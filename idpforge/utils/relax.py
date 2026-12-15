# Adapted from https://github.com/aqlaboratory/openfold/blob/main/openfold/utils/script_utils.py
# Copyright 2021 AlQuraishi Laboratory
# Copyright 2021 DeepMind Technologies Limited

import gc
import io
import logging
import os
import time
import numpy as np
from openfold.np import residue_constants, protein
from openfold.np.relax import relax, amber_minimize
from openfold.np.relax import utils as relax_utils
import openmm
from openmm import app as openmm_app
from openmm import OpenMMException

logging.basicConfig()
logger = logging.getLogger(__file__)
logger.setLevel(level=logging.INFO)

FORCEFIELDS = {"amber99sb": "amber99sb.xml", "ff14sb": "amber14/protein.ff14SB.xml"}
_forcefield = FORCEFIELDS["ff14sb"]  # set by relax_protein from the relax config's "forcefield"


def _openmm_minimize(pdb_str, max_iterations, tolerance, stiffness,
        restraint_set, exclude_residues, use_gpu):
    """OpenFold's restrained minimization, run with the force field relax_protein selected."""
    pdb = openmm_app.PDBFile(io.StringIO(pdb_str))
    force_field = openmm_app.ForceField(_forcefield)
    system = force_field.createSystem(pdb.topology, constraints=openmm_app.HBonds)
    if stiffness > 0 * amber_minimize.ENERGY / (amber_minimize.LENGTH ** 2):
        amber_minimize._add_restraints(system, pdb, stiffness, restraint_set, exclude_residues)

    integrator = openmm.LangevinIntegrator(0, 0.01, 0.0)
    platform = openmm.Platform.getPlatformByName("CUDA" if use_gpu else "CPU")
    simulation = openmm_app.Simulation(pdb.topology, system, integrator, platform)
    simulation.context.setPositions(pdb.positions)

    ret = {}
    state = simulation.context.getState(getEnergy=True, getPositions=True)
    ret["einit"] = state.getPotentialEnergy().value_in_unit(amber_minimize.ENERGY)
    ret["posinit"] = state.getPositions(asNumpy=True).value_in_unit(amber_minimize.LENGTH)
    simulation.minimizeEnergy(maxIterations=max_iterations, tolerance=tolerance)
    state = simulation.context.getState(getEnergy=True, getPositions=True)
    ret["efinal"] = state.getPotentialEnergy().value_in_unit(amber_minimize.ENERGY)
    ret["pos"] = state.getPositions(asNumpy=True).value_in_unit(amber_minimize.LENGTH)
    ret["min_pdb"] = amber_minimize._get_pdb_string(simulation.topology, state.getPositions())
    return ret


# OpenFold fixes its minimizer to amber99sb; the version above takes the force field from the relax config
amber_minimize._openmm_minimize = _openmm_minimize


def _process(self, *, prot, cif_output=False):
    """OpenFold's AmberRelaxation.process, writing the last minimization's own atom names with its coordinates."""
    out = amber_minimize.run_pipeline(
        prot=prot, max_iterations=self._max_iterations, tolerance=self._tolerance,
        stiffness=self._stiffness, exclude_residues=self._exclude_residues,
        max_outer_iterations=self._max_outer_iterations, use_gpu=self._use_gpu)
    rmsd = np.sqrt(np.sum((out["posinit"] - out["pos"]) ** 2) / out["posinit"].shape[0])
    debug_data = {"initial_energy": out["einit"], "final_energy": out["efinal"],
                  "attempts": out["min_attempts"], "rmsd": rmsd}
    # for histidine tautomers
    fresh = amber_minimize.clean_protein(prot)
    if sum(line.startswith(("ATOM", "HETATM")) for line in fresh.splitlines()) != len(out["pos"]):
        raise ValueError("The number of positions must match the number of atoms")
    min_pdb = relax_utils.overwrite_b_factors(out["min_pdb"], prot.b_factors)
    relax_utils.assert_equal_nonterminal_atom_types(protein.from_pdb_string(min_pdb).atom_mask, prot.atom_mask)
    violations = out["structural_violations"]["total_per_residue_violations_mask"]
    min_pdb = protein.add_pdb_headers(prot, min_pdb)
    output = protein.to_modelcif(protein.from_pdb_string(min_pdb)) if cif_output else min_pdb
    return output, debug_data, violations


relax.AmberRelaxation.process = _process

ring_AA = {residue_constants.restypes.index(a) for a in ["F", "Y", "W", "H", "P"]}


def relax_protein(config, model_device, unrelaxed_protein,
        output_dir, pdb_name, viol_threshold=0.02, viol_mask=None):
    global _forcefield
    config = dict(config)
    name = str(config.pop("forcefield", "ff14SB"))
    if name.lower() not in FORCEFIELDS:
        raise ValueError(f"relax forcefield must be amber99sb or ff14SB, got {name}")
    _forcefield = FORCEFIELDS[name.lower()]
    amber_relaxer = relax.AmberRelaxation(
        use_gpu=(model_device != "cpu"), **config,
    )

    t = time.perf_counter()
    visible_devices = os.getenv("CUDA_VISIBLE_DEVICES", default="")
    if type(model_device) is int:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(model_device)
    elif "," in model_device:
        os.environ["CUDA_VISIBLE_DEVICES"] = model_device

    struct_str = None
    viol = None
    try:
        try:
            struct_str, _, viol = amber_relaxer.process(prot=unrelaxed_protein, cif_output=False)
        except (ValueError, OpenMMException) as e:
            logger.info("Minimization failed...abort")
            print(f"       [RELAX] REJECT: minimization failed | {e}", flush=True)
            return 0
        aatype = unrelaxed_protein.aatype
        # Accept gate over the free residues (IDR + junctions)
        if viol_mask is None:
            viol_mask = np.ones(len(viol))
        free = viol_mask.astype(bool)
        n_free = int(free.sum())
        if n_free == 0:
            free = np.ones(len(viol), dtype=bool)
            n_free = len(viol)
        viol_free = viol * free

        # Ring-residue violation gate (free set)
        n_ring = sum(1 for a, f in zip(aatype, free) if f and a in ring_AA)
        ring_res = [f"{residue_constants.restypes[a]}{int(r)}"
                    for a, v, r in zip(aatype, viol_free, unrelaxed_protein.residue_index)
                    if bool(v) and a in ring_AA]
        if len(ring_res) > viol_threshold * n_ring:
            shown = ", ".join(ring_res[:10]) + (f" +{len(ring_res) - 10} more" if len(ring_res) > 10 else "")
            print(f"       [RELAX] REJECT: ring-AA {len(ring_res)}/{n_ring} viol "
                  f"(allow {int(viol_threshold * n_ring)}) | {shown}", flush=True)
            return 0

        # Accept gate over the free set
        viol_total = int(sum(viol_free))
        viol_frac = viol_total / n_free
        viol_cap = max(4, int(np.ceil(viol_threshold * n_free)))
        if viol_frac > viol_threshold or viol_total > viol_cap:
            reasons = []
            if viol_frac > viol_threshold:
                reasons.append(f"frac {viol_frac:.1%}>{viol_threshold:.0%}")
            if viol_total > viol_cap:
                reasons.append(f"count {viol_total}>cap {viol_cap}")
            print(f"       [RELAX] REJECT: {' & '.join(reasons)} | {viol_total}/{n_free} free res viol", flush=True)
            return 0

        # Restore CUDA_VISIBLE_DEVICES only if it was set on entry
        if visible_devices:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
        relaxation_time = time.perf_counter() - t
        relaxed_output = os.path.join(output_dir, f'{pdb_name}_relaxed.pdb')
        with open(relaxed_output, 'w') as fp:
            fp.write(struct_str)
        print(f"       [RELAX] Saved {relaxed_output} ({relaxation_time:.2f}s)", flush=True)
        return 1
    finally:
        del amber_relaxer
        struct_str = None
        viol = None
        gc.collect()
