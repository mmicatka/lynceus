# projects/candidates/src/candidates/preprocess/conformer_ensemble.py


import math
from dataclasses import dataclass

import dimorphite_dl
from rdkit import rdBase
from rdkit.Chem import (
    AddHs,
    AllChem,
    Mol,
    MolFromSmiles,
    MolToSmiles,
    RemoveHs,
    rdMolAlign,
    rdMolDescriptors,
)

# Silence RDKit stderr warnings; parse/embed failures are handled explicitly.
rdBase.DisableLog("rdApp.*")

MAX_PROTONATION_VARIANTS = 1
EMBED_SEED = 1000
EMBED_MAX_ITERS = 50
OPTIMIZE_MAX_ITERS = 80
MIN_RAW_CONFORMERS = 10
RAW_CONFS_PER_ROTATABLE_BOND = 6
PRE_PRUNE_RMSD_THRESHOLD = 0.50

# RT at 298.15 K in kcal/mol
GAS_CONSTANT_RT_298K = 0.00198720425864083 * 298.15


@dataclass(frozen=True, slots=True)
class ConformerConfig:
    num_raw_conformers: int = 40
    max_conformers: int = 16
    energy_window_kcal: float = 6.0
    rmsd_threshold: float = 0.75
    min_raw_conformers: int = MIN_RAW_CONFORMERS
    raw_confs_per_rotatable_bond: int = RAW_CONFS_PER_ROTATABLE_BOND
    pre_prune_rmsd_threshold: float = PRE_PRUNE_RMSD_THRESHOLD
    max_protonation_variants: int = MAX_PROTONATION_VARIANTS
    embed_seed: int = EMBED_SEED
    embed_max_iters: int = EMBED_MAX_ITERS
    optimize_max_iters: int = OPTIMIZE_MAX_ITERS


@dataclass(slots=True)
class ConformerResult:
    standardized_smiles: str
    mol_binary: bytes
    num_conformers: int
    energies: list[float]
    boltzmann_weights: list[float]


EMPTY_CONFORMER_RESULT = ConformerResult(
    standardized_smiles="",
    mol_binary=b"",
    num_conformers=0,
    energies=[],
    boltzmann_weights=[],
)


def build_embed_params(config: ConformerConfig) -> AllChem.EmbedParameters:
    params = AllChem.ETKDGv3()
    params.randomSeed = config.embed_seed
    params.maxIterations = config.embed_max_iters
    params.pruneRmsThresh = config.pre_prune_rmsd_threshold
    params.numThreads = 1
    return params


def _target_raw_conformers(mol: Mol, config: ConformerConfig) -> int:
    num_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    scaled = max(
        config.min_raw_conformers,
        num_rot * config.raw_confs_per_rotatable_bond,
    )
    return min(config.num_raw_conformers, scaled)


def standardize_protonation(smiles: str, max_variants: int) -> tuple[Mol | None, str]:
    variants = dimorphite_dl.protonate_smiles(
        smiles, validate_output=False, max_variants=max_variants
    )
    target_smiles = variants[0] if variants else smiles
    mol = MolFromSmiles(target_smiles)
    if mol is None:
        return None, ""
    canonical_smiles = MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return mol, canonical_smiles


def _optimize_and_sort(mol: Mol, max_iters: int) -> list[tuple[int, float]]:
    if AllChem.MMFFHasAllMoleculeParams(mol):
        results = AllChem.MMFFOptimizeMoleculeConfs(
            mol, numThreads=1, maxIters=max_iters
        )
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(
            mol, numThreads=1, maxIters=max_iters
        )

    converged = [
        (conf.GetId(), float(energy))
        for conf, (not_converged, energy) in zip(mol.GetConformers(), results)
        if not_converged != -1 and math.isfinite(energy)
    ]
    converged.sort(key=lambda item: item[1])
    return converged


def _symmetry_atom_maps(heavy_mol: Mol) -> list[list[tuple[int, int]]]:
    matches = heavy_mol.GetSubstructMatches(heavy_mol, uniquify=False)
    return [list(enumerate(match)) for match in matches]


def _symmetry_aware_rmsd(
    heavy_mol: Mol,
    prb_id: int,
    ref_id: int,
    atom_maps: list[list[tuple[int, int]]],
) -> float:
    best_rmsd = float("inf")
    for atom_map in atom_maps:
        rmsd = rdMolAlign.AlignMol(
            heavy_mol, heavy_mol, prbCid=prb_id, refCid=ref_id, atomMap=atom_map
        )
        if rmsd < best_rmsd:
            best_rmsd = rmsd
    return best_rmsd


def _filter_and_prune(
    mol: Mol,
    sorted_confs: list[tuple[int, float]],
    config: ConformerConfig,
) -> list[tuple[int, float]]:
    if not sorted_confs:
        return []

    min_energy = sorted_confs[0][1]
    in_window = [
        (conf_id, energy)
        for conf_id, energy in sorted_confs
        if (energy - min_energy) <= config.energy_window_kcal
    ]

    if len(in_window) <= 1 or config.rmsd_threshold <= 0.0:
        return in_window[: config.max_conformers]

    heavy_mol = RemoveHs(mol)
    atom_maps = _symmetry_atom_maps(heavy_mol)
    retained: list[tuple[int, float]] = [in_window[0]]

    for conf_id, energy in in_window[1:]:
        if len(retained) >= config.max_conformers:
            break

        is_diverse = all(
            _symmetry_aware_rmsd(heavy_mol, conf_id, kept_id, atom_maps)
            >= config.rmsd_threshold
            for kept_id, _ in retained
        )
        if is_diverse:
            retained.append((conf_id, energy))

    return retained


def _boltzmann_weights(energies: list[float]) -> list[float]:
    if not energies:
        return []
    min_energy = energies[0]
    raw = [math.exp(-(e - min_energy) / GAS_CONSTANT_RT_298K) for e in energies]
    total = sum(raw)
    if total <= 0.0:
        return [1.0 / len(energies)] * len(energies)
    return [w / total for w in raw]


def _pack_mol(mol: Mol, retained: list[tuple[int, float]], mol_id: str) -> Mol:
    packed = Mol(mol)
    packed.RemoveAllConformers()
    packed.SetProp("_Name", mol_id)

    for new_idx, (old_conf_id, energy) in enumerate(retained):
        conf_copy = AllChem.Conformer(mol.GetConformer(old_conf_id))
        conf_copy.SetId(new_idx)
        conf_copy.SetDoubleProp("energy", energy)
        packed.AddConformer(conf_copy, assignId=False)

    return packed


def generate_ligand_ensemble(
    mol_id: str,
    smiles: str,
    config: ConformerConfig,
    embed_params: AllChem.EmbedParameters,
) -> ConformerResult:
    base_mol, canonical_smiles = standardize_protonation(
        smiles, config.max_protonation_variants
    )
    if base_mol is None:
        return EMPTY_CONFORMER_RESULT

    raw_confs = _target_raw_conformers(base_mol, config)

    try:
        mol_with_hs = AddHs(base_mol)
    except Exception:
        return EMPTY_CONFORMER_RESULT

    conf_ids = AllChem.EmbedMultipleConfs(
        mol_with_hs,
        numConfs=raw_confs,
        params=embed_params,
    )
    if not conf_ids:
        return EMPTY_CONFORMER_RESULT

    sorted_confs = _optimize_and_sort(mol_with_hs, config.optimize_max_iters)
    retained = _filter_and_prune(mol_with_hs, sorted_confs, config)
    if not retained:
        return EMPTY_CONFORMER_RESULT

    energies = [energy for _, energy in retained]
    packed_mol = _pack_mol(mol_with_hs, retained, mol_id)

    return ConformerResult(
        standardized_smiles=canonical_smiles,
        mol_binary=packed_mol.ToBinary(),
        num_conformers=len(retained),
        energies=energies,
        boltzmann_weights=_boltzmann_weights(energies),
    )
