# projects/candidates/src/candidates/featurize/generators/unimol2.py


import json

import numpy as np
import pyarrow as pa
import torch
from rdkit.Chem import Mol

from .feature_generator import FeatureGenerator

BOLTZMANN_WEIGHTS_PROP = "_boltzmann_weights"


def attach_boltzmann_weights(mol: Mol, weights: list[float] | None) -> Mol:
    if weights:
        mol.SetProp(BOLTZMANN_WEIGHTS_PROP, json.dumps(weights))
    return mol


def _read_boltzmann_weights(mol: Mol) -> np.ndarray:
    num_confs = mol.GetNumConformers()
    if mol.HasProp(BOLTZMANN_WEIGHTS_PROP):
        weights = np.asarray(
            json.loads(mol.GetProp(BOLTZMANN_WEIGHTS_PROP)), dtype=np.float32
        )
        if len(weights) == num_confs:
            return weights
    return np.full(num_confs, 1.0 / max(1, num_confs), dtype=np.float32)


class UniMol2Feature(FeatureGenerator):
    name = "unimol2"
    device = "gpu"

    EMBEDDING_DIM = 768
    OUTPUT_DIM = EMBEDDING_DIM * 2  # Boltzmann-weighted mean + weighted std

    def __init__(
        self,
        model_size: str = "84m",
        conformer_batch_size: int = 128,
        remove_hs: bool = False,
    ) -> None:
        self._model_size = model_size
        self._conformer_batch_size = conformer_batch_size
        self._remove_hs = remove_hs
        self._repr_model = None

    def _get_model(self):
        if self._repr_model is None:
            from unimol_tools import UniMolRepr

            self._repr_model = UniMolRepr(
                data_type="molecule",
                remove_hs=self._remove_hs,
                model_name="unimol2",
                model_size=self._model_size,
                use_gpu=torch.cuda.is_available(),
            )
        return self._repr_model

    def compute_batch(self, batch: list[Mol]) -> list[list[float] | None]:
        if not batch:
            return []

        model = self._get_model()

        flat_atoms: list[list[str]] = []
        flat_coords: list[np.ndarray] = []
        mol_slices: list[tuple[int, int, np.ndarray]] = []

        for mol in batch:
            num_confs = mol.GetNumConformers()
            if num_confs == 0:
                mol_slices.append((0, 0, np.empty(0, dtype=np.float32)))
                continue

            atom_symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
            weights = _read_boltzmann_weights(mol)
            start = len(flat_atoms)

            for conf_idx in range(num_confs):
                coords = np.asarray(
                    mol.GetConformer(conf_idx).GetPositions(), dtype=np.float32
                )
                flat_atoms.append(atom_symbols)
                flat_coords.append(coords)

            mol_slices.append((start, len(flat_atoms), weights))

        if not flat_atoms:
            return [None] * len(batch)

        conformer_embeddings: list[np.ndarray] = []
        with (
            torch.inference_mode(),
            torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=torch.cuda.is_available(),
            ),
        ):
            for i in range(0, len(flat_atoms), self._conformer_batch_size):
                outputs = model.get_repr(
                    {
                        "atoms": flat_atoms[i : i + self._conformer_batch_size],
                        "coordinates": flat_coords[i : i + self._conformer_batch_size],
                    },
                    return_atomic_reprs=False,
                )
                conformer_embeddings.append(
                    np.asarray(outputs["cls_repr"], dtype=np.float32)
                )

        all_embeddings = np.concatenate(conformer_embeddings, axis=0)

        results: list[list[float] | None] = []
        for start, end, weights in mol_slices:
            if end <= start:
                results.append(None)
                continue

            emb = all_embeddings[start:end]  # (N_conf, 768)
            w = weights[:, None]  # (N_conf, 1)

            weighted_mean = np.sum(w * emb, axis=0)
            weighted_var = np.sum(w * np.square(emb - weighted_mean), axis=0)
            weighted_std = np.sqrt(np.maximum(weighted_var, 0.0))

            aggregated = np.concatenate([weighted_mean, weighted_std], axis=0)
            results.append(aggregated.astype(np.float16).tolist())

        return results

    def feature_field_name(self) -> str:
        return self.name

    def feature_field_type(self) -> pa.DataType:
        return pa.list_(pa.float16(), self.OUTPUT_DIM)

    def placeholder_value(self) -> list[float]:
        return [0.0] * self.OUTPUT_DIM
