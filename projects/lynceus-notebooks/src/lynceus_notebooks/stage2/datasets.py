# projects/lynceus-notebooks/src/lynceus_notebooks/stage2/datasets.py


import numpy as np
from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer
from chemprop.utils import make_mol
from torch.utils.data import DataLoader


def build_datapoint(
    smiles: str,
    x_d: np.ndarray | None,
    target: float | None,
    weight: float,
) -> MoleculeDatapoint:
    return MoleculeDatapoint(
        mol=make_mol(smiles, False, False, False, False),
        y=None if target is None else np.asarray([target], dtype=np.float32),
        weight=weight,
        x_d=x_d,
        name=smiles,
    )


def build_datapoints(
    smiles: list[str],
    descriptors: np.ndarray,
    targets: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> list[MoleculeDatapoint]:
    has_descriptors = descriptors.shape[1] > 0
    return [
        build_datapoint(
            smi,
            descriptors[i].astype(np.float32) if has_descriptors else None,
            None if targets is None else float(targets[i]),
            1.0 if weights is None else float(weights[i]),
        )
        for i, smi in enumerate(smiles)
    ]


def build_loader(
    datapoints: list[MoleculeDatapoint],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    cache: bool,
) -> DataLoader:
    dataset = MoleculeDataset(datapoints, SimpleMoleculeMolGraphFeaturizer())
    dataset.cache = cache
    return build_dataloader(
        dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle
    )
