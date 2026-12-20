# projects/surrogate-model/src/surrogate_model/models/painn/adapter.py


from dataclasses import dataclass

import polars as pl
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from surrogate_model.common.data import AFFINITY_COLUMN_NAME, compute_labels
from surrogate_model.common.io import CONFORMERS_COLUMN
from surrogate_model.common.model import TargetType


@dataclass(frozen=True)
class PaiNNConfig:
    hidden_dim: int = 128
    num_layers: int = 4
    num_rbf: int = 20
    cutoff: float = 5.0
    max_z: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    max_epochs: int = 30
    batch_size: int = 64
    val_batch_size: int = 128
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    tau_start: float = 0.50
    tau_end: float = 0.15
    rank_weight: float = 0.5
    tail_quantile: float = 0.05
    margin: float = 0.25
    huber_delta: float = 1.0
    active_top_pct: float = 0.01
    num_workers: int = 4
    single_conformer: bool = False
    remove_hs: bool = True


def mol_binary_to_tensors(
    mol_bytes: bytes,
    single_conformer: bool = False,
    remove_hs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    mol = Chem.Mol(mol_bytes)  # pyright: ignore[reportArgumentType, reportCallIssue]
    if remove_hs:
        mol = Chem.RemoveHs(mol)

    num_confs = mol.GetNumConformers()
    if num_confs == 0:
        raise ValueError("RDKit Mol contains zero conformers.")

    z_1d = torch.tensor(
        [atom.GetAtomicNum() for atom in mol.GetAtoms()],
        dtype=torch.long,
    )

    if single_conformer:
        pos = torch.tensor(
            mol.GetConformer(0).GetPositions(),
            dtype=torch.float32,
        )
        pos = pos - pos.mean(dim=0, keepdim=True)
        return z_1d, pos

    coords_list = []
    for cid in range(num_confs):
        pos = torch.tensor(
            mol.GetConformer(cid).GetPositions(),
            dtype=torch.float32,
        )
        pos = pos - pos.mean(dim=0, keepdim=True)
        coords_list.append(pos)

    coords = torch.stack(coords_list, dim=0)
    atomic_nums = z_1d.unsqueeze(0).expand(num_confs, -1)
    return atomic_nums, coords


class ConformerDataset(Dataset):
    def __init__(
        self,
        atomic_nums: list[torch.Tensor],
        coords: list[torch.Tensor],
        targets: torch.Tensor,
    ) -> None:
        self.atomic_nums = atomic_nums
        self.coords = coords
        self.targets = targets.to(torch.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # ty: ignore[lost-keyword-for-regular-parameter]
        return self.atomic_nums[idx], self.coords[idx], self.targets[idx]


def collate_conformers(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    nums_list, coords_list, targets_list = zip(*batch)
    targets = torch.stack(targets_list)
    is_multi = nums_list[0].dim() == 2

    if not is_multi:
        b = len(nums_list)
        max_n = max(x.shape[0] for x in nums_list)
        atomic_nums = torch.zeros((b, max_n), dtype=torch.long)
        coords = torch.zeros((b, max_n, 3), dtype=torch.float32)
        atom_mask = torch.zeros((b, max_n), dtype=torch.bool)

        for i, (z, c) in enumerate(zip(nums_list, coords_list)):
            n = z.shape[0]
            atomic_nums[i, :n] = z
            coords[i, :n] = c
            atom_mask[i, :n] = True

        return {
            "atomic_nums": atomic_nums,
            "coords": coords,
            "atom_mask": atom_mask,
            "targets": targets,
        }

    b = len(nums_list)
    max_k = max(x.shape[0] for x in nums_list)
    max_n = max(x.shape[1] for x in nums_list)

    atomic_nums = torch.zeros((b, max_k, max_n), dtype=torch.long)
    coords = torch.zeros((b, max_k, max_n, 3), dtype=torch.float32)
    atom_mask = torch.zeros((b, max_k, max_n), dtype=torch.bool)
    conf_mask = torch.zeros((b, max_k), dtype=torch.bool)

    for i, (z, c) in enumerate(zip(nums_list, coords_list)):
        k, n = z.shape
        atomic_nums[i, :k, :n] = z
        coords[i, :k, :n] = c
        atom_mask[i, :k, :n] = True
        conf_mask[i, :k] = True

    return {
        "atomic_nums": atomic_nums,
        "coords": coords,
        "atom_mask": atom_mask,
        "conf_mask": conf_mask,
        "targets": targets,
    }


def load_conformer_dataset(
    preprocessed_paths: list[str],
    labels_paths: list[str],
    threshold: float,
    target_type: TargetType,
    config: PaiNNConfig,
    feature_paths: list[str] | None = None,
) -> tuple[ConformerDataset, pl.Series]:
    lf_conf = (
        pl.scan_parquet(preprocessed_paths)
        .select(["id", CONFORMERS_COLUMN])
        .unique(subset=["id"], keep="first")
    )

    if feature_paths:
        lf_valid = (
            pl.scan_parquet(feature_paths)
            .filter(pl.all_horizontal(pl.col("^.*_valid$")))
            .select(["id"])
            .unique(subset=["id"], keep="first")
        )
        lf_conf = lf_conf.join(lf_valid, on="id", how="inner")

    lf_labels = (
        pl.scan_parquet(labels_paths)
        .select(["id", pl.col(AFFINITY_COLUMN_NAME).clip(upper_bound=0.0)])
        .unique(subset=["id"], keep="first")
    )

    df = lf_conf.join(lf_labels, on="id", how="inner").collect()

    atomic_nums: list[torch.Tensor] = []
    coords: list[torch.Tensor] = []
    for mol_bytes in df[CONFORMERS_COLUMN].to_list():
        z, c = mol_binary_to_tensors(
            mol_bytes,
            single_conformer=config.single_conformer,
            remove_hs=config.remove_hs,
        )
        atomic_nums.append(z)
        coords.append(c)

    raw_affinity = df[AFFINITY_COLUMN_NAME]
    if target_type == TargetType.BINARY:
        y = torch.tensor(
            compute_labels(raw_affinity, threshold=threshold), dtype=torch.float32
        )
    else:
        y = torch.tensor(raw_affinity.to_numpy(), dtype=torch.float32)

    return ConformerDataset(atomic_nums, coords, y), raw_affinity
