import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from lynceus_notebooks.experiments.painn.painn_surrogate import (
    PaiNNDockingSurrogate,
    TailRankingDockingLoss,
)


@dataclass
class TrainConfig:
    batch_size: int = 64  # Keep >= 64 so each batch contains ~3-4 top-5% tail binders
    grad_accum_steps: int = (
        1  # Increase (e.g., 2-4) if using K > 1 conformers on 8 GB VRAM
    )
    epochs: int = 30
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    max_grad_norm: float = 1.0
    tau_start: float = 0.50  # Soft-min pooling temperature schedule (multi-conformer)
    tau_end: float = 0.15
    num_workers: int = 4
    ckpt_dir: str = "checkpoints_painn"


class ConformerDataset(Dataset):
    """
    Expects pre-stripped heavy-atom arrays per molecule:
      - Single-conformer: atomic_nums (N,), coords (N, 3)
      - Multi-conformer:  atomic_nums (K, N), coords (K, N, 3)
    """

    def __init__(
        self,
        atomic_nums: list[torch.Tensor],
        coords: list[torch.Tensor],
        scores: torch.Tensor,
    ):
        self.atomic_nums = atomic_nums
        self.coords = coords
        self.scores = scores.to(torch.float32)

    def __len__(self) -> int:
        return len(self.scores)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # ty: ignore[lost-keyword-for-regular-parameter]
        return self.atomic_nums[idx], self.coords[idx], self.scores[idx]


def collate_conformers(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """
    Dynamically pads each batch to its local max heavy-atom count N_max (and K_max)
    to minimize O(N^2) pairwise memory and compute on an 8 GB GPU.
    """
    nums_list, coords_list, scores_list = zip(*batch)
    scores = torch.stack(scores_list)
    is_multi = nums_list[0].dim() == 2

    if not is_multi:
        B = len(nums_list)
        max_n = max(x.shape[0] for x in nums_list)
        atomic_nums = torch.zeros((B, max_n), dtype=torch.long)
        coords = torch.zeros((B, max_n, 3), dtype=torch.float32)
        atom_mask = torch.zeros((B, max_n), dtype=torch.bool)

        for i, (z, c) in enumerate(zip(nums_list, coords_list)):
            n = z.shape[0]
            atomic_nums[i, :n] = z
            coords[i, :n] = c
            atom_mask[i, :n] = True

        return {
            "atomic_nums": atomic_nums,
            "coords": coords,
            "atom_mask": atom_mask,
            "scores": scores,
        }

    B = len(nums_list)
    max_k = max(x.shape[0] for x in nums_list)
    max_n = max(x.shape[1] for x in nums_list)

    atomic_nums = torch.zeros((B, max_k, max_n), dtype=torch.long)
    coords = torch.zeros((B, max_k, max_n, 3), dtype=torch.float32)
    atom_mask = torch.zeros((B, max_k, max_n), dtype=torch.bool)
    conf_mask = torch.zeros((B, max_k), dtype=torch.bool)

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
        "scores": scores,
    }


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_painn(
    model: PaiNNDockingSurrogate,
    train_dataset: ConformerDataset,
    cfg: TrainConfig,
    device: torch.device = torch.device("cuda"),
) -> PaiNNDockingSurrogate:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = model.to(device)
    criterion = TailRankingDockingLoss(
        rank_weight=0.5,
        margin=0.25,
        tail_quantile=0.05,
        huber_delta=1.0,
    )

    loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
        collate_fn=collate_conformers,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = max(1, len(loader) // cfg.grad_accum_steps)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=cfg.min_lr / cfg.lr,
    )

    ckpt_path = Path(cfg.ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        # Anneal conformer soft-min temperature from smooth exploration to sharp min
        frac = (epoch - 1) / max(1, cfg.epochs - 1)
        model.pool_tau = cfg.tau_start + frac * (cfg.tau_end - cfg.tau_start)

        running_loss = 0.0
        num_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader, start=1):
            atomic_nums = batch["atomic_nums"].to(device, non_blocking=True)
            coords = batch["coords"].to(device, non_blocking=True)
            atom_mask = batch["atom_mask"].to(device, non_blocking=True)
            scores = batch["scores"].to(device, non_blocking=True)
            conf_mask = (
                batch["conf_mask"].to(device, non_blocking=True)
                if "conf_mask" in batch
                else None
            )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(atomic_nums, coords, atom_mask, conf_mask=conf_mask)
                loss = criterion(preds, scores) / cfg.grad_accum_steps

            loss.backward()
            running_loss += loss.item() * cfg.grad_accum_steps
            num_batches += 1

            if step % cfg.grad_accum_steps == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        epoch_loss = running_loss / max(1, num_batches)
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"Loss: {epoch_loss:.4f} | tau: {model.pool_tau:.3f} | LR: {lr_now:.2e}"
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_loss,
                },
                ckpt_path / "painn_best.pt",
            )

    return model
