import lightning as L
import numpy as np
import torch
import torch.nn as nn
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from surrogate_model.common.metrics import BEDROC_ALPHA_TOP_1_PCT, bedroc_score
from torch.utils.data import DataLoader

from lynceus_notebooks.experiments.painn.painn_surrogate import (
    PaiNNDockingSurrogate,
    TailRankingDockingLoss,
)
from lynceus_notebooks.experiments.painn.train_painn import (
    ConformerDataset,
    collate_conformers,
)


class PaiNNLightningModule(L.LightningModule):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 20,
        cutoff: float = 5.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 2,
        tau_start: float = 0.50,
        tau_end: float = 0.15,
        rank_weight: float = 0.5,
        tail_quantile: float = 0.05,
        margin: float = 0.25,
        huber_delta: float = 1.0,
        init_bias: float | None = None,
        active_top_pct: float = 0.01,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.tau_start = tau_start
        self.tau_end = tau_end
        self.active_top_pct = active_top_pct

        self.model = PaiNNDockingSurrogate(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_rbf=num_rbf,
            cutoff=cutoff,
            pool_tau=tau_start,
        )
        if init_bias is not None:
            readout_layers = [
                m
                for m in self.model.modules()
                if isinstance(m, nn.Linear) and m.out_features == 1
            ]
            if readout_layers and readout_layers[-1].bias is not None:
                readout_layers[-1].bias.data.fill_(float(init_bias))

        self.criterion = TailRankingDockingLoss(
            rank_weight=rank_weight,
            tail_quantile=tail_quantile,
            margin=margin,
            huber_delta=huber_delta,
        )
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []

    def forward(
        self,
        atomic_nums: torch.Tensor,
        coords: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(atomic_nums, coords, atom_mask)

    def on_train_epoch_start(self) -> None:
        max_epochs = max(1, (self.trainer.max_epochs or 1) - 1)
        progress = min(1.0, self.current_epoch / max_epochs)
        tau = self.tau_start + progress * (self.tau_end - self.tau_start)
        self.model.pool_tau = float(tau)
        self.log("train/tau", self.model.pool_tau, on_step=False, on_epoch=True)

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        preds = self(batch["atomic_nums"], batch["coords"], batch["atom_mask"])
        loss = self.criterion(preds, batch["scores"])
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["scores"].size(0),
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        with torch.autocast(device_type=self.device.type, enabled=False):
            preds = self(batch["atomic_nums"], batch["coords"], batch["atom_mask"])
            loss = self.criterion(preds, batch["scores"])
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["scores"].size(0),
            sync_dist=True,
        )
        self._val_preds.append(preds.detach())
        self._val_targets.append(batch["scores"].detach())

    def on_validation_epoch_end(self) -> None:
        if not self._val_preds:
            return

        preds = torch.cat(self._val_preds, dim=0)
        targets = torch.cat(self._val_targets, dim=0)
        self._val_preds.clear()
        self._val_targets.clear()

        if self.trainer.world_size > 1:
            gathered_preds = self.all_gather(preds)
            gathered_targets = self.all_gather(targets)
            assert isinstance(gathered_preds, torch.Tensor)
            assert isinstance(gathered_targets, torch.Tensor)
            preds = gathered_preds.reshape(-1)
            targets = gathered_targets.reshape(-1)

        preds_np = preds.float().cpu().numpy()
        targets_np = targets.float().cpu().numpy()
        y_true = targets_np <= np.quantile(targets_np, self.active_top_pct)
        val_bedroc = bedroc_score(
            y_true=y_true,
            y_prob=-preds_np,
            alpha=BEDROC_ALPHA_TOP_1_PCT,
        )
        self.log(
            "val/bedroc_160_9",
            float(val_bedroc),
            prog_bar=True,
        )

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        max_epochs = self.trainer.max_epochs or 40
        warmup = min(self.warmup_epochs, max(1, max_epochs - 1))

        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs - warmup),
            eta_min=self.lr * 0.01,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }


class PaiNNDataModule(L.LightningDataModule):
    def __init__(
        self,
        train_ds: ConformerDataset,
        val_ds: ConformerDataset,
        batch_size: int = 128,
        val_batch_size: int = 256,
        num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_conformers,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.val_batch_size,
            shuffle=False,
            collate_fn=collate_conformers,
            num_workers=self.num_workers,
            pin_memory=True,
        )
