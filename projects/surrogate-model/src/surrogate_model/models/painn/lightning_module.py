# projects/surrogate-model/src/surrogate_model/models/painn/lightning_module.py


import math

import lightning as L
import numpy as np
import torch
import torch.nn as nn
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch.utils.data import DataLoader

from surrogate_model.common.metrics import BEDROC_ALPHA_TOP_1_PCT, bedroc_score
from surrogate_model.common.model import TargetType
from surrogate_model.models.painn.adapter import (
    ConformerDataset,
    PaiNNConfig,
    collate_conformers,
)
from surrogate_model.models.painn.model import (
    PaiNNDockingSurrogate,
    TailRankingDockingLoss,
)


class PaiNNLightningModule(L.LightningModule):
    def __init__(
        self,
        config: PaiNNConfig,
        target_type: TargetType,
        threshold: float,
        init_bias: float | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["config"])
        self.config = config
        self.target_type = target_type
        self.threshold = threshold

        self.model = PaiNNDockingSurrogate(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            num_rbf=config.num_rbf,
            cutoff=config.cutoff,
            max_z=config.max_z,
            pool_tau=config.tau_start,
        )
        if init_bias is not None:
            readout_layers = [
                m
                for m in self.model.modules()
                if isinstance(m, nn.Linear) and m.out_features == 1
            ]
            if readout_layers and readout_layers[-1].bias is not None:
                readout_layers[-1].bias.data.fill_(float(init_bias))

        self.criterion: nn.Module
        if target_type == TargetType.CLASSIFICATION:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = TailRankingDockingLoss(
                rank_weight=config.rank_weight,
                tail_quantile=config.tail_quantile,
                margin=config.margin,
                huber_delta=config.huber_delta,
            )

        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []

    def forward(
        self,
        atomic_nums: torch.Tensor,
        coords: torch.Tensor,
        atom_mask: torch.Tensor,
        conf_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(atomic_nums, coords, atom_mask, conf_mask=conf_mask)

    def on_train_epoch_start(self) -> None:
        max_epochs = max(1, (self.trainer.max_epochs or 1) - 1)
        progress = min(1.0, self.current_epoch / max_epochs)
        tau = self.config.tau_start + progress * (
            self.config.tau_end - self.config.tau_start
        )
        self.model.pool_tau = float(tau)
        self.log("train/tau", self.model.pool_tau, on_step=False, on_epoch=True)

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        preds = self(
            batch["atomic_nums"],
            batch["coords"],
            batch["atom_mask"],
            conf_mask=batch.get("conf_mask"),
        )
        loss = self.criterion(preds, batch["targets"])
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["targets"].size(0),
            sync_dist=True,
        )
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        with torch.autocast(device_type=self.device.type, enabled=False):
            preds = self(
                batch["atomic_nums"],
                batch["coords"],
                batch["atom_mask"],
                conf_mask=batch.get("conf_mask"),
            )
            loss = self.criterion(preds, batch["targets"])
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch["targets"].size(0),
            sync_dist=True,
        )
        self._val_preds.append(preds.detach())
        self._val_targets.append(batch["targets"].detach())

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

        if self.target_type == TargetType.CLASSIFICATION:
            y_true = targets_np > 0.5
            y_score = 1.0 / (1.0 + np.exp(-preds_np))
        else:
            y_true = targets_np <= self.threshold
            y_score = -preds_np

        val_bedroc = bedroc_score(
            y_true=y_true,
            y_prob=y_score,
            alpha=BEDROC_ALPHA_TOP_1_PCT,
        )
        self.log(
            "val/bedroc_160_9",
            float(val_bedroc) if not math.isnan(val_bedroc) else 0.0,
            prog_bar=True,
        )

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        max_epochs = self.trainer.max_epochs or self.config.max_epochs
        warmup = min(self.config.warmup_epochs, max(1, max_epochs - 1))

        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            total_iters=warmup,
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, max_epochs - warmup),
            eta_min=self.config.lr * 0.01,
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
        config: PaiNNConfig,
    ) -> None:
        super().__init__()
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.config = config

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=collate_conformers,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.config.num_workers > 0,
            drop_last=len(self.train_ds) >= self.config.batch_size,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.config.val_batch_size,
            shuffle=False,
            collate_fn=collate_conformers,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.config.num_workers > 0,
        )
