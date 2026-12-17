# projects/surrogate-model/src/surrogate_model/models/painn/surrogate.py


import math
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import polars as pl
import pyarrow as pa
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lynceus_core.logging import get_lynceus_logger

from surrogate_model.common.data import compute_labels
from surrogate_model.common.io import CONFORMERS_COLUMN
from surrogate_model.common.metrics import evaluation_metrics
from surrogate_model.common.model import (
    ModelSpec,
    ModelType,
    SurrogateModel,
    TargetType,
    TrainData,
    register_model,
)
from surrogate_model.models.painn.adapter import (
    ConformerDataset,
    PaiNNConfig,
    load_conformer_dataset,
    mol_binary_to_tensors,
)
from surrogate_model.models.painn.inference import predict_painn_raw
from surrogate_model.models.painn.lightning_module import (
    PaiNNDataModule,
    PaiNNLightningModule,
)
from surrogate_model.models.painn.model import PaiNNDockingSurrogate

logger = get_lynceus_logger()


@dataclass
class PaiNNSurrogate:
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    config: PaiNNConfig
    model: PaiNNDockingSurrogate
    requires_conformers: bool = True

    def _raw_to_scores(self, raw: np.ndarray) -> np.ndarray:
        if self.target_type == TargetType.CLASSIFICATION:
            return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
        return (-raw).astype(np.float32)

    def predict_dataset(self, ds: ConformerDataset) -> np.ndarray:
        raw = predict_painn_raw(self.model, ds.atomic_nums, ds.coords)
        return self._raw_to_scores(raw)

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        preprocessed_chunk: pa.Table | None,
        eligible: np.ndarray,
    ) -> np.ndarray:
        if preprocessed_chunk is None:
            raise RuntimeError("PaiNNSurrogate requires preprocessed_chunk.")
        df = pl.DataFrame(preprocessed_chunk).filter(pl.Series(eligible))
        atomic_nums: list[torch.Tensor] = []
        coords: list[torch.Tensor] = []
        for mol_bytes in df[CONFORMERS_COLUMN].to_list():
            z, c = mol_binary_to_tensors(
                mol_bytes,
                single_conformer=self.config.single_conformer,
                remove_hs=self.config.remove_hs,
            )
            atomic_nums.append(z)
            coords.append(c)
        raw = predict_painn_raw(self.model, atomic_nums, coords)
        return self._raw_to_scores(raw)

    def to_bundle(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "pool_tau": float(self.model.pool_tau),
            "state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
        }


def _from_painn_bundle(
    target_type: TargetType,
    feature_cols: list[str],
    payload: dict[str, Any],
) -> SurrogateModel:
    cfg = PaiNNConfig(**payload["config"])
    model = PaiNNDockingSurrogate(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_rbf=cfg.num_rbf,
        cutoff=cfg.cutoff,
        max_z=cfg.max_z,
        pool_tau=float(payload.get("pool_tau", cfg.tau_end)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return PaiNNSurrogate(
        model_type=ModelType.PAINN,
        target_type=target_type,
        feature_cols=feature_cols,
        config=cfg,
        model=model,
    )


def _compute_init_bias(train_ds: ConformerDataset, target_type: TargetType) -> float:
    targets = train_ds.targets
    if target_type == TargetType.CLASSIFICATION:
        pos_rate = float(targets.mean().item())
        pos_rate = min(max(pos_rate, 1e-5), 1.0 - 1e-5)
        return math.log(pos_rate / (1.0 - pos_rate))
    return float(targets.median().item())


def _train_painn(data: TrainData) -> tuple[SurrogateModel, dict[str, Any]]:
    if not data.train_preprocessed_paths or data.validation_preprocessed_path is None:
        raise ValueError(
            "Model 'painn' requires --train-preprocessed and --validation-preprocessed."
        )

    L.seed_everything(data.random_seed, workers=True)
    cfg = PaiNNConfig(**data.hyperparameters)

    train_ds, _ = load_conformer_dataset(
        preprocessed_paths=data.train_preprocessed_paths,
        labels_paths=data.train_labels_paths,
        threshold=data.threshold,
        target_type=data.target_type,
        config=cfg,
        feature_paths=data.train_features_paths or None,
    )
    val_ds, val_raw_affinity = load_conformer_dataset(
        preprocessed_paths=[data.validation_preprocessed_path],
        labels_paths=[data.validation_labels_path],
        threshold=data.threshold,
        target_type=data.target_type,
        config=cfg,
        feature_paths=(
            [data.validation_features_path] if data.validation_features_path else None
        ),
    )

    init_bias = _compute_init_bias(train_ds, data.target_type)
    lit_module = PaiNNLightningModule(
        config=cfg,
        target_type=data.target_type,
        threshold=data.threshold,
        init_bias=init_bias,
    )
    datamodule = PaiNNDataModule(train_ds, val_ds, config=cfg)

    use_gpu = torch.cuda.is_available()
    precision = (
        "bf16-mixed"
        if (use_gpu and torch.cuda.is_bf16_supported())
        else ("16-mixed" if use_gpu else "32-true")
    )

    fit_start_time = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=data.scratch_dir) as ckpt_dir:
        ckpt_cb = ModelCheckpoint(
            dirpath=ckpt_dir,
            filename="best",
            monitor="val/bedroc_160_9",
            mode="max",
            save_top_k=1,
        )
        trainer = L.Trainer(
            max_epochs=cfg.max_epochs,
            accelerator="gpu" if use_gpu else "cpu",
            devices=1,
            precision=precision,
            gradient_clip_val=cfg.max_grad_norm,
            accumulate_grad_batches=cfg.grad_accum_steps,
            callbacks=[ckpt_cb, LearningRateMonitor(logging_interval="epoch")],
            default_root_dir=ckpt_dir,
            enable_model_summary=False,
        )
        trainer.fit(lit_module, datamodule=datamodule)

        if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).is_file():
            best_lit = PaiNNLightningModule.load_from_checkpoint(
                ckpt_cb.best_model_path,
                config=cfg,
                target_type=data.target_type,
                threshold=data.threshold,
            )
            trained_model = best_lit.model
        else:
            trained_model = lit_module.model

    trained_model.eval()
    logger.info(
        "Trained model",
        model_type=str(ModelType.PAINN),
        target_type=str(data.target_type),
        samples=len(train_ds),
        duration_seconds=round(time.perf_counter() - fit_start_time, 3),
    )

    surrogate = PaiNNSurrogate(
        model_type=ModelType.PAINN,
        target_type=data.target_type,
        feature_cols=[],
        config=cfg,
        model=trained_model,
    )

    y_val_classification = compute_labels(val_raw_affinity, threshold=data.threshold)
    val_metrics = evaluation_metrics(
        y_val_classification,
        surrogate.predict_dataset(val_ds),
        percents=data.eval_percents,
    )
    logger.info(
        "Evaluation metrics generated",
        dataset_name="Validation",
        metrics=val_metrics,
    )

    return surrogate, {
        "num_train_samples": len(train_ds),
        "metrics": val_metrics.to_dicts(),
    }


register_model(
    ModelSpec(
        model_type=ModelType.PAINN,
        supported_targets=frozenset({TargetType.CLASSIFICATION, TargetType.REGRESSION}),
        default_target=TargetType.REGRESSION,
        requires_features=False,
        requires_conformers=True,
        train_fn=_train_painn,
        from_bundle_fn=_from_painn_bundle,
        default_config_fn=lambda _tt: asdict(PaiNNConfig()),
    )
)
