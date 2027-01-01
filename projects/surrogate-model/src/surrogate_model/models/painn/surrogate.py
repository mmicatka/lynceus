# projects/surrogate-model/src/surrogate_model/models/painn/surrogate.py


import gc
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
from lightning.pytorch.loggers import CSVLogger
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

LIGHTNING_CKPT_BYTES_KEY = "lightning_ckpt_bytes"
MODEL_PREFIX = "model."


class EpochMetricsLogger(L.Callback):
    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return

        metrics: dict[str, float] = {}
        for key, val in trainer.callback_metrics.items():
            if isinstance(val, torch.Tensor) and val.numel() == 1:
                metrics[key] = round(float(val.detach().cpu().item()), 5)

        if not metrics:
            return

        lr = None
        if trainer.optimizers:
            lr = trainer.optimizers[0].param_groups[0].get("lr")

        logger.info(
            "Epoch metrics",
            epoch=trainer.current_epoch,
            step=trainer.global_step,
            lr=round(float(lr), 7) if lr is not None else None,
            **metrics,
        )


@dataclass
class PaiNNSurrogate:
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    config: PaiNNConfig
    model: PaiNNDockingSurrogate
    requires_conformers: bool = True
    lightning_ckpt_bytes: bytes | None = None

    @classmethod
    def load(cls, path: Path) -> "PaiNNSurrogate":
        ckpt_path = Path(path)
        with torch.serialization.safe_globals([TargetType, PaiNNConfig]):
            lit = PaiNNLightningModule.load_from_checkpoint(
                ckpt_path,
                map_location="cpu",
                weights_only=False,
            )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        lit.eval()

        hparams = getattr(lit, "hparams", None)
        raw_hparams = ckpt.get("hyper_parameters", {}) if isinstance(ckpt, dict) else {}

        raw_target = getattr(lit, "target_type", None)
        if raw_target is None and hparams is not None:
            raw_target = hparams.get("target_type")
        if raw_target is None and isinstance(raw_hparams, dict):
            raw_target = raw_hparams.get("target_type")
        target_type = _resolve_target_type(raw_target, TargetType.REGRESSION)

        raw_cfg = getattr(lit, "config", None)
        if raw_cfg is None and hparams is not None:
            raw_cfg = hparams.get("config")
        if raw_cfg is None and isinstance(raw_hparams, dict):
            raw_cfg = raw_hparams.get("config")
        config = _resolve_painn_config(raw_cfg, PaiNNConfig())

        model = getattr(lit, "model", None)
        if model is None:
            raise AttributeError(
                "PaiNNLightningModule does not expose a 'model' attribute"
            )
        model.eval()

        return cls(
            model_type=ModelType.PAINN,
            target_type=target_type,
            feature_cols=[],
            config=config,
            model=model,
            lightning_ckpt_bytes=ckpt_path.read_bytes(),
        )

    def save(self, path: Path) -> None:
        if self.lightning_ckpt_bytes is not None:
            path.write_bytes(self.lightning_ckpt_bytes)
            return

        lit = PaiNNLightningModule(
            config=self.config,
            target_type=self.target_type,
            threshold=0.0,
        )
        lit.model.load_state_dict(self.model.state_dict(), strict=True)
        torch.save(
            {
                "state_dict": lit.state_dict(),
                "hyper_parameters": {
                    "config": asdict(self.config),
                    "target_type": str(self.target_type),
                    "threshold": 0.0,
                    "pool_tau": float(self.model.pool_tau),
                },
            },
            path,
            _use_new_zipfile_serialization=True,
        )

    def _raw_to_scores(self, raw: np.ndarray) -> np.ndarray:
        if self.target_type == TargetType.BINARY:
            return (1.0 / (1.0 + np.exp(-raw))).astype(np.float32)
        return (-raw).astype(np.float32)

    def predict_dataset(self, ds: ConformerDataset) -> np.ndarray:
        raw = predict_painn_raw(
            self.model,
            ds.atomic_nums,
            ds.coords,
            max_batch_size=self.config.val_batch_size,
        )
        return self._raw_to_scores(raw)

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        eligible: np.ndarray,
    ) -> np.ndarray:
        df = pl.DataFrame(featurized_chunk).filter(pl.Series(eligible))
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
        bundle: dict[str, Any] = {
            "config": asdict(self.config),
            "pool_tau": float(self.model.pool_tau),
            "state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
        }
        if self.lightning_ckpt_bytes is not None:
            bundle[LIGHTNING_CKPT_BYTES_KEY] = self.lightning_ckpt_bytes
        return bundle


def _strip_model_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    if not state_dict:
        return state_dict
    if all(k.startswith(MODEL_PREFIX) for k in state_dict):
        return {k[len(MODEL_PREFIX) :]: v for k, v in state_dict.items()}
    return state_dict


def _load_from_lightning_ckpt_bytes(
    ckpt_bytes: bytes,
    target_type: TargetType,
    fallback_config: PaiNNConfig,
    fallback_pool_tau: float,
) -> tuple[PaiNNDockingSurrogate, PaiNNConfig, float]:
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "best.ckpt"
        ckpt_path.write_bytes(ckpt_bytes)

        with torch.serialization.safe_globals([TargetType, PaiNNConfig]):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    hparams = ckpt.get("hyper_parameters", {}) if isinstance(ckpt, dict) else {}
    raw_cfg = hparams.get("config")
    if isinstance(raw_cfg, PaiNNConfig):
        cfg = raw_cfg
    elif isinstance(raw_cfg, dict):
        cfg = PaiNNConfig(**raw_cfg)
    else:
        cfg = fallback_config

    resolved_target = hparams.get("target_type", target_type)
    if isinstance(resolved_target, str):
        resolved_target = TargetType(resolved_target)

    pool_tau = float(hparams.get("pool_tau", fallback_pool_tau))
    model = PaiNNDockingSurrogate(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_rbf=cfg.num_rbf,
        cutoff=cfg.cutoff,
        max_z=cfg.max_z,
        pool_tau=pool_tau,
    )

    raw_state_dict = ckpt.get("state_dict", {}) if isinstance(ckpt, dict) else {}
    model.load_state_dict(_strip_model_prefix(raw_state_dict), strict=True)
    model.eval()
    return model, cfg, pool_tau


def _from_painn_bundle(
    target_type: TargetType,
    feature_cols: list[str],
    payload: dict[str, Any],
) -> SurrogateModel:
    fallback_cfg = PaiNNConfig(**payload["config"])
    fallback_pool_tau = float(payload.get("pool_tau", fallback_cfg.tau_end))

    ckpt_bytes = payload.get(LIGHTNING_CKPT_BYTES_KEY)
    if isinstance(ckpt_bytes, (bytes, bytearray)) and len(ckpt_bytes) > 0:
        model, cfg, _ = _load_from_lightning_ckpt_bytes(
            bytes(ckpt_bytes),
            target_type=target_type,
            fallback_config=fallback_cfg,
            fallback_pool_tau=fallback_pool_tau,
        )
        return PaiNNSurrogate(
            model_type=ModelType.PAINN,
            target_type=target_type,
            feature_cols=feature_cols,
            config=cfg,
            model=model,
            lightning_ckpt_bytes=bytes(ckpt_bytes),
        )

    model = PaiNNDockingSurrogate(
        hidden_dim=fallback_cfg.hidden_dim,
        num_layers=fallback_cfg.num_layers,
        num_rbf=fallback_cfg.num_rbf,
        cutoff=fallback_cfg.cutoff,
        max_z=fallback_cfg.max_z,
        pool_tau=fallback_pool_tau,
    )
    state_dict = _strip_model_prefix(payload["state_dict"])
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return PaiNNSurrogate(
        model_type=ModelType.PAINN,
        target_type=target_type,
        feature_cols=feature_cols,
        config=fallback_cfg,
        model=model,
    )


def _compute_init_bias(train_ds: ConformerDataset, target_type: TargetType) -> float:
    targets = train_ds.targets
    if target_type == TargetType.BINARY:
        pos_rate = float(targets.mean().item())
        pos_rate = min(max(pos_rate, 1e-5), 1.0 - 1e-5)
        return math.log(pos_rate / (1.0 - pos_rate))
    return float(targets.median().item())


def _train_painn(data: TrainData) -> tuple[SurrogateModel, dict[str, Any]]:
    if not data.train_features_paths or data.validation_features_path is None:
        raise ValueError(
            "Model 'painn' requires --train-features and --validation-features."
        )

    L.seed_everything(data.random_seed, workers=True)
    cfg = PaiNNConfig(**data.hyperparameters)

    train_ds, _ = load_conformer_dataset(
        feature_paths=data.train_features_paths,
        labels_paths=data.train_labels_paths,
        threshold=data.threshold,
        target_type=data.target_type,
        config=cfg,
    )
    val_ds, val_raw_affinity = load_conformer_dataset(
        feature_paths=[data.validation_features_path],
        labels_paths=[data.validation_labels_path],
        threshold=data.threshold,
        target_type=data.target_type,
        config=cfg,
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

    lightning_ckpt_bytes: bytes | None = None

    fit_start_time = time.perf_counter()
    best_model_score: float | None = None
    checkpoint_restored = False

    logger.info(
        "Starting PaiNN training",
        model_type=str(ModelType.PAINN),
        target_type=str(data.target_type),
        train_samples=len(train_ds),
        val_samples=len(val_ds),
        seed=data.random_seed,
        precision=precision,
        max_epochs=cfg.max_epochs,
        grad_accum_steps=cfg.grad_accum_steps,
        init_bias=round(init_bias, 5),
        monitor="val/bedroc_160_9",
    )

    with tempfile.TemporaryDirectory(dir=data.scratch_dir) as ckpt_dir:
        csv_logger = CSVLogger(save_dir=ckpt_dir, name="painn_logs")
        epoch_logger = EpochMetricsLogger()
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
            callbacks=[
                ckpt_cb,
                epoch_logger,
                LearningRateMonitor(logging_interval="epoch"),
            ],
            logger=csv_logger,
            default_root_dir=ckpt_dir,
            enable_model_summary=False,
            enable_progress_bar=False,
        )

        trainer.fit(lit_module, datamodule=datamodule)

        if ckpt_cb.best_model_score is not None:
            best_model_score = float(ckpt_cb.best_model_score.detach().cpu().item())

        if ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).is_file():
            best_ckpt_path = Path(ckpt_cb.best_model_path)
            lightning_ckpt_bytes = best_ckpt_path.read_bytes()
            with torch.serialization.safe_globals([TargetType, PaiNNConfig]):
                best_lit = PaiNNLightningModule.load_from_checkpoint(
                    best_ckpt_path,
                    config=cfg,
                    target_type=data.target_type,
                    threshold=data.threshold,
                    map_location="cpu",
                )
            trained_model = best_lit.model
            checkpoint_restored = True
            del best_lit
        else:
            logger.warning(
                "No best checkpoint found; falling back to final epoch weights",
                model_type=str(ModelType.PAINN),
                monitor="val/bedroc_160_9",
            )
            trained_model = lit_module.model.cpu()

    del trainer, lit_module, datamodule
    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()

    trained_model = trained_model.to("cuda" if use_gpu else "cpu")
    trained_model.eval()

    fit_duration_s = round(time.perf_counter() - fit_start_time, 3)
    logger.info(
        "Trained model",
        model_type=str(ModelType.PAINN),
        target_type=str(data.target_type),
        train_samples=len(train_ds),
        val_samples=len(val_ds),
        checkpoint_restored=checkpoint_restored,
        best_val_bedroc_160_9=(
            round(best_model_score, 5) if best_model_score is not None else None
        ),
        ckpt_bytes=len(lightning_ckpt_bytes) if lightning_ckpt_bytes else 0,
        duration_seconds=fit_duration_s,
    )

    surrogate = PaiNNSurrogate(
        model_type=ModelType.PAINN,
        target_type=data.target_type,
        feature_cols=[],
        config=cfg,
        model=trained_model,
        lightning_ckpt_bytes=lightning_ckpt_bytes,
    )

    y_val_binary = compute_labels(val_raw_affinity, threshold=data.threshold)
    val_scores = surrogate.predict_dataset(val_ds)
    val_metrics = evaluation_metrics(
        y_val_binary,
        val_scores,
        percents=data.eval_percents,
    )
    metrics_rows = val_metrics.to_dicts()
    summary_metrics = metrics_rows[0] if len(metrics_rows) == 1 else metrics_rows

    logger.info(
        "Evaluation metrics generated",
        dataset_name="Validation",
        val_samples=len(val_ds),
        val_positives=int(np.sum(y_val_binary)),
        score_min=float(np.min(val_scores)) if len(val_scores) else None,
        score_max=float(np.max(val_scores)) if len(val_scores) else None,
        metrics=summary_metrics,
    )

    return surrogate, {
        "num_train_samples": len(train_ds),
        "metrics": val_metrics.to_dicts(),
    }


def _resolve_target_type(value: Any, fallback: TargetType) -> TargetType:
    if isinstance(value, TargetType):
        return value
    if isinstance(value, str):
        return TargetType(value)
    return fallback


def _resolve_painn_config(value: Any, fallback: PaiNNConfig) -> PaiNNConfig:
    if isinstance(value, PaiNNConfig):
        return value
    if isinstance(value, dict):
        return PaiNNConfig(**value)
    return fallback


register_model(
    ModelSpec(
        model_type=ModelType.PAINN,
        supported_targets=frozenset({TargetType.BINARY, TargetType.REGRESSION}),
        default_target=TargetType.REGRESSION,
        requires_features=True,
        requires_conformers=True,
        train_fn=_train_painn,
        from_bundle_fn=_from_painn_bundle,
        load_fn=PaiNNSurrogate.load,
        default_config_fn=lambda _tt: asdict(PaiNNConfig()),
    )
)
