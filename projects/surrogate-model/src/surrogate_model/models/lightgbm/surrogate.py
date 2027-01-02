# src/surrogate_model/models/lightgbm/surrogate.py


import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
from lynceus_core.logging import get_lynceus_logger
from sklearn.model_selection import train_test_split

from surrogate_model.common.data import (
    compute_labels,
    flatten_features,
    prepare_dataset,
)
from surrogate_model.common.metrics import evaluation_metrics
from surrogate_model.common.model import (
    ModelSpec,
    ModelType,
    SurrogateModel,
    TargetType,
    TrainData,
    register_model,
)

logger = get_lynceus_logger()


@dataclass
class LightGBMSurrogate:
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    estimator: Any
    requires_conformers: bool = False

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        if self.target_type == TargetType.BINARY:
            probs = np.asarray(self.estimator.predict_proba(x))
            return probs[:, 1].astype(np.float32)
        preds = np.asarray(self.estimator.predict(x))
        return (-preds).astype(np.float32)

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        eligible: np.ndarray,
    ) -> np.ndarray:
        df = pl.DataFrame(featurized_chunk).filter(pl.Series(eligible))
        x = flatten_features(df, self.feature_cols)
        return self.predict_scores(x)

    def to_bundle(self) -> dict[str, Any]:
        return {"estimator": self.estimator}

    def save(self, path: Path) -> None:
        payload = {
            "model_type": str(self.model_type),
            "target_type": str(self.target_type),
            "feature_cols": list(self.feature_cols),
            "payload": self.to_bundle(),
        }
        with path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "LightGBMSurrogate":
        with path.open("rb") as f:
            bundle = pickle.load(f)
        return cls(
            model_type=ModelType(bundle["model_type"]),
            target_type=TargetType(bundle["target_type"]),
            feature_cols=list(bundle.get("feature_cols", [])),
            estimator=bundle["payload"]["estimator"],
        )


def _lightgbm_config(target_type: TargetType) -> dict[str, Any]:
    return {
        "objective": "binary" if target_type == TargetType.BINARY else "huber",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
    }


def _build_lightgbm(
    target_type: TargetType,
    random_state: int,
    hyperparameters: dict[str, Any] | None = None,
) -> Any:
    cfg = {**_lightgbm_config(target_type), **(hyperparameters or {})}
    cls = lgb.LGBMClassifier if target_type == TargetType.BINARY else lgb.LGBMRegressor
    return cls(
        **cfg,
        random_state=random_state,
        deterministic=True,
        force_row_wise=True,
    )


def _from_lightgbm_bundle(
    target_type: TargetType,
    feature_cols: list[str],
    payload: dict[str, Any],
) -> SurrogateModel:
    return LightGBMSurrogate(
        model_type=ModelType.LIGHTGBM,
        target_type=target_type,
        feature_cols=list(feature_cols),
        estimator=payload["estimator"],
    )


def _train_lightgbm(data: TrainData) -> tuple[SurrogateModel, dict[str, Any]]:
    if data.validation_features_path is None:
        raise ValueError("Model 'lightgbm' requires --validation-features.")

    x_initial, y_initial = prepare_dataset(
        data.train_features_paths,
        data.train_labels_paths,
        data.features,
        threshold=data.threshold,
        target_type=data.target_type,
    )

    if data.target_type == TargetType.BINARY:
        logger.info("dataset", label_bins=np.bincount(y_initial))
    else:
        logger.info(
            "dataset",
            samples=len(y_initial),
            min_affinity=float(y_initial.min()),
            median_affinity=float(np.median(y_initial)),
        )

    x_train, x_test, y_train, y_test = train_test_split(
        x_initial, y_initial, train_size=0.8, random_state=data.random_seed
    )

    estimator = _build_lightgbm(
        data.target_type,
        data.random_seed,
        hyperparameters=data.hyperparameters,
    )
    fit_start_time = time.perf_counter()
    estimator.fit(x_train, y_train)

    logger.info(
        "Trained model",
        model_type=str(ModelType.LIGHTGBM),
        target_type=str(data.target_type),
        samples=len(x_train),
        duration_seconds=round(time.perf_counter() - fit_start_time, 3),
    )

    surrogate = LightGBMSurrogate(
        model_type=ModelType.LIGHTGBM,
        target_type=data.target_type,
        feature_cols=list(data.features),
        estimator=estimator,
    )

    y_test_binary = (
        y_test
        if data.target_type == TargetType.BINARY
        else compute_labels(y_test, data.threshold)
    )
    split_metrics = evaluation_metrics(
        y_test_binary,
        surrogate.predict_scores(x_test),
        percents=data.eval_percents,
    )
    logger.info(
        "Evaluation metrics generated",
        dataset_name="Initial Split",
        metrics=split_metrics,
    )

    x_val, y_val_raw = prepare_dataset(
        [data.validation_features_path],
        [data.validation_labels_path],
        data.features,
        threshold=data.threshold,
        target_type=data.target_type,
    )
    y_val_binary = (
        y_val_raw
        if data.target_type == TargetType.BINARY
        else compute_labels(y_val_raw, data.threshold)
    )
    val_metrics = evaluation_metrics(
        y_val_binary,
        surrogate.predict_scores(x_val),
        percents=data.eval_percents,
    )
    logger.info(
        "Evaluation metrics generated",
        dataset_name="Validation",
        metrics=val_metrics,
    )

    return surrogate, {
        "num_train_samples": len(x_train),
        "metrics": val_metrics.to_dicts(),
    }


register_model(
    ModelSpec(
        model_type=ModelType.LIGHTGBM,
        supported_targets=frozenset({TargetType.BINARY, TargetType.REGRESSION}),
        default_target=TargetType.BINARY,
        requires_features=True,
        requires_conformers=False,
        train_fn=_train_lightgbm,
        from_bundle_fn=_from_lightgbm_bundle,
        load_fn=LightGBMSurrogate.load,
        default_config_fn=_lightgbm_config,
    )
)
