# projects/surrogate-model/src/surrogate_model/models/tabular.py


import time
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow as pa
from lynceus_core.logging import get_lynceus_logger
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
class TabularSurrogate:
    model_type: ModelType
    target_type: TargetType
    feature_cols: list[str]
    estimator: Any
    requires_conformers: bool = False

    def predict_scores(self, x: np.ndarray) -> np.ndarray:
        if self.target_type == TargetType.CLASSIFICATION:
            probs = np.asarray(self.estimator.predict_proba(x))
            return probs[:, 1].astype(np.float32)
        preds = np.asarray(self.estimator.predict(x))
        return (-preds).astype(np.float32)

    def score_eligible(
        self,
        featurized_chunk: pa.Table,
        preprocessed_chunk: pa.Table | None,
        eligible: np.ndarray,
    ) -> np.ndarray:
        df = pl.DataFrame(featurized_chunk).filter(pl.Series(eligible))
        x = flatten_features(df, self.feature_cols)
        return self.predict_scores(x)

    def to_bundle(self) -> dict[str, Any]:
        return {"estimator": self.estimator}


def _lightgbm_config(target_type: TargetType) -> dict[str, Any]:
    return {
        "objective": "classification"
        if target_type == TargetType.CLASSIFICATION
        else "huber",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
    }


def _build_lightgbm(target_type: TargetType, random_state: int) -> Any:
    cfg = _lightgbm_config(target_type)
    cls = (
        lgb.LGBMClassifier
        if target_type == TargetType.CLASSIFICATION
        else lgb.LGBMRegressor
    )
    return cls(
        **cfg,
        random_state=random_state,
        deterministic=True,
        force_row_wise=True,
    )


def _mlp_config(_target_type: TargetType) -> dict[str, Any]:
    return {
        "hidden_layer_sizes": (128, 64),
        "activation": "relu",
        "learning_rate_init": 1e-3,
        "max_iter": 200,
        "early_stopping": True,
    }


def _build_mlp(target_type: TargetType, random_state: int) -> Any:
    cfg = _mlp_config(target_type)
    cls = MLPClassifier if target_type == TargetType.CLASSIFICATION else MLPRegressor
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", cls(**cfg, random_state=random_state)),
        ]
    )


def _train_tabular(
    model_type: ModelType,
    builder: Any,
    data: TrainData,
) -> tuple[SurrogateModel, dict[str, Any]]:
    if data.validation_features_path is None:
        raise ValueError(f"{model_type} requires --validation-features.")

    x_initial, y_initial = prepare_dataset(
        data.train_features_paths,
        data.train_labels_paths,
        data.features,
        threshold=data.threshold,
        target_type=data.target_type,
    )

    if data.target_type == TargetType.CLASSIFICATION:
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

    estimator = builder(data.target_type, data.random_seed)
    fit_start_time = time.perf_counter()
    estimator.fit(x_train, y_train)

    logger.info(
        "Trained model",
        model_type=str(model_type),
        target_type=str(data.target_type),
        samples=len(x_train),
        duration_seconds=round(time.perf_counter() - fit_start_time, 3),
    )

    surrogate = TabularSurrogate(
        model_type=model_type,
        target_type=data.target_type,
        feature_cols=list(data.features),
        estimator=estimator,
    )

    y_test_classification = (
        y_test
        if data.target_type == TargetType.CLASSIFICATION
        else compute_labels(y_test, data.threshold)
    )
    split_metrics = evaluation_metrics(
        y_test_classification,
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
    y_val_classification = (
        y_val_raw
        if data.target_type == TargetType.CLASSIFICATION
        else compute_labels(y_val_raw, data.threshold)
    )
    val_metrics = evaluation_metrics(
        y_val_classification,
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


def _from_tabular_bundle(
    model_type: ModelType,
    target_type: TargetType,
    feature_cols: list[str],
    payload: dict[str, Any],
) -> SurrogateModel:
    return TabularSurrogate(
        model_type=model_type,
        target_type=target_type,
        feature_cols=feature_cols,
        estimator=payload["estimator"],
    )


register_model(
    ModelSpec(
        model_type=ModelType.LIGHTGBM,
        supported_targets=frozenset({TargetType.CLASSIFICATION, TargetType.REGRESSION}),
        default_target=TargetType.CLASSIFICATION,
        requires_features=True,
        requires_conformers=False,
        train_fn=lambda data: _train_tabular(ModelType.LIGHTGBM, _build_lightgbm, data),
        from_bundle_fn=lambda tt, cols, payload: _from_tabular_bundle(
            ModelType.LIGHTGBM, tt, cols, payload
        ),
        default_config_fn=_lightgbm_config,
    )
)

register_model(
    ModelSpec(
        model_type=ModelType.MLP,
        supported_targets=frozenset({TargetType.CLASSIFICATION, TargetType.REGRESSION}),
        default_target=TargetType.CLASSIFICATION,
        requires_features=True,
        requires_conformers=False,
        train_fn=lambda data: _train_tabular(ModelType.MLP, _build_mlp, data),
        from_bundle_fn=lambda tt, cols, payload: _from_tabular_bundle(
            ModelType.MLP, tt, cols, payload
        ),
        default_config_fn=_mlp_config,
    )
)
