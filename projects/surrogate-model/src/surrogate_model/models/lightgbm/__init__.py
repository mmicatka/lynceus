# projects/surrogate-model/src/surrogate_model/models/__init__.py


from typing import Any

import lightgbm as lgb

from surrogate_model.common.model import (
    ModelSpec,
    ModelType,
    TargetType,
    register_model,
)
from surrogate_model.common.tabular import _from_tabular_bundle, _train_tabular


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


def _build_lightgbm(
    target_type: TargetType,
    random_state: int,
    hyperparameters: dict[str, Any] | None = None,
) -> Any:
    cfg = {**_lightgbm_config(target_type), **(hyperparameters or {})}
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
