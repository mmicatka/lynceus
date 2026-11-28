# projects/surrogate-model/src/surrogate_model/__init__.py

from .cli import (
    plan_surrogate_sample,
    sample_candidates,
    train_model,
)
from .common import (
    compute_labels,
    evaluate_and_log,
    get_validation_threshold,
    load_and_clean_data,
    prepare_dataset,
)

__all__ = [
    "plan_surrogate_sample",
    "sample_candidates",
    "train_model",
    # data
    "evaluate_and_log",
    "load_and_clean_data",
    "get_validation_threshold",
    "prepare_dataset",
    "compute_labels",
]
