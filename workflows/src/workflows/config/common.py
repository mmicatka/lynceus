# workflows/src/workflows/config/common.py


# workflows/src/workflows/config/common.py

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, TypeVar

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints

EXTENSION_KEY_PREFIX = "x-"
COMMON_FILENAME = "common.yaml"


class ConfigError(ValueError):
    pass


def _reject_dot_segments(value: str) -> str:
    if any(segment in {".", ".."} for segment in value.split("/")):
        raise ValueError("path segments '.' and '..' are not allowed")
    return value


ConfigSlug = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$"),
]

StoragePrefix = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=r"^[^/]+(/[^/]+)*$"),
    AfterValidator(_reject_dot_segments),
]


class StrictModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


ModelT = TypeVar("ModelT", bound=StrictModel)


def _strip_extension_keys(raw: Any) -> Any:
    if isinstance(raw, dict):
        return {
            key: _strip_extension_keys(value)
            for key, value in raw.items()
            if not (isinstance(key, str) and key.startswith(EXTENSION_KEY_PREFIX))
        }
    if isinstance(raw, list):
        return [_strip_extension_keys(item) for item in raw]
    return raw


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        raw = yaml.safe_load(handle)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(
            f"{path}: expected a mapping at the top level, got {type(raw).__name__}"
        )
    return _strip_extension_keys(raw)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path, model: type[ModelT]) -> ModelT:
    raw = read_yaml_mapping(path)
    return model.model_validate(raw)


def load_merged_config(
    paths: Iterable[Path],
    model: type[ModelT],
    *,
    required: Iterable[Path] = (),
) -> ModelT:
    required_set = {p.resolve() for p in required}
    merged: dict[str, Any] = {}
    for path in paths:
        if not path.exists():
            if path.resolve() in required_set:
                raise ConfigError(f"required config file missing: {path}")
            continue
        merged = deep_merge(merged, read_yaml_mapping(path))
    return model.model_validate(merged)


def load_with_defaults(
    component_dir: Path,
    slug: str,
    model: type[ModelT],
    *,
    subdir: str | None = None,
) -> ModelT:
    target_dir = component_dir / subdir if subdir else component_dir
    instance_path = target_dir / f"{slug}.yaml"
    return load_merged_config(
        paths=(component_dir / COMMON_FILENAME, instance_path),
        model=model,
        required=(instance_path,),
    )
