from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import yaml

from .schema import ExperimentConfig

PathLike = Union[str, Path]


class ConfigError(Exception):
    """Raised for any configuration loading / merging / validation failure."""


def _read_yaml(path: PathLike) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML file {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top-level YAML content in {path} must be a mapping, got {type(data)}")
    return data


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into `base`. `override` values win.
    Dicts are merged key-by-key; all other types (including lists) are replaced.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged

def _parse_scalar(raw: str) -> Any:
    """Best-effort conversion of a CLI override string to bool/int/float/None/str."""
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("null", "none", "~"):
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    # Fall back to YAML parsing for lists/dicts written inline, e.g. "[1, 2, 3]"
    try:
        parsed = yaml.safe_load(raw)
        return parsed
    except yaml.YAMLError:
        return raw


def _apply_cli_overrides(
    config_dict: Dict[str, Any], cli_overrides: Optional[List[str]]
) -> Dict[str, Any]:
    if not cli_overrides:
        return config_dict

    result = copy.deepcopy(config_dict)
    for item in cli_overrides:
        if "=" not in item:
            raise ConfigError(
                f"Invalid CLI override '{item}'. Expected format: 'section.key=value'"
            )
        dotted_key, raw_value = item.split("=", 1)
        keys = dotted_key.strip().split(".")
        if not keys or any(k == "" for k in keys):
            raise ConfigError(f"Invalid CLI override key in '{item}'")

        value = _parse_scalar(raw_value)

        cursor = result
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = value

    return result


def _dict_to_dataclass(data: Dict[str, Any], cls: Type) -> Any:
    """Recursively convert a plain dict into nested dataclass instances,
    matching the structure declared in `schema.py`. Unknown keys raise a
    ConfigError so typos are caught instead of silently ignored.
    """
    if not dataclasses.is_dataclass(cls):
        raise ConfigError(f"{cls} is not a dataclass; cannot build config from dict")

    field_types = {f.name: f.type for f in dataclasses.fields(cls)}
    unknown_keys = set(data.keys()) - set(field_types.keys())
    if unknown_keys:
        raise ConfigError(
            f"Unknown key(s) {sorted(unknown_keys)} for section '{cls.__name__}'. "
            f"Valid keys: {sorted(field_types.keys())}"
        )

    kwargs: Dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue  # let the dataclass default apply
        value = data[f.name]
        field_cls = f.type
        # `field_cls` may be a string (from `from __future__ import annotations`);
        # resolve it against the schema module's globals.
        if isinstance(field_cls, str):
            import config.schema as schema_module  # local import avoids cycles

            field_cls = getattr(schema_module, field_cls, None)

        if dataclasses.is_dataclass(field_cls) and isinstance(value, dict):
            kwargs[f.name] = _dict_to_dataclass(value, field_cls)
        else:
            kwargs[f.name] = value

    return cls(**kwargs)


def _validate_selected_dataset_paths(config: ExperimentConfig) -> None:
    """Check that a filesystem path exists for each *selected* dataset only.

    Unselected datasets (anything in SUPPORTED_DATASETS but not in
    `data.datasets`) are never checked, so `dataset_paths` in a shared
    base.yaml can list paths for datasets a given run doesn't use, or omit
    them entirely, without causing failures.
    """
    missing = []
    for dataset in config.data.datasets:
        path_str = config.data.dataset_paths.get(dataset)
        if path_str is None:
            # Already caught by schema-level validation, but guard anyway.
            continue
        if not Path(path_str).exists():
            missing.append((dataset, path_str))

    if missing:
        details = ", ".join(f"{d} -> '{p}'" for d, p in missing)
        raise ConfigError(
            f"The following selected datasets have paths that do not exist on disk: {details}"
        )


def load_config(
    base_path: PathLike,
    override_path: Optional[PathLike] = None,
    cli_overrides: Optional[List[str]] = None,
    validate_dataset_paths: bool = True,
) -> ExperimentConfig:
    """Load, merge, and validate configuration into an `ExperimentConfig`.

    Args:
        base_path: Path to the base YAML config (e.g. "config/base.yaml").
        override_path: Optional path to an experiment-specific override YAML.
        cli_overrides: Optional list of "section.key=value" strings (highest
            precedence).
        validate_dataset_paths: If True (default), verify on disk that each
            *selected* dataset (`data.datasets`) has an existing path.
            Datasets that are not selected are never checked. Set to False
            for dry runs / unit tests where the data does not need to exist
            yet.

    Returns:
        A fully validated `ExperimentConfig` instance.

    Raises:
        ConfigError: on missing files, malformed YAML, unknown keys,
            cross-field validation failures raised from `schema.py`, or
            missing dataset paths for selected datasets.
    """
    merged: Dict[str, Any] = _read_yaml(base_path)

    if override_path is not None:
        override_data = _read_yaml(override_path)
        merged = _deep_merge(merged, override_data)

    merged = _apply_cli_overrides(merged, cli_overrides)

    try:
        config = _dict_to_dataclass(merged, ExperimentConfig)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Failed to build ExperimentConfig: {exc}") from exc

    if validate_dataset_paths:
        _validate_selected_dataset_paths(config)

    return config


def save_config(config: ExperimentConfig, path: PathLike) -> None:
    """Serialize a resolved `ExperimentConfig` back to YAML (useful for logging
    the exact config used for a given run, alongside checkpoints).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dataclasses.asdict(config), f, sort_keys=False, default_flow_style=False)


def config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """Convenience helper: flatten a resolved config to a plain dict
    (e.g. for logging to TensorBoard / W&B as hyperparameters)."""
    return dataclasses.asdict(config)
