from __future__ import annotations

from typing import Dict, List, Type

_REGISTRY: Dict[str, Type] = {}


class DatasetRegistryError(Exception):
    """Raised for registry misuse: unknown dataset name, or double
    registration of the same name (almost certainly a copy-paste bug)."""


def register_dataset(name: str):
    """Class decorator: `@register_dataset("bigvul")` on a `DatasetLoader`
    subclass registers it under that name and stamps `cls.dataset_name`."""

    def decorator(cls):
        if name in _REGISTRY:
            raise DatasetRegistryError(
                f"Dataset '{name}' is already registered to {_REGISTRY[name].__name__}; "
                f"refusing to also register {cls.__name__} under the same name."
            )
        cls.dataset_name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_loader_class(name: str) -> Type:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise DatasetRegistryError(
            f"Unknown dataset '{name}'. Available: {available_datasets()}"
        ) from None


def available_datasets() -> List[str]:
    return sorted(_REGISTRY.keys())
