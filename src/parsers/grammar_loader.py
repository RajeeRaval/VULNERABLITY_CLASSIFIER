

from __future__ import annotations

import importlib
import logging
from typing import Dict, Iterable

from tree_sitter import Language

logger = logging.getLogger(__name__)


LANGUAGE_MODULE_MAP: Dict[str, str] = {
    "c": "tree_sitter_c",
    "cpp": "tree_sitter_cpp",
    "python": "tree_sitter_python",
    "java": "tree_sitter_java",
}


class GrammarLoadError(Exception):
    """Raised when a tree-sitter grammar cannot be located or loaded."""


def load_languages(
    languages: Iterable[str],
    grammars_dir: str = "",
    build_dir: str = "",
) -> Dict[str, Language]:
    """Load a `tree_sitter.Language` for every requested language key.

    Args:
        languages: internal language keys, e.g. ["c", "cpp", "python", "java"].
        grammars_dir: reserved for a future fallback (custom-compiled
            grammar source location); currently unused.
        build_dir: reserved for a future fallback (compiled grammar cache
            location); currently unused.

    Returns:
        Dict mapping language key -> `tree_sitter.Language`.

    Raises:
        GrammarLoadError: if any requested language has no known mapping,
            or its grammar package is not installed / fails to load. All
            failures are collected and reported together rather than
            failing on the first one, so a user fixing a multi-language
            setup sees every missing package in one pass.
    """
    del grammars_dir, build_dir  # unused for now; see module docstring

    loaded: Dict[str, Language] = {}
    errors = []

    for lang in languages:
        module_name = LANGUAGE_MODULE_MAP.get(lang)
        if module_name is None:
            errors.append(f"'{lang}' has no known tree-sitter grammar package mapping")
            continue
        try:
            module = importlib.import_module(module_name)
            capsule = module.language()
            loaded[lang] = Language(capsule)
        except ImportError as exc:
            errors.append(
                f"Grammar package '{module_name}' for language '{lang}' is not installed "
                f"(pip install {module_name}): {exc}"
            )
        except Exception as exc:  # pragma: no cover - defensive catch-all
            errors.append(f"Failed to load grammar for language '{lang}': {exc}")

    if errors:
        raise GrammarLoadError("; ".join(errors))

    return loaded
