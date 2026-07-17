from __future__ import annotations

import logging
import re
from typing import List

from .schema import RawCWEField

logger = logging.getLogger(__name__)


CANONICAL_LANGUAGES = frozenset({"c", "cpp", "python", "java", "php"})

_LANGUAGE_ALIASES = {
    "c": "c",
    "c89": "c",
    "c99": "c",
    "c11": "c",
    "c17": "c",
    "ansi c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "c/c++": "cpp",  # see note below
    "python": "python",
    "python2": "python",
    "python3": "python",
    "py": "python",
    "java": "java",
    "php": "php",
}


def normalize_language(raw: str | None) -> str:
    """Map a dataset's raw language string to the canonical set. Returns
    "unknown" for anything unrecognized rather than guessing.
    """
    if not raw:
        return "unknown"
    key = raw.strip().lower()
    return _LANGUAGE_ALIASES.get(key, "unknown")



_CWE_JUNK_VALUES = frozenset(
    {
        "",
        "nvd-cwe-noinfo",
        "nvd-cwe-other",
        "not_applicable",
        "n/a",
        "na",
        "none",
        "null",
        "unknown",
        "nan",
        "-1",
    }
)

_CWE_DELIMITERS = re.compile(r"[,;/|]")
_DIGITS = re.compile(r"(\d+)")


def _normalize_single_cwe_token(token: str) -> str | None:
    token = token.strip()
    if not token or token.lower() in _CWE_JUNK_VALUES:
        return None
    match = _DIGITS.search(token)
    if not match:
        logger.debug("Dropping unrecognized CWE token (no digits found): %r", token)
        return None
    # int() strips leading zeros ("CWE-079" and "CWE-79" both -> "CWE-79").
    return f"CWE-{int(match.group(1))}"


def normalize_cwe_list(raw: RawCWEField) -> List[str]:

    if raw is None:
        return []

    if isinstance(raw, (int, float)):
        tokens = [str(int(raw))]
    elif isinstance(raw, list):
        tokens = [str(t) for t in raw]
    else:
        tokens = _CWE_DELIMITERS.split(str(raw))

    result: List[str] = []
    seen = set()
    for token in tokens:
        normalized = _normalize_single_cwe_token(token)
        if normalized is not None and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result
