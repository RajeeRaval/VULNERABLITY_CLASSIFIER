from __future__ import annotations

from typing import Any, Dict, Optional

from ..registry import register_dataset
from ..schema import RawFields
from .base import JSONArrayDatasetLoader

_CODE_KEYS = ("code", "source", "func", "snippet")
_LABEL_KEYS = ("label", "vul", "is_vulnerable", "target")
_CWE_KEYS = ("cwe", "vulnerability_type", "cwe_id")


def _first_present(row: Dict[str, Any], keys):
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return None


@register_dataset("realvul")
class RealVulLoader(JSONArrayDatasetLoader):
    def __init__(self, path: str, default_cwe: Optional[str] = None):
        super().__init__(path)
        self.default_cwe = default_cwe

    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        code = _first_present(row, _CODE_KEYS)
        if not code:
            return None

        label_raw = _first_present(row, _LABEL_KEYS)
        is_vulnerable = str(label_raw).strip().lower() in ("1", "1.0", "true", "vulnerable")

        cwe_raw = _first_present(row, _CWE_KEYS) or self.default_cwe

        used_keys = set(_CODE_KEYS) | set(_LABEL_KEYS) | set(_CWE_KEYS)
        extra = {k: v for k, v in row.items() if k not in used_keys}

        return RawFields(
            source_id=str(row.get("id", row_index)),
            code=code,
            language_raw="php",
            is_vulnerable=is_vulnerable,
            cwe_raw=cwe_raw if is_vulnerable else None,
            extra=extra,
        )
