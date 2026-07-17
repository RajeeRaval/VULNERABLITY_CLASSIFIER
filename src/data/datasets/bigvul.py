from __future__ import annotations

from typing import Any, Dict, Optional

from ..registry import register_dataset
from ..schema import RawFields
from .base import CSVDatasetLoader

# Recognized verbatim so everything else in the row is preserved in
# `raw_metadata` without duplicating already-extracted fields.
_KNOWN_COLUMN_ALIASES = {
    "code": ("func_before", "func"),
    "label": ("vul", "target"),
    "cwe": ("CWE ID", "cwe_id", "cwe"),
    "cve": ("CVE ID", "cve_id"),
    "project": ("project",),
    "commit_id": ("commit_id",),
    "id": ("idx", "id"),
}


def _first_present(row: Dict[str, Any], names) -> Optional[Any]:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return None


@register_dataset("bigvul")
class BigVulLoader(CSVDatasetLoader):
    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        code = _first_present(row, _KNOWN_COLUMN_ALIASES["code"])
        if not code:
            return None

        label_raw = _first_present(row, _KNOWN_COLUMN_ALIASES["label"])
        is_vulnerable = str(label_raw).strip().lower() in ("1", "1.0", "true")

        cwe_raw = _first_present(row, _KNOWN_COLUMN_ALIASES["cwe"]) if is_vulnerable else None

        used_columns = {c for names in _KNOWN_COLUMN_ALIASES.values() for c in names}
        extra = {k: v for k, v in row.items() if k not in used_columns}
        # CVE ID is a known column (excluded from the generic "everything
        # else" extra above) but isn't mapped to any dedicated Sample
        # field, so it must be captured explicitly or it would be silently
        # lost - it's valuable provenance metadata for later experiments.
        cve_id = _first_present(row, _KNOWN_COLUMN_ALIASES["cve"])
        if cve_id is not None:
            extra["cve_id"] = cve_id

        return RawFields(
            source_id=_first_present(row, _KNOWN_COLUMN_ALIASES["id"]) or str(row_index),
            code=code,
            language_raw="c/c++",
            is_vulnerable=is_vulnerable,
            cwe_raw=cwe_raw,
            project=_first_present(row, _KNOWN_COLUMN_ALIASES["project"]),
            commit_id=_first_present(row, _KNOWN_COLUMN_ALIASES["commit_id"]),
            extra=extra,
        )
