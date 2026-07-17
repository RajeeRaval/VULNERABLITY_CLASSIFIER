from __future__ import annotations

from typing import Any, Dict, Optional

from ..registry import register_dataset
from ..schema import RawFields
from .base import CSVDatasetLoader

# Best-effort defaults - see module docstring. Override via `column_map`.
DEFAULT_COLUMN_MAP = {
    "code": "function",
    "label": "label",
    "cwe": "cwe_id",
    "cve": "cve_id",
    "project": "repo_name",
    "commit_id": "commit_id",
    "id": "function_id",
}


@register_dataset("icvul")
class ICVulLoader(CSVDatasetLoader):
    def __init__(self, path: str, column_map: Optional[Dict[str, str]] = None):
        super().__init__(path)
        self.column_map = {**DEFAULT_COLUMN_MAP, **(column_map or {})}

    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        cm = self.column_map
        code = row.get(cm["code"])
        if not code:
            return None

        label_raw = row.get(cm["label"])
        is_vulnerable = str(label_raw).strip().lower() in ("1", "1.0", "true", "vulnerable")

        used_columns = set(cm.values())
        extra = {k: v for k, v in row.items() if k not in used_columns}

        return RawFields(
            source_id=row.get(cm["id"]) or str(row_index),
            code=code,
            language_raw="c/c++",
            is_vulnerable=is_vulnerable,
            cwe_raw=row.get(cm["cwe"]) if is_vulnerable else None,
            project=row.get(cm["project"]),
            commit_id=row.get(cm["commit_id"]),
            extra=extra,
        )
