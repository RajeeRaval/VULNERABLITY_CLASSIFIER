from __future__ import annotations

from typing import Any, Dict, Optional

from ..registry import register_dataset
from ..schema import RawFields
from .base import JSONLinesDatasetLoader

_USED_KEYS = {"func", "target", "cwe", "project", "commit_id", "idx", "size", "message"}


@register_dataset("diversevul")
class DiverseVulLoader(JSONLinesDatasetLoader):
    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        code = row.get("func")
        if not code:
            return None

        target = row.get("target")
        is_vulnerable = bool(target) if isinstance(target, bool) else str(target).strip() in ("1", "true", "True")

        extra = {k: v for k, v in row.items() if k not in _USED_KEYS}
        if "message" in row:
            extra["message"] = row["message"]
        if "size" in row:
            extra["size"] = row["size"]

        return RawFields(
            source_id=str(row.get("idx", row_index)),
            code=code,
            language_raw="c/c++",
            is_vulnerable=is_vulnerable,
            cwe_raw=row.get("cwe"),
            project=row.get("project"),
            commit_id=row.get("commit_id"),
            extra=extra,
        )
