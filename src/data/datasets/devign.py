from __future__ import annotations

from typing import Any, Dict, Optional

from ..registry import register_dataset
from ..schema import RawFields
from .base import JSONLinesDatasetLoader

_USED_KEYS = {"func", "target", "commit_id", "project", "idx", "id"}


@register_dataset("devign")
class DevignLoader(JSONLinesDatasetLoader):
    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        code = row.get("func")
        if not code:
            return None

        target = row.get("target")
        is_vulnerable = bool(target) if isinstance(target, bool) else str(target).strip() in ("1", "true", "True")

        source_id = row.get("idx", row.get("id", row_index))
        extra = {k: v for k, v in row.items() if k not in _USED_KEYS}

        return RawFields(
            source_id=str(source_id),
            code=code,
            language_raw="c/c++",  # FFmpeg + Qemu are both C
            is_vulnerable=is_vulnerable,
            cwe_raw=None,  # Devign has no CWE labels - see module docstring
            project=row.get("project"),
            commit_id=row.get("commit_id"),
            extra=extra,
        )
