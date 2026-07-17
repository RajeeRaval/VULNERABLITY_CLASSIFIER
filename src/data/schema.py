from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


RawCWEField = Union[str, int, float, List[str], None]


@dataclass
class RawFields:
    """Output of one dataset loader's `parse_row` - pre-normalization."""

    source_id: str
    code: str
    is_vulnerable: bool
    language_raw: Optional[str] = None
    cwe_raw: RawCWEField = None
    project: Optional[str] = None
    commit_id: Optional[str] = None
    func_name: Optional[str] = None
    file_name: Optional[str] = None

    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Sample:
    """One fully normalized vulnerability-classification sample."""

    sample_id: str 
    source_id: str
    code: str
    language: str  # normalized: "c" | "cpp" | "python" | "java" | "php" | "unknown"
    is_vulnerable: bool
    cwe_ids: List[str] = field(default_factory=list)  # canonical "CWE-<n>", [] if none/unknown
    project: Optional[str] = None
    commit_id: Optional[str] = None
    func_name: Optional[str] = None
    file_name: Optional[str] = None

    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_dataset": self.source_dataset,
            "source_id": self.source_id,
            "code": self.code,
            "language": self.language,
            "is_vulnerable": self.is_vulnerable,
            "cwe_ids": list(self.cwe_ids),
            "project": self.project,
            "commit_id": self.commit_id,
            "func_name": self.func_name,
            "file_name": self.file_name,
            "raw_metadata": dict(self.raw_metadata),
        }
