
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

from .schema import Sample

logger = logging.getLogger(__name__)


@dataclass
class CleaningStats:
    dropped_missing: int = 0
    dropped_duplicates: int = 0
    dropped_unknown_language: int = 0
    dropped_language_filter: int = 0
    kept: int = 0
    notes: List[str] = field(default_factory=list)


def _normalize_code_for_dedup(code: str) -> str:

    return " ".join(code.split())


def drop_missing_essential_fields(samples: List[Sample], drop_unknown_language: bool = False) -> Tuple[List[Sample], int, int]:

    kept = []
    missing = 0
    unknown_lang = 0
    for s in samples:
        if not s.code or not s.code.strip():
            missing += 1
            continue
        if drop_unknown_language and s.language == "unknown":
            unknown_lang += 1
            continue
        kept.append(s)
    return kept, missing, unknown_lang


def deduplicate(samples: List[Sample]) -> Tuple[List[Sample], int]:

    seen: dict[str, Sample] = {}
    out: List[Sample] = []
    duplicates = 0
    for s in samples:
        key = _normalize_code_for_dedup(s.code)
        if key in seen:
            duplicates += 1
            kept_sample = seen[key]
            dup_sources = kept_sample.raw_metadata.setdefault("duplicate_of_sources", [])
            dup_sources.append(s.sample_id)
            continue
        seen[key] = s
        out.append(s)
    return out, duplicates


def clean_samples(samples: List[Sample], drop_unknown_language: bool = False) -> Tuple[List[Sample], CleaningStats]:

    stats = CleaningStats()
    cleaned, stats.dropped_missing, stats.dropped_unknown_language = drop_missing_essential_fields(
        samples, drop_unknown_language=drop_unknown_language
    )
    stats.kept = len(cleaned)
    if stats.dropped_missing:
        stats.notes.append(f"dropped {stats.dropped_missing} samples with empty/missing code")
    if stats.dropped_unknown_language:
        stats.notes.append(f"dropped {stats.dropped_unknown_language} samples with unrecognized language")
    return cleaned, stats
