from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from .pipeline import PipelineResult

logger = logging.getLogger(__name__)


@dataclass
class RemovedSamplesReport:
    missing_code: int = 0
    unknown_language_dropped: int = 0
    language_filter_dropped: int = 0
    duplicates_removed: int = 0

    @property
    def total(self) -> int:
        return (
            self.missing_code
            + self.unknown_language_dropped
            + self.language_filter_dropped
            + self.duplicates_removed
        )


@dataclass
class DuplicateStats:
    total_removed: int = 0
    removed_by_source_dataset: Dict[str, int] = field(default_factory=dict)


@dataclass
class DatasetReport:
    total_samples: int = 0
    samples_per_dataset_before_dedup: Dict[str, int] = field(default_factory=dict)
    samples_per_dataset_after_dedup: Dict[str, int] = field(default_factory=dict)
    language_distribution: Dict[str, int] = field(default_factory=dict)
    # A sample with multiple CWEs contributes to multiple buckets here -
    # this is a per-label distribution, not a per-sample partition.
    cwe_distribution: Dict[str, int] = field(default_factory=dict)
    samples_with_no_cwe: int = 0
    duplicate_stats: DuplicateStats = field(default_factory=DuplicateStats)
    removed_samples: RemovedSamplesReport = field(default_factory=RemovedSamplesReport)
    split_sizes: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    def save_json(self, path: str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=False)


def build_report(result: "PipelineResult") -> DatasetReport:
    report = DatasetReport()
    report.total_samples = result.merged.total
    report.samples_per_dataset_before_dedup = dict(result.merged.counts_by_source)

    after_dedup_counts = Counter(s.source_dataset for s in result.merged.samples)
    report.samples_per_dataset_after_dedup = dict(after_dedup_counts)

    report.language_distribution = result.merged.language_counts()

    cwe_counter: Counter = Counter()
    no_cwe = 0
    for sample in result.merged.samples:
        if not sample.cwe_ids:
            no_cwe += 1
        for cwe in sample.cwe_ids:
            cwe_counter[cwe] += 1
    report.cwe_distribution = dict(sorted(cwe_counter.items(), key=lambda kv: (-kv[1], kv[0])))
    report.samples_with_no_cwe = no_cwe

    # Duplicate provenance: `deduplicate()` records dropped duplicate
    # sample_ids on the *kept* sample's raw_metadata under
    # "duplicate_of_sources" (see cleaning.py). Recover which dataset
    # each dropped duplicate came from by parsing the "dataset:id" prefix.
    removed_by_source: Counter = Counter()
    for sample in result.merged.samples:
        for dup_id in sample.raw_metadata.get("duplicate_of_sources", []):
            source = dup_id.split(":", 1)[0]
            removed_by_source[source] += 1
    report.duplicate_stats = DuplicateStats(
        total_removed=result.num_duplicates_removed,
        removed_by_source_dataset=dict(removed_by_source),
    )

    removed = RemovedSamplesReport(duplicates_removed=result.num_duplicates_removed)
    for stats in result.per_dataset_stats.values():
        removed.missing_code += stats.dropped_missing
        removed.unknown_language_dropped += stats.dropped_unknown_language
        removed.language_filter_dropped += stats.dropped_language_filter
    report.removed_samples = removed

    report.split_sizes = {
        "train": len(result.splits.train),
        "val": len(result.splits.val),
        "test": len(result.splits.test),
    }

    return report
