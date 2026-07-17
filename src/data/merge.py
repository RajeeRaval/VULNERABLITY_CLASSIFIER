from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from .schema import Sample


@dataclass
class MergedDataset:
    samples: List[Sample] = field(default_factory=list)
    counts_by_source: Dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.samples)

    def vulnerable_count(self) -> int:
        return sum(1 for s in self.samples if s.is_vulnerable)

    def language_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for s in self.samples:
            counts[s.language] = counts.get(s.language, 0) + 1
        return counts


def merge_datasets(per_dataset_samples: Dict[str, List[Sample]]) -> MergedDataset:

    all_samples: List[Sample] = []
    counts: Dict[str, int] = {}
    for name, samples in per_dataset_samples.items():
        counts[name] = len(samples)
        all_samples.extend(samples)
    return MergedDataset(samples=all_samples, counts_by_source=counts)
