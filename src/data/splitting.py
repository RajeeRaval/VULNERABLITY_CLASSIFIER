from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List

from .schema import Sample


@dataclass
class DatasetSplits:
    train: List[Sample] = field(default_factory=list)
    val: List[Sample] = field(default_factory=list)
    test: List[Sample] = field(default_factory=list)
    seed: int = 0

    @property
    def total(self) -> int:
        return len(self.train) + len(self.val) + len(self.test)


def _split_one_group(
    group: List[Sample], train_ratio: float, val_ratio: float, rng: random.Random
) -> DatasetSplits:
    shuffled = list(group)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = round(n * train_ratio)
    n_val = round(n * val_ratio)
    # Remainder goes to test, guaranteeing the three splits sum to
    # exactly n regardless of rounding.
    n_val = min(n_val, n - n_train)
    return DatasetSplits(
        train=shuffled[:n_train],
        val=shuffled[n_train:n_train + n_val],
        test=shuffled[n_train + n_val:],
    )


def split_samples(
    samples: List[Sample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_by_label: bool = True,
) -> DatasetSplits:

    rng = random.Random(seed)

    if not stratify_by_label:
        result = _split_one_group(samples, train_ratio, val_ratio, rng)
        result.seed = seed
        return result

    vulnerable = [s for s in samples if s.is_vulnerable]
    non_vulnerable = [s for s in samples if not s.is_vulnerable]

    vuln_splits = _split_one_group(vulnerable, train_ratio, val_ratio, rng)
    non_vuln_splits = _split_one_group(non_vulnerable, train_ratio, val_ratio, rng)

    combined = DatasetSplits(
        train=vuln_splits.train + non_vuln_splits.train,
        val=vuln_splits.val + non_vuln_splits.val,
        test=vuln_splits.test + non_vuln_splits.test,
        seed=seed,
    )

    rng.shuffle(combined.train)
    rng.shuffle(combined.val)
    rng.shuffle(combined.test)
    return combined
