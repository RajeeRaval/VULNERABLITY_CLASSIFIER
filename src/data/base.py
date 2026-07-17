from __future__ import annotations

import csv
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ..normalization import normalize_cwe_list, normalize_language
from ..schema import RawFields, Sample

logger = logging.getLogger(__name__)


class DatasetLoadError(Exception):
    """Raised for unrecoverable load failures (missing/unreadable path)."""


class DatasetLoader(ABC):
    """Base class for a single dataset's loader.

    `dataset_name` is stamped by the `@register_dataset(...)` decorator -
    subclasses don't set it themselves, so the registry key and the
    loader's own idea of its name can never drift apart.
    """

    dataset_name: str = ""

    def __init__(self, path: str):
        self.path = Path(path)

    @abstractmethod
    def iter_rows(self) -> Iterator[Dict[str, Any]]:
        """Yield raw row dicts from `self.path`, in file order."""

    @abstractmethod
    def parse_row(self, row: Dict[str, Any], row_index: int) -> Optional[RawFields]:
        """Map one raw row to `RawFields`, or return None to skip a
        malformed/unusable row (e.g. missing source code)."""

    def load(self) -> List[Sample]:
        """Read every row, normalize it, and return the resulting samples.
        Malformed individual rows are skipped (and counted) rather than
        aborting the whole dataset - a large scraped dataset having a
        handful of bad rows shouldn't block the entire pipeline.
        """
        if not self.path.exists():
            raise DatasetLoadError(f"{self.dataset_name}: path not found: {self.path}")

        samples: List[Sample] = []
        skipped = 0
        for row_index, row in enumerate(self.iter_rows()):
            try:
                raw = self.parse_row(row, row_index)
            except Exception as exc:  # noqa: BLE001 - one bad row must not abort the load
                skipped += 1
                logger.warning(
                    "%s: failed to parse row %d (%s); skipping.",
                    self.dataset_name, row_index, exc,
                )
                continue
            if raw is None:
                skipped += 1
                continue
            samples.append(self._build_sample(raw))

        logger.info(
            "%s: loaded %d samples (%d rows skipped) from %s",
            self.dataset_name, len(samples), skipped, self.path,
        )
        return samples

    def _build_sample(self, raw: RawFields) -> Sample:
        return Sample(
            sample_id=f"{self.dataset_name}:{raw.source_id}",
            source_dataset=self.dataset_name,
            source_id=str(raw.source_id),
            code=raw.code,
            language=normalize_language(raw.language_raw),
            is_vulnerable=raw.is_vulnerable,
            cwe_ids=normalize_cwe_list(raw.cwe_raw),
            project=raw.project,
            commit_id=raw.commit_id,
            func_name=raw.func_name,
            file_name=raw.file_name,
            raw_metadata=raw.extra,
        )


class CSVDatasetLoader(DatasetLoader):
    """`iter_rows` for CSV files, via `csv.DictReader` (column order
    doesn't matter, only column names, which each concrete loader's
    `parse_row` looks up by name)."""

    def iter_rows(self) -> Iterator[Dict[str, Any]]:
        with self.path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            yield from reader


class JSONLinesDatasetLoader(DatasetLoader):
    """`iter_rows` for JSON-lines files (one JSON object per line), the
    format BigVul-lineage datasets (Devign/DiverseVul/PrimeVul) typically
    ship in."""

    def iter_rows(self) -> Iterator[Dict[str, Any]]:
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "%s: malformed JSON on line %d (%s); skipping.",
                        self.dataset_name, line_number, exc,
                    )
                    continue


class JSONArrayDatasetLoader(DatasetLoader):
    """`iter_rows` for a single JSON file containing either a top-level
    array of records, or a dict whose values are lists of records (some
    smaller/less standardized datasets ship one JSON file per split or
    per category rather than JSONL)."""

    def iter_rows(self) -> Iterator[Dict[str, Any]]:
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            for value in data.values():
                if isinstance(value, list):
                    yield from value
        else:
            raise DatasetLoadError(
                f"{self.dataset_name}: expected a JSON array or dict-of-arrays "
                f"in {self.path}, got {type(data).__name__}"
            )
