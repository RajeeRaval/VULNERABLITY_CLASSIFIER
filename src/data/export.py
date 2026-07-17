
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from .schema import Sample

logger = logging.getLogger(__name__)

CSV_COLUMNS = [
    "sample_id", "source_dataset", "source_id", "language", "is_vulnerable",
    "cwe_ids", "project", "commit_id", "func_name", "file_name", "code", "raw_metadata",
]


class ExportError(Exception):
    """Raised for export failures, including a requested format whose
    dependencies aren't installed (Parquet needs pandas + pyarrow)."""


def _sample_to_row(sample: Sample) -> Dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "source_dataset": sample.source_dataset,
        "source_id": sample.source_id,
        "language": sample.language,
        "is_vulnerable": sample.is_vulnerable,
        "cwe_ids": ";".join(sample.cwe_ids),
        "project": sample.project,
        "commit_id": sample.commit_id,
        "func_name": sample.func_name,
        "file_name": sample.file_name,
        "code": sample.code,
        "raw_metadata": json.dumps(sample.raw_metadata, ensure_ascii=False, default=str),
    }


def write_csv(samples: List[Sample], path: str) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for sample in samples:
            writer.writerow(_sample_to_row(sample))


def write_parquet(samples: List[Sample], path: str) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ExportError(
            "Parquet export requires 'pandas' and 'pyarrow' to be installed "
            "(pip install pandas pyarrow). Falling back is intentionally not "
            "automatic - request format='csv' explicitly if you don't have them."
        ) from exc

    rows = [_sample_to_row(s) for s in samples]
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    try:
        df.to_parquet(path, index=False)
    except ImportError as exc:
        raise ExportError(
            "Parquet export requires a Parquet engine ('pyarrow' or "
            "'fastparquet') in addition to pandas (pip install pyarrow)."
        ) from exc


_WRITERS = {"csv": write_csv, "parquet": write_parquet}
_EXTENSIONS = {"csv": "csv", "parquet": "parquet"}


def export_samples(samples: List[Sample], path: str, fmt: str) -> None:
    if fmt not in _WRITERS:
        raise ExportError(f"Unknown export format '{fmt}'. Supported: {sorted(_WRITERS)}")
    _WRITERS[fmt](samples, path)


def export_file_extension(fmt: str) -> str:
    return _EXTENSIONS[fmt]
