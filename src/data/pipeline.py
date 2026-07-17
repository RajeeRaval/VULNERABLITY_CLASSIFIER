from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

from .cleaning import CleaningStats, clean_samples, deduplicate
from .merge import MergedDataset, merge_datasets
from .registry import get_loader_class
from .splitting import DatasetSplits, split_samples

# Importing this triggers every built-in loader's @register_dataset(...).
from . import loaders  # noqa: F401

if TYPE_CHECKING:
    from config.schema import DataConfig, ExportConfig
    from .report import DatasetReport

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    merged: MergedDataset
    splits: DatasetSplits
    per_dataset_stats: Dict[str, CleaningStats] = field(default_factory=dict)
    num_duplicates_removed: int = 0
    export_paths: Dict[str, str] = field(default_factory=dict)
    report: "Optional[DatasetReport]" = None

    def summary(self) -> str:
        lines = [
            f"Merged dataset: {self.merged.total} samples "
            f"({self.merged.vulnerable_count()} vulnerable, "
            f"{self.num_duplicates_removed} cross/intra-dataset duplicates removed)",
        ]
        for name, count in sorted(self.merged.counts_by_source.items()):
            stats = self.per_dataset_stats.get(name)
            note = f", {stats.dropped_missing + stats.dropped_unknown_language} dropped" if stats else ""
            lines.append(f"  - {name}: {count} samples{note}")
        lines.append(f"Language distribution: {self.merged.language_counts()}")
        lines.append(
            f"Splits (seed={self.splits.seed}): "
            f"train={len(self.splits.train)}, val={len(self.splits.val)}, test={len(self.splits.test)}"
        )
        return "\n".join(lines)


def run_export_stage(result: PipelineResult, export_config: "ExportConfig") -> None:

    from .export import export_file_extension, export_samples
    from .report import build_report

    output_dir = Path(export_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ext = export_file_extension(export_config.format)
    basename = export_config.basename

    splits_to_write = {
        "all": result.merged.samples,
        "train": result.splits.train,
        "val": result.splits.val,
        "test": result.splits.test,
    }
    for split_name, samples in splits_to_write.items():
        out_path = output_dir / f"{basename}_{split_name}.{ext}"
        export_samples(samples, str(out_path), export_config.format)
        result.export_paths[split_name] = str(out_path)
        logger.info("Exported %s split (%d samples) to %s", split_name, len(samples), out_path)

    if export_config.write_report:
        report = build_report(result)
        report_path = output_dir / f"{basename}_report.json"
        report.save_json(str(report_path))
        result.report = report
        result.export_paths["report"] = str(report_path)
        logger.info("Wrote dataset report to %s", report_path)


def build_dataset(data_config: "DataConfig", seed: int = 42) -> PipelineResult:

    dataset_loader_kwargs = getattr(data_config, "dataset_loader_kwargs", {}) or {}

    per_dataset_samples = {}
    per_dataset_stats: Dict[str, CleaningStats] = {}

    for name in data_config.datasets:
        loader_cls = get_loader_class(name)
        path = data_config.dataset_paths[name]
        extra_kwargs = dataset_loader_kwargs.get(name, {})
        loader = loader_cls(path, **extra_kwargs)

        raw_samples = loader.load()
        if data_config.max_samples_per_dataset is not None:
            raw_samples = raw_samples[: data_config.max_samples_per_dataset]

        cleaned, stats = clean_samples(raw_samples)

        before_lang_filter = len(cleaned)
        cleaned = [s for s in cleaned if s.language in data_config.languages]
        dropped_for_language = before_lang_filter - len(cleaned)
        if dropped_for_language:
            stats.notes.append(
                f"dropped {dropped_for_language} samples outside configured "
                f"languages {list(data_config.languages)}"
            )
            logger.info(
                "%s: dropped %d samples outside configured languages %s",
                name, dropped_for_language, data_config.languages,
            )

        per_dataset_samples[name] = cleaned
        per_dataset_stats[name] = stats

    merged = merge_datasets(per_dataset_samples)
    deduped, num_duplicates = deduplicate(merged.samples)
    merged.samples = deduped

    splits = split_samples(
        deduped,
        train_ratio=data_config.split.train,
        val_ratio=data_config.split.val,
        test_ratio=data_config.split.test,
        seed=seed,
    )

    result = PipelineResult(
        merged=merged,
        splits=splits,
        per_dataset_stats=per_dataset_stats,
        num_duplicates_removed=num_duplicates,
    )

    export_config = getattr(data_config, "export", None)
    if export_config is not None and export_config.enabled:
        run_export_stage(result, export_config)

    logger.info("Dataset pipeline complete:\n%s", result.summary())
    return result
