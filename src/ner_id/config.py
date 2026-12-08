"""Configuration, paths, and runtime metadata utilities."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SEED = 42

ENTITY_TYPES: tuple[str, ...] = ("PER", "ORG", "LOC")
EXPECTED_SPLITS: tuple[str, ...] = ("train", "validation", "test")
SMOKE_SUBSET_SIZES: dict[str, int] = {
    "train": 300,
    "validation": 150,
    "test": 150,
}


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if it is not already absolute."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class OutputPaths:
    """Structured output paths under a given output directory."""

    root: Path
    data_audit: Path
    splits_dir: Path
    assignments: Path
    split_meta: Path
    training_dir: Path
    experiments_csv: Path
    selection_json: Path
    models_dir: Path
    effective_config: Path
    metrics_dir: Path
    final_metrics: Path
    predictions_dir: Path
    evaluation_predictions: Path

    def ensure_dirs(self) -> None:
        """Create required output subdirectories."""
        for directory in (
            self.root,
            self.splits_dir,
            self.training_dir,
            self.models_dir,
            self.metrics_dir,
            self.predictions_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def get_output_paths(output_dir: str | Path | None = None) -> OutputPaths:
    """Build OutputPaths rooted at output_dir (default: PROJECT_ROOT / 'outputs')."""
    root = DEFAULT_OUTPUT_DIR if output_dir is None else resolve_project_path(output_dir)
    return OutputPaths(
        root=root,
        data_audit=root / "data_audit.json",
        splits_dir=root / "splits",
        assignments=root / "splits" / "assignments.jsonl",
        split_meta=root / "splits" / "split_meta.json",
        training_dir=root / "training",
        experiments_csv=root / "training" / "experiments.csv",
        selection_json=root / "training" / "selection.json",
        models_dir=root / "models",
        effective_config=root / "effective_config.json",
        metrics_dir=root / "metrics",
        final_metrics=root / "metrics" / "final.json",
        predictions_dir=root / "predictions",
        evaluation_predictions=root / "predictions" / "evaluation.jsonl",
    )


def get_runtime_environment() -> dict[str, Any]:
    """Collect actual Python and compute environment details."""
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "compute_device": "cpu",
    }
