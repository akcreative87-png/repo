"""Shared utilities for YOLOv8 experiment scripts."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import yaml


def set_global_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def load_yaml(path: Path) -> Dict:
    """Load YAML from disk."""
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml(data: Dict, path: Path) -> None:
    """Save YAML to disk."""
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


@dataclass
class ExperimentLogger:
    """Lightweight experiment logger for parameters, metrics, and artifacts."""

    root_dir: Path
    experiment_name: str

    def __post_init__(self) -> None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.run_dir = self.root_dir / self.experiment_name / timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.params_path = self.run_dir / "params.json"

    def log_params(self, params: Dict) -> None:
        """Write experiment parameters to disk."""
        with self.params_path.open("w", encoding="utf-8") as handle:
            json.dump(params, handle, indent=2)

    def log_metrics(self, metrics: Dict) -> None:
        """Append metrics to JSONL log."""
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics) + "\n")

    def save_artifact(self, source: Path, name: str | None = None) -> Path:
        """Copy a file into the run directory for archival."""
        name = name or source.name
        destination = self.run_dir / name
        shutil.copy2(source, destination)
        return destination


def list_images(images_dir: Path) -> List[Path]:
    """List image files in a directory."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return [p for p in images_dir.iterdir() if p.suffix.lower() in valid_exts]


def split_dataset(
    images: List[Path],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path], List[Path]]:
    """Split dataset into train/val/test lists."""
    set_global_seed(seed)
    random.shuffle(images)
    train_end = int(len(images) * train_ratio)
    val_end = train_end + int(len(images) * val_ratio)
    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]
    return train_images, val_images, test_images


def build_label_path(images_path: Path, labels_dir: Path) -> Path:
    """Get label path for an image file."""
    return labels_dir / f"{images_path.stem}.txt"


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes (xyxy)."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area
    if union == 0:
        return 0.0
    return inter_area / union


def ensure_dir(path: Path) -> None:
    """Create directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def write_lines(path: Path, lines: Iterable[str]) -> None:
    """Write a list of lines to a file."""
    with path.open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(f"{line}\n")
