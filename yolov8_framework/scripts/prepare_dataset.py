"""Prepare a YOLOv8 dataset and create data.yaml.

This script expects:
- images directory containing images
- labels directory containing YOLO-format txt files (class x_center y_center w h)

It produces a train/val/test split and a data.yaml file for YOLOv8.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from utils import (
    build_label_path,
    ensure_dir,
    list_images,
    save_yaml,
    split_dataset,
    write_lines,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare YOLOv8 dataset")
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--class-names", required=True, type=str)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def copy_split(
    images: List[Path],
    labels_dir: Path,
    images_out: Path,
    labels_out: Path,
) -> None:
    ensure_dir(images_out)
    ensure_dir(labels_out)
    for image_path in images:
        label_path = build_label_path(image_path, labels_dir)
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path.name}")
        images_out.joinpath(image_path.name).write_bytes(image_path.read_bytes())
        labels_out.joinpath(label_path.name).write_bytes(label_path.read_bytes())


def main() -> None:
    args = parse_args()
    class_names = [name.strip() for name in args.class_names.split(",")]

    images = list_images(args.images_dir)
    if not images:
        raise ValueError("No images found in images-dir")

    train_images, val_images, test_images = split_dataset(
        images, args.train_ratio, args.val_ratio, args.seed
    )

    train_images_dir = args.output_dir / "images" / "train"
    val_images_dir = args.output_dir / "images" / "val"
    test_images_dir = args.output_dir / "images" / "test"
    train_labels_dir = args.output_dir / "labels" / "train"
    val_labels_dir = args.output_dir / "labels" / "val"
    test_labels_dir = args.output_dir / "labels" / "test"

    copy_split(train_images, args.labels_dir, train_images_dir, train_labels_dir)
    copy_split(val_images, args.labels_dir, val_images_dir, val_labels_dir)
    copy_split(test_images, args.labels_dir, test_images_dir, test_labels_dir)

    data_yaml = {
        "path": str(args.output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": class_names,
    }
    save_yaml(data_yaml, args.output_dir / "data.yaml")

    split_report = [
        f"train: {len(train_images)}",
        f"val: {len(val_images)}",
        f"test: {len(test_images)}",
    ]
    write_lines(args.output_dir / "split_summary.txt", split_report)

    print("Dataset prepared successfully.")


if __name__ == "__main__":
    main()
