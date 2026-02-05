"""Generate adverse-condition variants of a YOLOv8 dataset.

This script applies synthetic effects (fog, rain, low-light, glare, night)
while preserving labels. It creates a new dataset directory and mirrors
train/val/test splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List

import cv2
import numpy as np

from utils import ensure_dir, list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate adverse-condition dataset")
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["fog", "rain", "low_light", "glare", "night"],
        help="Which adverse conditions to apply",
    )
    return parser.parse_args()


def add_fog(image: np.ndarray) -> np.ndarray:
    """Simulate fog by blending with a light gray layer."""
    fog_layer = np.full_like(image, 200)
    return cv2.addWeighted(image, 0.6, fog_layer, 0.4, 0)


def add_rain(image: np.ndarray) -> np.ndarray:
    """Simulate rain with random streaks."""
    rain = image.copy()
    h, w = rain.shape[:2]
    num_drops = max(100, (h * w) // 2000)
    for _ in range(num_drops):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        length = np.random.randint(5, 15)
        thickness = np.random.randint(1, 2)
        cv2.line(rain, (x, y), (x + 1, y + length), (200, 200, 200), thickness)
    rain = cv2.blur(rain, (3, 3))
    return rain


def add_low_light(image: np.ndarray) -> np.ndarray:
    """Darken the image to simulate low-light conditions."""
    return cv2.convertScaleAbs(image, alpha=0.5, beta=-30)


def add_glare(image: np.ndarray) -> np.ndarray:
    """Add glare by overlaying a bright Gaussian spot."""
    glare = image.copy()
    h, w = glare.shape[:2]
    center = (np.random.randint(w // 4, 3 * w // 4), np.random.randint(h // 4, 3 * h // 4))
    sigma = min(h, w) // 6
    y_grid, x_grid = np.ogrid[:h, :w]
    mask = np.exp(-((x_grid - center[0]) ** 2 + (y_grid - center[1]) ** 2) / (2 * sigma**2))
    mask = (mask / mask.max()) * 255
    for c in range(3):
        glare[:, :, c] = cv2.add(glare[:, :, c], mask.astype(np.uint8))
    return glare


def add_night(image: np.ndarray) -> np.ndarray:
    """Simulate night by darkening and adding blue tint."""
    night = cv2.convertScaleAbs(image, alpha=0.4, beta=-40)
    night[:, :, 0] = cv2.add(night[:, :, 0], 30)
    return night


def get_effects() -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    return {
        "fog": add_fog,
        "rain": add_rain,
        "low_light": add_low_light,
        "glare": add_glare,
        "night": add_night,
    }


def process_split(
    split_dir: Path,
    output_split_dir: Path,
    effect: Callable[[np.ndarray], np.ndarray],
) -> None:
    ensure_dir(output_split_dir)
    images = list_images(split_dir)
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read {image_path}")
        transformed = effect(image)
        cv2.imwrite(str(output_split_dir / image_path.name), transformed)


def mirror_labels(dataset_dir: Path, output_dir: Path) -> None:
    for split in ["train", "val", "test"]:
        labels_src = dataset_dir / "labels" / split
        labels_dst = output_dir / "labels" / split
        ensure_dir(labels_dst)
        for label_path in labels_src.glob("*.txt"):
            labels_dst.joinpath(label_path.name).write_bytes(label_path.read_bytes())


def main() -> None:
    args = parse_args()
    effects = get_effects()

    selected_modes: List[str] = args.modes
    unknown = [mode for mode in selected_modes if mode not in effects]
    if unknown:
        raise ValueError(f"Unknown modes: {unknown}")

    for mode in selected_modes:
        output_dir = args.output_dir / mode
        for split in ["train", "val", "test"]:
            split_dir = args.dataset_dir / "images" / split
            output_split_dir = output_dir / "images" / split
            process_split(split_dir, output_split_dir, effects[mode])
        mirror_labels(args.dataset_dir, output_dir)
        (output_dir / "data.yaml").write_bytes(
            (args.dataset_dir / "data.yaml").read_bytes()
        )

    print("Adverse-condition datasets generated successfully.")


if __name__ == "__main__":
    main()
