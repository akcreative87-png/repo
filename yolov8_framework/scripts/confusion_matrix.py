"""Generate a non-normalized confusion matrix for a YOLOv8 model.

The confusion matrix includes an extra 'background' class to capture
false positives and false negatives explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from utils import compute_iou, list_images, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate confusion matrix")
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data-yaml", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("confusion_matrix.csv"))
    return parser.parse_args()


def load_labels(label_path: Path, image_shape: Tuple[int, int]) -> List[Tuple[int, np.ndarray]]:
    """Load YOLO-format labels and convert to xyxy pixel coords."""
    labels: List[Tuple[int, np.ndarray]] = []
    if not label_path.exists():
        return labels
    h, w = image_shape
    with label_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
            x1 = (x_center - width / 2) * w
            y1 = (y_center - height / 2) * h
            x2 = (x_center + width / 2) * w
            y2 = (y_center + height / 2) * h
            labels.append((cls_id, np.array([x1, y1, x2, y2], dtype=float)))
    return labels


def match_predictions(
    gt_boxes: List[Tuple[int, np.ndarray]],
    pred_boxes: List[Tuple[int, np.ndarray]],
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match ground truth boxes to predictions using greedy IoU matching."""
    if not gt_boxes and not pred_boxes:
        return [], [], []

    gt_indices = list(range(len(gt_boxes)))
    pred_indices = list(range(len(pred_boxes)))
    matches: List[Tuple[int, int]] = []

    iou_matrix = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=float)
    for i, (_, gt_box) in enumerate(gt_boxes):
        for j, (_, pred_box) in enumerate(pred_boxes):
            iou_matrix[i, j] = compute_iou(gt_box, pred_box)

    while True:
        if iou_matrix.size == 0:
            break
        max_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
        max_value = iou_matrix[max_idx]
        if max_value < iou_threshold:
            break
        gt_idx, pred_idx = max_idx
        matches.append((gt_indices[gt_idx], pred_indices[pred_idx]))
        iou_matrix = np.delete(iou_matrix, gt_idx, axis=0)
        iou_matrix = np.delete(iou_matrix, pred_idx, axis=1)
        gt_indices.pop(gt_idx)
        pred_indices.pop(pred_idx)

    return matches, gt_indices, pred_indices


def main() -> None:
    args = parse_args()
    data_yaml = load_yaml(args.data_yaml)
    class_names = data_yaml["names"]
    num_classes = len(class_names)
    background_idx = num_classes

    images_dir = Path(data_yaml["path"]) / data_yaml[args.split]
    labels_dir = Path(data_yaml["path"]) / "labels" / args.split

    model = YOLO(str(args.weights))

    confusion = np.zeros((num_classes + 1, num_classes + 1), dtype=int)

    for image_path in list_images(images_dir):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to read {image_path}")
        h, w = image.shape[:2]
        gt = load_labels(labels_dir / f"{image_path.stem}.txt", (h, w))

        preds = model.predict(
            source=str(image_path),
            conf=args.conf_threshold,
            iou=args.iou_threshold,
            verbose=False,
        )[0]
        pred_boxes: List[Tuple[int, np.ndarray]] = []
        for box in preds.boxes:
            cls_id = int(box.cls[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            pred_boxes.append((cls_id, np.array([x1, y1, x2, y2], dtype=float)))

        matches, unmatched_gt, unmatched_pred = match_predictions(
            gt, pred_boxes, args.iou_threshold
        )

        for gt_idx, pred_idx in matches:
            gt_cls = gt[gt_idx][0]
            pred_cls = pred_boxes[pred_idx][0]
            confusion[gt_cls, pred_cls] += 1

        for gt_idx in unmatched_gt:
            gt_cls = gt[gt_idx][0]
            confusion[gt_cls, background_idx] += 1

        for pred_idx in unmatched_pred:
            pred_cls = pred_boxes[pred_idx][0]
            confusion[background_idx, pred_cls] += 1

    header = class_names + ["background"]
    lines = [",".join(["gt/pred"] + header)]
    for i, row in enumerate(confusion):
        row_name = header[i]
        row_values = ",".join(str(value) for value in row)
        lines.append(f"{row_name},{row_values}")

    args.output.write_text("\n".join(lines), encoding="utf-8")

    print(f"Confusion matrix saved to {args.output}")


if __name__ == "__main__":
    main()
