# YOLOv8 Traffic Sign Detection Framework (Adverse Conditions)

This repository provides a complete, reproducible YOLOv8 experimental framework for a pilot study on traffic sign detection under adverse environmental conditions (fog, rain, low-light, glare, night-time). The workflow covers dataset preparation, preprocessing/augmentation, training, validation, non-normalized confusion matrix generation, metric extraction, and experiment logging for thesis-quality documentation.

## Directory Structure

```
./
├── README.md
└── yolov8_framework/
    ├── configs/
    │   └── experiment.yaml
    └── scripts/
        ├── prepare_dataset.py
        ├── preprocess_adverse.py
        ├── train_yolov8.py
        ├── validate_yolov8.py
        ├── confusion_matrix.py
        ├── extract_metrics.py
        └── utils.py
```

## Quick Start

1. **Install dependencies** (Python 3.9+ recommended):

```
pip install ultralytics opencv-python pillow numpy pyyaml pandas
```

2. **Prepare dataset** (YOLO format expected):

```
python yolov8_framework/scripts/prepare_dataset.py \
  --images-dir /path/to/images \
  --labels-dir /path/to/labels \
  --output-dir /path/to/output_dataset \
  --class-names "stop, yield, speed_limit, no_entry"
```

3. **Optional: Generate adverse-condition variants**

```
python yolov8_framework/scripts/preprocess_adverse.py \
  --dataset-dir /path/to/output_dataset \
  --output-dir /path/to/output_dataset_adverse \
  --modes fog rain low_light glare night
```

4. **Train YOLOv8**

```
python yolov8_framework/scripts/train_yolov8.py \
  --config yolov8_framework/configs/experiment.yaml \
  --data-yaml /path/to/output_dataset/data.yaml
```

5. **Validate and extract metrics**

```
python yolov8_framework/scripts/validate_yolov8.py \
  --weights runs/detect/train/weights/best.pt \
  --data-yaml /path/to/output_dataset/data.yaml

python yolov8_framework/scripts/confusion_matrix.py \
  --weights runs/detect/train/weights/best.pt \
  --data-yaml /path/to/output_dataset/data.yaml

python yolov8_framework/scripts/extract_metrics.py \
  --results-dir runs/detect/train
```

## Notes

- This framework assumes your dataset is already labeled in **YOLO format** (`.txt` per image).
- The adverse-condition preprocessing is **non-destructive** and produces a new dataset directory.
- All experiments log metadata and metrics to `runs/` by default.
