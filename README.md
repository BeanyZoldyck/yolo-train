# YOLO Train

![Demo](images/demo.png)

Two scripts for the full YOLO object-detection workflow:

1. `yolo_watermark_labeler.py` — interactive GUI to draw bounding boxes and build a YOLO-format dataset from images or videos.
2. `colab_train_yolo.py` — train, validate, run inference, and package artifacts in Google Colab using Ultralytics.

`colab_train_yolo.ipynb` is a ready-to-run Colab notebook that wraps the training script: upload a dataset zip, set config, train, and download the results.

## Requirements

- Python 3.10+
- OpenCV (`opencv-python`)
- NumPy
- Ultralytics (for training only)

```bash
pip install opencv-python numpy ultralytics pyyaml
```

## 1. Label a dataset

Draw a bounding box with the mouse in an OpenCV window. A label is saved for each image.

```bash
python yolo_watermark_labeler.py --name <dataset> --input-dir <folder>
```

Keys in the labeler window:

| Key            | Action                          |
|----------------|---------------------------------|
| Drag mouse     | Draw bounding box               |
| `S` / `Enter`  | Save the current box            |
| `N`            | Skip this sample                |
| `R`            | Reset the current box           |
| `Q` / `Esc`    | Quit (keeps what was saved)     |

### Options

| Option           | Default                  | Description                                   |
|------------------|--------------------------|-----------------------------------------------|
| `--name`         | *(required)*             | Dataset name; also sets default class name.   |
| `--input-dir`    | *(required)*             | Folder with source images and/or videos.      |
| `--output-dir`   | `yolo_<name>_dataset`    | Where the dataset is written.                 |
| `--class-id`     | `0`                      | Class ID written in the labels.               |
| `--class-name`   | `<name>`                 | Class name used in `dataset.yaml`.            |
| `--frame-step`   | `10`                     | Extract every Nth frame from videos.          |
| `--train-split`  | `0.8`                    | Fraction of samples used for training.        |
| `--seed`         | `42`                     | Random seed for the train/val split.          |
| `--append`       | *(flag)*                 | Add to an existing dataset instead of wiping. |

### Output structure

```
yolo_<name>_dataset/
├── dataset.yaml
├── train/
│   ├── images/   *.jpg
│   └── labels/   *.txt
└── val/
    ├── images/   *.jpg
    └── labels/   *.txt
```

Supported inputs: `.jpg .jpeg .png .bmp .webp` (images) and `.mp4 .mov .avi .mkv .webm .m4v` (videos).

## 2. Train in Colab

**Option A — notebook (recommended):** open `colab_train_yolo.ipynb` in Colab
(`File > Upload notebook` or open via GitHub). Run the cells in order: install deps,
upload a dataset zip, set config, train, download `_artifacts.zip`.

**Option B — script:** upload the script and your dataset folder, then:

```python
!pip install -q ultralytics pyyaml
!python colab_train_yolo.py --name <dataset> --model yolo11n.pt --epochs 50
```

The dataset's `dataset.yaml` is rewritten with an absolute path (`dataset.colab.yaml`) so paths resolve correctly in Colab.

### Options

| Option           | Default                         | Description                                    |
|------------------|---------------------------------|------------------------------------------------|
| `--name`         | *(required)*                    | Run name; also sets default dataset dir.       |
| `--dataset-dir`  | `yolo_<name>_dataset`           | Path to the dataset folder.                    |
| `--model`        | `yolo11n.pt`                    | Base YOLO checkpoint.                          |
| `--epochs`       | `50`                            | Number of training epochs.                     |
| `--imgsz`        | `640`                           | Image size for train/val/predict.              |
| `--batch`        | `16`                            | Batch size.                                    |
| `--device`       | `0`                             | Device ID (e.g. `0` for GPU).                  |
| `--project-dir`  | `/content/runs/detect`          | Where runs are saved.                          |
| `--run-name`     | `<name>`                        | Run name under the project dir.                |
| `--test-source`  | *(none)*                        | Optional image/video for post-training inference. |
| `--pred-conf`    | `0.10`                          | Confidence threshold for predictions.          |

After training it prints validation metrics, runs inference on `--test-source` if given, and packs the run into `<run-name>_artifacts.zip`.

## Typical workflow

```bash
# 1. Label
python yolo_watermark_labeler.py --name logo --input-dir raw_photos

# 2. Train — Option A: run colab_train_yolo.ipynb in Colab
#          Option B: !python colab_train_yolo.py --name logo --epochs 50 --test-source test_video.mp4

# 3. Download logo_artifacts.zip from Colab
```
