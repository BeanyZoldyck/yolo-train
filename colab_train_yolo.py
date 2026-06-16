#!/usr/bin/env python3
"""
Colab-friendly training + testing script for watermark detection with Ultralytics YOLO.

Supports multiple types (tiktok, sora, etc.) via --type argument.

Usage in Colab:
1) Upload this script and your dataset folder (or a zip of it).
2) Install dependencies:
   !pip install -q ultralytics pyyaml
3) Run:
   !python colab_train_yolo.py --type tiktok
   !python colab_train_yolo.py --type sora
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional

import yaml
from ultralytics import YOLO


# Type-specific defaults
TYPE_DEFAULTS = {
    "tiktok": {
        "dataset_dir": Path("yolo_tiktok_dataset"),
        "run_name": "tiktok_wm",
    },
    "sora": {
        "dataset_dir": Path("yolo_sora_dataset"),
        "run_name": "sora_wm",
    },
}


def prepare_dataset_yaml(dataset_dir: Path) -> Path:
    """
    Ensures dataset.yaml has an absolute `path` for reliable Colab execution.
    Writes a generated copy named dataset.colab.yaml and returns its path.
    """
    source_yaml = dataset_dir / "dataset.yaml"
    if not source_yaml.exists():
        raise FileNotFoundError(f"Missing dataset yaml: {source_yaml}")

    data = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML format in {source_yaml}")

    data["path"] = str(dataset_dir.resolve())
    out_yaml = dataset_dir / "dataset.colab.yaml"
    out_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out_yaml


def resolve_best_weights(project_dir: Path, run_name: str) -> Path:
    best = project_dir / run_name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training completed but best weights not found: {best}")
    return best


def train_and_test(
    dataset_dir: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    project_dir: Path,
    run_name: str,
    test_source: Optional[Path],
    pred_conf: float,
):
    dataset_yaml = prepare_dataset_yaml(dataset_dir)
    print(f"Using dataset config: {dataset_yaml}")

    model = YOLO(model_name)
    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    best_weights = resolve_best_weights(project_dir, run_name)
    print(f"Best weights: {best_weights}")

    trained = YOLO(str(best_weights))
    metrics = trained.val(data=str(dataset_yaml), imgsz=imgsz, device=device)
    print("Validation finished.")
    print(metrics)

    if test_source is not None:
        if not test_source.exists():
            raise FileNotFoundError(f"Test source not found: {test_source}")
        print(f"Running prediction on: {test_source}")
        pred_out = trained.predict(
            source=str(test_source),
            imgsz=imgsz,
            conf=pred_conf,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(project_dir),
            name=f"{run_name}_predict",
            exist_ok=True,
        )
        print(f"Prediction outputs saved under: {project_dir / (run_name + '_predict')}")
        for result in pred_out:
            print(f"\nFile: {result.path}")
            if result.boxes is None or len(result.boxes) == 0:
                print("  No detections.")
                continue
            boxes_xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            for i, (box, conf, cls_id) in enumerate(zip(boxes_xyxy, confs, classes), start=1):
                x1, y1, x2, y2 = box.tolist()
                print(
                    f"  det#{i}: class={int(cls_id)} conf={conf:.4f} "
                    f"xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
                )

    export_dir = project_dir / run_name
    archive_base = project_dir / f"{run_name}_artifacts"
    archive_file = shutil.make_archive(str(archive_base), "zip", root_dir=str(export_dir))
    print(f"Packed training artifacts: {archive_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and test a YOLO watermark detector in Colab."
    )
    parser.add_argument(
        "--type",
        type=str,
        default="tiktok",
        choices=list(TYPE_DEFAULTS.keys()),
        help="Dataset type. Sets defaults for dataset-dir and run-name.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path to dataset folder. Default depends on --type.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base YOLO checkpoint.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Training epochs.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image size for train/val/predict.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="Device id, e.g. 0 for GPU in Colab.",
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path("/content/runs/detect"),
        help="Output runs dir.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name under project dir. Default depends on --type.",
    )
    parser.add_argument(
        "--test-source",
        type=Path,
        default=None,
        help="Optional image/video path for inference after training.",
    )
    parser.add_argument(
        "--pred-conf",
        type=float,
        default=0.10,
        help="Prediction confidence threshold. Lower it to see weak detections.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    type_defaults = TYPE_DEFAULTS[args.type]

    dataset_dir = (args.dataset_dir or type_defaults["dataset_dir"]).resolve()
    run_name = args.run_name or type_defaults["run_name"]

    train_and_test(
        dataset_dir=dataset_dir,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project_dir=args.project_dir,
        run_name=run_name,
        test_source=args.test_source,
        pred_conf=args.pred_conf,
    )


if __name__ == "__main__":
    main()
