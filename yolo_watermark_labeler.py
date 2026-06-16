#!/usr/bin/env python3
"""
Interactive YOLO data generator for watermark bounding boxes.

Supports multiple video source types via --type (default: tiktok).

Features:
- Iterates through all image/video files in an input folder.
- For videos, extracts frames (ratio-based or all frames depending on type).
- GUI drag-to-draw bounding box (OpenCV window).
- Saves YOLO labels and dataset structure ready for training.

Types:
  tiktok  - extracts frames at 10% and 80% of video length (default)
  sora    - extracts all frames (or every Nth via --frame-step)
"""

from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

TYPE_DEFAULTS = {
    "tiktok": {
        "input_dir": Path("."),
        "class_name": "tiktok_watermark",
        "all_frames": False,
        "frame_step": 1,
    },
    "sora": {
        "input_dir": Path("benchmarks/sora"),
        "class_name": "sora_watermark",
        "all_frames": True,
        "frame_step": 1,
    },
}


@dataclass
class Sample:
    name: str
    image: np.ndarray
    source: Path


class BoxDrawer:
    def __init__(self, image: np.ndarray, title: str):
        self.title = title
        self.image = image
        self.display_image, self.scale = self._scaled(image)
        self.preview = self.display_image.copy()

        self.drawing = False
        self.start: Optional[Tuple[int, int]] = None
        self.end: Optional[Tuple[int, int]] = None
        self.final_box: Optional[Tuple[int, int, int, int]] = None

    @staticmethod
    def _scaled(image: np.ndarray, max_w: int = 1280, max_h: int = 900) -> Tuple[np.ndarray, float]:
        h, w = image.shape[:2]
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            resized = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            return resized, scale
        return image.copy(), 1.0

    def _mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end = (x, y)
            self._redraw()
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            self.end = (x, y)
            self._commit_box()
            self._redraw()

    def _commit_box(self):
        if self.start is None or self.end is None:
            self.final_box = None
            return
        x1, y1 = self.start
        x2, y2 = self.end
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if (x2 - x1) < 3 or (y2 - y1) < 3:
            self.final_box = None
            return
        self.final_box = (x1, y1, x2, y2)

    def _redraw(self):
        self.preview = self.display_image.copy()
        if self.final_box:
            x1, y1, x2, y2 = self.final_box
            cv2.rectangle(self.preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if self.drawing and self.start and self.end:
            x1, y1 = self.start
            x2, y2 = self.end
            cv2.rectangle(self.preview, (x1, y1), (x2, y2), (0, 180, 255), 2)

        info = "Drag box | [S]/[Enter] save | [N] skip | [R] reset | [Q] quit"
        cv2.putText(
            self.preview,
            info,
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def run(self) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.title, self._mouse)
        self._redraw()
        while True:
            cv2.imshow(self.title, self.preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, ord("s"), ord("S")):
                if self.final_box is None:
                    print("No valid box drawn yet.")
                    continue
                cv2.destroyWindow(self.title)
                return "save", self._to_original_coords(self.final_box)
            if key in (ord("n"), ord("N")):
                cv2.destroyWindow(self.title)
                return "skip", None
            if key in (ord("r"), ord("R")):
                self.final_box = None
                self.start = None
                self.end = None
                self._redraw()
            if key in (ord("q"), ord("Q"), 27):
                cv2.destroyWindow(self.title)
                return "quit", None

    def _to_original_coords(self, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = box
        if self.scale == 1.0:
            return x1, y1, x2, y2
        inv = 1.0 / self.scale
        ox1 = int(round(x1 * inv))
        oy1 = int(round(y1 * inv))
        ox2 = int(round(x2 * inv))
        oy2 = int(round(y2 * inv))
        h, w = self.image.shape[:2]
        ox1 = max(0, min(w - 1, ox1))
        ox2 = max(0, min(w - 1, ox2))
        oy1 = max(0, min(h - 1, oy1))
        oy2 = max(0, min(h - 1, oy2))
        ox1, ox2 = sorted((ox1, ox2))
        oy1, oy2 = sorted((oy1, oy2))
        return ox1, oy1, ox2, oy2


def yolo_line(box_xyxy: Tuple[int, int, int, int], w: int, h: int, class_id: int) -> str:
    x1, y1, x2, y2 = box_xyxy
    bw = x2 - x1
    bh = y2 - y1
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return f"{class_id} {xc / w:.6f} {yc / h:.6f} {bw / w:.6f} {bh / h:.6f}"


def extract_video_frames(
    video_path: Path,
    ratios: Tuple[float, float] = (0.1, 0.8),
    all_frames: bool = False,
    frame_step: int = 1,
) -> List[Sample]:
    samples: List[Sample] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Skipping unreadable video: {video_path}")
        return samples

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        print(f"Skipping video with unknown frame count: {video_path}")
        cap.release()
        return samples

    if all_frames:
        for fi in range(0, frame_count, frame_step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            name = f"{video_path.stem}_f{fi:06d}"
            samples.append(Sample(name=name, image=frame, source=video_path))
    else:
        for ratio in ratios:
            fi = min(frame_count - 1, max(0, int(round((frame_count - 1) * ratio))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"Could not read frame {fi} from {video_path}")
                continue
            name = f"{video_path.stem}_f{int(ratio * 100):02d}"
            samples.append(Sample(name=name, image=frame, source=video_path))

    cap.release()
    return samples


def collect_samples(
    input_dir: Path, all_frames: bool = False, frame_step: int = 1,
) -> List[Sample]:
    samples: List[Sample] = []
    files = sorted([p for p in input_dir.iterdir() if p.is_file()])
    for path in files:
        ext = path.suffix.lower()
        if ext in IMAGE_EXTS:
            img = cv2.imread(str(path))
            if img is None:
                print(f"Skipping unreadable image: {path}")
                continue
            samples.append(Sample(name=path.stem, image=img, source=path))
        elif ext in VIDEO_EXTS:
            samples.extend(
                extract_video_frames(path, all_frames=all_frames, frame_step=frame_step)
            )
    return samples


def ensure_unique_name(name: str, existing: set[str]) -> str:
    if name not in existing:
        existing.add(name)
        return name
    i = 2
    while True:
        candidate = f"{name}_{i}"
        if candidate not in existing:
            existing.add(candidate)
            return candidate
        i += 1


def write_dataset_yaml(output_dir: Path, class_name: str):
    yaml_text = (
        "path: .\n"
        "train: train/images\n"
        "val: val/images\n\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    (output_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")


def split_and_save(
    labeled: List[Tuple[Sample, Tuple[int, int, int, int]]],
    output_dir: Path,
    class_id: int,
    class_name: str,
    train_split: float,
    seed: int,
    append: bool = False,
):
    train_images = output_dir / "train" / "images"
    train_labels = output_dir / "train" / "labels"
    val_images = output_dir / "val" / "images"
    val_labels = output_dir / "val" / "labels"
    for d in [train_images, train_labels, val_images, val_labels]:
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    shuffled = labeled[:]
    rng.shuffle(shuffled)

    cutoff = int(len(shuffled) * train_split)
    train_set = shuffled[:cutoff]
    val_set = shuffled[cutoff:]
    if len(shuffled) == 1:
        train_set, val_set = shuffled, []

    used_names: set[str] = set()
    if append:
        for d in [train_images, val_images]:
            if d.exists():
                for p in d.iterdir():
                    if p.is_file():
                        used_names.add(p.stem)

    def write_one(item: Tuple[Sample, Tuple[int, int, int, int]], image_dir: Path, label_dir: Path):
        sample, box = item
        name = ensure_unique_name(sample.name, used_names)
        image_out = image_dir / f"{name}.jpg"
        label_out = label_dir / f"{name}.txt"
        cv2.imwrite(str(image_out), sample.image)
        h, w = sample.image.shape[:2]
        label_out.write_text(yolo_line(box, w, h, class_id) + "\n", encoding="utf-8")

    for item in train_set:
        write_one(item, train_images, train_labels)
    for item in val_set:
        write_one(item, val_images, val_labels)

    if not (output_dir / "dataset.yaml").exists():
        write_dataset_yaml(output_dir, class_name)
    print(f"Saved dataset to: {output_dir}")
    print(f"{'Appended' if append else 'Wrote'} train samples: {len(train_set)}")
    print(f"{'Appended' if append else 'Wrote'} val samples:   {len(val_set)}")
    print(f"dataset.yaml:  {output_dir / 'dataset.yaml'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive YOLO label generator for watermark bounding boxes."
    )
    parser.add_argument(
        "--type",
        type=str,
        default="tiktok",
        choices=list(TYPE_DEFAULTS.keys()),
        help="Source type. Sets defaults for input-dir, class-name, and frame extraction. "
             "Output goes to yolo_<type>_dataset unless --output-dir is set.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Folder containing source images/videos. Default depends on --type.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Output YOLO dataset directory. Default: yolo_<type>_dataset.",
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="Class ID to write in labels.",
    )
    parser.add_argument(
        "--class-name",
        type=str,
        default=None,
        help="Class name for dataset.yaml. Default depends on --type.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="Extract every Nth frame when type uses all_frames. Default: 1.",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Train split ratio (0.0-1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val split.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append labeled samples to an existing dataset without wiping it.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    type_defaults = TYPE_DEFAULTS[args.type]

    input_dir = (args.input_dir or type_defaults["input_dir"]).resolve()
    output_dir = (args.output_dir or Path(f"yolo_{args.type}_dataset")).resolve()
    class_name = args.class_name or type_defaults["class_name"]
    frame_step = args.frame_step or type_defaults["frame_step"]
    all_frames = type_defaults["all_frames"]

    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    if not (0.0 <= args.train_split <= 1.0):
        raise SystemExit("--train-split must be between 0.0 and 1.0")

    samples = collect_samples(input_dir, all_frames=all_frames, frame_step=frame_step)
    if not samples:
        raise SystemExit(f"No supported images/videos found in: {input_dir}")

    print(f"Type: {args.type} | All frames: {all_frames} | Frame step: {frame_step}")
    print(f"Found {len(samples)} sample(s) to review.")
    print("Instructions: draw a box, then press S/Enter to save, N to skip, Q to quit.")

    labeled: List[Tuple[Sample, Tuple[int, int, int, int]]] = []
    for i, sample in enumerate(samples, start=1):
        h, w = sample.image.shape[:2]
        title = f"[{i}/{len(samples)}] {sample.name} ({w}x{h})"
        drawer = BoxDrawer(sample.image, title)
        action, box = drawer.run()
        if action == "quit":
            break
        if action == "save" and box is not None:
            labeled.append((sample, box))
            print(f"Labeled: {sample.name}")
        else:
            print(f"Skipped: {sample.name}")

    cv2.destroyAllWindows()

    if not labeled:
        raise SystemExit("No labeled samples were saved.")

    if output_dir.exists() and not args.append:
        print(f"Output directory exists, removing: {output_dir}")
        shutil.rmtree(output_dir)

    split_and_save(
        labeled=labeled,
        output_dir=output_dir,
        class_id=args.class_id,
        class_name=class_name,
        train_split=args.train_split,
        seed=args.seed,
        append=args.append,
    )


if __name__ == "__main__":
    main()
