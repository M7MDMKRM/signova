"""Extract 42-D MediaPipe hand landmarks from 'RGB Arabic Alphabets Sign Language Dataset'.

Expects a root directory containing one subfolder per class label:
    dataset_dir/
        alef/  (or ا/)
            img1.jpg
            ...
        beh/   (or ب/)
            ...

Appends normalized 42-value vectors to the target CSV, skipping images with no detected hand.

Usage:
    python extract_rgb_dataset.py --dataset_dir "path/to/RGB Arabic Alphabets Sign Language Dataset"
"""

from __future__ import annotations

import argparse
import os

import cv2

from landmarks_utils import (
    DEFAULT_CSV_PATH,
    HandLandmarkDetector,
    append_samples_to_csv,
    normalize_landmarks,
    resolve_folder_label,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def extract_dataset(dataset_dir: str, csv_path: str) -> tuple[int, int]:
    """Process all class folders and append normalized landmarks to CSV."""
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    class_dirs = sorted(
        d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))
    )
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in: {dataset_dir}")

    total_saved = 0
    total_skipped = 0

    with HandLandmarkDetector(video_mode=False, num_hands=1) as detector:
        for folder in class_dirs:
            label = resolve_folder_label(folder)
            folder_path = os.path.join(dataset_dir, folder)
            files = [
                f
                for f in os.listdir(folder_path)
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            ]

            rows: list[list[object]] = []
            skipped = 0
            for fname in files:
                img_path = os.path.join(folder_path, fname)
                img = cv2.imread(img_path)
                if img is None:
                    skipped += 1
                    continue
                landmarks = detector.detect(img)
                if landmarks is None:
                    skipped += 1
                    continue
                vec = normalize_landmarks(landmarks)
                rows.append([label, *vec.tolist()])

            append_samples_to_csv(csv_path, rows)
            total_saved += len(rows)
            total_skipped += skipped
            print(f"[{folder} -> {label}] saved={len(rows)}, skipped={skipped}")

    print(f"Done. Total saved={total_saved}, skipped={total_skipped} -> {csv_path}")
    return total_saved, total_skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe 42-D landmarks from RGB Arabic Sign Language images."
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Path to 'RGB Arabic Alphabets Sign Language Dataset' root folder.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV_PATH,
        help="Output CSV path to append samples to.",
    )
    args = parser.parse_args()
    extract_dataset(args.dataset_dir, args.csv)


if __name__ == "__main__":
    main()
