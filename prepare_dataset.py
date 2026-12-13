"""Offline dataset preparation script for Signova (Unified Arabic one-handed alphabet + numbers).

Runs MediaPipe HandLandmarker over real image datasets:
  - ArSL21L (Mendeley: 8hrn3bvdvk/1)
  - ArASL / ArSL2018 (Mendeley: y7pckrw6z2/1)
  - Arabic Sign Language Numbers (Kaggle: eslamezzat/arabic-sign-language-arsl-for-numbers)

Skips images where no hand is detected, extracts:
  - 14-dim invariant hand geometry vector (extract_hand_geometry)
  - 42-dim wrist-centered normalized landmark vector (extract_normalized_landmarks)
  - Optional 1764-dim background-suppressed hand HOG (--include-hog)

Writes a CSV with columns:
  label, source, participant_id, geom_0..geom_13, lm_0..lm_41 [, hog_0..hog_1763]

Usage:
  python prepare_dataset.py --arsl21l path/to/ArSL21L --numbers path/to/Numbers --out data/arsl_features.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import Counter
from typing import Iterator

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from signova_hog import (
    HOG_DIM,
    INV_DIM,
    LM_DIM,
    extract_hand_geometry,
    extract_hand_hog,
    extract_normalized_landmarks,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "mediapipe", "hand_landmarker.task")
DEFAULT_FEATURES_CSV = os.path.join(BASE_DIR, "data", "arsl_features.csv")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Canonical mapping from dataset folder names / aliases to Unified Arabic one-handed alphabet & digits.
FOLDER_TO_CANONICAL: dict[str, str] = {
    # 28 base Arabic letters + laa + teh marbuta
    "aleff": "ا", "alef": "ا", "alif": "ا", "أ": "ا", "إ": "ا", "آ": "ا", "ا": "ا",
    "bb": "ب", "beh": "ب", "baa": "ب", "ba": "ب", "ب": "ب",
    "ta": "ت", "teh": "ت", "taa_letter": "ت", "ت": "ت",
    "thaa": "ث", "theh": "ث", "tha": "ث", "ث": "ث",
    "jeem": "ج", "jim": "ج", "jiim": "ج", "ج": "ج",
    "haa": "ح", "hah": "ح", "ha_letter": "ح", "ح": "ح",
    "khaa": "خ", "khah": "خ", "kha": "خ", "خ": "خ",
    "dal": "د", "daal": "د", "د": "د",
    "dhal": "ذ", "thal": "ذ", "zaal": "ذ", "ذ": "ذ",
    "raa": "ر", "reh": "ر", "ra": "ر", "ر": "ر",
    "zay": "ز", "zain": "ز", "zay_letter": "ز", "ز": "ز",
    "seen": "س", "siin": "س", "sin": "س", "س": "س",
    "sheen": "ش", "shiin": "ش", "shin": "ش", "ش": "ش",
    "saad": "ص", "sad": "ص", "ص": "ص",
    "daad": "ض", "dad": "ض", "dhad": "ض", "ض": "ض",
    "taa": "ط", "tah": "ط", "ط": "ط",
    "dhaa": "ظ", "dha": "ظ", "zah": "ظ", "zaa": "ظ", "ظ": "ظ",
    "ain": "ع", "ayn": "ع", "ع": "ع",
    "ghain": "غ", "ghayn": "غ", "غ": "غ",
    "fa": "ف", "feh": "ف", "faa": "ف", "ف": "ف",
    "gaaf": "ق", "qaf": "ق", "qaaf": "ق", "ق": "ق",
    "kaaf": "ك", "kaf": "ك", "ك": "ك",
    "laam": "ل", "lam": "ل", "ل": "ل",
    "meem": "م", "miim": "م", "mim": "م", "م": "م",
    "nun": "ن", "noon": "ن", "ن": "ن",
    "ha": "ه", "heh": "ه", "haa_end": "ه", "ه": "ه",
    "waw": "و", "waaw": "و", "و": "و",
    "ya": "ي", "yeh": "ي", "yaa": "ي", "ى": "ي", "ئ": "ي", "ي": "ي",
    "laa": "لا", "la": "لا", "لا": "لا",
    "toot": "ة", "teh_marbuta": "ة", "ta_marbuta": "ة", "ة": "ة",
    # Definite article ligature (dropped by default: not a single letter)
    "al": "ال", "ال": "ال",
    # Digits 0-9
    "0": "0", "zero": "0", "٠": "0", "صفر": "0",
    "1": "1", "one": "1", "١": "1", "واحد": "1",
    "2": "2", "two": "2", "٢": "2", "اثنان": "2",
    "3": "3", "three": "3", "٣": "3", "ثلاثة": "3",
    "4": "4", "four": "4", "٤": "4", "أربعة": "4",
    "5": "5", "five": "5", "٥": "5", "خمسة": "5",
    "6": "6", "six": "6", "٦": "6", "ستة": "6",
    "7": "7", "seven": "7", "٧": "7", "سبعة": "7",
    "8": "8", "eight": "8", "٨": "8", "ثمانية": "8",
    "9": "9", "nine": "9", "٩": "9", "تسعة": "9",
}

NON_ALPHABET_DROPPED = {"ال", "10"}
_PARTICIPANT_RE = re.compile(r"(?:^|[_\-\s])(p\d+|person\d+|signer\d+|user\d+|s\d+)(?:[_\-\s\.]|$)", re.IGNORECASE)


def resolve_canonical_label(raw_name: str) -> str | None:
    """Map a folder or class name to a canonical Arabic letter/digit, or None if unknown."""
    key = raw_name.strip().lower().replace(" ", "_")
    if key in FOLDER_TO_CANONICAL:
        return FOLDER_TO_CANONICAL[key]
    stripped = raw_name.strip()
    if stripped in FOLDER_TO_CANONICAL:
        return FOLDER_TO_CANONICAL[stripped]
    return None


def infer_participant_id(source: str, class_dir: str, file_path: str) -> str:
    """Infer a group/participant ID from subfolder structure or filename."""
    rel = os.path.relpath(file_path, class_dir)
    parts = rel.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return f"{source}:{parts[0]}"

    stem = os.path.splitext(os.path.basename(file_path))[0]
    match = _PARTICIPANT_RE.search(stem)
    if match:
        return f"{source}:{match.group(1).lower()}"

    # Fallback: leading numeric or ID prefix before underscore (e.g., 12_alef_003.jpg)
    tokens = stem.split("_")
    if len(tokens) >= 2 and tokens[0].isdigit():
        return f"{source}:p{tokens[0]}"

    # Final fallback: group by source + class + stem prefix to avoid leaking near-duplicate frames
    prefix = "_".join(tokens[:2]) if len(tokens) >= 2 else stem
    return f"{source}:{os.path.basename(class_dir)}:{prefix}"


def iter_dataset_images(root_dir: str) -> Iterator[tuple[str, str, str]]:
    """Yield (raw_class_name, class_dir, image_path) from class folders or ArSL21L YOLO layout."""
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    # Support ArSL21L nested 'data/sign_data/images' or 'sign_data/images' layout
    for sub in ("sign_data/images", "data/sign_data/images"):
        yolo_img_dir = os.path.join(root_dir, *sub.split("/"))
        if os.path.isdir(yolo_img_dir):
            for fname in sorted(os.listdir(yolo_img_dir)):
                if os.path.splitext(fname)[1].lower() not in IMAGE_EXTS:
                    continue
                stem = os.path.splitext(fname)[0]
                parts = stem.split("_")
                # ArSL21L filename format: <pid>_<age>_<gender>_<class>_<idx>.jpg
                raw_cls = parts[3] if len(parts) >= 5 else parts[0]
                yield raw_cls, yolo_img_dir, os.path.join(yolo_img_dir, fname)
            return

    # Support optional train/test/val wrapper directories if present
    candidates = sorted(
        d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))
    )
    split_names = {"train", "test", "val", "valid", "validation"}
    if candidates and all(d.lower() in split_names for d in candidates):
        search_roots = [os.path.join(root_dir, d) for d in candidates]
    else:
        search_roots = [root_dir]

    for base in search_roots:
        for class_name in sorted(os.listdir(base)):
            class_dir = os.path.join(base, class_name)
            if not os.path.isdir(class_dir):
                continue
            for walk_root, _, files in os.walk(class_dir):
                for fname in sorted(files):
                    if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                        yield class_name, class_dir, os.path.join(walk_root, fname)


def build_csv_header(include_hog: bool) -> list[str]:
    cols = ["label", "source", "participant_id"]
    cols.extend(f"geom_{i}" for i in range(INV_DIM))
    cols.extend(f"lm_{i}" for i in range(LM_DIM))
    if include_hog:
        cols.extend(f"hog_{i}" for i in range(HOG_DIM))
    return cols


def process_sources(
    sources: list[tuple[str, str]],
    out_csv: str,
    include_hog: bool = False,
    keep_al: bool = False,
    min_detection_conf: float = 0.5,
) -> dict[str, int]:
    """Run MediaPipe HandLandmarker over all image sources and stream features to CSV."""
    if not os.path.exists(HAND_MODEL_PATH):
        raise FileNotFoundError(f"MediaPipe hand model not found: {HAND_MODEL_PATH}")

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    header = build_csv_header(include_hog)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_detection_conf,
        min_hand_presence_confidence=min_detection_conf,
    )

    stats = Counter()
    dropped_classes = Counter()
    kept_classes = Counter()

    with (
        vision.HandLandmarker.create_from_options(options) as landmarker,
        open(out_csv, "w", newline="", encoding="utf-8") as csv_file,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(header)

        for source_name, root_dir in sources:
            print(f"\n[Source: {source_name}] Scanning {root_dir}...")
            for raw_cls, class_dir, img_path in iter_dataset_images(root_dir):
                canonical = resolve_canonical_label(raw_cls)
                if canonical is None:
                    dropped_classes[f"{raw_cls} (unknown)"] += 1
                    stats["dropped_class"] += 1
                    continue
                if canonical in NON_ALPHABET_DROPPED and not (keep_al and canonical == "ال"):
                    dropped_classes[f"{raw_cls} -> {canonical}"] += 1
                    stats["dropped_class"] += 1
                    continue

                frame_bgr = cv2.imread(img_path)
                if frame_bgr is None:
                    stats["unreadable"] += 1
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(frame_rgb),
                )
                result = landmarker.detect(mp_img)
                if not result.hand_landmarks:
                    stats["no_hand"] += 1
                    continue

                lms = [[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]]
                handedness = (
                    result.handedness[0][0].category_name
                    if result.handedness and result.handedness[0]
                    else "Right"
                )

                geom_vec = extract_hand_geometry(lms, label=handedness)
                lm_vec = extract_normalized_landmarks(lms, label=handedness)

                row: list[object] = [
                    canonical,
                    source_name,
                    infer_participant_id(source_name, class_dir, img_path),
                ]
                row.extend(round(float(v), 6) for v in geom_vec)
                row.extend(round(float(v), 6) for v in lm_vec)

                if include_hog:
                    hog_vec = extract_hand_hog(frame_bgr, lms, label=handedness)
                    if hog_vec is None:
                        stats["hog_failed"] += 1
                        continue
                    row.extend(round(float(v), 6) for v in hog_vec)

                writer.writerow(row)
                kept_classes[canonical] += 1
                stats["saved"] += 1

                if stats["saved"] % 1000 == 0:
                    print(f"  ...saved {stats['saved']} samples (skipped no-hand: {stats['no_hand']})")

    print("\n=== Dataset Preparation Summary ===")
    print(f"Saved samples   : {stats['saved']}")
    print(f"Skipped no-hand : {stats['no_hand']}")
    print(f"Skipped unreadable: {stats['unreadable']}")
    print(f"Dropped classes : {stats['dropped_class']}")
    if dropped_classes:
        print("  Dropped breakdown:", dict(dropped_classes))
    print(f"Kept classes ({len(kept_classes)}):", dict(sorted(kept_classes.items())))
    print(f"Output CSV      : {out_csv}")
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract MediaPipe hand geometry + 42-D landmarks (+ optional HOG) into a grouped CSV."
    )
    parser.add_argument("--arsl21l", type=str, default=None, help="Path to ArSL21L dataset root.")
    parser.add_argument("--arasl", type=str, default=None, help="Path to ArASL (ArSL2018) dataset root.")
    parser.add_argument("--numbers", type=str, default=None, help="Path to Arabic numbers dataset root.")
    parser.add_argument("--out", type=str, default=DEFAULT_FEATURES_CSV, help="Output CSV path.")
    parser.add_argument(
        "--include-hog",
        action="store_true",
        help="Also extract and write 1764-dim hand HOG features into the CSV.",
    )
    parser.add_argument(
        "--keep-al",
        action="store_true",
        help="Keep the 'ال' (al) two-letter ligature class instead of dropping it.",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.5,
        help="Minimum MediaPipe hand detection confidence (default: 0.5).",
    )
    args = parser.parse_args()

    sources: list[tuple[str, str]] = []
    if args.arsl21l:
        sources.append(("arsl21l", args.arsl21l))
    if args.arasl:
        sources.append(("arasl", args.arasl))
    if args.numbers:
        sources.append(("numbers", args.numbers))

    if not sources:
        parser.error("Provide at least one dataset path via --arsl21l, --arasl, or --numbers.")

    process_sources(
        sources=sources,
        out_csv=args.out,
        include_hog=args.include_hog,
        keep_al=args.keep_al,
        min_detection_conf=args.min_conf,
    )


if __name__ == "__main__":
    main()
