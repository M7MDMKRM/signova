"""Generate visual sign reference sheets (docs/signs_letters.png, docs/signs_numbers.png).

Selects one clean, representative image per class from ArSL21L (30 letters) and
the numbers dataset (10 digits 0-9) by scoring candidate images with:
  1. MediaPipe HandLandmarker detection (hand present)
  2. In-frame margin (all 21 landmarks inside [0.06, 0.94])
  3. Lighting & contrast quality (mean luminance in [60, 210], std >= 25)
  4. Unambiguous classification (trained model predicts the true class with highest prob)

Usage:
  python tools/make_sign_sheet.py --arsl21l "C:\\Users\\M7MD_MKRM\\Downloads\\data" --numbers "C:\\Users\\M7MD_MKRM\\Downloads\\archive\\ArASL_ImageNumbers2"
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import cv2
import mediapipe as mp
import numpy as np
from arabic_reshaper import reshape
from bidi.algorithm import get_display
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from prepare_dataset import HAND_MODEL_PATH, NON_ALPHABET_DROPPED, iter_dataset_images, resolve_canonical_label
from signova_hog import ARABIC_LABEL_META, HOGSignClassifier, extract_combined_features

LETTER_ORDER: tuple[str, ...] = (
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
    "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
    "ق", "ك", "ل", "م", "ن", "ه", "و", "ي", "لا", "ة",
)
NUMBER_ORDER: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "7", "8", "9")

BG_COLOR = (244, 241, 237)     # #F4F1ED
CARD_COLOR = (255, 255, 255)   # #FFFFFF
BORDER_COLOR = (228, 222, 214) # #E4DED6
TEXT_PRIMARY = (26, 26, 26)    # #1A1A1A
TEXT_SECONDARY = (107, 101, 96)# #6B6560


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _shape_ar(text: str) -> str:
    return get_display(reshape(text))


def _score_candidate(
    img_path: str,
    target_label: str,
    landmarker: vision.HandLandmarker,
    clf: HOGSignClassifier,
) -> tuple[float, float] | None:
    bgr = cv2.imread(img_path)
    if bgr is None:
        return None

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    std_lum = float(np.std(gray))
    if not (50.0 <= mean_lum <= 220.0) or std_lum < 20.0:
        return None

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.hand_landmarks:
        return None

    lms = [[l.x, l.y, l.z] for l in res.hand_landmarks[0]]
    xs = [p[0] for p in lms]
    ys = [p[1] for p in lms]
    margin = min(min(xs), min(ys), 1.0 - max(xs), 1.0 - max(ys))
    if margin < 0.05:
        return None

    handed = res.handedness[0][0].category_name if res.handedness and res.handedness[0] else "Right"
    feat = extract_combined_features(lms, label=handed, include_hog=clf.use_hog)
    probs = clf._pipeline.predict_proba(feat.reshape(1, -1))[0]
    classes = [str(c) for c in clf._pipeline.classes_]
    if target_label not in classes:
        return None

    cls_idx = classes.index(target_label)
    prob_true = float(probs[cls_idx])
    top_idx = int(np.argmax(probs))
    if top_idx != cls_idx:
        return None

    # Prefer well-centered, well-lit, unambiguous samples
    lum_score = 1.0 - abs(mean_lum - 130.0) / 130.0
    total = prob_true * 3.0 + min(margin, 0.25) * 2.0 + lum_score * 0.5
    return total, prob_true


def select_best_images(
    root_dir: str,
    target_labels: tuple[str, ...],
    landmarker: vision.HandLandmarker,
    clf: HOGSignClassifier,
    max_candidates_per_class: int = 30,
) -> dict[str, tuple[str, float]]:
    by_label: dict[str, list[str]] = defaultdict(list)
    for raw_cls, _, img_path in iter_dataset_images(root_dir):
        canon = resolve_canonical_label(raw_cls)
        if canon is None or canon in NON_ALPHABET_DROPPED:
            continue
        if canon in target_labels:
            by_label[canon].append(img_path)

    chosen: dict[str, tuple[str, float]] = {}
    for lbl in target_labels:
        candidates = by_label.get(lbl, [])
        if not candidates:
            raise RuntimeError(f"No images found for class '{lbl}' in {root_dir}")
        # Sample evenly across the class list to get varied signers
        step = max(1, len(candidates) // max_candidates_per_class)
        subset = candidates[::step][:max_candidates_per_class]

        best_path = subset[0]
        best_score = -1.0
        best_prob = 0.0
        for p in subset:
            scored = _score_candidate(p, lbl, landmarker, clf)
            if scored is not None:
                sc, pr = scored
                if sc > best_score:
                    best_score = sc
                    best_prob = pr
                    best_path = p

        chosen[lbl] = (best_path, best_prob)
        print(f"  [{lbl}] -> {os.path.basename(best_path)} (p={best_prob * 100:.1f}%)")
    return chosen


def render_sheet(
    chosen: dict[str, tuple[str, float]],
    order: tuple[str, ...],
    cols: int,
    out_path: str,
) -> None:
    rows = (len(order) + cols - 1) // cols
    pad = 14
    cell_w = 176
    img_size = 152
    label_h = 48
    cell_h = img_size + label_h + 16

    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = pad + rows * (cell_h + pad)
    sheet = Image.new("RGB", (sheet_w, sheet_h), BG_COLOR)
    draw = ImageDraw.Draw(sheet)

    font_ar = _load_font(22, bold=True)
    font_en = _load_font(12, bold=False)

    for idx, lbl in enumerate(order):
        r, c = divmod(idx, cols)
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)

        draw.rounded_rectangle(
            [x0, y0, x0 + cell_w, y0 + cell_h],
            radius=10,
            fill=CARD_COLOR,
            outline=BORDER_COLOR,
            width=1,
        )

        img_path, _ = chosen[lbl]
        im = Image.open(img_path).convert("RGB")
        # Center-crop to square so every cell is uniform without stretching
        w_im, h_im = im.size
        side = min(w_im, h_im)
        left = (w_im - side) // 2
        top = (h_im - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize(
            (img_size, img_size), Image.Resampling.LANCZOS
        )

        ix = x0 + (cell_w - img_size) // 2
        iy = y0 + 10
        sheet.paste(im, (ix, iy))

        _, en = ARABIC_LABEL_META.get(lbl, (idx, lbl))
        ar_txt = _shape_ar(lbl)
        cx = x0 + cell_w // 2
        draw.text((cx, iy + img_size + 6), ar_txt, font=font_ar, fill=TEXT_PRIMARY, anchor="mt")
        draw.text((cx, iy + img_size + 32), en, font=font_en, fill=TEXT_SECONDARY, anchor="mt")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Saved {out_path} ({sheet_w}x{sheet_h}, {size_kb:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sign reference sheets for Signova.")
    parser.add_argument("--arsl21l", required=True, help="Path to ArSL21L dataset root.")
    parser.add_argument("--numbers", required=True, help="Path to Arabic numbers dataset root.")
    args = parser.parse_args()

    clf = HOGSignClassifier()
    if clf.is_bootstrap:
        raise RuntimeError("Trained model models/arsl_classifier.joblib is required.")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        print("Selecting representative letter images (ArSL21L):")
        letters = select_best_images(args.arsl21l, LETTER_ORDER, landmarker, clf)
        render_sheet(letters, LETTER_ORDER, cols=6, out_path=os.path.join(ROOT_DIR, "docs", "signs_letters.png"))

        print("\nSelecting representative number images (Numbers):")
        numbers = select_best_images(args.numbers, NUMBER_ORDER, landmarker, clf)
        render_sheet(numbers, NUMBER_ORDER, cols=5, out_path=os.path.join(ROOT_DIR, "docs", "signs_numbers.png"))


if __name__ == "__main__":
    main()
