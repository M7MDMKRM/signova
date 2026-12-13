"""Shared MediaPipe Hands landmark extraction, 42-D normalization, and Arabic PIL rendering."""

from __future__ import annotations

import csv
import os
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np
from arabic_reshaper import reshape
from bidi.algorithm import get_display
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE_DIR, "mediapipe", "hand_landmarker.task")
DEFAULT_CSV_PATH = os.path.join(BASE_DIR, "data", "arsl_landmarks.csv")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "arsl_mlp.joblib")

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 2  # 42 (x, y)
CSV_HEADER = ["label"] + [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y")]

# Key bindings for webcam data collection (28+ Arabic letters)
KEY_TO_ARABIC: dict[str, str] = {
    "a": "ا",
    "b": "ب",
    "t": "ت",
    "v": "ث",
    "j": "ج",
    "h": "ح",
    "x": "خ",
    "d": "د",
    "z": "ذ",
    "r": "ر",
    "s": "ز",
    "c": "س",
    "w": "ش",
    "p": "ص",
    "q": "ض",
    "u": "ط",
    "y": "ظ",
    "e": "ع",
    "g": "غ",
    "f": "ف",
    "k": "ق",
    "l": "ك",
    "m": "ل",
    "n": "م",
    "o": "ن",
    "i": "ه",
    "1": "و",
    "2": "ي",
    "3": "لا",
}

# Mapping for "RGB Arabic Alphabets Sign Language Dataset" folder names -> Arabic letter
FOLDER_TO_ARABIC: dict[str, str] = {
    "aleff": "ا",
    "alef": "ا",
    "alif": "ا",
    "bb": "ب",
    "beh": "ب",
    "baa": "ب",
    "ta": "ت",
    "teh": "ت",
    "thaa": "ث",
    "theh": "ث",
    "tha": "ث",
    "jeem": "ج",
    "jim": "ج",
    "jiim": "ج",
    "haa": "ح",
    "hah": "ح",
    "khaa": "خ",
    "khah": "خ",
    "kha": "خ",
    "dal": "د",
    "daal": "د",
    "dhal": "ذ",
    "thal": "ذ",
    "raa": "ر",
    "reh": "ر",
    "zay": "ز",
    "zain": "ز",
    "seen": "س",
    "siin": "س",
    "sheen": "ش",
    "shiin": "ش",
    "saad": "ص",
    "sad": "ص",
    "daad": "ض",
    "dad": "ض",
    "taa": "ط",
    "tah": "ط",
    "dhaa": "ظ",
    "zah": "ظ",
    "zaa": "ظ",
    "ain": "ع",
    "ayn": "ع",
    "ghain": "غ",
    "ghayn": "غ",
    "fa": "ف",
    "feh": "ف",
    "faa": "ف",
    "gaaf": "ق",
    "qaf": "ق",
    "qaaf": "ق",
    "kaaf": "ك",
    "kaf": "ك",
    "laam": "ل",
    "lam": "ل",
    "meem": "م",
    "miim": "م",
    "nun": "ن",
    "noon": "ن",
    "ha": "ه",
    "heh": "ه",
    "waw": "و",
    "waaw": "و",
    "ya": "ي",
    "yeh": "ي",
    "yaa": "ي",
    "laa": "لا",
    "la": "لا",
    "al": "ال",
    "toot": "ة",
    "teh_marbuta": "ة",
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def resolve_folder_label(folder_name: str) -> str:
    """Normalize a dataset folder name to its Arabic letter (or keep as-is if already Arabic)."""
    cleaned = folder_name.strip().lower().replace(" ", "_")
    return FOLDER_TO_ARABIC.get(cleaned, folder_name.strip())


def normalize_landmarks(landmarks: Iterable) -> np.ndarray:
    """Normalize 21 hand landmarks relative to wrist (0) and max wrist distance -> 42-D vector."""
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
    pts -= pts[0:1, :]
    dists = np.hypot(pts[:, 0], pts[:, 1])
    max_dist = max(float(dists.max()), 1e-6)
    pts /= max_dist
    return pts.reshape(FEATURE_DIM)


def draw_hand_skeleton(frame_bgr: np.ndarray, landmarks: Iterable) -> None:
    """Draw 21 MediaPipe hand landmarks and connections onto a BGR frame."""
    h, w = frame_bgr.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (90, 200, 255), 2, cv2.LINE_AA)
    for px, py in pts:
        cv2.circle(frame_bgr, (px, py), 3, (40, 230, 130), -1, cv2.LINE_AA)


def append_samples_to_csv(csv_path: str, rows: list[list[object]]) -> None:
    """Append labeled 42-D landmark rows to CSV, creating header if file does not exist."""
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerows(rows)


def _load_arabic_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def draw_arabic_text_pil(
    frame_bgr: np.ndarray,
    text: str,
    pos: tuple[int, int],
    font_size: int = 44,
    color_rgb: tuple[int, int, int] = (56, 189, 248),
) -> np.ndarray:
    """Render properly shaped & bidi-ordered Arabic text onto a BGR frame using PIL."""
    if font_size not in _FONT_CACHE:
        _FONT_CACHE[font_size] = _load_arabic_font(font_size)
    font = _FONT_CACHE[font_size]

    bidi_text = get_display(reshape(text))
    pil_img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    draw.text(pos, bidi_text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


class HandLandmarkDetector:
    """Lightweight MediaPipe Hands wrapper optimized for 25+ FPS CPU execution."""

    def __init__(
        self,
        model_path: str = HAND_MODEL_PATH,
        video_mode: bool = True,
        num_hands: int = 1,
        min_detection_conf: float = 0.55,
        min_tracking_conf: float = 0.55,
    ):
        self.video_mode = video_mode
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_tracking_conf,
            min_tracking_confidence=min_tracking_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
        """Return the first detected hand's 21 landmarks, or None if no hand is detected."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(frame_rgb),
        )
        if self.video_mode:
            ts = timestamp_ms if timestamp_ms is not None else self._last_ts_ms + 33
            if ts <= self._last_ts_ms:
                ts = self._last_ts_ms + 1
            self._last_ts_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return None
        return result.hand_landmarks[0]

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandLandmarkDetector":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
