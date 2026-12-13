"""Real-time Arabic Sign Language alphabet recognizer (25+ FPS on CPU).

Pipeline:
    Webcam -> MediaPipe Hands (21 landmarks) -> 42-D Wrist-Normalized Vector
    -> MLP Classifier -> 7-frame Majority Vote (confidence > 0.8) -> PIL Arabic Display.

Usage:
    python infer_realtime.py [--model models/arsl_mlp.joblib] [--camera 0]
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from landmarks_utils import (
    DEFAULT_MODEL_PATH,
    HandLandmarkDetector,
    draw_arabic_text_pil,
    draw_hand_skeleton,
    normalize_landmarks,
)

WINDOW_SIZE = 7
CONF_THRESHOLD = 0.80


def open_camera(camera_idx: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_idx}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def majority_vote(window: deque[tuple[str, float]]) -> tuple[str, float] | None:
    """Return (label, avg_conf) for the majority class in the 7-frame window if conf > 0.8."""
    if not window:
        return None
    counts = Counter(lbl for lbl, _ in window)
    top_label, _ = counts.most_common(1)[0]
    confs = [c for lbl, c in window if lbl == top_label]
    avg_conf = float(sum(confs) / len(confs))
    if avg_conf <= CONF_THRESHOLD:
        return None
    return top_label, avg_conf


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time ArSL alphabet inference.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Trained MLP path.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(
            f"Trained model not found at {args.model}. Run collect_landmarks.py / extract_rgb_dataset.py and train_mlp.py first."
        )

    model = joblib.load(args.model)
    classes = model.classes_
    window: deque[tuple[str, float]] = deque(maxlen=WINDOW_SIZE)

    cap = open_camera(args.camera)
    try:
        with HandLandmarkDetector(video_mode=True, num_hands=1) as detector:
            prev_t = time.perf_counter()
            fps = 0.0

            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    continue

                frame_bgr = cv2.flip(frame_bgr, 1)
                ts_ms = int(time.perf_counter() * 1000)
                landmarks = detector.detect(frame_bgr, timestamp_ms=ts_ms)

                if landmarks is not None:
                    draw_hand_skeleton(frame_bgr, landmarks)
                    vec = normalize_landmarks(landmarks).reshape(1, -1)
                    probs = model.predict_proba(vec)[0]
                    best_idx = int(np.argmax(probs))
                    window.append((str(classes[best_idx]), float(probs[best_idx])))
                else:
                    window.clear()

                voted = majority_vote(window)

                now = time.perf_counter()
                fps = 0.85 * fps + 0.15 * (1.0 / max(now - prev_t, 1e-6))
                prev_t = now

                display_text = (
                    f"{voted[0]}  ({voted[1] * 100:.0f}%) | FPS: {fps:.1f}"
                    if voted is not None
                    else f"— | FPS: {fps:.1f}"
                )
                frame_bgr = draw_arabic_text_pil(
                    frame_bgr,
                    display_text,
                    pos=(16, 14),
                    font_size=40,
                    color_rgb=(52, 211, 153) if voted is not None else (156, 163, 175),
                )

                cv2.imshow("Signova - Real-Time ArSL (ESC to quit)", frame_bgr)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
