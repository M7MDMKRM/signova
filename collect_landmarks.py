"""Webcam data collection script for Arabic Sign Language (42-D MediaPipe landmarks).

Usage:
    python collect_landmarks.py [--samples 300] [--camera 0] [--csv data/arsl_landmarks.csv]

Controls:
    - Press a letter hotkey (e.g. 'a'->ا, 'b'->ب, 't'->ت, ...) to capture 300 samples.
    - Press ' ' (Space) to pause/resume capture for the current letter.
    - Press ']' / '[' to cycle through letters, then Space to capture.
    - Press ESC to quit.
"""

from __future__ import annotations

import argparse
import time

import cv2

from landmarks_utils import (
    DEFAULT_CSV_PATH,
    KEY_TO_ARABIC,
    HandLandmarkDetector,
    append_samples_to_csv,
    draw_arabic_text_pil,
    draw_hand_skeleton,
    normalize_landmarks,
)

ORDERED_KEYS = list(KEY_TO_ARABIC.keys())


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 42-D ArSL landmarks from webcam.")
    parser.add_argument("--samples", type=int, default=300, help="Samples per letter.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_PATH, help="Output CSV path.")
    args = parser.parse_args()

    print("Key bindings:")
    print("  " + "  ".join(f"{k}:{v}" for k, v in KEY_TO_ARABIC.items()))
    print("Press a key to start capturing 300 samples, Space to pause/resume, ESC to quit.")

    cap = open_camera(args.camera)
    key_idx = 0
    current_label = KEY_TO_ARABIC[ORDERED_KEYS[key_idx]]
    recording = False
    collected = 0
    buffer: list[list[object]] = []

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
                    if recording:
                        vec = normalize_landmarks(landmarks)
                        buffer.append([current_label, *vec.tolist()])
                        collected += 1
                        if collected >= args.samples:
                            append_samples_to_csv(args.csv, buffer)
                            print(f"Saved {len(buffer)} samples for '{current_label}' -> {args.csv}")
                            buffer.clear()
                            recording = False
                            collected = 0

                now = time.perf_counter()
                fps = 0.85 * fps + 0.15 * (1.0 / max(now - prev_t, 1e-6))
                prev_t = now

                status = (
                    f"REC [{collected}/{args.samples}]"
                    if recording
                    else "IDLE (press hotkey or Space)"
                )
                cv2.putText(
                    frame_bgr,
                    f"FPS: {fps:.1f} | {status}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 220, 120) if recording else (200, 200, 200),
                    2,
                    cv2.LINE_AA,
                )
                frame_bgr = draw_arabic_text_pil(
                    frame_bgr,
                    f"الحرف: {current_label}",
                    pos=(16, 44),
                    font_size=38,
                    color_rgb=(56, 189, 248),
                )

                cv2.imshow("Signova - Collect ArSL Landmarks (ESC to quit)", frame_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                if key == ord(" "):
                    if recording and buffer:
                        append_samples_to_csv(args.csv, buffer)
                        print(f"Saved {len(buffer)} partial samples for '{current_label}'.")
                        buffer.clear()
                    recording = not recording
                    collected = 0
                elif key == ord("]"):
                    key_idx = (key_idx + 1) % len(ORDERED_KEYS)
                    current_label = KEY_TO_ARABIC[ORDERED_KEYS[key_idx]]
                    recording = False
                    collected = 0
                    buffer.clear()
                elif key == ord("["):
                    key_idx = (key_idx - 1) % len(ORDERED_KEYS)
                    current_label = KEY_TO_ARABIC[ORDERED_KEYS[key_idx]]
                    recording = False
                    collected = 0
                    buffer.clear()
                elif key != 255:
                    ch = chr(key).lower()
                    if ch in KEY_TO_ARABIC:
                        if buffer:
                            append_samples_to_csv(args.csv, buffer)
                            buffer.clear()
                        key_idx = ORDERED_KEYS.index(ch)
                        current_label = KEY_TO_ARABIC[ch]
                        recording = True
                        collected = 0
    finally:
        if buffer:
            append_samples_to_csv(args.csv, buffer)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
