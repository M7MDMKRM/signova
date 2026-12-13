"""Core AI inference module for Signova (Arabic Sign Language Recognition).

Extracts MediaPipe Pose (33), Face (478), and Hand (21x2) landmarks,
normalizes 184 keypoints x 4 into (1, 50, 736) features matching training,
and runs inference with karsl502.onnx + continuous sign decoding.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import Callable

import numpy as np
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
MEDIAPIPE_DIR = os.path.join(BASE_DIR, "mediapipe")

POSE_IDX = (11, 12, 13, 14, 15, 16)  # shoulders, elbows, wrists
with open(os.path.join(MODELS_DIR, "face_idx.json"), "r", encoding="utf-8") as _f:
    FACE_IDX = tuple(json.load(_f)["face"])  # 136 contour+iris points

POSE_NUM, FACE_NUM, HAND_NUM = 6, 136, 21
FEAT_NUM = POSE_NUM + FACE_NUM + 2 * HAND_NUM  # 184
FEAT_DIM = 4
FRAME_SIZE = FEAT_NUM * FEAT_DIM  # 736
SEQ_LEN = 50

# Reference quirks kept to match karsl502.onnx training normalization exactly.
POSE_ANCHOR = 0
POSE_SCALE = (11, 12)
FACE_ANCHOR = 1
FACE_SCALE = (474, 469)
HAND_SCALE = (2, 17)

SL_POSE = slice(0, POSE_NUM)
SL_FACE = slice(POSE_NUM, POSE_NUM + FACE_NUM)
SL_RH = slice(POSE_NUM + FACE_NUM, POSE_NUM + FACE_NUM + HAND_NUM)
SL_LH = slice(POSE_NUM + FACE_NUM + HAND_NUM, FEAT_NUM)


def _dist(lms: list[list[float]], pair: tuple[int, int]) -> float:
    a, b = lms[pair[0]], lms[pair[1]]
    return max(float(np.hypot(a[0] - b[0], a[1] - b[1])), 1e-6)


class LandmarkExtractor:
    """Runs MediaPipe Pose, Face (478 landmarks), and Hand (21x2 landmarks) models."""

    def __init__(self, num_hands: int = 2):
        from mediapipe.tasks.python import BaseOptions, vision

        def opts(name: str) -> BaseOptions:
            return BaseOptions(
                model_asset_path=os.path.join(MEDIAPIPE_DIR, f"{name}_landmarker.task")
            )

        mode = vision.RunningMode.IMAGE
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=opts("pose"), running_mode=mode)
        )
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=opts("face"), running_mode=mode, num_faces=1
            )
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=opts("hand"), running_mode=mode, num_hands=num_hands
            )
        )

    def detect(
        self,
        frame_rgb: np.ndarray,
        detect_pose: bool = True,
        detect_face: bool = True,
        max_width: int = 480,
    ) -> dict:
        import cv2
        import mediapipe as mp

        h, w = frame_rgb.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            small_rgb = cv2.resize(
                frame_rgb,
                (max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small_rgb = frame_rgb

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small_rgb)
        )
        hand_res = self.hands.detect(image)
        pose_res = self.pose.detect(image) if detect_pose else None
        face_res = self.face.detect(image) if detect_face else None

        return {
            "pose": (
                [[l.x, l.y, l.z, l.visibility] for l in pose_res.pose_landmarks[0]]
                if (pose_res and pose_res.pose_landmarks)
                else None
            ),
            "face": (
                [[l.x, l.y, l.z] for l in face_res.face_landmarks[0]]
                if (face_res and face_res.face_landmarks)
                else None
            ),
            "hands": [
                {
                    "label": h[0].category_name,
                    "lms": [[l.x, l.y, l.z] for l in lms],
                }
                for h, lms in zip(hand_res.handedness, hand_res.hand_landmarks)
            ],
        }

    def close(self) -> None:
        self.pose.close()
        self.face.close()
        self.hands.close()


def extract_features(raw: dict) -> np.ndarray:
    """Raw landmarks for one frame -> normalized (184, 4) features."""
    out = np.zeros((FEAT_NUM, FEAT_DIM), dtype=np.float64)
    if raw["pose"]:
        lms = raw["pose"]
        vis_ok = lms[POSE_SCALE[0]][3] >= 0.25 and lms[POSE_SCALE[1]][3] >= 0.25
        if vis_ok:
            pose = np.array([lms[i] for i in POSE_IDX], dtype=np.float64)
            pose[:, :3] -= pose[POSE_ANCHOR, :3]
            pose[:, :3] /= _dist(lms, POSE_SCALE)
            out[SL_POSE] = pose
    if raw["face"]:
        lms = raw["face"]
        face = np.array([[*lms[i], 1.0] for i in FACE_IDX], dtype=np.float64)
        face[:, :3] -= face[FACE_ANCHOR, :3]
        face[:, :3] /= _dist(lms, FACE_SCALE)
        out[SL_FACE] = face
    for hand in raw["hands"]:
        lms = hand["lms"]
        h = np.array([[*p, 1.0] for p in lms], dtype=np.float64)
        h[:, :3] -= h[0, :3]
        h[:, :3] /= _dist(lms, HAND_SCALE)
        out[SL_LH if hand["label"] == "Left" else SL_RH] = h
    return out


def tsn_sample(seq: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Evaluation-mode TSN sampling: bin centres with linear interpolation."""
    n = seq.shape[0]
    ticks = np.linspace(0, n, target_len + 1)
    idx = ticks[:-1] + (ticks[1:] - ticks[:-1]) / 2.0
    idx = np.clip(idx, 0, max(n - 1 - 1e-6, 0.0))
    lo = np.floor(idx).astype(int)
    hi = np.minimum(np.ceil(idx).astype(int), n - 1)
    a = (idx - lo)[:, None, None]
    return (1.0 - a) * seq[lo] + a * seq[hi]


@dataclass
class Guess:
    id: int
    p: float
    ar: str
    en: str


class SignClassifier:
    """ONNX Runtime wrapper for karsl502.onnx (502 Arabic Sign Language signs)."""

    def __init__(self, model_path: str | None = None, signs_path: str | None = None):
        model_path = model_path or os.path.join(MODELS_DIR, "karsl502.onnx")
        signs_path = signs_path or os.path.join(MODELS_DIR, "signs.json")

        with open(signs_path, "r", encoding="utf-8") as f:
            signs_data = json.load(f)
        self.signs = {int(item["id"]): item for item in signs_data}

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self._lock = threading.Lock()

        # Restrict ONNX predictions to Letters, Numbers, and curated Expressions only
        num_onnx_classes = 502
        allowed_expr_ids = {288, 289, 290, 292, 355, 356, 363}
        self.allowed_mask = np.zeros(num_onnx_classes, dtype=bool)
        for sid, item in self.signs.items():
            if 0 <= sid < num_onnx_classes:
                cat = item.get("cat", "")
                if cat in ("letters", "numbers") or sid in allowed_expr_ids:
                    self.allowed_mask[sid] = True

    def label(self, sign_id: int) -> tuple[str, str]:
        item = self.signs.get(sign_id)
        if not item:
            return str(sign_id), str(sign_id)
        return str(item.get("ar", sign_id)), str(item.get("en", sign_id))

    def classify(self, frame_features: list[np.ndarray], k: int = 5) -> list[Guess]:
        seq = tsn_sample(np.stack(frame_features), SEQ_LEN)
        tensor = seq.reshape(1, SEQ_LEN, FRAME_SIZE).astype(np.float32)
        with self._lock:
            logits = self.session.run(None, {self.input_name: tensor})[0][0].copy()
        logits[~self.allowed_mask] = -1e9
        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        top_idx = np.argsort(probs)[::-1][:k]
        results = []
        for idx in top_idx:
            sid = int(idx)
            ar, en = self.label(sid)
            results.append(Guess(id=sid, p=float(probs[sid]), ar=ar, en=en))
        return results


class SignDecoder:
    """Continuous sign decoder ported from src/recognition/decoder.ts."""

    def __init__(
        self,
        classify_fn: Callable[[list[np.ndarray]], list[Guess]],
        on_live: Callable[[list[Guess]], None] | None = None,
        on_commit: Callable[[Guess], None] | None = None,
        static_fn: Callable[[], list[Guess]] | None = None,
    ):
        self.classify = classify_fn
        self.on_live = on_live
        self.on_commit = on_commit
        self.static_fn = static_fn
        self.mode = "auto"  # "auto", "hog", "onnx"

        self.step_ms = 120.0
        self.windows_ms = (900.0, 1600.0, 2600.0)
        self.min_frames = 5
        self.gap_ms = 350.0
        self.commit_p = 0.80
        self.commit_runs = 3
        self.peak_p = 0.70
        self.min_sign_ms = 600.0
        self.drop_p = 0.30
        self.switch_p = 0.50
        self.end_runs = 2
        self.final_p = 0.62
        self.max_buffer_ms = 5000.0
        self.tail_min_ms = 700.0
        self.tail_p = 0.80

        self.reset()

    def reset(self) -> None:
        self.frames: list[tuple[float, np.ndarray, bool]] = []
        self.window_start = -1.0
        self.last_hand_at = -1e12
        self.last_step_at = -1e12
        self.run_id = -1
        self.run_count = 0
        self.peak: tuple[list[Guess], float] | None = None
        self.ended = 0
        self.last_committed = -1
        self.in_segment = False
        self._ema_scores: dict[int, tuple[float, str, str]] = {}
        self._is_static = False
        self._used_static_last = False

    def push(
        self,
        t_ms: float,
        feat: np.ndarray,
        has_hand: bool,
        is_static: bool = False,
    ) -> None:
        self._is_static = is_static
        self.frames.append((t_ms, feat, has_hand))
        while self.frames and t_ms - self.frames[0][0] > self.max_buffer_ms:
            self.frames.pop(0)

        if has_hand:
            if not self.in_segment:
                self.in_segment = True
                self.window_start = t_ms
                self.run_id = -1
                self.run_count = 0
                self.peak = None
                self.ended = 0
                self.last_committed = -1
                self._ema_scores.clear()
            self.last_hand_at = t_ms
            if t_ms - self.last_step_at >= self.step_ms:
                self.last_step_at = t_ms
                self._step(t_ms)
            return

        if self.in_segment and t_ms - self.last_hand_at > self.gap_ms:
            self.in_segment = False
            self._finish(t_ms)

    def _hand_count(self, win: list[tuple[float, np.ndarray, bool]]) -> int:
        return sum(1 for _, _, h in win if h)

    def _best(self, wins: list[list[tuple[float, np.ndarray, bool]]]) -> list[Guess] | None:
        best: list[Guess] | None = None
        for win in wins:
            guesses = self.classify([f for _, f, _ in win])
            if not best or guesses[0].p > best[0].p:
                best = guesses
        return best

    def _smooth_guesses(self, guesses: list[Guess], alpha: float = 0.5) -> list[Guess]:
        """Apply exponential moving average across recent steps to reduce flicker."""
        current = {g.id: g for g in guesses}
        updated: dict[int, tuple[float, str, str]] = {}
        for sid, (old_p, ar, en) in self._ema_scores.items():
            new_p = current[sid].p if sid in current else 0.0
            blended = (1.0 - alpha) * old_p + alpha * new_p
            if blended >= 0.02:
                updated[sid] = (blended, ar, en)
        for sid, g in current.items():
            if sid not in updated:
                updated[sid] = (alpha * g.p, g.ar, g.en)
        self._ema_scores = updated
        ranked = sorted(updated.items(), key=lambda kv: kv[1][0], reverse=True)[:5]
        return [Guess(id=sid, p=p, ar=ar, en=en) for sid, (p, ar, en) in ranked]

    def _hybrid_guesses(self, wins: list[list[tuple[float, np.ndarray, bool]]]) -> list[Guess] | None:
        if self.mode == "hog" and self.static_fn is not None:
            self._used_static_last = True
            static_g = self.static_fn()
            return static_g if static_g else None

        if self.mode != "onnx" and self.static_fn is not None:
            static_g = self.static_fn()
            if static_g and (self._is_static or static_g[0].p >= 0.65):
                if static_g[0].p >= 0.50:
                    self._used_static_last = True
                    return static_g

        self._used_static_last = False
        return self._best(wins) if wins else None

    def _step(self, t_ms: float) -> None:
        since = [fr for fr in self.frames if fr[0] >= self.window_start]
        wins = []
        seen_lens = set()
        for w in self.windows_ms:
            win = [fr for fr in since if t_ms - fr[0] <= w]
            if self._hand_count(win) >= self.min_frames and len(win) not in seen_lens:
                seen_lens.add(len(win))
                wins.append(win)
        if not wins and self.mode != "hog":
            return

        raw_guesses = self._hybrid_guesses(wins)
        if not raw_guesses:
            return
        guesses = self._smooth_guesses(raw_guesses)
        if not guesses:
            return

        if self.on_live:
            self.on_live(guesses)

        if (
            self.mode != "hog"
            and not self._used_static_last
            and self._hand_count(since) >= self.min_frames
        ):
            whole = self._best([since])
            if whole:
                self._track_peak(whole, t_ms)

        top = guesses[0]
        bar = 0.68 if self.mode == "hog" else self.commit_p
        if top.p < bar:
            self.run_count = 0
            self.run_id = -1
            return

        if top.id == self.run_id:
            self.run_count += 1
        else:
            self.run_id = top.id
            self.run_count = 1

        if top.id != self.last_committed and self.run_count >= self.commit_runs:
            self._commit(guesses, t_ms)

    def _track_peak(self, whole: list[Guess], t_ms: float) -> None:
        top = whole[0]
        if (
            self.peak is None
            or (top.id == self.peak[0][0].id and top.p >= self.peak[0][0].p)
            or top.p > self.peak[0][0].p
        ):
            self.peak = (whole, t_ms)
            self.ended = 0
            return

        peak_guesses, peak_at = self.peak
        peak_id = peak_guesses[0].id
        p_now = next((g.p for g in whole if g.id == peak_id), 0.0)
        over = (top.id != peak_id and top.p >= self.switch_p) or (
            p_now <= peak_guesses[0].p - self.drop_p
        )
        self.ended = self.ended + 1 if over else 0
        if self.ended < self.end_runs:
            return

        trusted = (peak_at - self.window_start >= self.min_sign_ms) and (
            peak_guesses[0].p >= self.peak_p
        )
        if trusted and peak_id != self.last_committed:
            self._commit(peak_guesses, peak_at)
        elif trusted:
            self.window_start = max(self.window_start, peak_at)

        self.peak = None
        self.ended = 0

    def _commit(self, guesses: list[Guess], next_start: float) -> None:
        top = guesses[0]
        self.last_committed = top.id
        self.window_start = max(self.window_start, next_start)
        self.run_count = 0
        self.peak = None
        self.ended = 0
        if self.on_commit:
            self.on_commit(top)

    def _finish(self, t_ms: float) -> None:
        since = [
            fr for fr in self.frames if self.window_start <= fr[0] <= self.last_hand_at
        ]
        if self._hand_count(since) < self.min_frames:
            return
        after_commit = self.last_committed != -1
        if after_commit and (since[-1][0] - since[0][0] < self.tail_min_ms):
            return
        guesses = self._hybrid_guesses([since])
        bar = self.tail_p if after_commit else self.final_p
        if guesses and guesses[0].p >= bar and guesses[0].id != self.last_committed:
            self._commit(guesses, t_ms)
