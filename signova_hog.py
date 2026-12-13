"""Static Arabic Sign Language classifier, feature extractors, and temporal stabilizer.

Supports:
1. Trained scikit-learn classifier (models/arsl_classifier.joblib) using:
   - 14-dim rotation/tilt/scale/handedness-invariant hand geometry
   - 42-dim wrist-centered normalized hand landmarks
   - Optional 1764-dim background-suppressed hand HOG
2. Real predict_proba() confidence scores and top-2 probability margin.
3. DecisionStabilizer temporal layer (10-frame rolling buffer, 7/10 + 0.10 margin commit,
   hold while hand is still, 5-frame streak to switch, reset when hand drops).
4. Offline bootstrap fallback (CANONICAL_ARSL_SPECS) when no trained model exists.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
HOG_DATASET_PATH = os.path.join(MODELS_DIR, "hog_dataset.npz")
TRAINED_MODEL_PATH = os.path.join(MODELS_DIR, "arsl_classifier.joblib")
SIGNS_PATH = os.path.join(MODELS_DIR, "signs.json")
MODEL_DISPLAY_NAME = "Unified Arabic one-handed alphabet"

ROI_SIZE = 64
ROI_PAD_RATIO = 0.25
MIN_ROI_PX = 24

HOG_WIN_SIZE = (ROI_SIZE, ROI_SIZE)
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_NBINS = 9

FINGER_CHAINS = (
    (1, 2, 3, 4),      # Thumb
    (5, 6, 7, 8),      # Index
    (9, 10, 11, 12),   # Middle
    (13, 14, 15, 16),  # Ring
    (17, 18, 19, 20),  # Pinky
)
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

INV_DIM = 14
LM_DIM = 42
HOG_DIM = 1764

# Fallback metadata for Unified Arabic one-handed alphabet + digits 0-9
ARABIC_LABEL_META: dict[str, tuple[int, str]] = {
    "0": (0, "0"), "1": (1, "1"), "2": (2, "2"), "3": (3, "3"), "4": (4, "4"),
    "5": (5, "5"), "6": (6, "6"), "7": (7, "7"), "8": (8, "8"), "9": (9, "9"),
    "ا": (31, "alif"), "ب": (32, "baa"), "ت": (33, "taa"), "ث": (34, "thaa"),
    "ج": (35, "jiim"), "ح": (36, "haa"), "خ": (37, "khaa"), "د": (38, "daal"),
    "ذ": (39, "dhaal"), "ر": (40, "raa"), "ز": (41, "zaay"), "س": (42, "siin"),
    "ش": (43, "shiin"), "ص": (44, "saad"), "ض": (45, "daad"), "ط": (46, "taa'"),
    "ظ": (47, "dhaa'"), "ع": (48, "ayn"), "غ": (49, "ghayn"), "ف": (50, "faa"),
    "ق": (51, "qaaf"), "ك": (52, "kaaf"), "ل": (53, "laam"), "م": (54, "miim"),
    "ن": (55, "nuun"), "ه": (56, "haa'"), "و": (57, "waaw"), "ي": (58, "yaa"),
    "لا": (68, "laam alif"), "ة": (69, "taa marbuta"), "ال": (70, "al"),
}


@dataclass
class HOGMatch:
    id: int
    p: float
    ar: str
    en: str
    source: str  # "trained-lr", "trained-mlp", "bootstrap", or "custom-hog"


@dataclass
class StabilizerState:
    committed: HOGMatch | None
    top3: list[HOGMatch]
    margin: float
    just_committed: bool
    hand_present: bool


class DecisionStabilizer:
    """Temporal decision layer to eliminate per-frame flicker.

    Rules:
      - Rolling buffer of the last 10 per-frame (label, confidence, margin) results.
      - Commit a label when >= 7 of the last 10 agree AND top1 - top2 margin >= 0.10.
      - Once committed, hold that label while the hand stays present.
      - Switch to a different label only after 5 consecutive frames of that new label
        also clearing the margin >= 0.10.
      - Clear the buffer and drop the committed label when no hand is detected.
    """

    def __init__(
        self,
        window_size: int = 10,
        commit_votes: int = 7,
        min_margin: float = 0.10,
        switch_streak: int = 5,
    ):
        self.window_size = window_size
        self.commit_votes = commit_votes
        self.min_margin = min_margin
        self.switch_streak = switch_streak

        self._buffer: deque[tuple[str, float, float]] = deque(maxlen=window_size)
        self._committed: HOGMatch | None = None
        self._switch_label: str | None = None
        self._switch_count: int = 0

    def reset(self) -> None:
        self._buffer.clear()
        self._committed = None
        self._switch_label = None
        self._switch_count = 0

    def update(self, matches: list[HOGMatch] | None) -> StabilizerState:
        if not matches:
            self.reset()
            return StabilizerState(
                committed=None,
                top3=[],
                margin=0.0,
                just_committed=False,
                hand_present=False,
            )

        top = matches[0]
        runner_up_p = matches[1].p if len(matches) > 1 else 0.0
        margin = float(max(0.0, top.p - runner_up_p))
        top3 = matches[:3]

        self._buffer.append((top.ar, float(top.p), margin))
        just_committed = False

        if self._committed is None:
            votes = sum(1 for lbl, _, _ in self._buffer if lbl == top.ar)
            if votes >= self.commit_votes and margin >= self.min_margin:
                self._committed = top
                just_committed = True
        else:
            if top.ar != self._committed.ar and margin >= self.min_margin:
                if top.ar == self._switch_label:
                    self._switch_count += 1
                else:
                    self._switch_label = top.ar
                    self._switch_count = 1

                if self._switch_count >= self.switch_streak:
                    self._committed = top
                    just_committed = True
                    self._switch_label = None
                    self._switch_count = 0
            else:
                self._switch_label = None
                self._switch_count = 0

        return StabilizerState(
            committed=self._committed,
            top3=top3,
            margin=margin,
            just_committed=just_committed,
            hand_present=True,
        )


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


_HOG = cv2.HOGDescriptor(
    HOG_WIN_SIZE, HOG_BLOCK_SIZE, HOG_BLOCK_STRIDE, HOG_CELL_SIZE, HOG_NBINS
)
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _hand_bbox_square(
    lms: list[list[float]], frame_w: int, frame_h: int
) -> tuple[int, int, int, int] | None:
    xs = [pt[0] * frame_w for pt in lms]
    ys = [pt[1] * frame_h for pt in lms]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    box_w = max(x_max - x_min, MIN_ROI_PX)
    box_h = max(y_max - y_min, MIN_ROI_PX)
    side = max(box_w, box_h) * (1.0 + 2.0 * ROI_PAD_RATIO)

    cx, cy = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)
    x1 = max(0, int(round(cx - side * 0.5)))
    y1 = max(0, int(round(cy - side * 0.5)))
    x2 = min(frame_w, int(round(cx + side * 0.5)))
    y2 = min(frame_h, int(round(cy + side * 0.5)))
    if x2 - x1 < MIN_ROI_PX or y2 - y1 < MIN_ROI_PX:
        return None
    return x1, y1, x2, y2


def _render_hand_mask(
    lms: list[list[float]],
    bbox: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    roi_w, roi_h = x2 - x1, y2 - y1
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    pts = np.array(
        [[int(round(p[0] * frame_w)) - x1, int(round(p[1] * frame_h)) - y1] for p in lms],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    thickness = max(3, int(round(min(roi_w, roi_h) * 0.12)))
    for a, b in HAND_BONES:
        cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, thickness)
    k = max(5, int(round(min(roi_w, roi_h) * 0.12)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return cv2.GaussianBlur(mask, (k, k), 0)


def extract_hand_hog(
    frame_bgr: np.ndarray,
    lms: list[list[float]],
    label: str = "Right",
) -> np.ndarray | None:
    """Extract L2-normalized 1764-dim HOG descriptor from a background-suppressed hand ROI."""
    h, w = frame_bgr.shape[:2]
    bbox = _hand_bbox_square(lms, w, h)
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    roi_bgr = frame_bgr[y1:y2, x1:x2]
    if roi_bgr.size == 0:
        return None

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    mask = _render_hand_mask(lms, bbox, w, h)
    alpha = mask.astype(np.float32) / 255.0
    bg_val = float(np.median(gray))
    suppressed = (gray.astype(np.float32) * alpha + bg_val * (1.0 - alpha) * 0.35).astype(
        np.uint8
    )

    if label == "Left":
        suppressed = cv2.flip(suppressed, 1)

    resized = cv2.resize(suppressed, HOG_WIN_SIZE, interpolation=cv2.INTER_AREA)
    enhanced = _CLAHE.apply(resized)
    hog_vec = _HOG.compute(enhanced).reshape(-1).astype(np.float32)
    return _l2_normalize(hog_vec)


def _joint_cos(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Cosine of angle at joint b; -1.0 means straight (180 deg), +1.0 means folded."""
    v1 = a - b
    v2 = c - b
    denom = max(float(np.linalg.norm(v1) * np.linalg.norm(v2)), 1e-6)
    return float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))


def extract_normalized_landmarks(lms: list[list[float]], label: str = "Right") -> np.ndarray:
    """Extract 42-D wrist-centered, scale-normalized, handedness-canonical (x, y) landmarks."""
    pts = np.array([[p[0], p[1]] for p in lms], dtype=np.float32)
    if label == "Left":
        pts[:, 0] = 1.0 - pts[:, 0]
    pts -= pts[0:1, :]
    dists = np.hypot(pts[:, 0], pts[:, 1])
    max_dist = max(float(dists.max()), 1e-6)
    pts /= max_dist
    return pts.reshape(LM_DIM)


def extract_hand_geometry(lms: list[list[float]], label: str = "Right") -> np.ndarray:
    """Extract 14-dim rotation-, tilt-, scale-, and handedness-invariant finger state vector."""
    pts = np.array(lms, dtype=np.float32)
    if label == "Left":
        pts[:, 0] = 1.0 - pts[:, 0]

    pts -= pts[0:1, :]
    palm = max(float(np.linalg.norm(pts[9, :2])), 1e-5)

    thumb_straight = (-_joint_cos(pts[2], pts[3], pts[4]) + 1.0) * 0.5
    thumb_away_pinky = float(np.clip((np.linalg.norm(pts[4] - pts[17]) / palm - 0.85) / 0.75, 0.0, 1.0))
    thumb_away_index = float(np.clip((np.linalg.norm(pts[4] - pts[5]) / palm - 0.55) / 0.65, 0.0, 1.0))
    thumb_open = float(np.clip(0.35 * thumb_straight + 0.45 * thumb_away_pinky + 0.20 * thumb_away_index, 0.0, 1.0))

    openness = [thumb_open]
    curvatures: list[float] = []

    for chain in FINGER_CHAINS[1:]:
        mcp, pip, dip, tip = pts[chain[0]], pts[chain[1]], pts[chain[2]], pts[chain[3]]
        tip_w = float(np.linalg.norm(tip))
        pip_w = max(float(np.linalg.norm(pip)), 1e-5)
        ratio = float(np.clip((tip_w / pip_w - 0.82) / 0.55, 0.0, 1.0))

        pip_straight = (-_joint_cos(mcp, pip, dip) + 1.0) * 0.5
        dip_straight = (-_joint_cos(pip, dip, tip) + 1.0) * 0.5
        finger_open = float(np.clip(0.50 * ratio + 0.30 * pip_straight + 0.20 * dip_straight, 0.0, 1.0))
        openness.append(finger_open)

        hook = float(np.clip(pip_straight * (1.0 - dip_straight) * 1.4, 0.0, 1.0))
        curvatures.append(hook)

    pinches = []
    for f_idx, tip_id in enumerate((8, 12, 16), start=1):
        d = float(np.linalg.norm(pts[4] - pts[tip_id]) / palm)
        raw_p = float(np.clip(1.0 - (d - 0.22) / 0.45, 0.0, 1.0))
        gate = float(np.clip((thumb_open - 0.25) / 0.25, 0.0, 1.0)) * float(
            np.clip((openness[f_idx] - 0.15) / 0.25, 0.0, 1.0)
        )
        pinches.append(raw_p * gate)

    d_im = float(np.linalg.norm(pts[8] - pts[12]) / palm)
    d_rp = float(np.linalg.norm(pts[16] - pts[20]) / palm)
    spread_im = float(np.clip((d_im - 0.28) / 0.45, 0.0, 1.0)) * min(openness[1], openness[2])
    spread_rp = float(np.clip((d_rp - 0.25) / 0.45, 0.0, 1.0)) * min(openness[3], openness[4])

    return np.array(
        openness + curvatures + pinches + [spread_im, spread_rp],
        dtype=np.float32,
    )


def extract_combined_features(
    lms: list[list[float]],
    label: str = "Right",
    frame_bgr: np.ndarray | None = None,
    include_hog: bool = False,
) -> np.ndarray:
    """Concatenate 14-D geometry + 42-D normalized landmarks (+ optional 1764-D HOG)."""
    geom = extract_hand_geometry(lms, label=label)
    lm42 = extract_normalized_landmarks(lms, label=label)
    parts = [geom, lm42]
    if include_hog:
        hog = extract_hand_hog(frame_bgr, lms, label=label) if frame_bgr is not None else None
        if hog is None:
            hog = np.zeros(HOG_DIM, dtype=np.float32)
        parts.append(hog)
    return np.concatenate(parts, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Offline Bootstrap Defaults (used ONLY when models/arsl_classifier.joblib is absent)
# ---------------------------------------------------------------------------
CANONICAL_ARSL_SPECS: list[tuple[int, str, str, tuple[float, ...]]] = [
    (31, "ا", "alif",      (0.95, 0.05, 0.05, 0.05, 0.05, 0.00, 0.00, 0.00)),
    (32, "ب", "baa",       (0.15, 0.95, 0.05, 0.05, 0.05, 0.00, 0.00, 0.00)),
    (33, "ت", "ta",        (0.15, 0.95, 0.95, 0.05, 0.05, 0.00, 0.70, 0.00)),
    (34, "ث", "tha",       (0.15, 0.95, 0.95, 0.95, 0.05, 0.00, 0.60, 0.00)),
    (35, "ج", "Jiim",      (0.55, 0.45, 0.45, 0.45, 0.45, 0.35, 0.20, 0.75)),
    (36, "ح", "Haa",       (0.80, 0.55, 0.55, 0.10, 0.10, 0.10, 0.20, 0.75)),
    (38, "د", "daal",      (0.20, 0.55, 0.05, 0.05, 0.05, 0.10, 0.00, 0.80)),
    (42, "س", "siin",      (0.15, 0.95, 0.95, 0.95, 0.95, 0.00, 0.10, 0.00)),
    (43, "ش", "shiin",     (0.95, 0.95, 0.95, 0.95, 0.95, 0.00, 0.90, 0.00)),
    (44, "ص", "Saad",      (0.10, 0.05, 0.05, 0.05, 0.05, 0.20, 0.00, 0.00)),
    (48, "ع", "Ayn",       (0.60, 0.40, 0.40, 0.40, 0.40, 0.20, 0.50, 0.85)),
    (50, "ف", "faa",       (0.45, 0.35, 0.95, 0.95, 0.95, 0.95, 0.50, 0.20)),
    (51, "ق", "qaaf",      (0.45, 0.35, 0.35, 0.05, 0.05, 0.90, 0.10, 0.30)),
    (53, "ل", "laam",      (0.95, 0.95, 0.05, 0.05, 0.05, 0.00, 0.20, 0.00)),
    (54, "م", "miim",      (0.35, 0.30, 0.30, 0.25, 0.25, 0.90, 0.00, 0.30)),
    (57, "و", "waaw",      (0.45, 0.35, 0.05, 0.05, 0.05, 0.95, 0.00, 0.30)),
    (58, "ي", "yaa",       (0.15, 0.05, 0.05, 0.05, 0.95, 0.00, 0.00, 0.00)),
    (68, "لا", "laam Alif", (0.95, 0.95, 0.05, 0.05, 0.95, 0.00, 0.30, 0.00)),
    (0, "0", "0",          (0.65, 0.50, 0.50, 0.50, 0.50, 0.85, 0.10, 0.65)),
    (3, "3", "3",          (0.95, 0.95, 0.95, 0.05, 0.05, 0.00, 0.70, 0.00)),
    (4, "4", "4",          (0.15, 0.95, 0.95, 0.95, 0.95, 0.00, 0.85, 0.00)),
]


def _spec_to_inv_vec(spec: tuple[float, ...]) -> np.ndarray:
    t, i, m, r, p, pinch, spread, curve = spec
    return np.array(
        [
            t, i, m, r, p,
            curve * i, curve * m, curve * r, curve * p,
            pinch, pinch * 0.6 if m < 0.5 else 0.0, 0.0,
            spread, spread * 0.8 if r > 0.5 else 0.0,
        ],
        dtype=np.float32,
    )


def build_default_hog_dataset(save_path: str = HOG_DATASET_PATH) -> None:
    """Generate and save the offline bootstrap hand-written defaults."""
    ids, ars, ens, hog_vecs, geom_vecs, is_custom = [], [], [], [], [], []
    for sign_id, ar, en, spec in CANONICAL_ARSL_SPECS:
        ids.append(sign_id)
        ars.append(ar)
        ens.append(en)
        hog_vecs.append(np.zeros(HOG_DIM, dtype=np.float32))
        geom_vecs.append(_spec_to_inv_vec(spec))
        is_custom.append(False)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(
        save_path,
        ids=np.array(ids, dtype=np.int32),
        ars=np.array(ars, dtype=object),
        ens=np.array(ens, dtype=object),
        hog_vecs=np.stack(hog_vecs).astype(np.float32),
        geom_vecs=np.stack(geom_vecs).astype(np.float32),
        is_custom=np.array(is_custom, dtype=bool),
    )


class HOGSignClassifier:
    """Static classifier for Unified Arabic one-handed alphabet + digits.

    Loads trained scikit-learn Pipeline (models/arsl_classifier.joblib) when present;
    otherwise falls back to offline bootstrap defaults and sets is_bootstrap=True.
    """

    def __init__(
        self,
        dataset_path: str = HOG_DATASET_PATH,
        signs_path: str = SIGNS_PATH,
        trained_model_path: str = TRAINED_MODEL_PATH,
    ):
        self.dataset_path = dataset_path
        self.signs_path = signs_path
        self.trained_model_path = trained_model_path
        self._lock = threading.Lock()

        self.signs_by_id: dict[int, dict] = {}
        self.meta_by_ar: dict[str, tuple[int, str]] = dict(ARABIC_LABEL_META)
        if os.path.exists(self.signs_path):
            with open(self.signs_path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    sid = int(item["id"])
                    self.signs_by_id[sid] = item
                    ar = str(item.get("ar", "")).strip()
                    en = str(item.get("en", ar)).strip()
                    if ar and ar not in self.meta_by_ar:
                        self.meta_by_ar[ar] = (sid, en)

        self._pipeline = None
        self.is_bootstrap = True
        self.use_hog = False
        self.model_type = "bootstrap"
        self.model_label = MODEL_DISPLAY_NAME

        if os.path.exists(self.trained_model_path):
            self._load_trained_model(self.trained_model_path)

        if not os.path.exists(self.dataset_path):
            build_default_hog_dataset(self.dataset_path)

        self.ids = np.empty((0,), dtype=np.int32)
        self.ars = np.empty((0,), dtype=object)
        self.ens = np.empty((0,), dtype=object)
        self.hog_vecs = np.empty((0, HOG_DIM), dtype=np.float32)
        self.geom_vecs = np.empty((0, INV_DIM), dtype=np.float32)
        self.is_custom = np.empty((0,), dtype=bool)
        self.load()

        if self.geom_vecs.shape[1] != INV_DIM:
            build_default_hog_dataset(self.dataset_path)
            self.load()

    def _load_trained_model(self, path: str) -> None:
        bundle = joblib.load(path)
        self._pipeline = bundle["pipeline"]
        self.use_hog = bool(bundle.get("use_hog", False))
        self.model_type = str(bundle.get("model_type", "sklearn"))
        self.model_label = str(bundle.get("label", MODEL_DISPLAY_NAME))
        self.is_bootstrap = False

    def reload_trained_model(self) -> bool:
        if os.path.exists(self.trained_model_path):
            with self._lock:
                self._load_trained_model(self.trained_model_path)
            return True
        return False

    def load(self) -> None:
        with self._lock:
            data = np.load(self.dataset_path, allow_pickle=True)
            self.ids = data["ids"].astype(np.int32)
            self.ars = data["ars"]
            self.ens = data["ens"]
            self.hog_vecs = data["hog_vecs"].astype(np.float32)
            self.geom_vecs = data["geom_vecs"].astype(np.float32)
            self.is_custom = data["is_custom"].astype(bool)

    def save(self) -> None:
        with self._lock:
            np.savez_compressed(
                self.dataset_path,
                ids=self.ids,
                ars=self.ars,
                ens=self.ens,
                hog_vecs=self.hog_vecs,
                geom_vecs=self.geom_vecs,
                is_custom=self.is_custom,
            )

    def add_samples(
        self,
        sign_id: int,
        ar: str,
        en: str,
        hog_samples: list[np.ndarray],
        geom_samples: list[np.ndarray],
    ) -> int:
        if not hog_samples or len(hog_samples) != len(geom_samples):
            return 0
        n = len(hog_samples)
        with self._lock:
            self.ids = np.concatenate([self.ids, np.full(n, sign_id, dtype=np.int32)])
            self.ars = np.concatenate([self.ars, np.array([ar] * n, dtype=object)])
            self.ens = np.concatenate([self.ens, np.array([en] * n, dtype=object)])
            self.hog_vecs = np.vstack([self.hog_vecs, np.stack(hog_samples).astype(np.float32)])
            self.geom_vecs = np.vstack([self.geom_vecs, np.stack(geom_samples).astype(np.float32)])
            self.is_custom = np.concatenate([self.is_custom, np.ones(n, dtype=bool)])
        self.save()
        return n

    def reset_custom_samples(self) -> None:
        build_default_hog_dataset(self.dataset_path)
        self.load()

    def active_signs_summary(self) -> list[tuple[int, str, str, int, int]]:
        if not self.is_bootstrap and self._pipeline is not None:
            rows = []
            for idx, cls in enumerate(self._pipeline.classes_):
                ar = str(cls)
                sid, en = self.meta_by_ar.get(ar, (1000 + idx, ar))
                rows.append((sid, ar, en, 1, 0))
            return sorted(rows, key=lambda x: x[0])

        with self._lock:
            summary: dict[int, list] = {}
            for sid, ar, en, cust in zip(self.ids, self.ars, self.ens, self.is_custom):
                sid_int = int(sid)
                if sid_int not in summary:
                    summary[sid_int] = [sid_int, str(ar), str(en), 0, 0]
                summary[sid_int][4 if bool(cust) else 3] += 1
        return sorted(summary.values(), key=lambda x: x[0])

    def classify_frame(
        self,
        frame_bgr: np.ndarray,
        raw: dict,
        top_k: int = 5,
    ) -> list[HOGMatch]:
        """Per-frame scorer for single-hand letters and numbers."""
        hands = raw.get("hands", [])
        if not hands:
            return []
        return self.classify(frame_bgr, hands[0], top_k=top_k)

    def classify(
        self,
        frame_bgr: np.ndarray,
        hand: dict,
        top_k: int = 5,
    ) -> list[HOGMatch]:
        lms = hand["lms"]
        label = hand["label"]

        if not self.is_bootstrap and self._pipeline is not None:
            feat = extract_combined_features(
                lms, label=label, frame_bgr=frame_bgr, include_hog=self.use_hog
            )
            with self._lock:
                probs = self._pipeline.predict_proba(feat.reshape(1, -1))[0]
                classes = self._pipeline.classes_

            order = np.argsort(probs)[::-1][:top_k]
            src_tag = f"trained-{self.model_type}"
            results: list[HOGMatch] = []
            for idx in order:
                ar = str(classes[idx])
                sid, en = self.meta_by_ar.get(ar, (1000 + int(idx), ar))
                results.append(
                    HOGMatch(
                        id=sid,
                        p=float(probs[idx]),
                        ar=ar,
                        en=en,
                        source=src_tag,
                    )
                )
            return results

        # Offline bootstrap fallback (no trained model yet)
        geom_vec = extract_hand_geometry(lms, label=label)
        with self._lock:
            if len(self.ids) == 0:
                return []

            diff = self.geom_vecs - geom_vec[None, :]
            weights = np.array(
                [2.2, 2.5, 2.5, 2.2, 2.2, 1.0, 1.0, 0.8, 0.8, 1.8, 1.0, 0.5, 1.2, 1.0],
                dtype=np.float32,
            )
            sq_dist = np.sum((diff * diff) * weights[None, :], axis=1)
            geom_sim = np.exp(-0.65 * sq_dist)

            has_custom = bool(np.any(self.is_custom))
            if has_custom:
                hog_vec = extract_hand_hog(frame_bgr, lms, label=label)
                hog_sim = (
                    (self.hog_vecs @ hog_vec)
                    if (hog_vec is not None and hog_vec.shape[0] == self.hog_vecs.shape[1])
                    else np.zeros_like(geom_sim)
                )
                scores = np.where(
                    self.is_custom,
                    0.50 * np.clip(hog_sim, 0.0, 1.0) + 0.50 * geom_sim + 0.06,
                    geom_sim,
                )
            else:
                scores = geom_sim

            best_by_id: dict[int, tuple[float, str, str, bool]] = {}
            for idx in range(len(self.ids)):
                sid = int(self.ids[idx])
                sc = float(scores[idx])
                if sid not in best_by_id or sc > best_by_id[sid][0]:
                    best_by_id[sid] = (
                        sc,
                        str(self.ars[idx]),
                        str(self.ens[idx]),
                        bool(self.is_custom[idx]),
                    )

        ranked = sorted(best_by_id.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        if not ranked:
            return []

        scores_arr = np.array([max(v[0], 1e-8) for _, v in ranked], dtype=np.float32)
        probs = scores_arr / np.sum(scores_arr)
        return [
            HOGMatch(
                id=sid,
                p=float(p),
                ar=ar,
                en=en,
                source="custom-hog" if is_cust else "bootstrap",
            )
            for (sid, (sc, ar, en, is_cust)), p in zip(ranked, probs)
        ]
