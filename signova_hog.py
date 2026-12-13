"""Fast, rotation-invariant HOG + Finger-State & Geometry classifier for ArSL.

Combines:
1. Rotation- and tilt-invariant 3D finger openness, curl, pinch, and spread features.
2. Background-suppressed HOG (Histogram of Oriented Gradients) on 64x64 hand ROI.
3. Live user calibration persistence (models/hog_dataset.npz).
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
HOG_DATASET_PATH = os.path.join(MODELS_DIR, "hog_dataset.npz")
SIGNS_PATH = os.path.join(MODELS_DIR, "signs.json")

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

# 14-dim invariant feature vector size:
# 5 finger openness + 4 finger half-curl + 3 pinch/touch + 2 spread
INV_DIM = 14


@dataclass
class HOGMatch:
    id: int
    p: float
    ar: str
    en: str
    source: str  # "hog+state" or "custom-hog"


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


def extract_hand_geometry(lms: list[list[float]], label: str = "Right") -> np.ndarray:
    """Extract 14-dim rotation-, tilt-, scale-, and handedness-invariant finger state vector.

    Dims:
      0..4 : Finger openness in [0, 1] for (Thumb, Index, Middle, Ring, Pinky)
      5..8 : Finger curvature / hookness in [0, 1] for (Index, Middle, Ring, Pinky)
      9..11: Pinch proximity in [0, 1] for (Thumb-Index, Thumb-Middle, Thumb-Ring)
     12..13: Finger spread in [0, 1] for (Index-Middle, Ring-Pinky)
    """
    pts = np.array(lms, dtype=np.float32)
    if label == "Left":
        pts[:, 0] = 1.0 - pts[:, 0]

    pts -= pts[0:1, :]
    palm = max(float(np.linalg.norm(pts[9, :2])), 1e-5)

    # 1. Thumb openness: combination of IP straightness + distance from thumb tip to pinky MCP (17)
    thumb_straight = (-_joint_cos(pts[2], pts[3], pts[4]) + 1.0) * 0.5  # 1.0 = straight
    thumb_away_pinky = float(np.clip((np.linalg.norm(pts[4] - pts[17]) / palm - 0.85) / 0.75, 0.0, 1.0))
    thumb_away_index = float(np.clip((np.linalg.norm(pts[4] - pts[5]) / palm - 0.55) / 0.65, 0.0, 1.0))
    thumb_open = float(np.clip(0.35 * thumb_straight + 0.45 * thumb_away_pinky + 0.20 * thumb_away_index, 0.0, 1.0))

    openness = [thumb_open]
    curvatures: list[float] = []

    # 2. Four fingers openness & curvature
    for chain in FINGER_CHAINS[1:]:
        mcp, pip, dip, tip = pts[chain[0]], pts[chain[1]], pts[chain[2]], pts[chain[3]]
        tip_w = float(np.linalg.norm(tip))
        pip_w = max(float(np.linalg.norm(pip)), 1e-5)
        ratio = float(np.clip((tip_w / pip_w - 0.82) / 0.55, 0.0, 1.0))

        pip_straight = (-_joint_cos(mcp, pip, dip) + 1.0) * 0.5
        dip_straight = (-_joint_cos(pip, dip, tip) + 1.0) * 0.5
        finger_open = float(np.clip(0.50 * ratio + 0.30 * pip_straight + 0.20 * dip_straight, 0.0, 1.0))
        openness.append(finger_open)

        # Curved/hooked: PIP is somewhat extended, DIP is bent
        hook = float(np.clip(pip_straight * (1.0 - dip_straight) * 1.4, 0.0, 1.0))
        curvatures.append(hook)

    # 3. Pinch proximity (1.0 = touching, 0.0 = far) — gated by thumb not being tucked into palm
    pinches = []
    for f_idx, tip_id in enumerate((8, 12, 16), start=1):
        d = float(np.linalg.norm(pts[4] - pts[tip_id]) / palm)
        raw_p = float(np.clip(1.0 - (d - 0.22) / 0.45, 0.0, 1.0))
        # Only count as a pinch if thumb is reaching out (thumb_open >= 0.35) or finger is partly open
        gate = float(np.clip((thumb_open - 0.25) / 0.25, 0.0, 1.0)) * float(
            np.clip((openness[f_idx] - 0.15) / 0.25, 0.0, 1.0)
        )
        pinches.append(raw_p * gate)

    # 4. Spread between adjacent fingertips (only meaningful when both fingers are open)
    d_im = float(np.linalg.norm(pts[8] - pts[12]) / palm)
    d_rp = float(np.linalg.norm(pts[16] - pts[20]) / palm)
    spread_im = float(np.clip((d_im - 0.28) / 0.45, 0.0, 1.0)) * min(openness[1], openness[2])
    spread_rp = float(np.clip((d_rp - 0.25) / 0.45, 0.0, 1.0)) * min(openness[3], openness[4])

    return np.array(
        openness + curvatures + pinches + [spread_im, spread_rp],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Canonical ArSL Static Dataset (Explicit Invariant Finger States + HOG)
# ---------------------------------------------------------------------------
# Format: (id, ar, en, (thumb, index, middle, ring, pinky, pinch_idx, spread, curved_idx))
CANONICAL_ARSL_SPECS: list[tuple[int, str, str, tuple[float, ...]]] = [
    # Core Arabic Letters (الحروف العربية)
    (31, "ا", "alif",      (0.95, 0.05, 0.05, 0.05, 0.05, 0.00, 0.00, 0.00)),  # Thumb up (👍)
    (32, "ب", "baa",       (0.15, 0.95, 0.05, 0.05, 0.05, 0.00, 0.00, 0.00)),  # Index up (☝️)
    (33, "ت", "ta",        (0.15, 0.95, 0.95, 0.05, 0.05, 0.00, 0.70, 0.00)),  # Index+Middle V (✌️)
    (34, "ث", "tha",       (0.15, 0.95, 0.95, 0.95, 0.05, 0.00, 0.60, 0.00)),  # 3 fingers up
    (35, "ج", "Jiim",      (0.55, 0.45, 0.45, 0.45, 0.45, 0.35, 0.20, 0.75)),  # C-shape curved
    (36, "ح", "Haa",       (0.80, 0.55, 0.55, 0.10, 0.10, 0.10, 0.20, 0.75)),  # 2 curved + thumb
    (38, "د", "daal",      (0.20, 0.55, 0.05, 0.05, 0.05, 0.10, 0.00, 0.80)),  # Index hooked
    (42, "س", "siin",      (0.15, 0.95, 0.95, 0.95, 0.95, 0.00, 0.10, 0.00)),  # 4 fingers together
    (43, "ش", "shiin",     (0.95, 0.95, 0.95, 0.95, 0.95, 0.00, 0.90, 0.00)),  # 5 fingers spread
    (44, "ص", "Saad",      (0.10, 0.05, 0.05, 0.05, 0.05, 0.20, 0.00, 0.00)),  # Closed fist (✊)
    (48, "ع", "Ayn",       (0.60, 0.40, 0.40, 0.40, 0.40, 0.20, 0.50, 0.85)),  # Claw curved
    (50, "ف", "faa",       (0.45, 0.35, 0.95, 0.95, 0.95, 0.95, 0.50, 0.20)),  # OK sign (👌)
    (51, "ق", "qaaf",      (0.45, 0.35, 0.35, 0.05, 0.05, 0.90, 0.10, 0.30)),  # Thumb+Index+Middle pinch
    (53, "ل", "laam",      (0.95, 0.95, 0.05, 0.05, 0.05, 0.00, 0.20, 0.00)),  # L-shape (Thumb+Index)
    (54, "م", "miim",      (0.35, 0.30, 0.30, 0.25, 0.25, 0.90, 0.00, 0.30)),  # All tips pinched
    (57, "و", "waaw",      (0.45, 0.35, 0.05, 0.05, 0.05, 0.95, 0.00, 0.30)),  # Thumb+Index circle
    (58, "ي", "yaa",       (0.15, 0.05, 0.05, 0.05, 0.95, 0.00, 0.00, 0.00)),  # Pinky up
    (68, "لا", "laam Alif", (0.95, 0.95, 0.05, 0.05, 0.95, 0.00, 0.30, 0.00)), # ILY sign (🤟)
    # Distinct Numbers (الأرقام المميزة)
    (0, "0", "0",          (0.65, 0.50, 0.50, 0.50, 0.50, 0.85, 0.10, 0.65)),  # O-ring
    (3, "3", "3",          (0.95, 0.95, 0.95, 0.05, 0.05, 0.00, 0.70, 0.00)),  # Thumb+Index+Middle
    (4, "4", "4",          (0.15, 0.95, 0.95, 0.95, 0.95, 0.00, 0.85, 0.00)),  # 4 fingers spread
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
    """Generate and save the canonical invariant ArSL HOG + Finger-State dataset."""
    ids, ars, ens, hog_vecs, geom_vecs, is_custom = [], [], [], [], [], []
    for sign_id, ar, en, spec in CANONICAL_ARSL_SPECS:
        ids.append(sign_id)
        ars.append(ar)
        ens.append(en)
        hog_vecs.append(np.zeros(1764, dtype=np.float32))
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
    """Fast hybrid HOG + Rotation-Invariant Finger-State classifier."""

    def __init__(
        self,
        dataset_path: str = HOG_DATASET_PATH,
        signs_path: str = SIGNS_PATH,
    ):
        self.dataset_path = dataset_path
        self.signs_path = signs_path
        self._lock = threading.Lock()

        if not os.path.exists(self.dataset_path):
            build_default_hog_dataset(self.dataset_path)

        self.signs_by_id: dict[int, dict] = {}
        if os.path.exists(self.signs_path):
            with open(self.signs_path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    self.signs_by_id[int(item["id"])] = item

        self.ids = np.empty((0,), dtype=np.int32)
        self.ars = np.empty((0,), dtype=object)
        self.ens = np.empty((0,), dtype=object)
        self.hog_vecs = np.empty((0, 1764), dtype=np.float32)
        self.geom_vecs = np.empty((0, INV_DIM), dtype=np.float32)
        self.is_custom = np.empty((0,), dtype=bool)
        self.load()

        if self.geom_vecs.shape[1] != INV_DIM:
            build_default_hog_dataset(self.dataset_path)
            self.load()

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
        """Classify 1-hand static signs and 2-hand / face-relative expressions."""
        hands = raw.get("hands", [])
        if not hands:
            return []

        # 1. Two-hand expressions
        if len(hands) >= 2:
            w1 = hands[0]["lms"][0]
            w2 = hands[1]["lms"][0]
            both_raised = w1[1] < 0.78 and w2[1] < 0.78
            wrist_dist = float(np.hypot(w1[0] - w2[0], w1[1] - w2[1]))
            if both_raised:
                if wrist_dist >= 0.14:
                    return [
                        HOGMatch(
                            id=502,
                            p=0.95,
                            ar="لا إله إلا الله",
                            en="La ilaha illallah",
                            source="expr-2hand",
                        ),
                        HOGMatch(
                            id=503,
                            p=0.04,
                            ar="الحمد لله",
                            en="Alhamdulillah",
                            source="expr-2hand",
                        ),
                    ]
                return [
                    HOGMatch(
                        id=503,
                        p=0.92,
                        ar="الحمد لله",
                        en="Alhamdulillah",
                        source="expr-2hand",
                    )
                ]

        # 2. Face-relative 1-hand expressions (only when hand is right next to face)
        primary = hands[0]
        face = raw.get("face")
        if face and len(face) > 152:
            geom_now = extract_hand_geometry(primary["lms"], label=primary["label"])
            open_count = sum(1 for v in geom_now[1:5] if v > 0.65)
            if open_count >= 3:
                tip = primary["lms"][8]
                forehead = face[10]
                chin = face[152]
                d_forehead = float(np.hypot(tip[0] - forehead[0], tip[1] - forehead[1]))
                d_chin = float(np.hypot(tip[0] - chin[0], tip[1] - chin[1]))
                if d_forehead < 0.16:
                    return [
                        HOGMatch(
                            id=289,
                            p=0.88,
                            ar="السلام عليكم",
                            en="Assalamu Alaikum",
                            source="expr-face",
                        )
                    ]
                if d_chin < 0.14:
                    return [
                        HOGMatch(
                            id=292,
                            p=0.88,
                            ar="شكراً",
                            en="Shukran",
                            source="expr-face",
                        )
                    ]

        # 3. Single-hand HOG + Invariant Finger-State classification
        return self.classify(frame_bgr, primary, top_k=top_k)

    def classify(
        self,
        frame_bgr: np.ndarray,
        hand: dict,
        top_k: int = 5,
    ) -> list[HOGMatch]:
        lms = hand["lms"]
        label = hand["label"]
        geom_vec = extract_hand_geometry(lms, label=label)

        with self._lock:
            if len(self.ids) == 0:
                return []

            # RBF similarity on invariant finger-state features (0..1)
            diff = self.geom_vecs - geom_vec[None, :]
            # Emphasize the 5 finger openness dims (0..4)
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

        scores_arr = np.array([v[0] for _, v in ranked], dtype=np.float32)
        shifted = (scores_arr - np.max(scores_arr)) * 10.0
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        top_sim = ranked[0][1][0]
        sim_gate = float(np.clip((top_sim - 0.35) / 0.50, 0.10, 1.0))

        return [
            HOGMatch(
                id=sid,
                p=float(p * sim_gate),
                ar=ar,
                en=en,
                source="custom-hog" if is_cust else "hog+state",
            )
            for (sid, (sc, ar, en, is_cust)), p in zip(ranked, probs)
        ]
