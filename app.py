"""CustomTkinter Desktop GUI for Signova — Unified Arabic one-handed alphabet."""

from __future__ import annotations

import argparse
import queue
import threading
import time
import tkinter as tk

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from signova_hog import (
    MODEL_DISPLAY_NAME,
    DecisionStabilizer,
    HOGSignClassifier,
    StabilizerState,
    extract_hand_geometry,
    extract_hand_hog,
)
from signova_model import (
    POSE_IDX,
    Guess,
    LandmarkExtractor,
    SignClassifier,
    SignDecoder,
    extract_features,
)
from signova_tts import ALL_STATIC_LABELS, EGYPTIAN_VOICES, EgyptianTTS
from ui_icons import render_icon

# ---------------------------------------------------------------------------
# Strict Design System Tokens
# ---------------------------------------------------------------------------
BG_BASE = "#F4F1ED"
BG_CARD = "#FFFFFF"
BORDER_CARD = "#E4DED6"
SURFACE_SUBTLE = "#EFECE6"
TEXT_PRIMARY = "#1A1A1A"
TEXT_SECONDARY = "#6B6560"
ACCENT_RED = "#C62828"
ACCENT_RED_HOVER = "#A81F1F"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
POSE_CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
FACE_CONTOURS = (
    # Face oval
    (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
     400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10),
    # Left eye & eyebrow
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33),
    (70, 63, 105, 66, 107, 55, 65, 52, 53, 46),
    # Right eye & eyebrow
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263),
    (300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
    # Lips outer
    (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61),
    # Nose bridge
    (168, 6, 197, 195, 5, 4),
)
FACE_ACCENT_IDX = {i for loop in FACE_CONTOURS for i in loop} | {468, 473}


def _spaced(text: str) -> str:
    """Format uppercase section label with thin-space letter spacing."""
    return "\u2009".join(text.upper())


def draw_landmarks(
    frame_bgr: np.ndarray,
    raw: dict,
    show_face: bool = True,
    show_hands: bool = True,
    show_pose: bool = True,
) -> None:
    h, w = frame_bgr.shape[:2]

    if show_face and raw["face"]:
        face = raw["face"]
        n_face = len(face)
        # Clean white contour lines for oval, eyes, brows, lips, nose
        for loop in FACE_CONTOURS:
            pts = [
                (int(face[idx][0] * w), int(face[idx][1] * h))
                for idx in loop
                if idx < n_face
            ]
            for a, b in zip(pts, pts[1:]):
                cv2.line(frame_bgr, a, b, (245, 245, 245), 1, cv2.LINE_AA)

        # White mesh dots + red (#C62828) key contour & iris accents
        for i, pt in enumerate(face):
            x, y = int(pt[0] * w), int(pt[1] * h)
            if 0 <= x < w and 0 <= y < h:
                if i in (468, 473):
                    cv2.circle(frame_bgr, (x, y), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                    cv2.circle(frame_bgr, (x, y), 2, (40, 40, 198), -1, lineType=cv2.LINE_AA)
                elif i in FACE_ACCENT_IDX:
                    cv2.circle(frame_bgr, (x, y), 2, (40, 40, 198), -1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(frame_bgr, (x, y), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    if show_pose and raw["pose"]:
        pose = raw["pose"]
        for a, b in POSE_CONNECTIONS:
            pa, pb = pose[a], pose[b]
            cv2.line(
                frame_bgr,
                (int(pa[0] * w), int(pa[1] * h)),
                (int(pb[0] * w), int(pb[1] * h)),
                (210, 210, 210),
                2,
                cv2.LINE_AA,
            )
        for idx in POSE_IDX:
            cv2.circle(
                frame_bgr,
                (int(pose[idx][0] * w), int(pose[idx][1] * h)),
                3,
                (255, 255, 255),
                -1,
                lineType=cv2.LINE_AA,
            )

    if show_hands and raw["hands"]:
        for hand in raw["hands"]:
            pts = [(int(p[0] * w), int(p[1] * h)) for p in hand["lms"]]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame_bgr, pts[a], pts[b], (245, 245, 245), 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(frame_bgr, (px, py), 3, (40, 40, 198), -1, lineType=cv2.LINE_AA)


class SignovaApp:
    def __init__(self, root: ctk.CTk, auto_start: bool = True):
        self.root = root
        self.root.title(f"Signova — {MODEL_DISPLAY_NAME}")
        self.root.geometry("1220x740")
        self.root.minsize(1040, 700)
        self.root.configure(fg_color=BG_BASE)

        self._running = False
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._ui_queue: queue.Queue = queue.Queue(maxsize=4)
        self._video_ctk_img: ctk.CTkImage | None = None

        self.show_face = tk.BooleanVar(value=True)
        self.show_hands = tk.BooleanVar(value=True)
        self.show_pose = tk.BooleanVar(value=True)
        self.mirror_cam = tk.BooleanVar(value=True)
        self.voice_enabled = tk.BooleanVar(value=True)
        self.voice_choice = tk.StringVar(value="Female")
        self.camera_idx = tk.StringVar(value="0")
        self.recog_mode = tk.StringVar(value="Static Letters & Numbers")
        self.calib_sign_choice = tk.StringVar(value="31: ا (alif)")

        self._latest_hog_guesses: list[Guess] = []
        self._prev_wrist: tuple[float, float] | None = None
        self._hand_speed: float = 0.0
        self._calib_lock = threading.Lock()
        self._calib_target: tuple[int, str, str] | None = None
        self._calib_hog: list[np.ndarray] = []
        self._calib_geom: list[np.ndarray] = []
        self._calib_needed = 15

        self.transcript_words: list[str] = []

        self._init_fonts_and_icons()
        self._build_ui()
        self._load_models()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self._poll_ui_queue)
        if auto_start:
            self.start_camera()

    def _init_fonts_and_icons(self) -> None:
        # Three font sizes only: 10px section, 12px body, 72px committed letter
        self.font_section = ctk.CTkFont(family="Segoe UI", size=10, weight="bold")
        self.font_body = ctk.CTkFont(family="Segoe UI", size=12)
        self.font_body_bold = ctk.CTkFont(family="Segoe UI", size=12, weight="bold")
        self.font_letter = ctk.CTkFont(family="Segoe UI", size=72, weight="bold")

        self.icons = {
            "video": render_icon("video", "#FFFFFF", 18),
            "video_off": render_icon("video-off", ACCENT_RED, 18),
            "face": render_icon("face", TEXT_SECONDARY, 18),
            "hand": render_icon("hand", TEXT_SECONDARY, 18),
            "hand_empty": render_icon("hand", TEXT_SECONDARY, 24),
            "pose": render_icon("pose", TEXT_SECONDARY, 18),
            "mirror": render_icon("mirror", TEXT_SECONDARY, 18),
            "volume": render_icon("volume", TEXT_SECONDARY, 18),
            "volume_btn": render_icon("volume", TEXT_PRIMARY, 18),
            "trash": render_icon("trash", TEXT_PRIMARY, 18),
            "record": render_icon("record", ACCENT_RED, 18),
            "database": render_icon("database", TEXT_PRIMARY, 18),
        }

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # 1. Top slim status strip (no duplicated title)
        status_strip = ctk.CTkFrame(self.root, fg_color="transparent", height=32)
        status_strip.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 0))
        status_strip.grid_columnconfigure(1, weight=1)

        self.model_chip = ctk.CTkFrame(
            status_strip,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=999,
        )
        self.model_chip.grid(row=0, column=0, sticky="w")
        self.model_chip_lbl = ctk.CTkLabel(
            self.model_chip,
            text="Loading model...",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
        )
        self.model_chip_lbl.pack(padx=12, pady=4)

        self.telemetry_lbl = ctk.CTkLabel(
            status_strip,
            text="Face: 0 pts · Hands: 0 · Pose: — · FPS: 0.0",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
        )
        self.telemetry_lbl.grid(row=0, column=1, sticky="e")

        # 2. Main content area (left camera, right fixed 340px column)
        main = ctk.CTkFrame(self.root, fg_color="transparent")
        main.grid(row=1, column=0, sticky="nsew", padx=12, pady=12)
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=0, minsize=340)

        # Left: Camera Card
        self.cam_card = ctk.CTkFrame(
            main,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        self.cam_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.cam_card.grid_rowconfigure(0, weight=1)
        self.cam_card.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.cam_card,
            text="",
            fg_color=SURFACE_SUBTLE,
            corner_radius=8,
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        # Calm empty-state pill inside camera card when no hand is detected
        self.empty_hand_pill = ctk.CTkFrame(
            self.cam_card,
            fg_color=BG_CARD,
            bg_color=SURFACE_SUBTLE,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=999,
        )
        self.empty_hand_lbl = ctk.CTkLabel(
            self.empty_hand_pill,
            text="  Raise a hand to begin",
            image=self.icons["hand_empty"],
            compound="left",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
        )
        self.empty_hand_lbl.pack(padx=16, pady=8)
        self.empty_hand_pill.place(relx=0.5, rely=0.88, anchor="center")

        # Right: Fixed 340px column
        right = ctk.CTkFrame(main, fg_color="transparent", width=340)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        # 2a. Committed Letter Card (first and biggest)
        letter_card = ctk.CTkFrame(
            right,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        letter_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        letter_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            letter_card,
            text=_spaced("COMMITTED LETTER"),
            font=self.font_section,
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 4))

        self.live_ar_lbl = ctk.CTkLabel(
            letter_card,
            text="Raise a hand",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
            height=76,
        )
        self.live_ar_lbl.grid(row=1, column=0, sticky="ew", padx=12, pady=(2, 2))

        self.live_sub_lbl = ctk.CTkLabel(
            letter_card,
            text="Hold a sign steady for 0.25s",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
        )
        self.live_sub_lbl.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 10))

        # 2b. Top-3 Candidates Card
        cand_card = ctk.CTkFrame(
            right,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        cand_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        cand_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            cand_card,
            text=_spaced("TOP-3 CANDIDATES"),
            font=self.font_section,
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        self.cand_rows: list[tuple[ctk.CTkLabel, ctk.CTkLabel]] = []
        for idx in range(3):
            row_f = ctk.CTkFrame(cand_card, fg_color="transparent")
            row_f.grid(row=idx + 1, column=0, sticky="ew", padx=12, pady=2)
            row_f.grid_columnconfigure(0, weight=1)
            lbl_l = ctk.CTkLabel(row_f, text="—", font=self.font_body, text_color=TEXT_PRIMARY, anchor="w")
            lbl_l.grid(row=0, column=0, sticky="w")
            lbl_r = ctk.CTkLabel(row_f, text="", font=self.font_body, text_color=TEXT_SECONDARY, anchor="e")
            lbl_r.grid(row=0, column=1, sticky="e")
            self.cand_rows.append((lbl_l, lbl_r))

        self.margin_lbl = ctk.CTkLabel(
            cand_card,
            text="Margin: —",
            font=self.font_body,
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self.margin_lbl.grid(row=4, column=0, sticky="w", padx=12, pady=(6, 12))

        # 2c. Mode & Calibration Card
        ctrl_card = ctk.CTkFrame(
            right,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        ctrl_card.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        ctrl_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            ctrl_card,
            text=_spaced("MODE & CALIBRATION"),
            font=self.font_section,
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        self.mode_menu = ctk.CTkOptionMenu(
            ctrl_card,
            variable=self.recog_mode,
            values=["Static Letters & Numbers", "Auto (Static + ONNX)", "Dynamic Words (ONNX)"],
            command=self._on_mode_change,
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            button_color=BORDER_CARD,
            button_hover_color=BORDER_CARD,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
            dropdown_hover_color=SURFACE_SUBTLE,
            height=30,
        )
        self.mode_menu.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))

        calib_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        calib_row.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))
        calib_row.grid_columnconfigure(0, weight=1)

        self.calib_menu = ctk.CTkOptionMenu(
            calib_row,
            variable=self.calib_sign_choice,
            values=["31: ا (alif)"],
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            button_color=BORDER_CARD,
            button_hover_color=BORDER_CARD,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
            dropdown_hover_color=SURFACE_SUBTLE,
            height=30,
        )
        self.calib_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.btn_record = ctk.CTkButton(
            calib_row,
            text="Record",
            image=self.icons["record"],
            compound="left",
            command=self.start_calibration,
            font=self.font_body_bold,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            text_color=ACCENT_RED,
            border_width=1,
            border_color=ACCENT_RED,
            width=84,
            height=30,
        )
        self.btn_record.grid(row=0, column=1, padx=(0, 6))

        self.btn_dataset = ctk.CTkButton(
            calib_row,
            text="",
            image=self.icons["database"],
            command=self.show_dataset_window,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            border_width=1,
            border_color=BORDER_CARD,
            width=34,
            height=30,
        )
        self.btn_dataset.grid(row=0, column=2)

        # 2d. Transcript Card
        trans_card = ctk.CTkFrame(
            right,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        trans_card.grid(row=3, column=0, sticky="nsew")
        trans_card.grid_columnconfigure(0, weight=1)
        trans_card.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            trans_card,
            text=_spaced("TRANSCRIPT"),
            font=self.font_section,
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(12, 6))

        trans_btns = ctk.CTkFrame(trans_card, fg_color="transparent")
        trans_btns.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        trans_btns.grid_columnconfigure(0, weight=1)

        self.voice_menu = ctk.CTkOptionMenu(
            trans_btns,
            variable=self.voice_choice,
            values=list(EGYPTIAN_VOICES.keys()),
            command=self._on_voice_change,
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            button_color=BORDER_CARD,
            button_hover_color=BORDER_CARD,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
            dropdown_hover_color=SURFACE_SUBTLE,
            height=30,
        )
        self.voice_menu.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            trans_btns,
            text="Speak",
            image=self.icons["volume_btn"],
            compound="left",
            command=self.speak_sentence,
            font=self.font_body,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=BORDER_CARD,
            width=76,
            height=30,
        ).grid(row=0, column=1, padx=(0, 6))

        ctk.CTkButton(
            trans_btns,
            text="Clear",
            image=self.icons["trash"],
            compound="left",
            command=self.clear_transcript,
            font=self.font_body,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=BORDER_CARD,
            width=72,
            height=30,
        ).grid(row=0, column=2)

        self.transcript_box = ctk.CTkTextbox(
            trans_card,
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=8,
            wrap="word",
            height=84,
        )
        self.transcript_box.grid(row=2, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.transcript_box._textbox.tag_configure("rtl", justify="right")
        self.transcript_box.configure(state="disabled")

        # 3. Bottom Toolbar Row
        toolbar = ctk.CTkFrame(
            self.root,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        toolbar.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 12))
        toolbar.grid_columnconfigure(1, weight=1)

        # Left: Camera control + Cam selector
        cam_ctrl = ctk.CTkFrame(toolbar, fg_color="transparent")
        cam_ctrl.grid(row=0, column=0, sticky="w", padx=12, pady=10)

        self.btn_toggle = ctk.CTkButton(
            cam_ctrl,
            text="Stop Camera",
            image=self.icons["video_off"],
            compound="left",
            command=self.toggle_camera,
            font=self.font_body_bold,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            text_color=ACCENT_RED,
            border_width=1,
            border_color=ACCENT_RED,
            height=32,
        )
        self.btn_toggle.pack(side="left", padx=(0, 12))

        ctk.CTkLabel(
            cam_ctrl, text="Cam", font=self.font_body, text_color=TEXT_SECONDARY
        ).pack(side="left", padx=(0, 6))
        self.cam_menu = ctk.CTkOptionMenu(
            cam_ctrl,
            variable=self.camera_idx,
            values=["0", "1", "2", "3", "4"],
            command=lambda _v: self._restart_camera(),
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            button_color=BORDER_CARD,
            button_hover_color=BORDER_CARD,
            text_color=TEXT_PRIMARY,
            dropdown_fg_color=BG_CARD,
            dropdown_text_color=TEXT_PRIMARY,
            width=60,
            height=30,
        )
        self.cam_menu.pack(side="left")

        # Right: Five toggles with icons
        toggles = ctk.CTkFrame(toolbar, fg_color="transparent")
        toggles.grid(row=0, column=1, sticky="e", padx=12, pady=10)

        self._add_icon_toggle(toggles, "Face Mesh", self.icons["face"], self.show_face)
        self._add_icon_toggle(toggles, "Hands", self.icons["hand"], self.show_hands)
        self._add_icon_toggle(toggles, "Pose", self.icons["pose"], self.show_pose)
        self._add_icon_toggle(toggles, "Mirror", self.icons["mirror"], self.mirror_cam)
        self._add_icon_toggle(
            toggles,
            "Voice (ar-EG)",
            self.icons["volume"],
            self.voice_enabled,
            command=self._on_voice_toggle,
        )

    def _add_icon_toggle(
        self,
        parent: ctk.CTkFrame,
        label: str,
        icon: ctk.CTkImage,
        var: tk.BooleanVar,
        command=None,
    ) -> None:
        wrap = ctk.CTkFrame(parent, fg_color="transparent")
        wrap.pack(side="left", padx=(12, 0))
        ctk.CTkLabel(wrap, text="", image=icon).pack(side="left", padx=(0, 4))
        sw = ctk.CTkSwitch(
            wrap,
            text=label,
            variable=var,
            command=command,
            font=self.font_body,
            text_color=TEXT_PRIMARY,
            fg_color=BORDER_CARD,
            progress_color=ACCENT_RED,
            button_color=BG_CARD,
            button_hover_color=SURFACE_SUBTLE,
            switch_width=34,
            switch_height=18,
        )
        sw.pack(side="left")

    # -----------------------------------------------------------------------
    # Model Loading & State Helpers (unchanged AI logic)
    # -----------------------------------------------------------------------
    def _load_models(self) -> None:
        self.tts = EgyptianTTS()
        self.tts.warm_cache_async(list(ALL_STATIC_LABELS))
        self.extractor = LandmarkExtractor(num_hands=2)
        self.classifier = SignClassifier()
        self.hog_classifier = HOGSignClassifier()
        self.stabilizer = DecisionStabilizer(
            window_size=10,
            commit_votes=7,
            min_margin=0.10,
            switch_streak=5,
        )
        self.decoder = SignDecoder(
            classify_fn=lambda seq: self.classifier.classify(seq, k=5),
            on_live=self._on_live_guesses,
            on_commit=self._on_commit_guess,
            static_fn=lambda: list(self._latest_hog_guesses),
        )
        self.decoder.mode = "hog"
        self._latest_guesses: list[Guess] = []
        self._refresh_calib_options()
        self._update_model_banner()

    def _update_model_banner(self) -> None:
        if self.hog_classifier.is_bootstrap:
            self.model_chip.configure(border_color=ACCENT_RED, fg_color=BG_CARD)
            self.model_chip_lbl.configure(
                text="Bootstrap mode · hand-written defaults (not trained)",
                text_color=ACCENT_RED,
            )
        else:
            hog_tag = " + HOG" if self.hog_classifier.use_hog else ""
            self.model_chip.configure(border_color=BORDER_CARD, fg_color=BG_CARD)
            self.model_chip_lbl.configure(
                text=f"{self.hog_classifier.model_label} · {self.hog_classifier.model_type.upper()}{hog_tag}",
                text_color=TEXT_SECONDARY,
            )

    def _refresh_calib_options(self) -> None:
        items: list[str] = []
        for sid, item in sorted(self.classifier.signs.items()):
            cat = item.get("cat", "")
            if cat in ("letters", "numbers"):
                items.append(f"{sid}: {item['ar']} ({item['en']})")
        if items:
            self.calib_menu.configure(values=items)
            if self.calib_sign_choice.get() not in items:
                alif = next((x for x in items if x.startswith("31:")), items[0])
                self.calib_sign_choice.set(alif)

    def _on_mode_change(self, choice: str) -> None:
        if "Static" in choice:
            self.decoder.mode = "hog"
        elif "Dynamic" in choice:
            self.decoder.mode = "onnx"
        else:
            self.decoder.mode = "auto"
        self.stabilizer.reset()
        self.decoder.reset()

    def start_calibration(self) -> None:
        choice = self.calib_sign_choice.get()
        if ":" not in choice:
            return
        sid = int(choice.split(":", 1)[0].strip())
        ar, en = self.classifier.label(sid)
        with self._calib_lock:
            self._calib_target = (sid, ar, en)
            self._calib_hog.clear()
            self._calib_geom.clear()
        self.btn_record.configure(text="Recording...", fg_color=ACCENT_RED, text_color="#FFFFFF")

    def show_dataset_window(self) -> None:
        win = ctk.CTkToplevel(self.root)
        win.title("Active Sign Dataset")
        win.geometry("480x520")
        win.configure(fg_color=BG_BASE)

        card = ctk.CTkFrame(
            win, fg_color=BG_CARD, border_width=1, border_color=BORDER_CARD, corner_radius=12
        )
        card.pack(fill="both", expand=True, padx=12, pady=12)

        ctk.CTkLabel(
            card,
            text=_spaced("ACTIVE SIGNS IN CLASSIFIER"),
            font=self.font_section,
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w", padx=12, pady=(12, 6))

        txt = ctk.CTkTextbox(
            card,
            font=self.font_body,
            fg_color=SURFACE_SUBTLE,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=BORDER_CARD,
        )
        txt.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        rows = self.hog_classifier.active_signs_summary()
        txt.insert("end", f"Active static classes: {len(rows)}\n")
        txt.insert("end", f"Plus 502 dynamic signs in karsl502.onnx\n")
        txt.insert("end", "-" * 40 + "\n")
        for sid, ar, en, _can_n, cust_n in rows:
            tag = f" [custom:{cust_n}]" if cust_n else ""
            txt.insert("end", f"{sid:>3} | {ar:<6} | {en:<14}{tag}\n")
        txt.configure(state="disabled")

        def _reset() -> None:
            self.hog_classifier.reset_custom_samples()
            win.destroy()

        ctk.CTkButton(
            card,
            text="Reset Custom Samples",
            command=_reset,
            font=self.font_body_bold,
            fg_color=BG_CARD,
            hover_color=SURFACE_SUBTLE,
            text_color=ACCENT_RED,
            border_width=1,
            border_color=ACCENT_RED,
        ).pack(pady=(0, 12))

    def _on_live_guesses(self, guesses: list[Guess]) -> None:
        self._latest_guesses = guesses

    def _on_commit_guess(self, guess: Guess) -> None:
        self.transcript_words.append(guess.ar)
        self.tts.speak(guess.ar)
        self.root.after(0, self._refresh_transcript)

    def _on_voice_toggle(self) -> None:
        self.tts.enabled = self.voice_enabled.get()

    def _on_voice_change(self, _val=None) -> None:
        self.tts.set_voice(self.voice_choice.get())
        self.tts.warm_cache_async(list(ALL_STATIC_LABELS))

    def speak_sentence(self) -> None:
        if self.transcript_words:
            self.tts.speak(" ".join(self.transcript_words), adapt_egyptian=False)

    def _refresh_transcript(self) -> None:
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        self.transcript_box.insert("1.0", " ".join(self.transcript_words), "rtl")
        self.transcript_box.configure(state="disabled")

    def clear_transcript(self) -> None:
        self.transcript_words.clear()
        self.stabilizer.reset()
        self.decoder.reset()
        self._refresh_transcript()

    def toggle_camera(self) -> None:
        if self._running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self.btn_toggle.configure(
            text="Stop Camera",
            image=self.icons["video_off"],
            fg_color=BG_CARD,
            text_color=ACCENT_RED,
            border_color=ACCENT_RED,
        )
        self._worker = threading.Thread(target=self._camera_loop, daemon=True)
        self._worker.start()

    def stop_camera(self) -> None:
        self._running = False
        self._stop_event.set()
        self.btn_toggle.configure(
            text="Start Camera",
            image=self.icons["video"],
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOVER,
            text_color="#FFFFFF",
            border_color=ACCENT_RED,
        )

    def _restart_camera(self) -> None:
        if self._running:
            self.stop_camera()
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=1.5)
            self.start_camera()

    def _camera_loop(self) -> None:
        cam_id = int(self.camera_idx.get())
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_id)

        if not cap.isOpened():
            self._push_ui(
                {
                    "error": (
                        f"Cannot open camera {cam_id}.\n"
                        "Make sure no other app is using it, or select another Cam index."
                    )
                }
            )
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        prev_t = time.perf_counter()
        fps = 0.0
        frame_idx = 0

        try:
            while not self._stop_event.is_set():
                ok, frame_bgr = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue

                frame_idx += 1
                mode_now = self.decoder.mode
                need_pose = mode_now != "hog" and (frame_idx % 2 == 0 or self.show_pose.get())
                need_face = (mode_now != "hog" and frame_idx % 2 == 0) or self.show_face.get()

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                raw = self.extractor.detect(
                    frame_rgb,
                    detect_pose=need_pose,
                    detect_face=need_face,
                    max_width=480,
                )

                has_hand = len(raw["hands"]) > 0
                is_static = False
                if has_hand:
                    primary_hand = raw["hands"][0]
                    wrist = primary_hand["lms"][0]
                    if self._prev_wrist is not None:
                        spd = float(
                            np.hypot(
                                wrist[0] - self._prev_wrist[0],
                                wrist[1] - self._prev_wrist[1],
                            )
                        )
                        self._hand_speed = 0.6 * self._hand_speed + 0.4 * spd
                    self._prev_wrist = (wrist[0], wrist[1])
                    is_static = (len(raw["hands"]) >= 2) or (self._hand_speed < 0.035)

                    with self._calib_lock:
                        target = self._calib_target
                    if target is not None:
                        hv = extract_hand_hog(
                            frame_bgr, primary_hand["lms"], label=primary_hand["label"]
                        )
                        gv = extract_hand_geometry(
                            primary_hand["lms"], label=primary_hand["label"]
                        )
                        if hv is not None:
                            done_target = None
                            with self._calib_lock:
                                if self._calib_target is not None:
                                    self._calib_hog.append(hv)
                                    self._calib_geom.append(gv)
                                    if len(self._calib_hog) >= self._calib_needed:
                                        done_target = (
                                            self._calib_target,
                                            list(self._calib_hog),
                                            list(self._calib_geom),
                                        )
                                        self._calib_target = None
                                        self._calib_hog.clear()
                                        self._calib_geom.clear()
                            if done_target is not None:
                                (sid, ar, en), h_list, g_list = done_target
                                self.hog_classifier.add_samples(sid, ar, en, h_list, g_list)
                                self.root.after(
                                    0,
                                    lambda: self.btn_record.configure(
                                        text="Record",
                                        fg_color=BG_CARD,
                                        text_color=ACCENT_RED,
                                    ),
                                )

                    hog_matches = self.hog_classifier.classify_frame(frame_bgr, raw, top_k=5)
                    stab_state = self.stabilizer.update(hog_matches)
                    if (
                        self.decoder.mode == "hog"
                        and stab_state.just_committed
                        and stab_state.committed is not None
                    ):
                        c = stab_state.committed
                        self._on_commit_guess(Guess(id=c.id, p=c.p, ar=c.ar, en=c.en))
                    self._latest_hog_guesses = [
                        Guess(id=m.id, p=m.p, ar=m.ar, en=m.en) for m in hog_matches
                    ]
                else:
                    self._prev_wrist = None
                    self._hand_speed = 0.0
                    self._latest_hog_guesses = []
                    stab_state = self.stabilizer.update([])

                feat = extract_features(raw)
                t_ms = time.perf_counter() * 1000.0
                if self.decoder.mode != "hog":
                    self.decoder.push(t_ms, feat, has_hand, is_static=is_static)

                draw_landmarks(
                    frame_bgr,
                    raw,
                    show_face=self.show_face.get(),
                    show_hands=self.show_hands.get(),
                    show_pose=self.show_pose.get(),
                )

                if self.mirror_cam.get():
                    frame_bgr = cv2.flip(frame_bgr, 1)

                now = time.perf_counter()
                dt = max(now - prev_t, 1e-6)
                fps = 0.85 * fps + 0.15 * (1.0 / dt)
                prev_t = now

                face_count = len(raw["face"]) if raw["face"] else 0
                hand_count = len(raw["hands"])
                pose_ok = "OK" if raw["pose"] else "—"

                disp_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                self._push_ui(
                    {
                        "image": disp_rgb,
                        "face_count": face_count,
                        "hand_count": hand_count,
                        "pose_ok": pose_ok,
                        "fps": fps,
                        "guesses": list(self._latest_guesses),
                        "stab_state": stab_state,
                    }
                )
        except Exception as exc:
            self._push_ui({"error": f"Camera error: {exc}"})
        finally:
            cap.release()

    def _push_ui(self, payload: dict) -> None:
        try:
            if self._ui_queue.full():
                self._ui_queue.get_nowait()
            self._ui_queue.put_nowait(payload)
        except queue.Empty:
            pass

    def _poll_ui_queue(self) -> None:
        try:
            while True:
                data = self._ui_queue.get_nowait()
                if "error" in data:
                    self.video_label.configure(image=None, text=data["error"], text_color=TEXT_SECONDARY)
                    self.empty_hand_pill.place_forget()
                    self.stop_camera()
                    continue

                pil_img = Image.fromarray(data["image"])
                lw = max(self.video_label.winfo_width() - 8, 480)
                lh = max(self.video_label.winfo_height() - 8, 360)
                scale = min(lw / pil_img.width, lh / pil_img.height)
                new_w = max(1, int(round(pil_img.width * scale)))
                new_h = max(1, int(round(pil_img.height * scale)))
                pil_img = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
                ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
                self._video_ctk_img = ctk_img
                self.video_label.configure(image=ctk_img, text="")

                self.telemetry_lbl.configure(
                    text=(
                        f"Face: {data['face_count']} pts · "
                        f"Hands: {data['hand_count']} · "
                        f"Pose: {data['pose_ok']} · "
                        f"FPS: {data['fps']:.1f}"
                    )
                )

                stab_state: StabilizerState | None = data.get("stab_state")
                if self.decoder.mode == "hog" and stab_state is not None:
                    self._render_static_state(stab_state)
                else:
                    self._render_dynamic_state(data.get("guesses", []), data["hand_count"] > 0)
        except queue.Empty:
            pass

        interval = 25 if (not self._stop_event.is_set() or self._running) else 100
        self.root.after(interval, self._poll_ui_queue)

    def _render_static_state(self, stab_state: StabilizerState) -> None:
        if not stab_state.hand_present:
            self.empty_hand_pill.place(relx=0.5, rely=0.88, anchor="center")
            self.live_ar_lbl.configure(
                text="Raise a hand to begin",
                font=self.font_body,
                text_color=TEXT_SECONDARY,
            )
            self.live_sub_lbl.configure(text="Waiting for hand landmarks")
            for idx, (lbl_l, lbl_r) in enumerate(self.cand_rows):
                lbl_l.configure(
                    text="No candidates yet" if idx == 0 else "",
                    text_color=TEXT_SECONDARY,
                )
                lbl_r.configure(text="")
            self.margin_lbl.configure(text="Margin: —")
            return

        self.empty_hand_pill.place_forget()

        if stab_state.committed is not None:
            c = stab_state.committed
            self.live_ar_lbl.configure(
                text=c.ar,
                font=self.font_letter,
                text_color=ACCENT_RED,
            )
            self.live_sub_lbl.configure(
                text=f"{c.en} · {c.p * 100:.1f}% · margin {stab_state.margin * 100:.1f}%"
            )
        else:
            lead = stab_state.top3[0] if stab_state.top3 else None
            lead_txt = f"{lead.ar} ({lead.en}) · {lead.p * 100:.1f}%" if lead else "Detecting..."
            self.live_ar_lbl.configure(
                text=lead_txt,
                font=self.font_body_bold,
                text_color=TEXT_PRIMARY,
            )
            self.live_sub_lbl.configure(
                text=f"Stabilizing · margin {stab_state.margin * 100:.1f}%"
            )

        for idx, (lbl_l, lbl_r) in enumerate(self.cand_rows):
            if idx < len(stab_state.top3):
                m = stab_state.top3[idx]
                lbl_l.configure(text=f"{idx + 1}.  {m.ar}  —  {m.en}", text_color=TEXT_PRIMARY)
                lbl_r.configure(text=f"{m.p * 100:.1f}%")
            else:
                lbl_l.configure(text="", text_color=TEXT_SECONDARY)
                lbl_r.configure(text="")
        self.margin_lbl.configure(text=f"Top-2 margin: {stab_state.margin * 100:.1f}%")

    def _render_dynamic_state(self, guesses: list[Guess], hand_present: bool) -> None:
        if not hand_present:
            self.empty_hand_pill.place(relx=0.5, rely=0.88, anchor="center")
        else:
            self.empty_hand_pill.place_forget()

        if guesses:
            top = guesses[0]
            self.live_ar_lbl.configure(text=top.ar, font=self.font_letter, text_color=ACCENT_RED)
            self.live_sub_lbl.configure(text=f"{top.en} · {top.p * 100:.1f}%")
            for idx, (lbl_l, lbl_r) in enumerate(self.cand_rows):
                if idx < len(guesses):
                    g = guesses[idx]
                    lbl_l.configure(text=f"{idx + 1}.  {g.ar}  —  {g.en}", text_color=TEXT_PRIMARY)
                    lbl_r.configure(text=f"{g.p * 100:.1f}%")
                else:
                    lbl_l.configure(text="", text_color=TEXT_SECONDARY)
                    lbl_r.configure(text="")
            margin = (guesses[0].p - guesses[1].p) if len(guesses) > 1 else guesses[0].p
            self.margin_lbl.configure(text=f"Top-2 margin: {margin * 100:.1f}%")
        else:
            self.live_ar_lbl.configure(
                text="Raise a hand to begin", font=self.font_body, text_color=TEXT_SECONDARY
            )
            self.live_sub_lbl.configure(text="Waiting for hand landmarks")

    def on_close(self) -> None:
        self._stop_event.set()
        if hasattr(self, "tts"):
            self.tts.close()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Signova Desktop App")
    parser.add_argument(
        "--warm-tts",
        action="store_true",
        help="Pre-synthesize all 40 static letter/number labels into .tts_cache and exit.",
    )
    args = parser.parse_args()

    if args.warm_tts:
        tts = EgyptianTTS()
        written, elapsed = tts.warm_cache(list(ALL_STATIC_LABELS))
        print(f"Warmed TTS cache: wrote {written} new files in {elapsed:.2f}s")
        tts.close()
        return

    ctk.set_appearance_mode("light")
    root = ctk.CTk()
    SignovaApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
