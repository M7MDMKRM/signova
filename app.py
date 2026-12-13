"""Tkinter Desktop GUI for Signova Arabic Sign Language AI + 478-Point Face Mesh."""

from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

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
from signova_tts import EGYPTIAN_VOICES, EgyptianTTS

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)

POSE_CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))


def draw_landmarks(
    frame_bgr: np.ndarray,
    raw: dict,
    show_face: bool = True,
    show_hands: bool = True,
    show_pose: bool = True,
) -> None:
    h, w = frame_bgr.shape[:2]

    # 1. Face Mesh (478 landmarks: 468 mesh + 10 iris)
    if show_face and raw["face"]:
        face = raw["face"]
        for i, pt in enumerate(face):
            x, y = int(pt[0] * w), int(pt[1] * h)
            if 0 <= x < w and 0 <= y < h:
                # Highlight iris landmarks (468..477) in cyan, mesh (0..467) in green
                color = (255, 220, 0) if i >= 468 else (80, 235, 130)
                radius = 2 if i >= 468 else 1
                cv2.circle(frame_bgr, (x, y), radius, color, -1, lineType=cv2.LINE_AA)

    # 2. Upper-body Pose
    if show_pose and raw["pose"]:
        pose = raw["pose"]
        for a, b in POSE_CONNECTIONS:
            pa, pb = pose[a], pose[b]
            xa, ya = int(pa[0] * w), int(pa[1] * h)
            xb, yb = int(pb[0] * w), int(pb[1] * h)
            cv2.line(frame_bgr, (xa, ya), (xb, yb), (255, 165, 60), 2, cv2.LINE_AA)
        for idx in POSE_IDX:
            px, py = int(pose[idx][0] * w), int(pose[idx][1] * h)
            cv2.circle(frame_bgr, (px, py), 4, (255, 140, 0), -1, lineType=cv2.LINE_AA)

    # 3. Hands (21 landmarks per hand)
    if show_hands and raw["hands"]:
        for hand in raw["hands"]:
            lms = hand["lms"]
            is_left = hand["label"] == "Left"
            line_col = (90, 170, 255) if is_left else (255, 110, 190)
            dot_col = (40, 210, 255) if is_left else (255, 80, 160)
            pts = [(int(p[0] * w), int(p[1] * h)) for p in lms]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame_bgr, pts[a], pts[b], line_col, 2, cv2.LINE_AA)
            for px, py in pts:
                cv2.circle(frame_bgr, (px, py), 3, dot_col, -1, lineType=cv2.LINE_AA)


class SignovaApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"Signova — {MODEL_DISPLAY_NAME}")
        self.root.geometry("1180x740")
        self.root.minsize(980, 640)
        self.root.configure(bg="#111827")

        self._running = False
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._ui_queue: queue.Queue = queue.Queue(maxsize=4)
        self._photo_ref: ImageTk.PhotoImage | None = None

        self.show_face = tk.BooleanVar(value=True)
        self.show_hands = tk.BooleanVar(value=True)
        self.show_pose = tk.BooleanVar(value=True)
        self.mirror_cam = tk.BooleanVar(value=True)
        self.voice_enabled = tk.BooleanVar(value=True)
        self.voice_choice = tk.StringVar(value="Salma (ar-EG)")
        self.camera_idx = tk.IntVar(value=0)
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

        self._build_ui()
        self._load_models()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(30, self._poll_ui_queue)
        self.start_camera()

    def _build_ui(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#111827")
        style.configure("Card.TFrame", background="#1f2937")
        style.configure(
            "TLabel", background="#111827", foreground="#f3f4f6", font=("Segoe UI", 10)
        )
        style.configure(
            "Card.TLabel",
            background="#1f2937",
            foreground="#f3f4f6",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Header.TLabel",
            background="#111827",
            foreground="#38bdf8",
            font=("Segoe UI", 15, "bold"),
        )
        style.configure(
            "TCheckbutton",
            background="#1f2937",
            foreground="#e5e7eb",
            font=("Segoe UI", 10),
        )

        # Top Bar
        top = ttk.Frame(self.root, padding=(16, 12, 16, 8))
        top.pack(fill=tk.X)

        ttk.Label(
            top, text=f"Signova — {MODEL_DISPLAY_NAME}", style="Header.TLabel"
        ).pack(side=tk.LEFT)

        self.status_lbl = ttk.Label(
            top,
            text="Loading AI models...",
            foreground="#9ca3af",
            font=("Segoe UI", 10),
        )
        self.status_lbl.pack(side=tk.RIGHT)

        self.model_banner_lbl = tk.Label(
            self.root,
            text="Checking model status...",
            bg="#1f2937",
            fg="#fbbf24",
            font=("Segoe UI", 9, "bold"),
            pady=4,
        )
        self.model_banner_lbl.pack(fill=tk.X, padx=16, pady=(0, 4))

        # Main Body
        body = ttk.Frame(self.root, padding=(16, 4, 16, 12))
        body.pack(fill=tk.BOTH, expand=True)

        # Left: Video Panel
        left = ttk.Frame(body, style="Card.TFrame", padding=10)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.video_label = tk.Label(
            left,
            bg="#030712",
            fg="#9ca3af",
            text="Starting camera...",
            font=("Segoe UI", 12),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Controls Bar under video
        ctrl = ttk.Frame(left, style="Card.TFrame", padding=(0, 10, 0, 0))
        ctrl.pack(fill=tk.X)

        self.btn_toggle = tk.Button(
            ctrl,
            text="Stop Camera",
            command=self.toggle_camera,
            bg="#ef4444",
            fg="#ffffff",
            activebackground="#dc2626",
            relief=tk.FLAT,
            padx=12,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        )
        self.btn_toggle.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Checkbutton(
            ctrl, text="Face Mesh (478 pts)", variable=self.show_face
        ).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(ctrl, text="Hands", variable=self.show_hands).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Checkbutton(ctrl, text="Pose", variable=self.show_pose).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Checkbutton(ctrl, text="Mirror", variable=self.mirror_cam).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Checkbutton(
            ctrl,
            text="Voice (ar-EG)",
            variable=self.voice_enabled,
            command=self._on_voice_toggle,
        ).pack(side=tk.LEFT, padx=6)

        ttk.Label(ctrl, text="Cam:", style="Card.TLabel").pack(side=tk.RIGHT, padx=(8, 4))
        cam_spin = ttk.Spinbox(
            ctrl,
            from_=0,
            to=4,
            width=3,
            textvariable=self.camera_idx,
            command=self._restart_camera,
        )
        cam_spin.pack(side=tk.RIGHT)

        # Right: AI Output Panel
        right = ttk.Frame(body, style="Card.TFrame", padding=14, width=350)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)

        ttk.Label(
            right,
            text="LANDMARK TELEMETRY",
            style="Card.TLabel",
            foreground="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W)

        self.telemetry_lbl = ttk.Label(
            right,
            text="Face: 0 pts | Hands: 0 | FPS: 0.0",
            style="Card.TLabel",
            foreground="#34d399",
            font=("Consolas", 10, "bold"),
        )
        self.telemetry_lbl.pack(anchor=tk.W, pady=(4, 14))

        # Live Sign Prediction
        pred_hdr = ttk.Frame(right, style="Card.TFrame")
        pred_hdr.pack(fill=tk.X)
        ttk.Label(
            pred_hdr,
            text="LIVE PREDICTION (HOG + ONNX)",
            style="Card.TLabel",
            foreground="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        mode_box = ttk.Combobox(
            pred_hdr,
            textvariable=self.recog_mode,
            values=("Static Letters & Numbers", "Auto (Static + ONNX)", "Dynamic Words (ONNX)"),
            state="readonly",
            width=22,
            font=("Segoe UI", 8),
        )
        mode_box.pack(side=tk.RIGHT)
        mode_box.bind("<<ComboboxSelected>>", self._on_mode_change)

        self.live_ar_lbl = tk.Label(
            right,
            text="—",
            bg="#111827",
            fg="#38bdf8",
            font=("Segoe UI", 24, "bold"),
            pady=10,
        )
        self.live_ar_lbl.pack(fill=tk.X, pady=(6, 2))

        self.live_en_lbl = ttk.Label(
            right,
            text="Show hands to start signing",
            style="Card.TLabel",
            foreground="#d1d5db",
            font=("Segoe UI", 10),
        )
        self.live_en_lbl.pack(anchor=tk.CENTER, pady=(0, 12))

        # Top-3 Raw Candidates
        ttk.Label(
            right,
            text="TOP-3 RAW CANDIDATES",
            style="Card.TLabel",
            foreground="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W)

        self.topk_text = tk.Text(
            right,
            height=6,
            bg="#111827",
            fg="#e5e7eb",
            relief=tk.FLAT,
            font=("Segoe UI", 10),
            padx=8,
            pady=6,
            state=tk.DISABLED,
        )
        self.topk_text.pack(fill=tk.X, pady=(6, 10))

        # HOG Calibration & Dataset Controls
        hog_hdr = ttk.Frame(right, style="Card.TFrame")
        hog_hdr.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(
            hog_hdr,
            text="HOG DATASET & CALIBRATION",
            style="Card.TLabel",
            foreground="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Button(
            hog_hdr,
            text="Dataset",
            command=self.show_dataset_window,
            bg="#374151",
            fg="#f3f4f6",
            relief=tk.FLAT,
            padx=8,
            pady=1,
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        hog_ctrl = ttk.Frame(right, style="Card.TFrame")
        hog_ctrl.pack(fill=tk.X, pady=(0, 10))
        self.calib_combo = ttk.Combobox(
            hog_ctrl,
            textvariable=self.calib_sign_choice,
            values=(),
            state="readonly",
            width=18,
            font=("Segoe UI", 8),
        )
        self.calib_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self.btn_record = tk.Button(
            hog_ctrl,
            text="Record (HOG)",
            command=self.start_calibration,
            bg="#059669",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            font=("Segoe UI", 8, "bold"),
        )
        self.btn_record.pack(side=tk.RIGHT)

        # Committed Transcript
        transcript_hdr = ttk.Frame(right, style="Card.TFrame")
        transcript_hdr.pack(fill=tk.X)
        ttk.Label(
            transcript_hdr,
            text="RECOGNIZED SENTENCE",
            style="Card.TLabel",
            foreground="#9ca3af",
            font=("Segoe UI", 9, "bold"),
        ).pack(side=tk.LEFT)

        tk.Button(
            transcript_hdr,
            text="Clear",
            command=self.clear_transcript,
            bg="#374151",
            fg="#f3f4f6",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        tk.Button(
            transcript_hdr,
            text="Speak",
            command=self.speak_sentence,
            bg="#0284c7",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            font=("Segoe UI", 8, "bold"),
        ).pack(side=tk.RIGHT, padx=(0, 6))

        voice_box = ttk.Combobox(
            transcript_hdr,
            textvariable=self.voice_choice,
            values=list(EGYPTIAN_VOICES.keys()),
            state="readonly",
            width=15,
            font=("Segoe UI", 8),
        )
        voice_box.pack(side=tk.RIGHT, padx=(0, 6))
        voice_box.bind("<<ComboboxSelected>>", self._on_voice_change)

        self.transcript_box = tk.Text(
            right,
            bg="#111827",
            fg="#f9fafb",
            relief=tk.FLAT,
            font=("Segoe UI", 13),
            padx=10,
            pady=10,
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.transcript_box.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def _load_models(self) -> None:
        self.tts = EgyptianTTS()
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
        self.status_lbl.config(
            text=f"Ready: {MODEL_DISPLAY_NAME} + Face Mesh (478 pts)",
            foreground="#34d399",
        )

    def _update_model_banner(self) -> None:
        if self.hog_classifier.is_bootstrap:
            self.model_banner_lbl.config(
                text=(
                    "BOOTSTRAP MODE: Running on hand-written default specs (not trained on real data). "
                    "Run prepare_dataset.py and train_classifier.py to train the real model."
                ),
                bg="#78350f",
                fg="#fde68a",
            )
        else:
            hog_tag = " + HOG" if self.hog_classifier.use_hog else ""
            self.model_banner_lbl.config(
                text=(
                    f"TRAINED MODEL: {self.hog_classifier.model_label} "
                    f"({self.hog_classifier.model_type.upper()}{hog_tag} | real predict_proba)"
                ),
                bg="#064e3b",
                fg="#a7f3d0",
            )

    def _refresh_calib_options(self) -> None:
        # Clean dataset: Letters, Numbers, and Expressions only
        items: list[str] = []
        for sid, item in sorted(self.classifier.signs.items()):
            cat = item.get("cat", "")
            if cat in ("letters", "numbers", "expressions", "social"):
                items.append(f"{sid}: {item['ar']} ({item['en']})")
        self.calib_combo["values"] = items
        if items and self.calib_sign_choice.get() not in items:
            alif = next((x for x in items if x.startswith("31:")), items[0])
            self.calib_sign_choice.set(alif)

    def _on_mode_change(self, _event=None) -> None:
        choice = self.recog_mode.get()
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
        self.btn_record.config(text="Recording...", bg="#d97706")
        self.status_lbl.config(
            text=f"Hold sign '{ar}' steady in front of camera...",
            foreground="#fbbf24",
        )

    def show_dataset_window(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("HOG + Geometry Sign Dataset")
        win.geometry("480x520")
        win.configure(bg="#111827")

        ttk.Label(
            win,
            text="Active Static Signs in HOG + Geometry Dataset",
            style="Header.TLabel",
            font=("Segoe UI", 12, "bold"),
        ).pack(padx=14, pady=(12, 4), anchor=tk.W)

        txt = tk.Text(
            win,
            bg="#1f2937",
            fg="#f3f4f6",
            font=("Consolas", 10),
            relief=tk.FLAT,
            padx=10,
            pady=10,
        )
        txt.pack(fill=tk.BOTH, expand=True, padx=14, pady=8)

        rows = self.hog_classifier.active_signs_summary()
        txt.insert(tk.END, f"Total active HOG signs: {len(rows)}\n")
        txt.insert(tk.END, f"Plus 502 dynamic signs in karsl502.onnx\n")
        txt.insert(tk.END, "-" * 44 + "\n")
        for sid, ar, en, can_n, cust_n in rows:
            tag = f" [custom:{cust_n}]" if cust_n else ""
            txt.insert(tk.END, f"{sid:>3} | {ar:<6} | {en:<14}{tag}\n")
        txt.config(state=tk.DISABLED)

        def _reset() -> None:
            self.hog_classifier.reset_custom_samples()
            win.destroy()
            self.status_lbl.config(
                text="Reset HOG dataset to canonical ArSL signs.",
                foreground="#34d399",
            )

        tk.Button(
            win,
            text="Reset Custom Samples",
            command=_reset,
            bg="#ef4444",
            fg="#ffffff",
            relief=tk.FLAT,
            padx=10,
            pady=5,
            font=("Segoe UI", 9, "bold"),
        ).pack(pady=(0, 12))

    def _on_live_guesses(self, guesses: list[Guess]) -> None:
        self._latest_guesses = guesses

    def _on_commit_guess(self, guess: Guess) -> None:
        self.transcript_words.append(guess.ar)
        self.tts.speak(guess.ar)
        self.root.after(0, self._refresh_transcript)

    def _on_voice_toggle(self) -> None:
        self.tts.enabled = self.voice_enabled.get()

    def _on_voice_change(self, _event=None) -> None:
        self.tts.set_voice(self.voice_choice.get())

    def speak_sentence(self) -> None:
        if self.transcript_words:
            self.tts.speak(" ".join(self.transcript_words), adapt_egyptian=False)

    def _refresh_transcript(self) -> None:
        self.transcript_box.config(state=tk.NORMAL)
        self.transcript_box.delete("1.0", tk.END)
        self.transcript_box.insert(tk.END, " ".join(self.transcript_words))
        self.transcript_box.config(state=tk.DISABLED)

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
        self.btn_toggle.config(text="Stop Camera", bg="#ef4444", activebackground="#dc2626")
        self._worker = threading.Thread(target=self._camera_loop, daemon=True)
        self._worker.start()

    def stop_camera(self) -> None:
        self._running = False
        self._stop_event.set()
        self.btn_toggle.config(text="Start Camera", bg="#10b981", activebackground="#059669")

    def _restart_camera(self) -> None:
        if self._running:
            self.stop_camera()
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=1.5)
            self.start_camera()

    def _camera_loop(self) -> None:
        cap = cv2.VideoCapture(self.camera_idx.get(), cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_idx.get())

        if not cap.isOpened():
            self._push_ui(
                {
                    "error": (
                        f"Cannot open camera {self.camera_idx.get()}.\n"
                        "Make sure no other app is using it, or try another Cam index."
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

                # Run AI detection on un-mirrored frame to match training orientation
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

                    # Handle live HOG calibration recording if active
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
                                    cnt = len(self._calib_hog)
                                    if cnt >= self._calib_needed:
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
                                    lambda a=ar: (
                                        self.btn_record.config(
                                            text="Record (HOG)", bg="#059669"
                                        ),
                                        self.status_lbl.config(
                                            text=f"Saved HOG samples for '{a}'!",
                                            foreground="#34d399",
                                        ),
                                    ),
                                )

                    hog_matches = self.hog_classifier.classify_frame(
                        frame_bgr, raw, top_k=5
                    )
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

                cv2.putText(
                    frame_bgr,
                    f"Face: {face_count} pts | Hands: {hand_count} | FPS: {fps:.1f}",
                    (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (80, 235, 130),
                    2,
                    cv2.LINE_AA,
                )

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
                    self.video_label.config(image="", text=data["error"])
                    self.btn_toggle.config(
                        text="Start Camera", bg="#10b981", activebackground="#059669"
                    )
                    continue

                img = Image.fromarray(data["image"])
                lw = max(self.video_label.winfo_width(), 320)
                lh = max(self.video_label.winfo_height(), 240)
                img.thumbnail((lw, lh), Image.Resampling.BILINEAR)
                photo = ImageTk.PhotoImage(img)
                self._photo_ref = photo
                self.video_label.config(image=photo, text="")

                self.telemetry_lbl.config(
                    text=(
                        f"Face: {data['face_count']} pts | "
                        f"Hands: {data['hand_count']} | "
                        f"Pose: {data['pose_ok']} | "
                        f"FPS: {data['fps']:.1f}"
                    )
                )

                stab_state: StabilizerState | None = data.get("stab_state")
                if self.decoder.mode == "hog" and stab_state is not None:
                    if stab_state.committed is not None:
                        c = stab_state.committed
                        self.live_ar_lbl.config(text=c.ar, fg="#38bdf8")
                        self.live_en_lbl.config(
                            text=f"{c.en}  |  prob {c.p * 100:.1f}%  |  margin {stab_state.margin * 100:.1f}%"
                        )
                    elif stab_state.hand_present:
                        self.live_ar_lbl.config(text="…", fg="#9ca3af")
                        self.live_en_lbl.config(
                            text=f"Stabilizing… (margin {stab_state.margin * 100:.1f}%)"
                        )
                    else:
                        self.live_ar_lbl.config(text="—", fg="#6b7280")
                        self.live_en_lbl.config(text="Show hand to start signing")

                    self.topk_text.config(state=tk.NORMAL)
                    self.topk_text.delete("1.0", tk.END)
                    for i, m in enumerate(stab_state.top3, 1):
                        self.topk_text.insert(
                            tk.END, f"{i}. {m.ar}  —  {m.en} ({m.p * 100:.1f}%)\n"
                        )
                    if stab_state.hand_present:
                        self.topk_text.insert(
                            tk.END, f"\nMargin (top1 - top2): {stab_state.margin * 100:.1f}%"
                        )
                    self.topk_text.config(state=tk.DISABLED)
                else:
                    guesses: list[Guess] = data["guesses"]
                    if guesses:
                        top = guesses[0]
                        self.live_ar_lbl.config(text=top.ar, fg="#38bdf8")
                        self.live_en_lbl.config(text=f"{top.en} ({top.p * 100:.1f}%)")
                        self.topk_text.config(state=tk.NORMAL)
                        self.topk_text.delete("1.0", tk.END)
                        for i, g in enumerate(guesses[:3], 1):
                            self.topk_text.insert(
                                tk.END, f"{i}. {g.ar}  —  {g.en} ({g.p * 100:.1f}%)\n"
                            )
                        self.topk_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass

        if not self._stop_event.is_set() or self._running:
            self.root.after(25, self._poll_ui_queue)
        else:
            self.root.after(100, self._poll_ui_queue)

    def on_close(self) -> None:
        self._stop_event.set()
        self._running = False
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self.tts.close()
        self.extractor.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SignovaApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
