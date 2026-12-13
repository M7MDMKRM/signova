"""Egyptian Colloquial Arabic (ar-EG) Text-to-Speech module for Signova.

Uses Microsoft Edge Neural Egyptian Arabic voices (ar-EG-SalmaNeural / ar-EG-ShakirNeural)
with local MP3 caching and an offline pyttsx3 fallback, running on a non-blocking
background worker thread.
"""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import queue
import re
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, ".tts_cache")

EGYPTIAN_VOICES = {
    "Salma (ar-EG)": "ar-EG-SalmaNeural",
    "Shakir (ar-EG)": "ar-EG-ShakirNeural",
}

# Map formal KArSL Arabic labels to natural Egyptian colloquial Arabic when appropriate.
COLLOQUIAL_MAP = {
    "أهلا وسهلاً": "أهلاً وسهلاً بيك",
    "السلام عليكم": "السلام عليكم",
    "شكراً": "شكراً ليك",
    "يقفل ( يغلق )": "بيقفل",
    "يفتح": "بيفتح",
    "يأكل": "بياكل",
    "يشرب": "بيشرب",
    "ينام": "بينام",
    "يستيقظ": "بيصحى",
    "يسمع": "بيسمع",
    "يسكت": "بيسكت",
    "يمشي": "بيمشي",
    "يحب": "بيحب",
    "يكره": "بيكره",
    "يفكر": "بيفكر",
    "يساعد": "بيساعد",
    "يقف": "بيقف",
    "يدخل": "بيدخل",
    "جيد": "كويس",
    "سيء": "وحش",
    "جميل": "حلو",
    "قبيح": "وحش",
    "كثير": "كتير",
    "قليل": "شوية",
    "الآن": "دلوقتي",
    "غداً": "بكره",
    "أمس": "امبارح",
    "هاتف ( تلفون)": "تليفون",
    "دورة مياه (حمام)": "حمام",
    "طاولة": "ترابيزة",
    "حقيبة سفر": "شنطة سفر",
    "معلم / مدرس": "مدرس",
    "طبيب": "دكتور",
    "ممرضة": "ممرضة",
    "صديق": "صاحبي",
    "بيت": "بيت",
    "أب": "بابا",
    "أم": "ماما",
    "أخ": "أخويا",
    "أخت": "أختي",
    "طفل": "طفل",
    "رجل": "راجل",
    "شاب": "شاب",
    "بنت": "بنت",
    "سعيد (مسرور)": "مبسوط",
    "حزين": "زعلان",
    "خائف": "خايف",
    "تعب": "تعبان",
    "صداع": "صداع",
    "ألم": "وجع",
    "مريض / مرض": "تعبان",
    "دواء": "دوا",
    "مستشفى": "مستشفى",
    "صيدلية": "صيدلية",
    # Arabic Alphabet letters spoken clearly by name
    "ا": "ألف",
    "أ": "ألف",
    "إ": "ألف",
    "آ": "ألف",
    "ب": "باء",
    "ت": "تاء",
    "ث": "ثاء",
    "ج": "جيم",
    "ح": "حاء",
    "خ": "خاء",
    "د": "دال",
    "ذ": "ذال",
    "ر": "راء",
    "ز": "زاي",
    "س": "سين",
    "ش": "شين",
    "ص": "صاد",
    "ض": "ضاد",
    "ط": "طاء",
    "ظ": "ظاء",
    "ع": "عين",
    "غ": "غين",
    "ف": "فاء",
    "ق": "قاف",
    "ك": "كاف",
    "ل": "لام",
    "م": "ميم",
    "ن": "نون",
    "ه": "هاء",
    "و": "واو",
    "ي": "ياء",
    "لا": "لام ألف",
}


def to_egyptian_speech(text: str) -> str:
    """Clean KArSL label and adapt to natural Egyptian colloquial Arabic."""
    raw = text.strip()
    if not raw:
        return ""
    if raw in COLLOQUIAL_MAP:
        return COLLOQUIAL_MAP[raw]

    # Strip Latin characters and parenthetical hints, take primary option before '/'.
    cleaned = re.sub(r"[A-Za-z]+", "", raw)
    cleaned = re.sub(r"\([^)]*\)", "", cleaned)
    if "/" in cleaned:
        cleaned = cleaned.split("/", 1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -،")
    return COLLOQUIAL_MAP.get(cleaned, cleaned) or raw


def _play_mp3_windows(path: str) -> None:
    """Play an MP3 file synchronously using Windows MCI (winmm.dll)."""
    winmm = ctypes.windll.winmm
    alias = f"signova_{int(time.time() * 1000)}_{threading.get_ident()}"
    buf = ctypes.create_unicode_buffer(256)

    def mci(cmd: str) -> int:
        return winmm.mciSendStringW(cmd, buf, len(buf), 0)

    if mci(f'open "{path}" type mpegvideo alias {alias}') != 0:
        raise RuntimeError("MCI failed to open audio")
    try:
        mci(f"play {alias} wait")
    finally:
        mci(f"close {alias}")


class EgyptianTTS:
    """Non-blocking Egyptian Arabic TTS player with caching and offline fallback."""

    def __init__(self, voice_name: str = "ar-EG-SalmaNeural"):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.voice_name = voice_name
        self.enabled = True
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def set_voice(self, voice_label_or_id: str) -> None:
        self.voice_name = EGYPTIAN_VOICES.get(voice_label_or_id, voice_label_or_id)

    def speak(self, text: str, adapt_egyptian: bool = True) -> None:
        if not self.enabled:
            return
        spoken = to_egyptian_speech(text) if adapt_egyptian else text.strip()
        if not spoken:
            return
        try:
            if self._queue.full():
                self._queue.get_nowait()
            self._queue.put_nowait(spoken)
        except queue.Empty:
            pass

    def _cache_path(self, text: str, voice: str) -> str:
        key = hashlib.sha256(f"{voice}:{text}".encode("utf-8")).hexdigest()[:24]
        return os.path.join(CACHE_DIR, f"{key}.mp3")

    def _synthesize_edge(self, text: str, voice: str, out_path: str) -> None:
        import edge_tts

        async def _run() -> None:
            comm = edge_tts.Communicate(text, voice)
            await comm.save(out_path)

        asyncio.run(_run())

    def _speak_offline(self, text: str) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        for v in engine.getProperty("voices"):
            if "ar" in str(v.id).lower() or "hoda" in str(v.name).lower():
                engine.setProperty("voice", v.id)
                break
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if text is None:
                break
            if not self.enabled:
                continue

            voice = self.voice_name
            mp3_path = self._cache_path(text, voice)
            try:
                if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
                    self._synthesize_edge(text, voice, mp3_path)
                _play_mp3_windows(mp3_path)
            except Exception:
                try:
                    self._speak_offline(text)
                except Exception:
                    pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
