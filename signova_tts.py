"""Egyptian Colloquial Arabic (ar-EG) Text-to-Speech module for Signova.

Uses Microsoft Edge Neural Egyptian Arabic voices (ar-EG-SalmaNeural / ar-EG-ShakirNeural)
with local MP3 caching (keyed by voice + text), pre-warming, non-blocking async MCI
playback, and an offline pyttsx3 fallback.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import hashlib
import itertools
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

# All 40 static classes: 30 Arabic letters + 10 digits (0-9)
ALL_STATIC_LABELS: tuple[str, ...] = (
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
    "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
    "ق", "ك", "ل", "م", "ن", "ه", "و", "ي", "لا", "ة",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
)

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
    "ة": "تاء مربوطة",
}

_ALIAS_COUNTER = itertools.count(1)
_ALIAS_LOCK = threading.Lock()


def to_egyptian_speech(text: str) -> str:
    """Clean KArSL label and adapt to natural Egyptian colloquial Arabic."""
    raw = text.strip()
    if not raw:
        return ""
    if raw in COLLOQUIAL_MAP:
        return COLLOQUIAL_MAP[raw]

    cleaned = re.sub(r"[A-Za-z]+", "", raw)
    cleaned = re.sub(r"\([^)]*\)", "", cleaned)
    if "/" in cleaned:
        cleaned = cleaned.split("/", 1)[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -،")
    return COLLOQUIAL_MAP.get(cleaned, cleaned) or raw


def _mci_send(cmd: str) -> tuple[int, str]:
    buf = ctypes.create_unicode_buffer(256)
    rc = ctypes.windll.winmm.mciSendStringW(cmd, buf, len(buf), 0)
    return rc, buf.value


def _play_mp3_async(path: str) -> str:
    """Open and start playing an MP3 asynchronously via Windows MCI; returns the unique alias."""
    with _ALIAS_LOCK:
        alias = f"signova_{os.getpid()}_{next(_ALIAS_COUNTER)}"
    rc, _ = _mci_send(f'open "{path}" type mpegvideo alias {alias}')
    if rc != 0:
        raise RuntimeError(f"MCI failed to open audio: {path}")
    rc, _ = _mci_send(f"play {alias}")
    if rc != 0:
        _mci_send(f"close {alias}")
        raise RuntimeError(f"MCI failed to play audio: {path}")
    return alias


class EgyptianTTS:
    """Non-blocking Egyptian Arabic TTS player with cache warming and offline fallback."""

    def __init__(self, voice_name: str = "ar-EG-SalmaNeural"):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.voice_name = voice_name
        self.enabled = True
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._active_aliases: list[str] = []
        self._alias_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._warm_thread: threading.Thread | None = None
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

        tmp_path = f"{out_path}.{threading.get_ident()}.tmp"
        try:
            async def _run() -> None:
                comm = edge_tts.Communicate(text, voice)
                await comm.save(tmp_path)

            asyncio.run(_run())
            if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
                raise RuntimeError("Edge TTS produced empty audio file")
            os.replace(tmp_path, out_path)
        except Exception:
            for p in (tmp_path, out_path):
                if os.path.exists(p) and (p == tmp_path or os.path.getsize(p) == 0):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            raise

    def _ensure_cached(self, spoken: str, voice: str) -> tuple[str, bool]:
        """Return (mp3_path, was_synthesized_now). Removes any zero-byte cached file first."""
        mp3_path = self._cache_path(spoken, voice)
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) == 0:
            try:
                os.remove(mp3_path)
            except OSError:
                pass
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
            return mp3_path, False

        with self._synth_lock:
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
                return mp3_path, False
            self._synthesize_edge(spoken, voice, mp3_path)
            return mp3_path, True

    def warm_cache(
        self,
        texts: list[str],
        adapt_egyptian: bool = True,
        voice: str | None = None,
    ) -> tuple[int, float]:
        """Pre-synthesize all labels into .tts_cache without playing them."""
        t0 = time.perf_counter()
        target_voice = voice or self.voice_name
        written = 0
        seen: set[str] = set()

        for raw in texts:
            if self._stop.is_set():
                break
            spoken = to_egyptian_speech(raw) if adapt_egyptian else raw.strip()
            if not spoken or spoken in seen:
                continue
            seen.add(spoken)
            try:
                _, created = self._ensure_cached(spoken, target_voice)
                if created:
                    written += 1
            except Exception:
                continue

        elapsed = time.perf_counter() - t0
        return written, elapsed

    def warm_cache_async(
        self,
        texts: list[str],
        adapt_egyptian: bool = True,
        voice: str | None = None,
    ) -> None:
        """Warm the TTS cache on a background daemon thread."""
        self._warm_thread = threading.Thread(
            target=self.warm_cache,
            args=(list(texts), adapt_egyptian, voice),
            daemon=True,
        )
        self._warm_thread.start()

    def _reap_finished_aliases(self, force_close_all: bool = False) -> None:
        with self._alias_lock:
            still_playing: list[str] = []
            for alias in self._active_aliases:
                if force_close_all:
                    _mci_send(f"stop {alias}")
                    _mci_send(f"close {alias}")
                    continue
                rc, mode = _mci_send(f"status {alias} mode")
                if rc != 0 or mode.strip().lower() != "playing":
                    _mci_send(f"close {alias}")
                else:
                    still_playing.append(alias)
            self._active_aliases = still_playing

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
            self._reap_finished_aliases()
            try:
                text = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if text is None:
                break
            if not self.enabled:
                continue

            voice = self.voice_name
            try:
                mp3_path, _ = self._ensure_cached(text, voice)
                alias = _play_mp3_async(mp3_path)
                with self._alias_lock:
                    self._active_aliases.append(alias)
            except Exception:
                try:
                    self._speak_offline(text)
                except Exception:
                    pass

        self._reap_finished_aliases(force_close_all=True)

    def close(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._reap_finished_aliases(force_close_all=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Signova Egyptian Arabic TTS utility.")
    parser.add_argument(
        "--warm-tts",
        action="store_true",
        help="Pre-synthesize all 40 static letter/number labels into .tts_cache and exit.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default="ar-EG-SalmaNeural",
        help="Voice ID or label (default: ar-EG-SalmaNeural).",
    )
    args = parser.parse_args()

    if args.warm_tts:
        tts = EgyptianTTS(voice_name=EGYPTIAN_VOICES.get(args.voice, args.voice))
        written, elapsed = tts.warm_cache(list(ALL_STATIC_LABELS))
        print(f"Warmed TTS cache: wrote {written} new files in {elapsed:.2f}s ({CACHE_DIR})")
        tts.close()


if __name__ == "__main__":
    main()
