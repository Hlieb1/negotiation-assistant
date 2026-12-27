import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .preprocessing import SAMPLE_RATE


MIN_AVG_LOGPROB = -1.0
SUBTITLE_ARTIFACTS = re.compile(r"(дякую|дякуємо|спасибі|спасибо) за (перегляд|просмотр)|субтитр|підпи(сатися|суйтесь|шіться) на канал"
                                r"|подпи(сывайтесь|шитесь) на канал|продолжение следует|далі буде", re.IGNORECASE)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"[\w']+", text.lower()))


def is_artifact(text: str, prompt: str | None = None) -> bool:
    if SUBTITLE_ARTIFACTS.search(text):
        return True
    words = normalized(text)
    return len(words.split()) >= 4 and words in normalized(prompt or "")


def add_nvidia_dll_dirs() -> None:
    nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if os.name != "nt" or not nvidia.exists():
        return
    for bin_dir in nvidia.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]


@dataclass
class Transcript:
    ts: int
    text: str
    duration_s: float
    processing_ms: float


class SpeechRecognizer:
    def __init__(self, model: str = "small", language: str = "uk", device: str = "cuda",
                 compute_type: str = "float16", beam_size: int = 1):
        add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language
        self.beam_size = beam_size

    def warm_up(self) -> None:
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), 0)

    def transcribe(self, audio: np.ndarray, ts: int, prompt: str | None = None) -> Transcript:
        started = time.perf_counter()
        segments, _ = self._model.transcribe(audio.astype(np.float32), language=self.language,
                                             beam_size=self.beam_size, condition_on_previous_text=False,
                                             vad_filter=False, initial_prompt=prompt or None)
        text = " ".join(s.text.strip() for s in segments
                        if s.no_speech_prob < 0.6 and s.avg_logprob > MIN_AVG_LOGPROB
                        and not is_artifact(s.text, prompt)).strip()
        return Transcript(ts=ts, text=text, duration_s=round(len(audio) / SAMPLE_RATE, 2),
                          processing_ms=(time.perf_counter() - started) * 1000)
