from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np
import webrtcvad

from .preprocessing import SAMPLE_RATE, frame_levels_db

START_WINDOW = 5
START_FRAMES = 3
MAX_GAP_MS = 1000


@dataclass
class Utterance:
    audio: np.ndarray
    start_ts: int
    end_ts: int


class FrameClassifier:
    def __init__(self, aggressiveness: int = 2, frame_ms: int = 30, min_rms_db: float = -55.0,
                 target_level_db: float = -20.0, max_gain_db: float = 30.0, noise_margin_db: float = 6.0,
                 history_s: float = 30.0):
        self.frame_len = SAMPLE_RATE * frame_ms // 1000
        self._vad = webrtcvad.Vad(aggressiveness)
        self.min_rms_db = min_rms_db
        self.target_level_db = target_level_db
        self.max_gain_db = max_gain_db
        self.noise_margin_db = noise_margin_db
        self._levels: deque[float] = deque(maxlen=int(history_s * 1000 / frame_ms))

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        levels = frame_levels_db(frames.reshape(-1), self.frame_len)
        self._levels.extend(levels)
        history = np.array(self._levels)
        loud = max(np.percentile(history, 95), np.percentile(levels, 95))
        gain_db = float(np.clip(self.target_level_db - loud, 0.0, self.max_gain_db))
        threshold = max(self.min_rms_db - gain_db, float(np.percentile(history, 10)) + self.noise_margin_db)
        pcm = (np.clip(frames * 10 ** (gain_db / 20), -1, 1) * 32767).astype("<i2")
        voiced = np.array([self._vad.is_speech(f.tobytes(), SAMPLE_RATE) for f in pcm], dtype=bool)
        return voiced & (levels > threshold)


class SpeechStream:
    def __init__(self, classify: Callable[[np.ndarray], np.ndarray], frame_len: int = 480, min_pause_s: float = 0.6,
                 max_utterance_s: float = 10.0, padding_s: float = 0.25, min_speech_s: float = 0.3):
        self.classify = classify
        self.frame_len = frame_len
        self.frame_ms = frame_len * 1000 / SAMPLE_RATE
        self.pause_frames = round(min_pause_s * 1000 / self.frame_ms)
        self.max_frames = round(max_utterance_s * 1000 / self.frame_ms)
        self.padding_frames = round(padding_s * 1000 / self.frame_ms)
        self.min_speech_frames = round(min_speech_s * 1000 / self.frame_ms)
        self._rest = np.zeros(0, dtype=np.float32)
        self._next_ts: float | None = None
        self._reset()

    @classmethod
    def from_settings(cls, audio, asr) -> "SpeechStream":
        classify = FrameClassifier(audio.vad_aggressiveness, audio.vad_frame_ms, audio.min_rms_db,
                                   -20.0 if audio.target_level_db is None else audio.target_level_db,
                                   audio.max_gain_db, audio.noise_margin_db)
        return cls(classify, classify.frame_len, asr.min_pause_s, asr.max_utterance_s, audio.speech_padding_s)

    def _reset(self) -> None:
        self._before: deque[np.ndarray] = deque(maxlen=self.padding_frames + START_WINDOW)
        self._recent: deque[bool] = deque(maxlen=START_WINDOW)
        self._frames: list[np.ndarray] = []
        self._active = False
        self._silence = self._speech = 0
        self._start_ts = self._end_ts = 0.0

    def feed(self, audio: np.ndarray, ts: int) -> list[Utterance]:
        if self._next_ts is not None and abs(ts - self._next_ts) > MAX_GAP_MS:
            self._rest = np.zeros(0, dtype=np.float32)
            self._reset()
        first_ts = ts - len(self._rest) * 1000 / SAMPLE_RATE
        self._next_ts = ts + len(audio) * 1000 / SAMPLE_RATE
        audio = np.concatenate([self._rest, audio.astype(np.float32)])
        count = len(audio) // self.frame_len
        self._rest = audio[count * self.frame_len:]
        if not count:
            return []
        frames = audio[:count * self.frame_len].reshape(count, self.frame_len)
        finished = []
        for i, (frame, speech) in enumerate(zip(frames, self.classify(frames))):
            utterance = self._push(frame, bool(speech), first_ts + (i + 1) * self.frame_ms)
            if utterance is not None:
                finished.append(utterance)
        return finished

    def _push(self, frame: np.ndarray, speech: bool, frame_end_ts: float) -> Utterance | None:
        if not self._active:
            self._before.append(frame)
            self._recent.append(speech)
            if sum(self._recent) < START_FRAMES:
                return None
            self._active = True
            self._frames = list(self._before)
            self._start_ts = frame_end_ts - len(self._frames) * self.frame_ms
            self._speech, self._silence, self._end_ts = sum(self._recent), 0, frame_end_ts
            return None
        self._frames.append(frame)
        if speech:
            self._speech += 1
            self._silence = 0
            self._end_ts = frame_end_ts
        else:
            self._silence += 1
        if self._silence < self.pause_frames and len(self._frames) < self.max_frames:
            return None
        extra = max(0, self._silence - self.padding_frames)
        kept = self._frames[:len(self._frames) - extra]
        utterance = Utterance(np.concatenate(kept), round(self._start_ts), round(self._end_ts))
        enough = self._speech >= self.min_speech_frames
        self._reset()
        return utterance if enough else None


class WindowBuffer:
    def __init__(self, window_s: float):
        self.size = int(window_s * SAMPLE_RATE)
        self._parts: list[np.ndarray] = []
        self._start_ts = 0
        self._next_ts: float | None = None

    def add(self, audio: np.ndarray, ts: int) -> list[tuple[np.ndarray, int]]:
        if self._next_ts is not None and abs(ts - self._next_ts) > MAX_GAP_MS:
            self._parts = []
        if not self._parts:
            self._start_ts = ts
        self._next_ts = ts + len(audio) * 1000 / SAMPLE_RATE
        self._parts.append(audio)
        joined = np.concatenate(self._parts)
        windows = []
        while len(joined) >= self.size:
            windows.append((joined[:self.size], self._start_ts))
            joined = joined[self.size:]
            self._start_ts += self.size * 1000 // SAMPLE_RATE
        self._parts = [joined] if len(joined) else []
        return windows


def normalize_level(audio: np.ndarray, target_db: float | None, max_gain_db: float, frame_len: int = 480) -> np.ndarray:
    levels = frame_levels_db(audio, frame_len)
    if target_db is None or not len(levels):
        return audio
    gain_db = float(np.clip(target_db - np.percentile(levels, 95), 0.0, max_gain_db))
    return np.clip(audio * 10 ** (gain_db / 20), -1.0, 1.0).astype(np.float32)
