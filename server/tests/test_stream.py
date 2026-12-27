import numpy as np
import pytest

from app.audio.preprocessing import SAMPLE_RATE
from app.audio.stream import FrameClassifier, SpeechStream, WindowBuffer, normalize_level

FRAME = 480


def loud(frames: np.ndarray) -> np.ndarray:
    return np.abs(frames).max(axis=1) > 0.05


def make_stream(**kwargs) -> SpeechStream:
    return SpeechStream(loud, FRAME, **kwargs)


def seconds(value: float, level: float) -> np.ndarray:
    return np.full(int(value * SAMPLE_RATE), level, dtype=np.float32)


def feed(stream: SpeechStream, audio: np.ndarray, chunk_s: float, start_ts: int = 10_000) -> list:
    size, found = int(chunk_s * SAMPLE_RATE), []
    for i in range(0, len(audio), size):
        ts = start_ts + i * 1000 // SAMPLE_RATE
        found += [(u, ts + len(audio[i:i + size]) * 1000 // SAMPLE_RATE) for u in stream.feed(audio[i:i + size], ts)]
    return found


@pytest.mark.parametrize("chunk_s", [0.1, 0.5, 2.0])
def test_phrase_boundaries_do_not_depend_on_chunk_size(chunk_s):
    audio = np.concatenate([seconds(1.0, 0), seconds(1.5, 0.2), seconds(2.5, 0)])
    [(utterance, _)] = feed(make_stream(), audio, chunk_s)
    assert utterance.end_ts == pytest.approx(12_500, abs=40)
    assert utterance.start_ts == pytest.approx(10_750, abs=100)
    assert len(utterance.audio) / SAMPLE_RATE == pytest.approx(2.0, abs=0.1)


def test_short_chunks_finish_the_phrase_sooner():
    audio = np.concatenate([seconds(1.0, 0), seconds(1.2, 0.2), seconds(3.8, 0)])
    delays = {c: feed(make_stream(), audio, c)[0][1] - 12_200 for c in (0.5, 2.0)}
    assert delays[0.5] <= 1100 < delays[2.0]


def test_short_pause_stays_inside_one_phrase_and_noise_is_dropped():
    audio = np.concatenate([seconds(0.06, 0.2), seconds(1.0, 0), seconds(1.0, 0.2), seconds(0.4, 0),
                            seconds(1.0, 0.2), seconds(1.0, 0)])
    assert len(feed(make_stream(), audio, 0.5)) == 1
    click = np.concatenate([seconds(0.12, 0.2), seconds(1.0, 0)])
    assert feed(make_stream(), click, 0.5) == []


def test_long_speech_is_split():
    found = feed(make_stream(max_utterance_s=3.0), np.concatenate([seconds(7.0, 0.2), seconds(1.0, 0)]), 0.5)
    assert len(found) == 3


def test_gap_in_timestamps_resets_the_phrase():
    stream = make_stream()
    stream.feed(seconds(1.0, 0.2), 0)
    assert stream.feed(seconds(1.0, 0), 60_000) == []


def test_window_buffer_joins_chunks():
    buffer = WindowBuffer(2.0)
    windows = [w for i in range(9) for w in buffer.add(seconds(0.5, i), 1000 + i * 500)]
    assert [ts for _, ts in windows] == [1000, 3000]
    assert all(len(w) == 2 * SAMPLE_RATE for w, _ in windows)


def test_quiet_audio_is_raised_and_loud_is_not():
    assert np.abs(normalize_level(seconds(1.0, 0.002), -20, 30)).max() == pytest.approx(0.0632, rel=0.1)
    assert np.abs(normalize_level(seconds(1.0, 0.3), -20, 30)).max() == pytest.approx(0.3)


def test_classifier_ignores_steady_noise():
    noise = np.random.default_rng(0).normal(0, 0.001, (200, FRAME)).astype(np.float32)
    assert FrameClassifier()(noise).mean() < 0.05
