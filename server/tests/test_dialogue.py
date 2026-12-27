import asyncio
import base64
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio.asr import Transcript
from app.audio.speaker import ME, OTHER, SpeakerResult
from app.audio.voice_emotion import VoiceResult
from app.config import Settings
from app.decision import build_decisions
from app.audio.asr import is_artifact
from app.audio.stream import Utterance
from app.decision.base import NegotiationBrief, StateVector
from app.decision.llm import LLMReply, describe_situation
from app.fusion.fusion import FusedEmotion
from app.fusion.states import NegotiationState, StateStabilizer
from app.hint import HintPolicy
from app.main import create_app
from app.pipeline import Models, Pipeline, Turn, format_dialogue
from app.video.face_emotion import EMOTIONS

STATES = ("злість", "напруга", "сумнів", "згода", "нейтральний")


def negotiation_state(degrees: dict) -> NegotiationState:
    fused = FusedEmotion(probs=np.full(len(EMOTIONS), 1 / 7), valence=0, arousal=0.5, hesitation=0,
                         modalities=["face"], coverage=1.0)
    full = {s: degrees.get(s, 0.0) for s in STATES}
    return NegotiationState(name=max(full, key=full.get), degrees=full, confidence=0.4, fused=fused)


def test_stabilizer_keeps_state_until_margin():
    stabilizer = StateStabilizer(margin=0.05)
    assert stabilizer.update(negotiation_state({"злість": 0.4, "нейтральний": 0.3})).name == "злість"
    assert stabilizer.update(negotiation_state({"злість": 0.36, "нейтральний": 0.39})).name == "злість"
    assert stabilizer.update(negotiation_state({"злість": 0.3, "нейтральний": 0.4})).name == "нейтральний"


def test_speech_trigger_respects_its_own_interval():
    policy = HintPolicy(min_interval_s=4, stable_s=1, min_confidence=0.1, speech_min_interval_s=2)
    state = StateVector("сумнів", {s: 0.2 for s in STATES}, 0.4)
    assert policy.should_hint_on_speech(state, 0)
    assert not policy.should_hint_on_speech(state, 1500)
    assert policy.should_hint_on_speech(state, 2500)
    assert not policy.should_hint(state, 9000)


def test_dialogue_and_context_reach_the_prompt():
    dialogue = format_dialogue([Turn(1, ME, "Ціна 60 тисяч."), Turn(2, OTHER, "Це задорого.")])
    assert dialogue == "Я: Ціна 60 тисяч.\nСпіврозмовник: Це задорого."
    situation = describe_situation(StateVector("злість", {"злість": 0.5}, 0.4), {}, dialogue, [], None, None,
                                   NegotiationBrief("Продаю CRM.", "60 тисяч", "до 10 %", "не нижче 54 тисяч"))
    assert "Мета користувача: 60 тисяч" in situation and "Червона лінія" in situation
    assert "Продаю CRM" in situation and "Співрозмовник: Це задорого." in situation


class FakeASR:
    def transcribe(self, audio, ts, prompt=None):
        return Transcript(ts=ts, text="Це задорого.", duration_s=1.0, processing_ms=1.0)


class FakeSpeaker:
    enrolled = True

    def __init__(self, label):
        self.label = label

    def identify(self, audio):
        return SpeakerResult(self.label, 0.1 if self.label == OTHER else 0.7)


PHRASE = Utterance(np.zeros(16000, dtype=np.float32), 1000, 2000)


def make_pipeline(label: str, logged: list, mode: str = "fuzzy") -> Pipeline:
    settings = Settings.model_validate({"decision": {"llm": {"enabled": False}}})
    models = Models(face=None, executor=ThreadPoolExecutor(1), asr=FakeASR(), speaker=FakeSpeaker(label),
                    decisions=build_decisions(settings, warm_up_llm=False))
    return Pipeline(mode, settings, models, lambda event, **data: logged.append((event, data)),
                    NegotiationBrief("контекст"))


def test_counterpart_phrase_is_pending_and_mine_is_not():
    logged = []
    other = make_pipeline(OTHER, logged)
    asyncio.run(other._transcribe(PHRASE, 1000))
    assert other._pending_phrase.text == "Це задорого." and other.dialogue[-1].speaker == OTHER
    mine = make_pipeline(ME, logged)
    asyncio.run(mine._transcribe(PHRASE, 1000))
    assert mine._pending_phrase is None and mine.dialogue[-1].speaker == ME
    assert [e for e, _ in logged] == ["transcript", "transcript"]


@pytest.mark.parametrize("mode, stages", [("fuzzy", ["final"]), ("llm", ["draft", "final"]),
                                          ("hybrid", ["draft", "final"])])
def test_phrase_gives_draft_then_final_with_one_id(mode, stages):
    logged = []

    async def scenario():
        pipeline = make_pipeline(OTHER, logged, mode)
        pipeline.voice_smoother.add(VoiceResult(1500, np.eye(len(EMOTIONS))[EMOTIONS.index("happy")]))
        pipeline.models.decisions["llm"].generate = lambda *args: LLMReply(reply="Домовились.", tone="теплий")
        await pipeline._transcribe(PHRASE, 1000)
        hints = [h async for h in pipeline.next_hints()]
        pipeline.hint_shown(hints[-1].hint_id, "final", 3500)
        return hints

    hints = asyncio.run(scenario())
    assert [h.stage for h in hints] == stages and len({h.hint_id for h in hints}) == 1
    assert all(h.heard == "Це задорого." and h.phrase_end_ts == 2000 for h in hints)
    assert hints[-1].reply
    if mode == "llm":
        assert hints[0].reply == hints[0].strategy == ""
    if mode == "hybrid":
        assert hints[0].strategy == hints[1].strategy != "закріпити домовленість" and hints[0].tone == hints[1].tone
    assert logged[-1][0] == "hint_shown" and logged[-1][1]["total_ms"] == 1500


def test_phrase_gets_a_hint_without_face_and_voice_state():
    async def scenario():
        pipeline = make_pipeline(OTHER, [])
        await pipeline._transcribe(PHRASE, 1000)
        return [h async for h in pipeline.next_hints()]

    [hint] = asyncio.run(scenario())
    assert hint.state == "нейтральний" and hint.confidence == 0.0 and hint.reply


@pytest.mark.parametrize("text, expected", [
    ("Дякую за перегляд!", True), ("Редактор субтитров О.Голубкин", True), ("Дякую, подумаю.", False),
    ("Продаю велосипед, стан відмінний", True), ("Стан відмінний?", False),
])
def test_recognizer_artifacts(text, expected):
    assert is_artifact(text, "Продаю велосипед, стан відмінний, ланцюг новий") == expected


def test_reading_the_hint_aloud_gives_no_new_hint():
    logged = []

    async def scenario():
        pipeline = make_pipeline(OTHER, logged)
        pipeline.reading.add_reply("Це задорого.", 900)
        await pipeline._transcribe(PHRASE, 1000)
        return pipeline, [h async for h in pipeline.next_hints()]

    pipeline, hints = asyncio.run(scenario())
    assert hints == [] and pipeline.dialogue[-1].speaker == ME
    assert logged[-1][1]["reading"] is True


def test_enroll_without_speaker_model_reports_error(tmp_path):
    settings = Settings.model_validate({"storage": {"log_dir": str(tmp_path)}})
    models = Models(face=None, executor=ThreadPoolExecutor(1))
    with TestClient(create_app(settings, models)).websocket_connect("/ws") as ws:
        pcm = base64.b64encode(np.zeros(16000, dtype="<i2").tobytes()).decode()
        ws.send_text(json.dumps({"type": "enroll", "ts": 1, "pcm16_b64": pcm}))
        reply = ws.receive_json()
        assert reply["type"] == "enrolled" and reply["ok"] is False
