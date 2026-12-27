import asyncio
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import AsyncIterator, Callable

import numpy as np

from .audio.asr import SpeechRecognizer, Transcript
from .audio.features import voice_features
from .audio.preprocessing import SpeechDetector, pcm16_to_float
from .audio.speaker import ME, OTHER, UNKNOWN, SpeakerResult, SpeakerVerifier
from .audio.stream import SpeechStream, Utterance, WindowBuffer, normalize_level
from .audio.voice_emotion import VoiceEmotionClassifier, VoiceResult
from .config import Settings, resolve_path
from .fusion.fusion import LateFusion, ProsodyBaseline
from .fusion.states import StateMapper, StateStabilizer, load_rules
from .fusion.sync import synchronize
from .decision import build_decisions
from .decision.base import STATE_KEYS, Decision, DecisionModule, NegotiationBrief, StateVector
from .hint import HintPolicy, build_hint
from .reading import ReadingDetector
from .stance import AGREEMENT, TEXT_RULES, phrase_stance
from .protocol import Hint, Mode, now_ms
from .video.face_emotion import EMOTIONS, FaceEmotionRecognizer
from .video.preprocessing import FrameSampler, prepare_frame
from .video.smoothing import EmotionSmoother

logger = logging.getLogger("negotiation")
AUDIO_QUEUE_SIZE = 12
STATE_LOG_INTERVAL_MS = 1000
SPEAKER_NAMES = {ME: "Я", OTHER: "Співрозмовник", UNKNOWN: "Невідомий мовець"}


@dataclass
class Turn:
    ts: int
    speaker: str
    text: str
    similarity: float | None = None
    end_ts: int | None = None
    recv_ms: int = 0
    asr_ms: int = 0


def format_dialogue(turns: list[Turn]) -> str:
    return "\n".join(f"{SPEAKER_NAMES[t.speaker]}: {t.text}" for t in turns)


@dataclass
class Models:
    face: FaceEmotionRecognizer | None
    executor: ThreadPoolExecutor
    voice: VoiceEmotionClassifier | None = None
    asr: SpeechRecognizer | None = None
    speaker: SpeakerVerifier | None = None
    audio_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(1, "audio"))
    asr_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(1, "asr"))
    decisions: dict[str, DecisionModule] = field(default_factory=dict)
    decision_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(1, "decision"))

    def shutdown(self) -> None:
        for executor in (self.executor, self.audio_executor, self.asr_executor, self.decision_executor):
            executor.shutdown(wait=False, cancel_futures=True)


def load_models(settings: Settings) -> Models:
    models = Models(face=None, executor=ThreadPoolExecutor(1, "video"))
    video, audio, asr = settings.video, settings.audio, settings.asr
    if video.enabled:
        models.face = FaceEmotionRecognizer(video.detector_backend, video.classifier, video.hsemotion_model,
                                            video.min_face_size, video.face_margin)
        models.executor.submit(models.face.warm_up).result()
    if audio.enabled:
        models.voice = VoiceEmotionClassifier(audio.voice_model, audio.voice_device, audio.min_speech_s)
        models.audio_executor.submit(models.voice.warm_up).result()
    if asr.enabled:
        models.asr = SpeechRecognizer(asr.model, asr.language, asr.device, asr.compute_type, asr.beam_size)
        models.asr_executor.submit(models.asr.warm_up).result()
    if settings.speaker.enabled:
        s = settings.speaker
        models.speaker = SpeakerVerifier(s.source, resolve_path(s.savedir), resolve_path(s.profile_path), s.device,
                                         s.threshold, s.min_speech_s)
        models.audio_executor.submit(models.speaker.warm_up).result()
    models.decisions = models.decision_executor.submit(build_decisions, settings).result()
    return models


class Pipeline:
    def __init__(self, mode: Mode, settings: Settings, models: Models, log: Callable[..., None],
                 brief: NegotiationBrief = NegotiationBrief()):
        self.mode = mode
        self.brief = brief
        self.asr_prompt = f"{brief.context} {brief.goal}".strip()[:settings.asr.context_prompt_chars]
        self.wake = asyncio.Event()
        self.reading = ReadingDetector(settings.speaker.reading_min_share, settings.speaker.reading_window_s)
        self._hint_id = 0
        self._phrase_ends: dict[int, int] = {}
        self.settings = settings
        self.models = models
        self.log = log
        decision = settings.decision
        self.policy = HintPolicy(decision.min_interval_s, decision.stable_s, decision.min_confidence,
                                 decision.speech_min_interval_s)
        self.dialogue: deque[Turn] = deque(maxlen=50)
        self._pending_phrase: Turn | None = None
        self._last_speaker = UNKNOWN
        self.history: deque[Decision] = deque(maxlen=decision.history_size)
        self._logged_state: str | None = None
        self._logged_state_ms = 0
        self.sampler = FrameSampler(settings.video.max_fps)
        self.face_smoother = EmotionSmoother(settings.video.smoothing_window_s, settings.video.min_face_ratio)
        self.voice_smoother = EmotionSmoother(settings.audio.smoothing_window_s)
        audio = settings.audio
        self.speech_detector = SpeechDetector(audio.vad_aggressiveness, audio.vad_frame_ms, audio.min_rms_db,
                                              denoise=audio.denoise, target_level_db=audio.target_level_db,
                                              max_gain_db=audio.max_gain_db, noise_margin_db=audio.noise_margin_db)
        self.stream = SpeechStream.from_settings(audio, settings.asr)
        self.windows = WindowBuffer(audio.analysis_window_s)
        self.frames = 0
        self.frames_analyzed = 0
        self.audio_seconds = 0.0
        fusion = settings.fusion
        rules = load_rules(resolve_path(fusion.rules_path))
        self.fusion = LateFusion(fusion.emotion_weights, fusion.valence_weights, rules["emotion_dimensions"],
                                 fusion.prosody_arousal_weight, fusion.face_conflict_voice, fusion.face_conflict_weight)
        self.state_mapper = StateMapper(rules, TEXT_RULES)
        self._stance: tuple[str | None, int] = (None, 0)
        self.stabilizer = StateStabilizer(fusion.state_switch_margin)
        self.baseline = ProsodyBaseline(fusion.baseline_history, fusion.baseline_min_samples)
        self.prosody_z: dict[str, float] = {}
        self.prosody_ts: int | None = None
        self._pending_frame: tuple[np.ndarray, int, int] | None = None
        self._frame_ready = asyncio.Event()
        self._audio_queue: asyncio.Queue = asyncio.Queue(maxsize=AUDIO_QUEUE_SIZE)
        self._last_data_ms: int | None = None
        self._tasks: list[asyncio.Task] = []

    def start(self) -> None:
        if self.models.face is not None:
            self._tasks.append(asyncio.create_task(self._video_loop()))
        if self.settings.audio.enabled:
            self._tasks.append(asyncio.create_task(self._audio_loop()))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    def add_video(self, frame: np.ndarray, ts: int, recv_ms: int) -> None:
        self.frames += 1
        if self.models.face is not None and self.sampler.accept(ts):
            self._pending_frame = (frame, ts, recv_ms)
            self._frame_ready.set()

    def add_audio(self, samples: np.ndarray, sample_rate: int, ts: int, recv_ms: int) -> None:
        self.audio_seconds += len(samples) / sample_rate
        if not self.settings.audio.enabled:
            return
        if self._audio_queue.full():
            self._audio_queue.get_nowait()
            logger.warning("audio processing is behind real time, dropping a chunk")
        self._audio_queue.put_nowait((samples, sample_rate, ts, recv_ms))

    async def _video_loop(self) -> None:
        loop = asyncio.get_running_loop()
        video = self.settings.video
        while True:
            await self._frame_ready.wait()
            self._frame_ready.clear()
            frame, ts, recv_ms = self._pending_frame
            prepared = prepare_frame(frame, video.max_width, video.equalize)
            result = await loop.run_in_executor(self.models.executor, self.models.face.analyze, prepared, ts)
            self.frames_analyzed += 1
            self.face_smoother.add(result)
            self._last_data_ms = recv_ms
            self.log(
                "face",
                frame_ts=ts,
                face_found=result.face_found,
                probs=dict(zip(EMOTIONS, np.round(result.probs, 4).tolist())) if result.face_found else None,
                box=result.box,
                processing_ms=round(result.processing_ms, 1),
            )

    def _split_audio(self, samples: np.ndarray, sample_rate: int, ts: int):
        audio = pcm16_to_float(samples, sample_rate)
        return self.stream.feed(audio, ts), self.windows.add(audio, ts)

    def _analyze_window(self, window: np.ndarray, ts: int):
        segment = self.speech_detector.process(window)
        features = voice_features(segment)
        speech = segment.speech_span(self.settings.audio.speech_padding_s)
        verifier = self.models.speaker
        speaker = verifier.identify(segment.speech_audio()) if verifier else SpeakerResult(UNKNOWN)
        if speaker.label == UNKNOWN and segment.has_speech and verifier is not None and verifier.enrolled:
            speaker = SpeakerResult(self._last_speaker)
        if self.models.voice is None or speaker.label == ME:
            return segment, features, VoiceResult(ts, None), speaker
        return segment, features, self.models.voice.predict(speech, ts), speaker

    async def _audio_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            samples, sample_rate, ts, recv_ms = await self._audio_queue.get()
            utterances, windows = await loop.run_in_executor(
                self.models.audio_executor, self._split_audio, samples, sample_rate, ts)
            if self.models.asr is not None:
                for utterance in utterances:
                    task = asyncio.create_task(self._transcribe(utterance, recv_ms))
                    self._tasks.append(task)
                    task.add_done_callback(lambda t: t in self._tasks and self._tasks.remove(t))
            for window, window_ts in windows:
                await self._process_window(window, window_ts, recv_ms)

    async def _process_window(self, window: np.ndarray, ts: int, recv_ms: int) -> None:
        started = now_ms()
        segment, features, voice, speaker = await asyncio.get_running_loop().run_in_executor(
            self.models.audio_executor, self._analyze_window, window, ts)
        if segment.has_speech:
            self._last_speaker = speaker.label
        self.voice_smoother.add(voice)
        if "f0_mean_hz" in features and speaker.label != ME:
            self.prosody_z = self.baseline.zscores(features)
            self.prosody_ts = ts
            self.baseline.update(features)
        self._last_data_ms = recv_ms
        self.log(
            "voice",
            chunk_ts=ts,
            speaker=speaker.label if segment.has_speech else None,
            similarity=speaker.similarity,
            features={k: v for k, v in features.items() if k != "mfcc"},
            probs=dict(zip(EMOTIONS, np.round(voice.probs, 4).tolist())) if voice.probs is not None else None,
            unknown=round(voice.unknown, 4),
            emotion_ms=round(voice.processing_ms, 1),
            processing_ms=now_ms() - started,
        )

    def _transcribe_and_identify(self, utterance: Utterance) -> tuple[Transcript, SpeakerResult]:
        audio = normalize_level(utterance.audio, self.settings.audio.target_level_db, self.settings.audio.max_gain_db)
        transcript = self.models.asr.transcribe(audio, utterance.start_ts, self.asr_prompt or None)
        speaker = self.models.speaker.identify(audio) if self.models.speaker else SpeakerResult(UNKNOWN)
        return transcript, speaker

    async def _transcribe(self, utterance: Utterance, recv_ms: int) -> None:
        loop = asyncio.get_running_loop()
        transcript, speaker = await loop.run_in_executor(self.models.asr_executor, self._transcribe_and_identify,
                                                         utterance)
        reading = self.reading.is_reading(transcript.text, recv_ms)
        if reading:
            speaker = SpeakerResult(ME, speaker.similarity)
        if transcript.text:
            turn = Turn(ts=utterance.start_ts, speaker=speaker.label, text=transcript.text,
                        similarity=speaker.similarity, end_ts=utterance.end_ts, recv_ms=recv_ms,
                        asr_ms=now_ms() - recv_ms)
            self.dialogue.append(turn)
            if speaker.label != ME:
                self._pending_phrase = turn
                self._stance = (phrase_stance(transcript.text, self.brief), utterance.end_ts)
                self._last_data_ms = recv_ms
                self.wake.set()
        self.log("transcript", utterance_ts=utterance.start_ts, end_ts=utterance.end_ts, text=transcript.text,
                 speaker=speaker.label, similarity=speaker.similarity, reading=reading, duration_s=transcript.duration_s,
                 processing_ms=round(transcript.processing_ms, 1))

    def _current_stance(self, ts: int) -> str | None:
        stance, said_ts = self._stance
        return stance if ts - said_ts <= self.settings.fusion.text_max_age_s * 1000 else None

    def current_state(self):
        observation = synchronize(self.face_smoother.current(), self.voice_smoother.current(), self.prosody_z,
                                  self.prosody_ts, "", self.settings.fusion.max_age_s)
        if observation is None:
            return None, None
        fused = self.fusion.fuse(observation, observation.prosody)
        if fused is None:
            return observation, None
        return observation, self.stabilizer.update(self.state_mapper.map(fused, self._current_stance(observation.ts)))

    def _log_state(self, state, now: int) -> None:
        if state.name == self._logged_state and now - self._logged_state_ms < STATE_LOG_INTERVAL_MS:
            return
        self._logged_state, self._logged_state_ms = state.name, now
        fused = state.fused
        self.log("state", state=state.name, degrees=state.degrees, confidence=state.confidence,
                 emotions=fused.as_dict(), valence=round(fused.valence, 3), arousal=round(fused.arousal, 3),
                 hesitation=round(fused.hesitation, 3), modalities=fused.modalities, stance=self._stance[0],
                 prosody_z={k: round(v, 2) for k, v in fused.prosody_z.items()})

    async def next_hints(self) -> AsyncIterator[Hint]:
        now = now_ms()
        if self._last_data_ms is None:
            return
        observation, state = self.current_state()
        phrase = self._pending_phrase
        agreed = self._current_stance(phrase.end_ts if phrase else self._stance[1]) == AGREEMENT
        if state is not None:
            self._log_state(state, now)
            prosody_z = state.fused.prosody_z
            vector = StateVector(name=state.name, degrees=state.degrees, confidence=state.confidence,
                                 valence=state.fused.valence, arousal=state.fused.arousal,
                                 hesitation=state.fused.hesitation, agreed=agreed)
        elif phrase is not None:
            prosody_z = {}
            vector = StateVector(name="нейтральний", degrees={s: float(s == "нейтральний") for s in STATE_KEYS},
                                 confidence=0.0, valence=0.0, arousal=0.3, hesitation=0.0, agreed=agreed)
        else:
            return
        if phrase is not None and self.policy.should_hint_on_speech(vector, now):
            self._pending_phrase = None
        elif self.mode in self.settings.decision.state_hint_modes and self.policy.should_hint(vector, now):
            phrase = None
        else:
            return
        self._hint_id += 1
        hint_id = self._hint_id
        since_ms = phrase.recv_ms if phrase else self._last_data_ms
        about = {"trigger": "speech" if phrase else "state", "heard": phrase.text if phrase else "",
                 "phrase_end_ts": phrase.end_ts if phrase else None}
        if phrase and phrase.end_ts is not None:
            self._phrase_ends[hint_id] = phrase.end_ts
        module = self.models.decisions[self.mode]
        if phrase and self.settings.decision.draft_hints and self.mode != "fuzzy":
            strategy, tone = module.preview(vector)
            draft = Decision(reply="", tone=tone, confidence=vector.confidence, source="draft", strategy=strategy)
            sent = now_ms()
            yield build_hint(hint_id, draft, vector, self.mode, sent, sent - since_ms, "draft", **about)
        dialogue = format_dialogue(list(self.dialogue)[-self.settings.decision.dialogue_turns:])
        decision = await asyncio.get_running_loop().run_in_executor(
            self.models.decision_executor, module.decide, vector, prosody_z, dialogue,
            list(self.history), self.brief)
        self.history.append(decision)
        sent = now_ms()
        self.reading.add_reply(decision.reply, sent)
        hint = build_hint(hint_id, decision, vector, self.mode, sent, sent - since_ms, **about)
        self.log("hint", hint_id=hint_id, state=vector.name, confidence=hint.confidence, reply=decision.reply,
                 tone=decision.tone, strategy=decision.strategy, source=decision.source, details=decision.details,
                 dialogue=dialogue, asr_ms=phrase.asr_ms if phrase else None, decision_ms=sent - now,
                 latency_ms=hint.latency_ms, **about)
        yield hint

    def hint_shown(self, hint_id: int, stage: str, shown_ts: int) -> None:
        phrase_end = self._phrase_ends.get(hint_id)
        self.log("hint_shown", hint_id=hint_id, stage=stage, shown_ts=shown_ts,
                 total_ms=shown_ts - phrase_end if phrase_end is not None else None)
