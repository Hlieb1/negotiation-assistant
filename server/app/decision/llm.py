import json
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from ..stance import DISAGREEMENT, phrase_stance
from .base import STRATEGIES_UK, Decision, DecisionModule, NegotiationBrief, StateVector

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}, "tone": {"type": "string"}},
    "required": ["reply", "tone"],
}
VOICE_PHRASES = {
    "loudness_db": ("говорить голосніше, ніж зазвичай", "говорить тихіше, ніж зазвичай"),
    "pitch_st": ("тон голосу вищий за звичний", "тон голосу нижчий за звичний"),
    "f0_std_st": ("інтонація жвава, тон сильно змінюється", "інтонація монотонна"),
    "speech_rate": ("говорить швидше, ніж зазвичай", "говорить повільніше, ніж зазвичай"),
    "pause_ratio": ("робить багато пауз, вагається", "говорить майже без пауз"),
}


DIGITS = re.compile(r"(\d[\d ]*\d|\d)(?:[.,]\d+)?\s*(тис)?", re.IGNORECASE)
NUMERALS = {"одн": 1, "дв": 2, "три": 3, "трь": 3, "чотир": 4, "п'ят": 5, "шіст": 6, "шест": 6, "сім": 7, "сем": 7,
            "вісім": 8, "восьм": 8, "дев'ят": 9, "десят": 10, "одинадцят": 11, "дванадцят": 12, "тринадцят": 13,
            "чотирнадцят": 14, "п'ятнадцят": 15, "шістнадцят": 16, "сімнадцят": 17, "вісімнадцят": 18,
            "дев'ятнадцят": 19, "двадцят": 20, "тридцят": 30, "сорок": 40, "п'ятдесят": 50, "шістдесят": 60,
            "сімдесят": 70, "вісімдесят": 80, "дев'яност": 90}
NUMERAL_STEMS = sorted(NUMERALS, key=len, reverse=True)
MIN_CHECKED_NUMBER = 100
SAME_REPLY = 0.9
AGREEING = re.compile(r"(\bне\s+)?\b(погоджу\w*|погоджен\w*|погодимо\w*|згоден|згодна|домовил\w*|домовлено)\b",
                      re.IGNORECASE)


def numeral(word: str) -> int:
    return next((NUMERALS[stem] for stem in NUMERAL_STEMS if word.startswith(stem)), 0)


def mentioned_numbers(text: str) -> set[int]:
    values = set()
    for digits, thousands in DIGITS.findall(text):
        value = int(digits.replace(" ", ""))
        values.add(value * 1000 if thousands else value)
    words = re.findall(r"[\w']+", re.sub("[’ʼ]", "'", text.lower()))
    for i, word in enumerate(words):
        if i and word.startswith("тис"):
            value = numeral(words[i - 1])
            if i > 1 and 0 < value < 10 and numeral(words[i - 2]) >= 20:
                value += numeral(words[i - 2])
            values.add(value * 1000)
    return {v for v in values if v >= MIN_CHECKED_NUMBER}


def allowed_numbers(brief: NegotiationBrief, dialogue: str) -> set[int]:
    if mentioned_numbers(brief.red_line):
        dialogue = "\n".join(line for line in dialogue.splitlines() if line.startswith("Я: "))
    return mentioned_numbers(brief.speakable()) | mentioned_numbers(dialogue)


def agrees(reply: str) -> bool:
    return any(not match.group(1) for match in AGREEING.finditer(reply))


def repeats(reply: str, history: list[Decision]) -> bool:
    return any(SequenceMatcher(None, reply.lower(), d.reply.lower(), autojunk=False).ratio() >= SAME_REPLY
               for d in history[-3:])


class LLMReply(BaseModel):
    reply: str = Field(min_length=3, max_length=240)
    tone: str = Field(min_length=2, max_length=80)

    @field_validator("reply", "tone")
    @classmethod
    def strip(cls, value: str) -> str:
        return value.strip().strip("«»\"")


class LLMError(Exception):
    pass


def describe_voice(prosody_z: dict[str, float], threshold: float = 1.0) -> str:
    phrases = [VOICE_PHRASES[k][0 if v > 0 else 1] for k, v in prosody_z.items()
               if k in VOICE_PHRASES and abs(v) >= threshold]
    return "; ".join(phrases) or "голос звичний для цього співрозмовника"


def last_counterpart_phrase(dialogue: str) -> str:
    for line in reversed(dialogue.splitlines()):
        speaker, _, text = line.partition(": ")
        if speaker != "Я" and text:
            return text
    return ""


def describe_situation(state: StateVector, voice_features: dict, dialogue: str, history: list[Decision],
                       strategy: str | None, tone: str | None,
                       brief: NegotiationBrief = NegotiationBrief()) -> str:
    others = ", ".join(f"{name} {degree:.2f}" for name, degree in
                       sorted(state.degrees.items(), key=lambda kv: kv[1], reverse=True) if name != state.name)
    lines = [brief.describe()]
    lines.append(f"Розмова (останні репліки):\n{dialogue}" if dialogue else "Слова розмови поки не розпізнано.")
    last = last_counterpart_phrase(dialogue)
    if last:
        lines.append(f"Дай відповідь саме на останню репліку співрозмовника: «{last}»")
        if phrase_stance(last) == DISAGREEMENT:
            lines.append("Співрозмовник НЕ погоджується або торгується. Не кажи, що ти погоджуєшся чи що ви домовилися.")
    lines += [
        f"Стан співрозмовника: {state.name} (ступінь {state.degrees.get(state.name, 0):.2f}, "
        f"впевненість розпізнавання {state.confidence:.2f}). Інші стани: {others}.",
        f"Голос співрозмовника: {describe_voice(voice_features)}.",
    ]
    if history:
        lines.append("Попередні підказки: " + " | ".join(f"«{d.reply}»" for d in history[-3:]) + ". Не повторюй їх.")
    if strategy:
        lines.append(f"Обов'язкова стратегія: {STRATEGIES_UK[strategy]}. Тон: {tone}.")
    return "\n".join(lines)


class LLMDecision(DecisionModule):
    name = "llm"

    def __init__(self, base_url: str, model: str, prompt_path: Path, fallback: DecisionModule,
                 timeout_s: float = 4.0, temperature: float = 0.6, max_tokens: int = 120,
                 keep_alive: str = "30m"):
        self.model = model
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.keep_alive = keep_alive
        prompt = json.loads(prompt_path.read_text(encoding="utf-8"))
        self.system_prompt: str = prompt["system"]
        self.examples: list[dict] = prompt["examples"]
        self._client = httpx.Client(base_url=base_url)

    def warm_up(self) -> None:
        self.generate(self.examples[0]["situation"], timeout_s=300)

    def _messages(self, situation: str) -> list[dict]:
        messages = [{"role": "system", "content": self.system_prompt}]
        for example in self.examples:
            messages.append({"role": "user", "content": example["situation"]})
            messages.append({"role": "assistant", "content": json.dumps(example["answer"], ensure_ascii=False)})
        messages.append({"role": "user", "content": situation})
        return messages

    def generate(self, situation: str, timeout_s: float | None = None) -> LLMReply:
        payload = {
            "model": self.model,
            "messages": self._messages(situation),
            "format": RESPONSE_SCHEMA,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        try:
            response = self._client.post("/api/chat", json=payload, timeout=timeout_s or self.timeout_s)
            response.raise_for_status()
            return LLMReply.model_validate_json(response.json()["message"]["content"])
        except httpx.TimeoutException as exc:
            raise LLMError("timeout") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"http: {exc}") from exc
        except (ValidationError, KeyError, ValueError) as exc:
            raise LLMError(f"invalid response: {str(exc)[:200]}") from exc

    def generate_checked(self, situation: str, dialogue: str, history: list[Decision],
                         brief: NegotiationBrief) -> tuple[LLMReply, dict]:
        allowed = allowed_numbers(brief, dialogue)
        refused = phrase_stance(last_counterpart_phrase(dialogue)) == DISAGREEMENT
        answer = self.generate(situation)
        invented = mentioned_numbers(answer.reply) - allowed
        notes, rejected = [], {}
        if invented:
            rejected["rejected_numbers"] = sorted(invented)
            notes.append(f"були числа {', '.join(str(n) for n in sorted(invented))}, які не можна називати: вони "
                         f"вигадані або суперечать червоній лінії. Не погоджуйся на них і не пропонуй нових цін")
        if refused and agrees(answer.reply):
            rejected["false_agreement"] = True
            notes.append("була згода, хоча співрозмовник відмовився. Не погоджуйся, а поясни цінність або запитай")
        if repeats(answer.reply, history):
            rejected["repeated"] = True
            notes.append("повторено попередню підказку. Скажи інше")
        if not notes:
            return answer, {"retries": 0}
        answer = self.generate(f"{situation}\nУВАГА: у попередньому варіанті " + "; ".join(notes) + ".")
        still = mentioned_numbers(answer.reply) - allowed
        if still:
            raise LLMError(f"invented numbers: {sorted(still)}")
        if refused and agrees(answer.reply):
            raise LLMError("agrees with a refusal")
        return answer, {"retries": 1, **rejected}

    def decide(self, state: StateVector, voice_features: dict, transcript: str,
               history: list[Decision], brief: NegotiationBrief = NegotiationBrief()) -> Decision:
        started = time.perf_counter()
        try:
            answer, check = self.generate_checked(
                describe_situation(state, voice_features, transcript, history, None, None, brief),
                transcript, history, brief)
        except LLMError as exc:
            decision = self.fallback.decide(state, voice_features, transcript, history)
            decision.source = f"{self.name}_fallback"
            decision.details.update(error=str(exc), llm_ms=round((time.perf_counter() - started) * 1000))
            return decision
        return Decision(reply=answer.reply, tone=answer.tone, confidence=state.confidence, source=self.name,
                        details={"llm_ms": round((time.perf_counter() - started) * 1000), **check})
