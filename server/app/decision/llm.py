import json
import logging
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import httpx
from pydantic import BaseModel, Field, ValidationError, field_validator

from ..prices import mentioned_numbers, prices
from ..stance import AGREEMENT, BUYER, INTENTS, RULES, SELLER, mentions_forbidden
from .advice import Advice, prepare_advice
from .base import STRATEGIES_UK, Decision, DecisionModule, NegotiationBrief, StateVector

logger = logging.getLogger("negotiation")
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


SAME_REPLY = 0.9
SCRIPT_TONE = "спокійний, чесний"
AGREEING = re.compile(r"(\bне\s+)?\b(погоджу\w*|(?<!ви )погодил\w*(?!\s+б)|згоджу\w*|погоджен\w*|погодимо\w*|згоден|згодна|домовил\w*|домовлено)\b",
                      re.IGNORECASE)


ROLES_UK = {
    SELLER: "Ти продаєш, співрозмовник купує. Забирає і платить він, а не ти.",
    BUYER: "Ти купуєш, співрозмовник продає. Платиш і забираєш ти, а не він.",
}
WRONG_ROLE = {
    SELLER: re.compile(r"\b(заберу|візьму|куплю|купую|заплачу|можу дати)\b", re.IGNORECASE),
    BUYER: re.compile(r"\b(продам|продаю|віддам|заберете)\b", re.IGNORECASE),
}
RUSSIAN = re.compile(r"[ыэъё]|\b(да|если|сейчас|сегодня|понятно|конечно|хорошо|спасибо)\b", re.IGNORECASE)
CLAIMS = re.compile(r"\b(" + "|".join(RULES["claims"]) + ")", re.IGNORECASE)
PROMISES, VAGUE_DISCOUNT, DISCOUNT, RUDE, FINAL_PRICE = (re.compile(RULES[key], re.IGNORECASE)
                                      for key in ("promises", "vague_discount", "discount", "rude", "final_price"))
DECLINES = re.compile(r"\b(не|без|лише|тільки|неможлив\w+)\b", re.IGNORECASE)
CORRECTIONS = ((re.compile(r"\b(я\s+)?готов(ий|а)\s+(?=\w+ти(ся)?\b)", re.IGNORECASE), "можу "),
               (re.compile(r"\b(радий|рада),?\s+що\b", re.IGNORECASE), "добре, що"),
               (re.compile(r"\bзабереш\b", re.IGNORECASE), "заберете"), (re.compile(r"\bзабираєш\b", re.IGNORECASE), "забираєте"))


def correct(reply: str) -> str:
    for pattern, neutral in CORRECTIONS:
        reply = pattern.sub(neutral, reply)
    return reply[:1].upper() + reply[1:]


def agrees(reply: str) -> bool:
    return any(not match.group(1) for match in AGREEING.finditer(reply))


def repeats(reply: str, history: list[Decision]) -> bool:
    return any(SequenceMatcher(None, reply.lower(), d.reply.lower(), autojunk=False).ratio() >= SAME_REPLY
               for d in history[-3:])


def find_problems(reply: str, history: list[Decision], advice: Advice) -> dict[str, str]:
    problems = {}
    wrong = prices(reply, advice.known) - advice.allowed
    if advice.known and wrong or not advice.known and mentioned_numbers(reply) - advice.allowed:
        problems["price"] = "названо ціну, якої не можна називати"
    if advice.stance != AGREEMENT and agrees(reply):
        problems["false_agreement"] = "є згода, хоча співрозмовник її не дав"
    if advice.role and WRONG_ROLE[advice.role].search(reply):
        problems["role"] = "переплутано, хто продає, а хто купує"
    prepared = advice.prepared.lower()
    unsupported = {m.group(1).lower() for m in CLAIMS.finditer(reply)} - {c for c in RULES["claims"] if c in prepared}
    asked = {c for c in unsupported if c[:6] in advice.last_phrase.lower()}
    if unsupported - asked or asked and PROMISES.search(reply):
        problems["claim"] = "обіцяно те, чого немає в підготовці"
    if mentions_forbidden(reply, advice.brief.red_line) and not DECLINES.search(reply):
        problems["red_line"] = "порушено обов'язкову умову з червоної лінії"
    if FINAL_PRICE.search(reply):
        problems["final_price"] = "ціну названо останньою чи мінімальною"
    if RUDE.search(reply):
        problems["rude"] = "є тиск, погроза або образа"
    if VAGUE_DISCOUNT.search(reply) or not advice.concession and DISCOUNT.search(reply):
        problems["discount"] = "запропоновано знижку, якої зараз не можна пропонувати"
    if RUSSIAN.search(reply):
        problems["language"] = "відповідь має бути лише українською"
    if repeats(reply, history):
        problems["repeated"] = "повторено попередню підказку"
    return problems


def fallback_reply(advice: Advice, history: list[Decision]) -> str | None:
    reply = INTENTS[advice.intent]["reply"] if advice.last_phrase else None
    return reply if reply and not repeats(reply, history) else None


class LLMReply(BaseModel):
    reply: str = Field(min_length=3, max_length=240)
    tone: str = Field(min_length=2, max_length=80)

    @field_validator("reply", "tone")
    @classmethod
    def strip(cls, value: str) -> str:
        return correct(value.strip().strip("«»\""))


class LLMError(Exception):
    pass


def describe_voice(prosody_z: dict[str, float], threshold: float = 1.0) -> str:
    phrases = [VOICE_PHRASES[k][0 if v > 0 else 1] for k, v in prosody_z.items()
               if k in VOICE_PHRASES and abs(v) >= threshold]
    return "; ".join(phrases) or "голос звичний для цього співрозмовника"


def describe_situation(state: StateVector, voice_features: dict, dialogue: str, history: list[Decision],
                       strategy: str | None, tone: str | None,
                       brief: NegotiationBrief = NegotiationBrief(), advice: Advice | None = None) -> str:
    advice = advice or prepare_advice(dialogue, history, brief, state.name)
    others = ", ".join(f"{name} {degree:.2f}" for name, degree in
                       sorted(state.degrees.items(), key=lambda kv: kv[1], reverse=True) if name != state.name)
    lines = [advice.brief.describe()]
    if advice.role:
        lines.append(ROLES_UK[advice.role])
    lines.append(f"Розмова (останні репліки):\n{dialogue}" if dialogue else "Слова розмови поки не розпізнано.")
    last = advice.last_phrase
    if last:
        lines.append(f"Дай відповідь саме на останню репліку співрозмовника: «{last}»")
    lines += [
        f"Стан співрозмовника: {state.name} (ступінь {state.degrees.get(state.name, 0):.2f}, "
        f"впевненість розпізнавання {state.confidence:.2f}). Інші стани: {others}.",
        f"Голос співрозмовника: {describe_voice(voice_features)}.",
    ]
    if history:
        lines.append("Попередні підказки: " + " | ".join(f"«{d.reply}»" for d in history[-3:]) + ". Не повторюй їх.")
    if strategy:
        lines.append(f"Обов'язкова стратегія: {STRATEGIES_UK[strategy]}. Тон: {tone}.")
    if last:
        lines.append(f"Що зробити зараз: {INTENTS[advice.intent]['say']}")
        if advice.stance != AGREEMENT:
            lines.append("Згоди ще немає: не кажи, що ти погоджуєшся або що ви домовилися.")
    return "\n".join(lines)


class LLMDecision(DecisionModule):
    name = "llm"

    def __init__(self, base_url: str, model: str, prompt_path: Path, fallback: DecisionModule,
                 timeout_s: float = 4.0, temperature: float = 0.6, max_tokens: int = 120,
                 keep_alive: str = "30m", context_tokens: int = 4096):
        self.model = model
        self.fallback = fallback
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.keep_alive = keep_alive
        self.context_tokens = context_tokens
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
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens,
                        "num_ctx": self.context_tokens},
        }
        try:
            response = self._client.post("/api/chat", json=payload, timeout=timeout_s or self.timeout_s)
            response.raise_for_status()
            body = response.json()
            if body.get("prompt_eval_count", 0) + self.max_tokens >= self.context_tokens:
                logger.warning("prompt of %s tokens does not fit into the context", body["prompt_eval_count"])
            return LLMReply.model_validate_json(body["message"]["content"])
        except httpx.TimeoutException as exc:
            raise LLMError("timeout") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"http: {exc}") from exc
        except (ValidationError, KeyError, ValueError) as exc:
            raise LLMError(f"invalid response: {str(exc)[:200]}") from exc

    def generate_checked(self, situation: str, history: list[Decision], advice: Advice) -> tuple[LLMReply, dict]:
        if advice.script and not repeats(advice.script, history):
            return LLMReply(reply=advice.script, tone=SCRIPT_TONE), {"retries": 0, "scripted": True}
        answer = self.generate(situation)
        problems = find_problems(answer.reply, history, advice)
        if not problems:
            return answer, {"retries": 0}
        answer = self.generate(f"{situation}\nУВАГА: попередній варіант «{answer.reply}» не підходить: "
                               + "; ".join(problems.values()) + ". Дай інший варіант.")
        still = set(find_problems(answer.reply, history, advice)) - {"repeated"}
        if still:
            raise LLMError(f"rejected: {sorted(still)}")
        return answer, {"retries": 1, "rejected": sorted(problems)}

    def decide(self, state: StateVector, voice_features: dict, transcript: str,
               history: list[Decision], brief: NegotiationBrief = NegotiationBrief()) -> Decision:
        started = time.perf_counter()
        advice = prepare_advice(transcript, history, brief, state.name)
        try:
            answer, check = self.generate_checked(
                describe_situation(state, voice_features, transcript, history, None, None, brief, advice),
                history, advice)
        except LLMError as exc:
            decision = self.fallback.decide(state, voice_features, transcript, history)
            decision.reply = fallback_reply(advice, history) or decision.reply
            decision.source = f"{self.name}_fallback"
            decision.details.update(intent=advice.intent, error=str(exc),
                                    llm_ms=round((time.perf_counter() - started) * 1000))
            return decision
        return Decision(reply=answer.reply, tone=answer.tone, confidence=state.confidence, source=self.name,
                        details={"intent": advice.intent, "llm_ms": round((time.perf_counter() - started) * 1000), **check})
