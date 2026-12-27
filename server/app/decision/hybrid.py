import time

from .advice import prepare_advice
from .base import Decision, DecisionModule, NegotiationBrief, StateVector
from .fuzzy import FuzzyDecision
from .llm import LLMDecision, LLMError, describe_situation, fallback_reply


class HybridDecision(DecisionModule):
    name = "hybrid"

    def __init__(self, fuzzy: FuzzyDecision, llm: LLMDecision):
        self.fuzzy = fuzzy
        self.llm = llm

    def preview(self, state: StateVector) -> tuple[str | None, str]:
        strategy, level, _, _ = self.fuzzy.evaluate(state)
        return strategy, self.fuzzy.replies.tone(strategy, level)

    def decide(self, state: StateVector, voice_features: dict, transcript: str,
               history: list[Decision], brief: NegotiationBrief = NegotiationBrief()) -> Decision:
        base = self.fuzzy.decide(state, voice_features, transcript, history)
        started = time.perf_counter()
        advice = prepare_advice(transcript, history, brief, state.name)
        base.details["intent"] = advice.intent
        situation = describe_situation(state, voice_features, transcript, history, base.strategy, base.tone,
                                       brief, advice)
        try:
            answer, check = self.llm.generate_checked(situation, history, advice)
        except LLMError as exc:
            base.reply = fallback_reply(advice, history) or base.reply
            base.source = f"{self.name}_fallback"
            base.details.update(error=str(exc), llm_ms=round((time.perf_counter() - started) * 1000))
            return base
        base.details.update(llm_ms=round((time.perf_counter() - started) * 1000), **check)
        return Decision(reply=answer.reply, tone=base.tone, confidence=state.confidence, source=self.name,
                        strategy=base.strategy, details=base.details)
