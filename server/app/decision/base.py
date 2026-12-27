from abc import ABC, abstractmethod
from dataclasses import dataclass, field

STATE_KEYS = {"злість": "anger", "напруга": "tension", "сумнів": "doubt", "згода": "agreement",
              "нейтральний": "neutral"}
STRATEGIES = ("calm", "argue", "clarify", "close", "pause")
STRATEGIES_UK = {
    "calm": "заспокоїти",
    "argue": "аргументувати",
    "clarify": "уточнити",
    "close": "закріпити домовленість",
    "pause": "пауза",
}


@dataclass
class StateVector:
    name: str
    degrees: dict[str, float]
    confidence: float
    valence: float = 0.0
    arousal: float = 0.5
    hesitation: float = 0.0
    agreed: bool | None = None


@dataclass
class Decision:
    reply: str
    tone: str
    confidence: float
    source: str
    strategy: str | None = None
    details: dict = field(default_factory=dict)


@dataclass(frozen=True)
class NegotiationBrief:
    context: str = ""
    goal: str = ""
    concessions: str = ""
    red_line: str = ""

    def describe(self) -> str:
        parts = [("Про що переговори", self.context), ("Мета користувача", self.goal),
                 ("Допустимі поступки", self.concessions),
                 ("Червона лінія (не переходь і не розкривай співрозмовнику)", self.red_line)]
        return "\n".join(f"{name}: {text.strip()}" for name, text in parts if text.strip()) \
            or "Контекст переговорів не задано."

    def speakable(self) -> str:
        return "\n".join((self.context, self.goal, self.concessions))


class DecisionModule(ABC):
    name: str

    @abstractmethod
    def decide(self, state: StateVector, voice_features: dict, transcript: str,
               history: list[Decision], brief: NegotiationBrief = NegotiationBrief()) -> Decision:
        ...

    def preview(self, state: StateVector) -> tuple[str | None, str]:
        return None, ""

    def warm_up(self) -> None:
        pass
