import re
from dataclasses import dataclass

import yaml

from .config import SERVER_DIR
from .prices import mentioned_numbers, offers

DISAGREEMENT, AGREEMENT = "disagreement", "agreement"
SELLER, BUYER = "seller", "buyer"
RULES: dict = yaml.safe_load((SERVER_DIR / "rules" / "text_rules.yaml").read_text(encoding="utf-8"))
TEXT_RULES: dict = RULES["stances"]
INTENTS: dict = RULES["intents"]


def _compile(patterns) -> re.Pattern:
    return re.compile(patterns if isinstance(patterns, str) else "|".join(patterns), re.IGNORECASE)


STANCES = {name: _compile(rule["patterns"]) for name, rule in TEXT_RULES.items()}
INTENT_PATTERNS = {name: _compile(rule["patterns"]) for name, rule in INTENTS.items() if "patterns" in rule}
URGENT = ("insult", "distrust", "leaving", "installments")
IDIOMS, GIVING, CONDITION = (_compile(RULES[key]) for key in ("idioms", "giving", "condition"))
SELLING = re.compile(r"\b(прода|здаю|здати|надаю|надати|пропоную)", re.IGNORECASE)
BUYING = re.compile(r"\b(купу|купит|купівл|придба|оренду|винайн|шукаю)", re.IGNORECASE)


@dataclass(frozen=True)
class Phrase:
    stance: str | None
    intent: str


def scripted_reply(phrase: Phrase, text: str, brief) -> str | None:
    if phrase.intent == RULES["scripted_if_missing"]:
        prepared = f"{brief.context} {brief.goal} {brief.concessions}".lower()
        subjects = [m.group(0).lower()[:4] for m in INTENT_PATTERNS[phrase.intent].finditer(text)]
        if not all(re.search(rf"\b{re.escape(subject)}", prepared) for subject in subjects):
            return INTENTS[phrase.intent]["reply"]
    forbidden = RULES["scripted_if_forbidden"].get(phrase.intent)
    if forbidden and re.search(forbidden, brief.red_line, re.IGNORECASE):
        return INTENTS[phrase.intent]["reply"]
    return None


def forbidden_terms(red_line: str) -> list[str]:
    return [word.lower()[:max(5, len(word) - 3)] for word in re.findall(r"\bбез\s+(\w{4,})", red_line, re.IGNORECASE)]


def mentions_forbidden(text: str, red_line: str) -> bool:
    return any(re.search(rf"\b{re.escape(term)}", text, re.IGNORECASE) for term in forbidden_terms(red_line))


def user_role(brief) -> str | None:
    for text in (brief.goal, brief.context) if brief else ():
        selling, buying = SELLING.search(text), BUYING.search(text)
        if selling or buying:
            return SELLER if selling and (not buying or selling.start() < buying.start()) else BUYER
    return None


def acceptable(price: int, brief) -> bool:
    limits = mentioned_numbers("\n".join((brief.goal, brief.concessions, brief.red_line))) \
        or mentioned_numbers(brief.context)
    role = user_role(brief)
    if role == SELLER:
        return price >= min(limits)
    if role == BUYER:
        return price <= max(limits)
    return price in limits


def known_prices(brief) -> set[int]:
    return mentioned_numbers("\n".join((brief.context, brief.goal, brief.concessions, brief.red_line))) \
        if brief else set()


def _stance(text: str, brief) -> tuple[str | None, bool]:
    named = offers(text, known_prices(brief))
    if any(not acceptable(price, brief) for price in named):
        return DISAGREEMENT, True
    refused = STANCES[DISAGREEMENT].search(GIVING.sub(" ", text) if named else text)
    agreed = STANCES[AGREEMENT].search(text) or (named and GIVING.search(text))
    if refused:
        return DISAGREEMENT, False
    if agreed:
        return (DISAGREEMENT if CONDITION.search(text) and not named else AGREEMENT), False
    return None, False


def read_phrase(text: str, brief=None) -> Phrase:
    text = IDIOMS.sub(" ", text)
    stance, low_offer = _stance(text, brief)
    matched = [name for name, pattern in INTENT_PATTERNS.items() if pattern.search(text)]
    urgent = next((name for name in matched if name in URGENT), None)
    if urgent:
        intent = urgent
    elif low_offer:
        intent = "competitor" if "competitor" in matched else "offer"
    elif stance == AGREEMENT:
        intent = "agreed"
    elif matched:
        intent = matched[0]
    else:
        intent = "refusal" if stance == DISAGREEMENT else "unknown"
    return Phrase(INTENTS[intent].get("stance", stance), intent)


def phrase_stance(text: str, brief=None) -> str | None:
    return read_phrase(text, brief).stance
