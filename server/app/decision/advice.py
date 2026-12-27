import re
from dataclasses import dataclass, replace

from ..prices import mentioned_numbers, offers
from ..stance import AGREEMENT, DISAGREEMENT, RULES, acceptable, known_prices, mentions_forbidden, read_phrase, scripted_reply, user_role
from .base import Decision, NegotiationBrief

NEGATIVE_STATES = ("злість", "напруга")
PRICE = re.compile(r"\d[\d ]*\d")


@dataclass(frozen=True)
class Advice:
    intent: str
    stance: str | None
    role: str | None
    concession: bool
    brief: NegotiationBrief
    allowed: set[int]
    known: set[int]
    last_phrase: str
    prepared: str
    script: str | None


def counterpart_phrases(dialogue: str) -> list[str]:
    parts = (line.partition(": ") for line in dialogue.splitlines())
    return [text for speaker, _, text in parts if speaker != "Я" and text]


def prepare_advice(dialogue: str, history: list[Decision], brief: NegotiationBrief, state: str) -> Advice:
    phrases = counterpart_phrases(dialogue)
    last = phrases[-1] if phrases else ""
    phrase = read_phrase(last, brief)
    intent = "sarcasm" if phrase.intent == "liking" and state in NEGATIVE_STATES else phrase.intent
    known = known_prices(brief)
    mine = "\n".join([line for line in dialogue.splitlines() if line.startswith("Я: ")] + [d.reply for d in history])
    conceded = mentioned_numbers(brief.concessions) - mentioned_numbers(f"{brief.context}\n{brief.goal}")
    refusals = sum(read_phrase(text, brief).stance == DISAGREEMENT for text in phrases)
    policy = RULES["concession"]
    concession = bool(brief.concessions.strip()) and phrase.stance != AGREEMENT and (
        phrase.stance == DISAGREEMENT and (refusals >= policy["after_refusals"] or intent in policy["at_once"])
        or bool(conceded & mentioned_numbers(mine)))

    named = offers(last, known)
    allowed = mentioned_numbers(f"{brief.context}\n{brief.goal}") | mentioned_numbers(mine)
    if mentions_forbidden(last, brief.red_line) and phrase.stance != AGREEMENT and intent != "installments":
        intent = "forbidden_term"
    offered = not brief.concessions.strip() or bool(conceded & mentioned_numbers(mine))
    if phrase.stance == DISAGREEMENT and offered and (
            refusals >= RULES["no_deal_after_refusals"] or intent == "leaving"):
        intent = "no_deal"
    allowed |= {price for price in named if acceptable(price, brief)}
    if concession:
        allowed |= mentioned_numbers(brief.concessions)
    if not mentioned_numbers(brief.red_line):
        allowed |= {n for n in mentioned_numbers("\n".join(phrases))
                    if user_role(brief) is None or not known or acceptable(n, brief)}
    shown = brief if concession else replace(brief, concessions="", red_line=PRICE.sub("(сума прихована)",
                                                                                      brief.red_line))
    return Advice(intent, phrase.stance, user_role(brief), concession, shown, allowed, known, last,
                  "\n".join((brief.context, brief.goal, brief.concessions)), scripted_reply(phrase, last, brief))
