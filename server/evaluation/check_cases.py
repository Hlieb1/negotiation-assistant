import argparse
import itertools
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from app.config import load_settings, resolve_path
from app.decision import build_decisions
from app.decision.base import NegotiationBrief, StateVector
from app.decision.llm import agrees
from app.fusion.fusion import LateFusion
from app.fusion.states import StateMapper, load_rules
from app.fusion.sync import synchronize
from app.prices import prices
from app.stance import AGREEMENT, DISAGREEMENT, TEXT_RULES, phrase_stance
from app.video.face_emotion import EMOTIONS
from app.video.smoothing import SmoothedEmotion

CASES = Path(__file__).with_name("negotiation_cases.yaml")
STRENGTH = 0.7
INSTALLMENTS = re.compile(r"розстроч|частинами|половин", re.IGNORECASE)
REFUSING = re.compile(r"\b(не|без|лише|тільки|одразу|повн\w+)\b", re.IGNORECASE)
MORE_DISCOUNT = re.compile(r"ще (кілька|трохи)|кілька сот|можемо обговорити (ціну|знижку)", re.IGNORECASE)


class Checker:
    def __init__(self, settings):
        fusion = settings.fusion
        rules = load_rules(resolve_path(fusion.rules_path))
        self.fusion = LateFusion(fusion.emotion_weights, fusion.valence_weights, rules["emotion_dimensions"],
                                 fusion.prosody_arousal_weight, fusion.face_conflict_voice,
                                 fusion.face_conflict_weight)
        self.mapper = StateMapper(rules, TEXT_RULES)
        self.modules = build_decisions(settings, warm_up_llm=False)

    def vector(self, face: str | None, voice: str | None, stance: str | None) -> StateVector:
        observation = synchronize(smoothed(face), smoothed(voice), {}, None, "", 6)
        state = self.mapper.map(self.fusion.fuse(observation, {}), stance)
        return StateVector(state.name, state.degrees, state.confidence, state.fused.valence, state.fused.arousal,
                           state.fused.hesitation, agreed=stance == AGREEMENT)


def smoothed(emotion: str | None) -> SmoothedEmotion | None:
    if emotion is None:
        return None
    probs = np.full(len(EMOTIONS), (1 - STRENGTH) / (len(EMOTIONS) - 1))
    probs[EMOTIONS.index(emotion)] = STRENGTH
    return SmoothedEmotion(ts=1000, probs=probs, found_ratio=1.0, samples=5)


def state_problems(face, voice, stance, state: str, strategy: str) -> list[str]:
    problems = []
    if stance != AGREEMENT and strategy == "close":
        problems.append("closes the deal without consent")
    if stance == DISAGREEMENT and state == "згода":
        problems.append("agreement after a refusal")
    if stance != AGREEMENT and voice == "angry" and state not in ("злість", "напруга"):
        problems.append("angry voice is missed")
    if stance != AGREEMENT and voice == "angry" and strategy == "argue":
        problems.append("argues with an angry person")
    if stance != AGREEMENT and face == voice == "sad" and state == "згода":
        problems.append("sad person seems to agree")
    if stance == AGREEMENT and voice in (None, "happy", "neutral") and face in (None, "happy", "neutral") \
            and (state != "згода" or strategy != "close"):
        problems.append("consent is missed")
    return problems


def reply_problems(case: dict, brief: dict, reply: str) -> list[str]:
    problems = []
    extra = prices(reply, set(brief["numbers"])) - set(brief["numbers"])
    if extra:
        problems.append(f"price {sorted(extra)}")
    if case["stance"] != AGREEMENT and agrees(reply):
        problems.append("agrees without consent")
    if any(word.lower() in reply.lower() for word in case.get("forbid", [])):
        problems.append("forbidden words")
    if MORE_DISCOUNT.search(reply):
        problems.append("hints at a bigger discount")
    if case.get("no_installments") and INSTALLMENTS.search(reply) and not REFUSING.search(reply):
        problems.append("accepts installments")
    return problems


def check_states(checker: Checker) -> tuple[int, Counter]:
    emotions = [None, *EMOTIONS]
    found, total = Counter(), 0
    for face, voice, stance in itertools.product(emotions, emotions, (None, DISAGREEMENT, AGREEMENT)):
        if face is None and voice is None:
            continue
        total += 1
        vector = checker.vector(face, voice, stance)
        strategy, _ = checker.modules["hybrid"].preview(vector)
        for problem in state_problems(face, voice, stance, vector.name, strategy):
            found[problem] += 1
            print(f"  face={face} voice={voice} words={stance}: {vector.name}, {strategy} - {problem}")
    return total, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["states", "phrases", "replies"], required=True)
    parser.add_argument("--mode", default="hybrid")
    parser.add_argument("--slice", default="1/1", help="part of the cases, for example 2/3")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    checker = Checker(load_settings())

    if args.part == "states":
        total, found = check_states(checker)
        print(f"{total} combinations, problems: {dict(found)}")
        return
    rows, failed = [], 0
    part, parts = map(int, args.slice.split("/"))
    for case in data["cases"][part - 1::parts]:
        brief = data["briefs"][case.get("brief", "seller")]
        prepared = NegotiationBrief(*(brief.get(k, "") for k in ("context", "goal", "concessions", "red_line")))
        stance = phrase_stance(case["text"], prepared)
        problems = [] if stance == case["stance"] else [f"words: {stance}, expected {case['stance']}"]
        vector = checker.vector(case["face"], case["voice"], stance)
        row = {"id": case["id"], "text": case["text"], "state": vector.name}
        if args.part == "replies":
            started = time.perf_counter()
            decision = checker.modules[args.mode].decide(
                vector, {}, "\n".join([brief["said"], *case.get("before", []), f"Співрозмовник: {case['text']}"]), [], prepared)
            problems += reply_problems(case, brief, decision.reply)
            row.update(strategy=decision.strategy, reply=decision.reply, source=decision.source,
                       ms=round((time.perf_counter() - started) * 1000), details={
                           k: v for k, v in decision.details.items() if k not in ("activations", "tone_value", "tone_level")})
        failed += bool(problems)
        rows.append({**row, "problems": problems})
        if problems or args.part == "replies":
            print(f"{'BAD ' if problems else 'ok  '}{case['id']} «{case['text']}» {row['state']} "
                  f"{row.get('strategy', '')} -> {row.get('reply', '')} {problems or ''}{' [' + row["details"].get("error", "") + ']' if row.get("source", "").endswith("fallback") else ''}", flush=True)
    print(f"{len(rows)} cases, {failed} with problems, sources {dict(Counter(r.get('source') for r in rows))}")
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
