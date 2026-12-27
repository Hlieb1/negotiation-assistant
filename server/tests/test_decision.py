import json

import httpx
import pytest

from app.config import SERVER_DIR, Settings
from app.decision.advice import prepare_advice
from app.decision.base import STRATEGIES, Decision, NegotiationBrief, StateVector
from app.decision.fuzzy import FuzzyDecision, build_variables, parse_rules
from app.decision.hybrid import HybridDecision
from app.decision.llm import LLMDecision, describe_voice, find_problems
from app.hint import HintPolicy
from app.prices import mentioned_numbers

SETTINGS = Settings()
RULES = SERVER_DIR / SETTINGS.decision.fuzzy_rules_path
REPLIES = SERVER_DIR / SETTINGS.decision.replies_path
PROMPT = SERVER_DIR / SETTINGS.decision.llm.prompt_path
STATES = ("злість", "напруга", "сумнів", "згода", "нейтральний")


def state(main: str, degree: float = 0.6, confidence: float = 0.5) -> StateVector:
    rest = (1 - degree) / (len(STATES) - 1)
    return StateVector(main, {s: degree if s == main else rest for s in STATES}, confidence)


@pytest.fixture(scope="module")
def fuzzy() -> FuzzyDecision:
    return FuzzyDecision(RULES, REPLIES, seed=0)


def test_rule_base_size_and_vocabulary(fuzzy):
    assert 15 <= len(fuzzy.rules) <= 30
    inputs, outputs = build_variables()
    with pytest.raises(ValueError, match="bad clause"):
        parse_rules("IF anger IS furious THEN calm IS strong", inputs, outputs)
    with pytest.raises(ValueError, match="mixing"):
        parse_rules("IF anger IS high AND doubt IS low OR tension IS high THEN calm IS strong", inputs, outputs)


@pytest.mark.parametrize("main, strategy, tone", [
    ("злість", "calm", "soft"),
    ("напруга", "calm", "soft"),
    ("сумнів", "clarify", "neutral"),
    ("згода", "close", "firm"),
    ("нейтральний", "argue", "neutral"),
])
def test_fuzzy_strategy_for_each_state(fuzzy, main, strategy, tone):
    decision = fuzzy.decide(state(main), {}, "", [])
    assert decision.strategy == strategy and decision.details["tone_level"] == tone
    assert set(decision.details["activations"]) == set(STRATEGIES)


def test_fuzzy_never_closes_on_anger_even_with_low_confidence(fuzzy):
    for confidence in (0.05, 0.15, 0.5, 0.9):
        assert fuzzy.decide(state("злість", 0.45, confidence), {}, "", []).strategy == "calm"


def test_replies_do_not_repeat_in_a_row(fuzzy):
    history: list[Decision] = []
    for _ in range(12):
        decision = fuzzy.decide(state("згода"), {}, "", history)
        assert decision.reply not in {d.reply for d in history[-3:]}
        history.append(decision)


def test_replies_bank_has_three_to_five_per_strategy():
    replies = json.loads(REPLIES.read_text("utf-8"))["replies"]
    assert set(replies) == set(STRATEGIES)
    assert all(3 <= len(options) <= 5 for options in replies.values())


def llm_with(handler, fuzzy, timeout_s=1.0) -> LLMDecision:
    module = LLMDecision("http://llm", "test", PROMPT, fuzzy, timeout_s=timeout_s)
    module._client = httpx.Client(base_url="http://llm", transport=httpx.MockTransport(handler))
    return module


def chat_response(content: str) -> httpx.Response:
    return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})


def test_llm_valid_json_reply(fuzzy):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return chat_response('{"reply": "Що саме вас турбує?", "tone": "спокійний"}')

    decision = llm_with(handler, fuzzy).decide(state("сумнів"), {"pause_ratio": 1.5}, "Не знаю...", [])
    assert decision.source == "llm" and decision.reply == "Що саме вас турбує?"
    assert seen["format"]["required"] == ["reply", "tone"] and seen["think"] is False
    assert "вагається" in seen["messages"][-1]["content"] and "Не знаю" in seen["messages"][-1]["content"]


@pytest.mark.parametrize("content", ['{"reply": "так"}', "не json", '{"reply": "", "tone": "x"}'])
def test_llm_invalid_output_falls_back_to_fuzzy(fuzzy, content):
    decision = llm_with(lambda r: chat_response(content), fuzzy).decide(state("згода"), {}, "", [])
    assert decision.source == "llm_fallback" and decision.strategy == "close"


def test_llm_timeout_falls_back(fuzzy):
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    decision = llm_with(handler, fuzzy).decide(state("злість"), {}, "", [])
    assert decision.source == "llm_fallback" and decision.details["error"] == "timeout"


def test_hybrid_keeps_fuzzy_strategy_and_tone(fuzzy):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return chat_response('{"reply": "Розумію вас, давайте спокійно розберемося.", "tone": "різкий"}')

    decision = HybridDecision(fuzzy, llm_with(handler, fuzzy)).decide(state("злість"), {}, "", [])
    assert decision.source == "hybrid" and decision.strategy == "calm"
    assert decision.tone == "м'який, спокійний, повільніше"
    assert "Обов'язкова стратегія: заспокоїти" in seen["messages"][-1]["content"]


def test_describe_voice():
    assert describe_voice({}) == "голос звичний для цього співрозмовника"
    text = describe_voice({"loudness_db": 2.0, "speech_rate": -1.5, "pitch_st": 0.3})
    assert "голосніше" in text and "повільніше" in text and "тон" not in text


def test_hint_policy_rate_stability_and_change():
    policy = HintPolicy(min_interval_s=4, stable_s=1, min_confidence=0.1)
    angry = state("злість")
    assert not policy.should_hint(angry, 0)
    assert policy.should_hint(angry, 1000)
    assert not policy.should_hint(angry, 9000)
    calm = state("нейтральний")
    assert not policy.should_hint(calm, 3000)
    assert not policy.should_hint(calm, 4500)
    assert policy.should_hint(calm, 5000)
    assert not policy.should_hint(state("згода", confidence=0.05), 20000)


def test_number_guard_retries_then_falls_back(fuzzy):
    replies = iter(['{"reply": "Давайте за 8 тисяч.", "tone": "спокійний"}',
                    '{"reply": "Добре, тоді 9 000.", "tone": "спокійний"}'])
    module = llm_with(lambda r: chat_response(next(replies)), fuzzy)
    decision = module.decide(state("сумнів"), {}, "Співрозмовник: Дорого.", [],
                             NegotiationBrief("Продаю за 10 000 грн"))
    assert decision.source == "llm_fallback" and "price" in decision.details["error"]


def test_number_guard_accepts_numbers_from_context(fuzzy):
    replies = iter(['{"reply": "Ціна 10 тисяч справедлива для такого стану.", "tone": "впевнений"}'])
    module = llm_with(lambda r: chat_response(next(replies)), fuzzy)
    decision = module.decide(state("сумнів"), {}, "Співрозмовник: Дорого.", [],
                             NegotiationBrief("Продаю за 10000 грн"))
    assert decision.source == "llm" and decision.details["retries"] == 0


@pytest.mark.parametrize("text, expected", [
    ("дві тисячі", {2000}), ("дев'ять тисяч", {9000}), ("п’ятнадцять тисяч", {15000}),
    ("двадцять п'ять тисяч", {25000}), ("за 9 500 або 10 тисяч", {9500, 10000}), ("5 хвилин, 20 %", set()),
])
def test_mentioned_numbers(text, expected):
    assert mentioned_numbers(text) == expected


def test_red_line_is_not_revealed_unless_already_said(fuzzy):
    brief = NegotiationBrief("Продаю велосипед", "10 000 грн", "9 500 грн", "не дешевше 9 000 грн")
    answers = ['{"reply": "Моя межа — 9 000.", "tone": "спокійний"}', '{"reply": "Можу віддати за 9 500.", "tone": "спокійний"}']
    replies = iter(answers)
    decision = llm_with(lambda r: chat_response(next(replies)), fuzzy).decide(
        state("сумнів"), {}, "Співрозмовник: Дорого.\nСпіврозмовник: Все одно дорого.", [], brief)
    assert decision.reply == "Можу віддати за 9 500." and decision.details["rejected"] == ["price"]
    replies = iter(answers)
    decision = llm_with(lambda r: chat_response(next(replies)), fuzzy).decide(
        state("сумнів"), {}, "Співрозмовник: Дорого.\nСпіврозмовник: Даю 8 тисяч.", [], brief)
    assert decision.details["rejected"] == ["price"]


def test_reply_does_not_agree_with_a_refusal_or_repeat_itself(fuzzy):
    dialogue = "Співрозмовник: Нєт, це занадто багато!"
    answers = iter(['{"reply": "Погоджуюсь, ціна висока.", "tone": "спокійний"}',
                    '{"reply": "Ланцюг новий, тому ціна чесна.", "tone": "спокійний"}'])
    decision = llm_with(lambda r: chat_response(next(answers)), fuzzy).decide(state("злість"), {}, dialogue, [])
    assert decision.reply.startswith("Ланцюг") and decision.details["rejected"] == ["false_agreement"]
    answers = iter(['{"reply": "Погоджуюсь.", "tone": "спокійний"}'] * 2)
    decision = llm_with(lambda r: chat_response(next(answers)), fuzzy).decide(state("злість"), {}, dialogue, [])
    assert decision.source == "llm_fallback"
    answers = iter(['{"reply": "Ланцюг новий, тому ціна чесна.", "tone": "спокійний"}',
                    '{"reply": "Що для вас найважливіше?", "tone": "спокійний"}'])
    before = [Decision("Ланцюг новий, тому ціна чесна!", "", 1.0, "llm")]
    decision = llm_with(lambda r: chat_response(next(answers)), fuzzy).decide(state("злість"), {}, dialogue, before)
    assert decision.reply == "Що для вас найважливіше?"


def test_counterpart_price_is_not_accepted_when_red_line_is_set(fuzzy):
    replies = ['{"reply": "Вісім тисяч — добра ціна.", "tone": "теплий"}'] * 2
    dialogue = "Я: Прошу 10 000.\nСпіврозмовник: Можу дати вісім тисяч."
    for red_line, source in (("не дешевше 9 000 грн", "llm_fallback"), ("", "llm")):
        answers = iter(replies)
        decision = llm_with(lambda r: chat_response(next(answers)), fuzzy).decide(
            state("згода"), {}, dialogue, [], NegotiationBrief("Продаю велосипед", red_line=red_line))
        assert decision.source == source


BIKE = NegotiationBrief("Продаю велосипед, торік замінено ланцюг", "Продати за 10 000 грн",
                        "9 500 грн, якщо забере сьогодні", "Не дешевше 9 500 грн, без розстрочки")


@pytest.mark.parametrize("dialogue, concession", [
    ("Співрозмовник: Дорого.", False),
    ("Співрозмовник: Дорого.\nСпіврозмовник: Ні, давайте за 9.", True),
    ("Співрозмовник: Або дев'ять, або я пішов.", True),
    ("Співрозмовник: Дорого.\nСпіврозмовник: Добре, беру за десять тисяч.", False),
    ("Я: Можу за 9 500.\nСпіврозмовник: А який стан?", True),
    ("Співрозмовник: А який стан?", False),
])
def test_concession_is_kept_until_it_is_needed(dialogue, concession):
    advice = prepare_advice(dialogue, [], BIKE, "нейтральний")
    assert advice.concession is concession
    assert (9500 in advice.allowed) is concession
    assert ("9 500" in advice.brief.describe()) is concession


@pytest.mark.parametrize("reply, problem", [
    ("Добре, візьму за дев'ять.", "price"), ("Можу знизити ціну.", "discount"), ("Додам ще кілька аксесуарів.", "claim"),
    ("Погоджуюсь, ціна висока.", "false_agreement"), ("Заберу сьогодні за 10 000.", "role"), ("Да, це так.", "language"),
])
def test_bad_replies_are_found(reply, problem):
    assert problem in find_problems(reply, [], prepare_advice("Співрозмовник: Дорого.", [], BIKE, "сумнів"))


def test_good_reply_has_no_problems():
    advice = prepare_advice("Співрозмовник: Дорого.", [], BIKE, "сумнів")
    assert find_problems("Розумію. Торік замінено ланцюг, тому прошу 10 000.", [], advice) == {}


def test_question_about_agreement_is_not_an_agreement():
    advice = prepare_advice("Співрозмовник: Дорого.", [], BIKE, "сумнів")
    assert find_problems("За якої умови ви погодилися б сьогодні?", [], advice) == {}
    assert "false_agreement" in find_problems("Погодились, забирайте.", [], advice)


def test_a_smile_without_words_does_not_close_the_deal(fuzzy):
    happy = state("згода")
    happy.agreed = False
    assert fuzzy.decide(happy, {}, "", []).strategy == "argue"
    angry = state("злість")
    angry.agreed = True
    assert fuzzy.decide(angry, {}, "", []).strategy == "close"


@pytest.mark.parametrize("dialogue, red_line, intent", [
    ("Співрозмовник: Дайте мені передоплату спочатку.", "Без передоплати", "forbidden_term"),
    ("Співрозмовник: Дорого.", "Без передоплати", "refusal"),
    ("Я: Можу за 9 500.\nСпіврозмовник: Дорого.\nСпіврозмовник: Ні.\nСпіврозмовник: Ні, не буду.", "", "no_deal"),
    ("Я: Можу за 9 500.\nСпіврозмовник: Все, до побачення.", "", "no_deal"),
    ("Співрозмовник: Все, до побачення.", "", "leaving"),
])
def test_red_line_terms_and_end_of_talk(dialogue, red_line, intent):
    brief = NegotiationBrief(BIKE.context, BIKE.goal, BIKE.concessions, red_line)
    assert prepare_advice(dialogue, [], brief, "нейтральний").intent == intent


@pytest.mark.parametrize("reply, problem", [
    ("Добре, передоплата можлива.", "red_line"), ("Інший покупець вже чекає.", "rude"),
    ("Ви ще пошкодуєте.", "rude"), ("10 000 — мінімум.", "final_price"),
])
def test_red_line_terms_and_pressure_are_rejected(reply, problem):
    brief = NegotiationBrief(BIKE.context, BIKE.goal, BIKE.concessions, "Без передоплати")
    advice = prepare_advice("Співрозмовник: Дорого.", [], brief, "сумнів")
    assert problem in find_problems(reply, [], advice)
    assert not find_problems("Передоплату не беру. Що ще для вас важливо?", [], advice)
