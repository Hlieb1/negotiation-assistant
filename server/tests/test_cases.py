import pytest
import yaml

from app.config import Settings
from app.decision.base import NegotiationBrief
from app.stance import phrase_stance
from evaluation.check_cases import CASES, Checker, check_states

DATA = yaml.safe_load(CASES.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda case: case["id"])
def test_meaning_of_phrase(case):
    brief = DATA["briefs"][case.get("brief", "seller")]
    prepared = NegotiationBrief(*(brief.get(k, "") for k in ("context", "goal", "concessions", "red_line")))
    assert phrase_stance(case["text"], prepared) == case["stance"]


def test_all_combinations_of_face_voice_and_words():
    total, problems = check_states(Checker(Settings()))
    assert total == 189 and not problems
