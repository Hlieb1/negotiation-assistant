import pytest

from app.reading import ReadingDetector

REPLY = "Погоджуюсь, стан справжній. Якщо заберете сьогодні, можу зробити по 9 500."


def detector() -> ReadingDetector:
    found = ReadingDetector()
    found.add_reply(REPLY, 1000)
    return found


@pytest.mark.parametrize("text, expected", [
    ("Погоджую, стан справжній, якщо зберете сьогодні, можу зробити по 9 500", True),
    ("якщо заберете сьогодні, можу зробити", True),
    ("Погоджусь!", True),
    ("Добре, за 9 500 заберу сьогодні", False),
    ("Яка ваша найнижча ціна?", False),
    ("Можу дати 8 000", False),
    ("А можна в розстрочку на 3 місяці", False),
    ("Сьогодні", False),
    ("", False),
])
def test_reading_is_told_from_an_answer(text, expected):
    assert detector().is_reading(text, 5000) == expected


def test_short_fragment_counts_only_while_reading_continues():
    found = detector()
    assert found.is_reading("Погоджуюсь, стан справжній", 5000)
    assert found.is_reading("9 500", 8000)
    assert not found.is_reading("9 500", 25_000)


def test_agreement_repeating_the_offer_is_not_reading():
    found = ReadingDetector()
    found.add_reply("Погодимось на 9 500, якщо заберете сьогодні. В розстрочку — ні.", 1000)
    assert not found.is_reading("Добре, за 9 500 заберу сьогодні", 5000)


def test_old_hint_is_forgotten():
    assert not detector().is_reading(REPLY, 40_000)
