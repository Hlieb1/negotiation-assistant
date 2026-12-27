import re

DIGITS = re.compile(r"(\d[\d ]*\d|\d)(?:[.,](\d+))?\s*(тис|тыс)?", re.IGNORECASE)
NUMERALS = {"одн": 1, "дв": 2, "три": 3, "трь": 3, "чотир": 4, "четыр": 4, "п'ят": 5, "пят": 5, "шіст": 6, "шест": 6,
            "сім": 7, "сем": 7, "вісім": 8, "восьм": 8, "восем": 8, "дев'ят": 9, "девят": 9, "десят": 10,
            "одинадцят": 11, "дванадцят": 12, "тринадцят": 13, "чотирнадцят": 14, "четырнадцат": 14,
            "п'ятнадцят": 15, "пятнадцат": 15, "шістнадцят": 16, "сімнадцят": 17, "вісімнадцят": 18,
            "дев'ятнадцят": 19, "двадцят": 20, "тридцят": 30, "сорок": 40, "п'ятдесят": 50, "шістдесят": 60,
            "сімдесят": 70, "вісімдесят": 80, "дев'яност": 90}
NUMERAL_STEMS = sorted(NUMERALS, key=len, reverse=True)
NUMERAL_ENDINGS = re.compile(r"(ь|и|а|і|е|у|ох|ьох|ьома|ма|ми|им|ими|о|)")
HUNDREDS = {"двісті": 200, "двести": 200, "триста": 300, "чотириста": 400, "четыреста": 400, "п'ятсот": 500,
            "пятьсот": 500, "шістсот": 600, "шестьсот": 600, "сімсот": 700, "семьсот": 700, "вісімсот": 800,
            "восемьсот": 800, "дев'ятсот": 900, "девятьсот": 900}
BEFORE_PRICE = {"за", "по", "до", "від", "от", "менше", "меньше", "більше", "больше", "дешевше", "ніж", "давайте"}
UNITS = re.compile(r"(шт|хв|мин|хвил|год|час|дн|день|доб|тиж|недел|міс|мес|рок|рік|год|лет|км|кіл|метр|раз(?!ом)|процент|відсот"
                   r"|покуп|люд|крок|пункт)")
MIN_CHECKED_NUMBER = 100


def _words(text: str) -> list[str]:
    return re.findall(r"[\w']+", re.sub("[’ʼ]", "'", text.lower()))


def numeral(word: str) -> int:
    return next((NUMERALS[stem] for stem in NUMERAL_STEMS if word.startswith(stem)), 0)


def _exact_numeral(word: str) -> int:
    if word.isdigit():
        return int(word) if len(word) <= 2 else 0
    return next((NUMERALS[stem] for stem in NUMERAL_STEMS
                 if word.startswith(stem) and NUMERAL_ENDINGS.fullmatch(word[len(stem):])), 0)


def mentioned_numbers(text: str) -> set[int]:
    values = set()
    for digits, fraction, thousands in DIGITS.findall(text):
        value = int(digits.replace(" ", ""))
        values.add(round((value + float(f"0.{fraction or 0}")) * 1000) if thousands else value)
    words = _words(text)
    for i, word in enumerate(words):
        if i and word.startswith(("тис", "тыс")):
            value = numeral(words[i - 1])
            if i > 1 and 0 < value < 10 and numeral(words[i - 2]) >= 20:
                value += numeral(words[i - 2])
            values.add(value * 1000)
    return {v for v in values if v >= MIN_CHECKED_NUMBER}


def _short_prices(text: str, known: set[int]) -> set[int]:
    if not known or max(known) < 1000:
        return set()
    words, values = _words(text), set()
    for i, word in enumerate(words):
        value = _exact_numeral(word)
        following = words[i + 1] if i + 1 < len(words) else ""
        if not value or word.isdigit() and following.isdigit():
            continue
        if value >= 20 and 0 < _exact_numeral(following) < 10:
            value += _exact_numeral(following)
            following = words[i + 2] if i + 2 < len(words) else ""
        elif i and _exact_numeral(words[i - 1]) >= 20 and value < 10:
            continue
        if following.startswith(("тис", "тыс")):
            hundreds = HUNDREDS.get(words[i + 2], 0) if i + 2 < len(words) else 0
            if hundreds:
                values.add(value * 1000 + hundreds)
        elif following in HUNDREDS:
            values.add(value * 1000 + HUNDREDS[following])
        elif (i == 0 or words[i - 1] in BEFORE_PRICE) and not UNITS.match(following):
            if any(0.5 * k <= value * 1000 <= 1.5 * k for k in known):
                values.add(value * 1000)
    return values


def prices(text: str, known: set[int]) -> set[int]:
    short = _short_prices(text, known)
    return {v for v in mentioned_numbers(text) if v not in {s // 1000 * 1000 for s in short if s % 1000}} | short


def offers(text: str, known: set[int]) -> set[int]:
    if not known:
        return set()
    with_units = {int(n.replace(" ", "")) for n, unit in re.findall(r"(\d[\d ]*\d)\s*([^\W\d]+)", text.lower())
                  if UNITS.match(unit)}
    return {v for v in prices(text, known) - with_units if 0.2 * min(known) <= v <= 3 * max(known)}
