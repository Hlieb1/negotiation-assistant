import re
from collections import deque
from difflib import SequenceMatcher

SAME_WORD = 0.7
SHORT_PHRASE = 2


def split_words(text: str) -> list[str]:
    joined = re.sub(r"(?<=\d)\s(?=\d{3}\b)", "", text.lower().replace("’", "'"))
    return re.findall(r"[\w']+", joined)


def same_word(a: str, b: str) -> bool:
    if a.isdigit() or b.isdigit():
        return a == b
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= SAME_WORD


def common_in_order(phrase: list[str], reply: list[str]) -> int:
    row = [0] * (len(reply) + 1)
    for word in phrase:
        previous = 0
        for j, other in enumerate(reply, 1):
            previous, row[j] = row[j], previous + 1 if same_word(word, other) else max(row[j], row[j - 1])
    return row[-1]


class ReadingDetector:
    def __init__(self, min_share: float = 0.7, window_s: float = 30.0, short_window_s: float = 10.0,
                 history: int = 3):
        self.min_share = min_share
        self.window_ms = window_s * 1000
        self.short_window_ms = short_window_s * 1000
        self._replies: deque[tuple[list[str], int]] = deque(maxlen=history)
        self._last_read_ms: int | None = None

    def add_reply(self, reply: str, now_ms: int) -> None:
        self._replies.append((split_words(reply), now_ms))

    def is_reading(self, text: str, now_ms: int) -> bool:
        phrase = split_words(text)
        continues = self._last_read_ms is not None and now_ms - self._last_read_ms <= self.short_window_ms
        found = bool(phrase) and any(self._matches(phrase, reply, now_ms - shown_ms, continues)
                                     for reply, shown_ms in self._replies)
        if found:
            self._last_read_ms = now_ms
        return found

    def _matches(self, phrase: list[str], reply: list[str], age_ms: int, continues: bool) -> bool:
        if not 0 <= age_ms <= self.window_ms:
            return False
        if len(phrase) > SHORT_PHRASE:
            return common_in_order(phrase, reply) / len(phrase) >= self.min_share
        size = len(phrase)
        starts = [i for i in range(len(reply) - size + 1)
                  if all(same_word(a, b) for a, b in zip(phrase, reply[i:i + size]))]
        return (0 in starts and age_ms <= self.short_window_ms) or (bool(starts) and continues)
