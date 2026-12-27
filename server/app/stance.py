import re

import yaml

from .config import SERVER_DIR

DISAGREEMENT, AGREEMENT = "disagreement", "agreement"
TEXT_RULES: dict = yaml.safe_load((SERVER_DIR / "rules" / "text_rules.yaml").read_text(encoding="utf-8"))
PATTERNS = {name: re.compile("|".join(rule["patterns"]), re.IGNORECASE) for name, rule in TEXT_RULES.items()}


def phrase_stance(text: str) -> str | None:
    return next((name for name, pattern in PATTERNS.items() if pattern.search(text)), None)
