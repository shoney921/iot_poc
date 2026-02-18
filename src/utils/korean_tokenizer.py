from __future__ import annotations

import re
from dataclasses import dataclass

from kiwipiepy import Kiwi


@dataclass
class Token:
    form: str       # surface form
    tag: str        # POS tag (e.g. NNG, VV, NNP)
    start: int
    end: int


class KoreanTokenizer:
    """Wrapper around Kiwi morphological analyzer."""

    _instance: KoreanTokenizer | None = None
    _kiwi: Kiwi | None = None

    def __new__(cls) -> KoreanTokenizer:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._kiwi = Kiwi()
        return cls._instance

    def tokenize(self, text: str) -> list[Token]:
        if not text or not text.strip():
            return []
        result = self._kiwi.tokenize(text)
        return [
            Token(form=t.form, tag=t.tag, start=t.start, end=t.end)
            for t in result
        ]

    def nouns(self, text: str) -> list[str]:
        """Extract nouns (NNG, NNP, NNB)."""
        tokens = self.tokenize(text)
        return [t.form for t in tokens if t.tag.startswith("NN")]

    def verbs(self, text: str) -> list[str]:
        """Extract verb stems (VV, VA, VX)."""
        tokens = self.tokenize(text)
        return [t.form for t in tokens if t.tag.startswith("V")]

    def extract_numbers(self, text: str) -> list[int | float]:
        """Extract numeric values from text."""
        numbers = []
        # Match Korean number patterns like "24도", "60%"
        for m in re.finditer(r"(\d+(?:\.\d+)?)", text):
            val = m.group(1)
            numbers.append(float(val) if "." in val else int(val))
        # Also check Kiwi tokens for number tags
        for t in self.tokenize(text):
            if t.tag in ("SN",) and t.form.isdigit():
                num = int(t.form)
                if num not in numbers:
                    numbers.append(num)
        return numbers

    def stems(self, text: str) -> list[str]:
        """Extract all meaningful stems (nouns + verb stems)."""
        tokens = self.tokenize(text)
        return [
            t.form
            for t in tokens
            if t.tag.startswith(("NN", "V", "MA"))
        ]
