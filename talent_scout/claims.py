"""Check that every number the LLM writes is backed by the computed evidence.

The brief writer is told to use only numbers from the evidence, but a model can
still round, mix up or invent a figure. After generation, each piece of model
text is scanned for numbers; any number that doesn't match a number in the
evidence it may draw on (allowing for rounding and "165k"-style shorthand) is
"unsupported", and the text is replaced by the computed fact. Non-numeric
judgements ("demand is high") can't be checked this way and are left as written.
"""

from __future__ import annotations

import re
from typing import Iterable

# 1,234 / 1234 / 12.5, optionally followed by k (thousands). Ids and years are rare in briefs.
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(\s?[kK]\b)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.finditer(text or ""):
        x = float(m.group(1).replace(",", ""))
        out.append(x * 1000 if m.group(2) else x)
    return out


def allowed_numbers(texts: Iterable[str]) -> list[float]:
    return [x for t in texts for x in numbers_in(t)]


def _matches(x: float, allowed: list[float]) -> bool:
    # Rounding tolerance: 0.5 absolute (54% vs 53.7%) or 0.5% relative (USD 126,200 vs 126,225).
    return any(abs(x - a) <= max(0.51, 0.005 * a) for a in allowed)


def unsupported(text: str, allowed: list[float]) -> list[str]:
    """Numbers in ``text`` that match nothing in ``allowed``, as written."""
    bad = []
    for x in numbers_in(text):
        if not _matches(x, allowed):
            bad.append(f"{x:g}")
    return bad
