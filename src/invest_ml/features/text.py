"""Annual report text signals: how much the wording changed and how often themes appear.

Based on Cohen, Malloy and Nguyen, "Lazy Prices": firms that quietly change their 10-K
language, especially risk factors, have tended to do worse afterwards.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"[a-z][a-z\-]+")
_RISK_START = re.compile(r"item\s*1a\.?\s*risk\s*factors", re.IGNORECASE)
_RISK_END = re.compile(r"item\s*1b\.?|item\s*2\.?\s*properties", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def cosine(a: str, b: str) -> float:
    """Cosine similarity of word-count vectors (1 = identical wording)."""
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    if not ca or not cb:
        return float("nan")
    keys = set(ca) | set(cb)
    va = np.array([ca[k] for k in keys], dtype=float)
    vb = np.array([cb[k] for k in keys], dtype=float)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def risk_section(text: str) -> str:
    """Item 1A. Skips the table of contents by taking the longest candidate section."""
    best = ""
    for m in _RISK_START.finditer(text):
        end = _RISK_END.search(text, m.end())
        chunk = text[m.end(): end.start() if end else m.end() + 200_000]
        if len(chunk) > len(best):
            best = chunk
    return best


def theme_mentions(text: str, terms_by_theme: dict[str, list[str]]) -> dict[str, float]:
    """Mentions per 10,000 words for each theme's terms."""
    low = text.lower()
    n_words = max(len(tokens(low)), 1)
    return {
        slug: round(sum(low.count(term.lower()) for term in terms) * 10_000 / n_words, 3)
        for slug, terms in terms_by_theme.items()
    }


def filing_signals(text: str, prev_text: str | None, terms_by_theme: dict[str, list[str]]) -> dict:
    risk = risk_section(text)
    out = {
        "risk_words": len(tokens(risk)),
        "theme_mentions": theme_mentions(text, terms_by_theme),
        "sim_prev_full": None,
        "sim_prev_risk": None,
    }
    if prev_text:
        out["sim_prev_full"] = cosine(text, prev_text)
        prev_risk = risk_section(prev_text)
        if risk and prev_risk:
            out["sim_prev_risk"] = cosine(risk, prev_risk)
    return out
