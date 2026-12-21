"""Ticker extraction shared by the agents and the retriever.

The previous per-agent helpers only matched upper-case symbols ("AAPL"), so a
natural question like "What was Apple's revenue?" never reached the analyst or
forecasting agents. Company names and common aliases are now recognised too.
"""

from __future__ import annotations

import re

KNOWN_TICKERS: frozenset[str] = frozenset(
    {"AAPL", "MSFT", "GOOGL", "GOOG", "META", "AMZN", "NVDA", "TSLA", "JPM", "V", "WMT"}
)

# alias (lower-case) → canonical ticker
_ALIASES: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "meta": "META",
    "facebook": "META",
    "amazon": "AMZN",
    "nvidia": "NVDA",
    "tesla": "TSLA",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "visa": "V",
    "walmart": "WMT",
}

_SYMBOL_RE = re.compile(r"(?<![A-Za-z])\$?([A-Z]{1,5})(?![A-Za-z])")
_ALIAS_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in sorted(_ALIASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def extract_tickers(question: str) -> list[str]:
    """Return known tickers mentioned in ``question``, in order of first mention.

    Single-letter symbols (Visa's "V") are only accepted with a ``$`` prefix so
    that "Part V" or "Item V" in a question are not read as tickers.
    """
    found: list[tuple[int, str]] = []

    for m in _SYMBOL_RE.finditer(question):
        symbol = m.group(1)
        if symbol not in KNOWN_TICKERS:
            continue
        if len(symbol) == 1 and not m.group(0).startswith("$"):
            continue
        found.append((m.start(), "GOOGL" if symbol == "GOOG" else symbol))

    for m in _ALIAS_RE.finditer(question):
        found.append((m.start(), _ALIASES[m.group(1).lower()]))

    ordered: list[str] = []
    for _, ticker in sorted(found):
        if ticker not in ordered:
            ordered.append(ticker)
    return ordered
