"""Month-end adjusted prices for labels.

Not chosen yet. The provider MUST include delisted companies (bankruptcies, takeovers),
otherwise the training data only contains survivors and the model learns that falls are rarer
than they are. Free sources (Yahoo, Stooq) generally drop delisted tickers, so they are only
acceptable for a quick prototype, never for an accepted model.

Implement `fetch_monthly(ticker, start, end) -> list[{"month_end", "close_adj"}]` for the
chosen provider and register it in PROVIDERS.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

PROVIDERS: dict[str, Callable[[str, date, date], list[dict]]] = {}


def fetch_monthly(provider: str, ticker: str, start: date, end: date) -> list[dict]:
    if provider not in PROVIDERS:
        raise RuntimeError(
            f"Price provider {provider!r} is not implemented. Choose one that includes delisted "
            "companies, then add it to invest_ml/sources/prices.py."
        )
    return PROVIDERS[provider](ticker, start, end)
