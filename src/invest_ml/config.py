"""Settings read from the environment. Nothing secret is hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass

SCHEMA = "invest_ml"

# Label definitions. Change here, not inline, so every run records the same meaning.
SEVERE_FALL_DRAWDOWN = -0.30   # worse than -30% peak-to-trough within 12 months
REVENUE_DECEL_POINTS = 0.10    # growth falls by more than 10 percentage points
HORIZON_MONTHS = 12

# A model is only accepted if it beats the baseline by this much AUC on unseen years.
MIN_AUC_GAIN = 0.02

# Development years (test years up to 2021) are free for tuning through an inner walk-forward.
# Test years from HOLDOUT_FIRST_YEAR on are a locked holdout: scored once per merge candidate,
# never used to choose features, settings or anything else (docs/NIGHTLY.md, 10 Dec 2026).
DEV_LAST_TEST_YEAR = 2021
HOLDOUT_FIRST_YEAR = 2022


@dataclass(frozen=True)
class Settings:
    database_url: str | None
    sec_user_agent: str | None
    price_provider: str | None
    price_api_key: str | None


def load() -> Settings:
    return Settings(
        database_url=os.environ.get("DATABASE_URL"),
        sec_user_agent=os.environ.get("SEC_USER_AGENT"),
        price_provider=os.environ.get("PRICE_PROVIDER") or None,
        price_api_key=os.environ.get("PRICE_API_KEY") or None,
    )


def require(value: str | None, name: str) -> str:
    if not value:
        raise RuntimeError(f"{name} is not set. See .env.example.")
    return value
