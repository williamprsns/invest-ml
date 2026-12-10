# CLAUDE.md for invest-ml

1. Follow William's engineering manual: GitHub is the source of truth, Supabase migrations go in `supabase/migrations` as timestamped SQL, every new table gets RLS and explicit policies, conventional commits.
2. Python 3.12, pandas, scikit-learn, psycopg. Run `ruff check src tests` and `pytest -q` before every commit.
3. Never break point-in-time: features may only use data with a date on or before the as-of date. Add a test for any new feature that proves it.
4. Never weaken the acceptance rule in `model.py` or the label definitions in `config.py` to get a model accepted. Changing them needs William's say-so, recorded in the commit message.
5. Store only public company data in `invest_ml`. Never his balances, positions or personal details.
6. The SEC User-Agent comes from the `SEC_USER_AGENT` secret only. Never hardcode a name or email.
