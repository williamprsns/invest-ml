# invest-ml

A model that estimates, for each listed US company, the chance of a severe fall (worse than -30%) in the next 12 months. It is built to catch the kind of slow-building disruption that headline numbers miss, such as AI replacing a company's service, by combining:

1. How exposed a company is to long-term themes (AI substitution, quantum, war, US-China, stablecoins and others), measured from the wording of its own annual reports.
2. How fast each theme is heating up in world news compared with its own past (GDELT, weekly, from 2017).
3. How much a company's 10-K wording, especially its risk factors, changed from last year ("Lazy Prices").
4. Point-in-time fundamentals from SEC filings: growth and its slowdown, margins, cash conversion, return on capital, debt, dilution and stock pay.

The score feeds the bear case in the `invest-evaluate` skill and the nightly portfolio email. It never makes a buy or sell decision on its own.

## Rules that keep it honest

A test (`test_no_training_row_overlaps_test_outcomes`) checks that no training example's 12-month outcome reaches into its test year, and features are chosen only from years before the first test year.

1. Point in time: every feature uses only filings and news public on the as-of date. Restatements never overwrite the first-reported value.
2. Embargo: training uses only examples whose 12-month outcome was known before the test period starts.
3. Survivorship: delisted companies must stay in the data. The price provider must include them.
4. Acceptance: a run writes scores only if, on all out-of-sample predictions pooled, it beats a simple logistic-regression baseline by at least 0.02 AUC and the 95% lower bound of that gain (bootstrap over companies) is above zero. Since 11 Dec 2026 (stricter, under William's nightly permissions) the same rule must also hold on the development test years alone (to 2021), and on the locked holdout (2022 onwards, scored once per merge candidate, never used to choose anything) the 95% lower bound of the gain must be above zero. Otherwise the run is saved as `rejected`.

## Where things live

1. Code: this repo. Tests run on every push (`ci.yml`).
2. Data and results: Supabase project TreeNav Production, schema `invest_ml` (migration in `supabase/migrations`). Server-side access only: anon and authenticated are denied by grants and RLS. Public company data only.
3. Schedules: `weekly-attention.yml` (Mondays) and `monthly-refresh.yml` (1st of the month).

## Secrets

Kept in Infisical (project "Invest ML", Production) and synced to the repo's GitHub Actions secrets.

1. `INVEST_ML_DB_PASSWORD`: password of the `invest_ml_writer` Postgres role, which can only touch the `invest_ml` schema (migration `20261210205000`). Generated in Infisical; set on the role with `alter role invest_ml_writer with password '...'`.
2. `SEC_USER_AGENT`: name and contact email, required by the SEC on every request.
3. `NASDAQ_DATA_LINK_API_KEY` (free): one-off download of the frozen Quandl WIKI prices.
4. `TIINGO_API_KEY` (free, 500 symbols a month): prices of companies that delisted after 2018.

## Free survivorship handling

Paid survivorship-free price data costs more than this project could return, so labels are built from free sources:

1. SEC filings say when and why each company left the market (`delistings`): bankruptcy (8-K item 1.03) and exchange removal (3.01) count as severe falls; takeovers (5.01 or merger forms) do not; anything unclear is left out of training.
2. Quandl WIKI gives 2009-2018 prices for ~3,000 companies, including ones that delisted before April 2018; Tiingo's free tier (500 symbols a month) extends them to today and covers later delistings, unclear exits first. Stooq refused automated downloads in December 2026.
3. Every label records its source (`labels.label_source`), and old price series are matched to SEC companies only when the delisting date is within 60 days and the names match.
4. Survivorship check: WIKI histories can only be matched to companies still listed today (WIKI's names list is gone), so those price labels favour survivors. Every training report splits results by `label_source`; Tiingo's free symbols go first to past holdings of the paper strategies, to check their results (`lab_prices`, which no label or model reads), and what is left goes to companies that delisted after 2018, closing that gap month by month.
5. Hindsight: theme search terms and Wikipedia articles were chosen in 2026. Judge attention features mainly on years after the themes became obvious, never on the full history alone.
6. Known gap: a company that crashed and was then bought cheaply is labelled from its price path if we have one, otherwise as not a severe fall. Once at university, recheck everything against CRSP.

Run the `db-check` workflow to confirm the connection, and that TreeNav tables are blocked.

## Commands

```
pip install -e ".[dev]"
invest-ml companies | fundamentals | attention [--since 2017-01-01] | filings [--limit 300] | train
pytest -q
```

## Status (10 Dec 2026)

1. Done: schema, SEC fundamentals, GDELT attention, 10-K text signals, labels, walk-forward training with baseline and bootstrap acceptance, workflows, tests.
2. Open: earnings-call transcript signals (Bigdata.com, later, if the free signals prove useful); CRSP check once WRDS access exists.
