# Time-machine replay from 2010: design and evolution rules

Backlog item 1 (William, 13 Dec 2026). Stage (a), written 14 Dec 2026 before any replay code or run exists.
Everything under "Evolution rules" and "Portfolio rules" is fixed from this commit. Changing any of it later is a
new try (see "Changing these rules").

## 1. What the replay answers

If this model had existed in January 2010, seeing only what was public each month, retraining itself as outcomes
became known, and running a paper portfolio under William's 2% floor, what would have happened month by month to
today, and would it have beaten simple alternatives?

It is paper only. No real orders, ever. It never reads or stores William's balances, positions or personal details:
the portfolio is a notional 10,000 starting value.

## 2. The monthly loop

For each decision date D, every month-end from 31 Jan 2010 to the latest complete month:

1. **Data as of D.** Build each company's features from filings with `filed_on <= D`, first-reported values only
   (never restated), using the same feature code and feature list as main's model at the time of the run
   (13 fundamentals features at 3be11dc). Attention and text features join only if and when main's model uses them.
   Prices only up to month-end D. Nothing from `companies.is_active`, `delistings` dated after D, or any row
   whose source document was filed after D.
2. **Universe at D.** US SEC filers with a 10-K filed in the 15 months to D, and public float of at least
   $300m on the latest 10-K cover filed by D (`dei:EntityPublicFloat`). This needs no price, so delisted companies
   are in the universe exactly as often as they were in real life. (Price-based filters would keep only companies
   we happen to have prices for, which before 2018 means WIKI survivors.)
3. **Retrain.** At each quarter-end, retrain on all panel examples whose label was known by D:
   - the 12-month outcome window has closed (`as_of + 12 months <= D`, the embargo), and
   - for an SEC-outcome label, the filing that reveals the delisting was filed by D (if its filing date is unknown,
     `delisted_on + 30 days <= D`).
   Between quarter-ends, the last quarter's model is used. Model settings are frozen at main's (`model.py` at 3be11dc:
   gradient boosting with the settings there, balanced class weights; logistic baseline alongside).
4. **Warm-up.** No risky positions until a retrain has at least 2,000 known examples with at least 200 severe falls.
   Until then the portfolio sits in the safe asset and the months are reported as warm-up. Expected warm-up: into
   2011 or 2012, because SEC XBRL fundamentals start in 2009-2011.
5. **Score** every company in the universe at D (predicted chance of a severe fall in the next 12 months, used only
   as a ranking: the probabilities are not calibrated).
6. **Decide** under the portfolio rules (section 3) and write every decision to the journal (section 4) before
   looking at anything dated after D.
7. **Step forward** one month: value the holdings at the next month-end, apply delistings, accrue interest on the
   safe asset, update floor and risk budget.

## 3. Portfolio rules (fixed)

They follow the `invest-mandate` skill, applied to a notional US-dollar account.

1. **Start:** 10,000 notional, all in the safe asset. Safe asset: 3-month US Treasury bills (FRED `DTB3`, free),
   risk charge 0%. The replay runs in US dollars because its companies are US; William's real account is in pounds,
   where the safe asset would be gilts or a sterling money-market fund. Results are reported in dollars and say so.
2. **Floor:** 98% of the starting value; at each review date (the first month-end on or after 4 December, so
   31 December) it moves up to 98% of the portfolio value if that is higher. It never moves down.
3. **Risk budget** = (value - floor) + 75% of the interest the safe asset is forecast to earn to the next review, at
   the T-bill yield known at D.
4. **Risk charge:** every single company 100%. So the risky sleeve can never exceed the risk budget, after the cost
   of the planned trades.
5. **Choosing holdings:** at each quarter-end, rank the universe by predicted risk, lowest first. Hold the lowest-risk
   names, equal-weighted, as many as the budget allows with each position at least 200 and at most 10 positions
   (ties broken by a fixed hash of the CIK).
6. **Selling (conditions written before buying):** a holding is sold only (a) at a quarter-end, if it is no longer
   in the lowest-risk 30% of the universe; (b) at any month-end, if the risky sleeve exceeds the risk budget, then
   all holdings are cut pro rata to fit; (c) when the company delists. At most 4 sells and 4 buys a quarter.
   No stop-losses: risk is limited by size, as the mandate says.
7. **Costs:** every trade pays $1 commission plus 0.2% of its value for spread and slippage, taken from the safe
   asset. Fractional shares are allowed.
8. **Delistings while held:** takeover: proceeds at the deal price if known, else the last available price.
   Bankruptcy, exchange removal or an unclear exit with no later price: the position is worth zero.
9. **Floor breaches** are counted, never prevented by hindsight: months where value < floor, and calendar years
   where the portfolio lost more than 2%.

## 4. Decision journal: how it learns from mistakes

Table `invest_ml.replay_decisions`, one row per company per decision (buy, hold, sell, and the five best-ranked
names not bought because of the budget):

1. At decision time: run id, D, CIK, action, predicted risk and rank, model version (retrain date), the reason
   (rule 5 or 6a-c), and each feature's contribution: how much the predicted risk changes when that feature is set to
   its training median. Written before the replay steps past D.
2. When known: the outcome date, 12-month return, severe fall yes/no, and the **misleading feature**: for a holding
   that suffered a severe fall, the feature whose contribution pushed its predicted risk down the most.
3. Outcomes become training data once known: each journal outcome, once its window has closed, joins the training
   examples, deduplicated so a company counts at most once per calendar quarter (the regular panel row wins).
4. Outcomes also drive the annual feature review (rule E2), which is the only way the model changes its own makeup.

## 5. Evolution rules (fixed): how the model may change itself

1. **E1 Retraining:** every quarter-end, on everything known by then. Settings never change during a replay.
2. **E2 Feature review:** each 31 December from 2013 (the first year with 36 months of known outcomes), compute each
   feature's permutation importance (AUC) on journal decisions whose outcomes became known in the previous 36 months
   (all out-of-sample for the models that made them). A feature is dropped if its importance has been below zero in
   three consecutive reviews and the upper end of its 95% bootstrap interval (over companies) is below zero in the
   latest one.
3. **E3 Speed limits:** at most one feature dropped a year (the most harmful); at least 8 features always kept; a
   dropped feature stays out at least three years and returns only by the same test in reverse (importance, measured
   by retraining with it, above zero in three consecutive reviews with the lower end of its interval above zero).
4. **E4 Nothing else moves:** no new features, no sample or feature reweighting beyond main's class balance, no change
   to portfolio rules, during a replay.
5. **E5 Same rules every year:** E1-E4 run mechanically from 2010 to today, 2022 onwards included. The rules are fixed
   now; results from 2022 onwards are never used to choose or change them.

## 6. Yardsticks and reports

Over the same months:

1. S&P 500 total return (SPY adjusted prices, one Tiingo symbol), 100% invested.
2. **Simple floor yardstick:** the same floor rules with the risky sleeve in an S&P 500 fund at a 40% risk charge.
   This is the fair comparison: does picking companies with the model beat just using the budget on the index?
3. Equal-weight universe, 100% invested, over the companies whose prices are available (coverage stated).
4. Baseline-model portfolio: the same rules, ranked by the logistic baseline instead of the model.
5. Random portfolios: the same rules with random picks, 100 seeds, to show how much is luck.

Model check independent of the portfolio: for each decision date, the observed severe-fall rate and 12-month return by
predicted-risk decile, split by label source.

The report gives, for the replay and every yardstick: total and annual return, worst calendar year, maximum drawdown,
months below the floor and years losing more than 2%, number of trades and costs; then a month-by-month table since
2010 of the replay's return next to the S&P 500 and the yardsticks, with a short plain note on the best and worst
months and what drove them. Everything is split into development (2010-2021) and locked holdout (2022 onwards).

## 7. Known gaps and biases (stated, not hidden)

1. **No prices after March 2018 yet.** `prices_monthly` holds only WIKI prices (1,351 companies, to 2018-03); Tiingo
   has written nothing so far (its job crashed every night until the 14 Dec fix). Default plan: because eligibility
   (rule 2.2) needs no price, prices are needed only for the few companies the replay actually holds (about 4 new
   names a quarter, under 200 symbols in total) plus SPY, which fits Tiingo's free 500 symbols a month. Stage (b)
   makes Tiingo fetch replay holdings first. If Tiingo has no series for a held company, rule 3.8 applies. The
   equal-weight yardstick is limited to companies with prices and says so. A paid survivorship-free source is
   William's decision, never taken at night.
2. **Survivorship before 2018:** WIKI series were matched to companies still listed in 2026, so they favour survivors.
   The replay's universe and holdings do not depend on having a WIKI price, but WIKI prices still value holdings
   where they exist; results are split by price source.
3. **Hindsight in the design:** the feature list and model settings were chosen in December 2026 after seeing
   development-year results (2012-2021 test years). The settings were never tuned (one try), but the replay's early
   years are still judged by a model designed later. The holdout years are the honest test.
4. **Labels from 2018 on are SEC delisting outcomes only** (as in the main model's audit): the model's training data
   after 2018 has no surviving companies. The decile check is split by label source so this shows.
5. **Currency:** dollars, not pounds (rule 3.1).

## 8. What stage (c) must prove with tests before any run

1. No feature at D uses a filing with `filed_on > D` (random D, planted future filings must be ignored).
2. Every training example at D has `as_of + 12 months <= D`, and every SEC label's revealing filing is dated by D.
3. The model used at D is the one trained at the last quarter-end on or before D.
4. Decisions at D use no price after month-end D; the return from D to the next month never reaches a decision at D.
5. The universe at D uses no field set after D (`is_active`, later delistings, later public float).
6. A feature review in year Y uses only outcomes known by 31 December Y.
7. A planted leak column (the future 12-month return) makes the leak test fail.
8. Same inputs, same journal (deterministic).
9. The rule constants in this file live in one frozen config block, and no code path reads replay results to set them.

## 9. Stages, one a night

(a) this design (14 Dec 2026). (b) migration for `replay_runs`, `replay_decisions`, `replay_positions`,
`replay_monthly`, `replay_feature_reviews` (RLS on, explicit policies, server-only like the rest of `invest_ml`);
as-of data access; public float ingest; SPY and T-bill series; Tiingo fetching replay holdings first. (c) the loop and
the tests in section 8. (d) the first full run and a `backtest-audit`. (e) the report emailed to William (milestone).
(f) live paper portfolio: each month-end from then on, decide with the current model, record before the month starts,
score when it ends.

Stage (b) as built (15 Dec 2026, `exp/2026-12-15-replay-data`): migration `20261215030000_invest_ml_replay.sql`
(replay tables plus `public_float` and `market_series`, RLS on, writer-only), `replay/asof.py` (the only door the loop
may use to read data, with the rules above in one frozen `ReplayRules` block), `invest-ml public-float` and
`invest-ml market-series` (FRED DTB3, SPY). Not yet done, moved to stage (c) where the holdings exist: Tiingo fetching
replay holdings first. The migration is applied to the live database and the two commands added to `overnight.yml`
only once William merges the design; until then nothing here touches live data.

Stage (c) as built (16 Dec 2026, `exp/2026-12-16-replay-loop`): `replay/loop.py` runs the monthly loop in memory through
`asof` only, and `invest-ml replay [--ranker model|baseline|random] [--seed N]` loads the inputs, runs it and writes the
replay tables (not run yet: stage d). Choices made where this design was silent, all fixed now and none from results:
the interest credit in the risk budget uses the safe-asset balance at the T-bill yield known at D; existing holdings are
not rebalanced when new ones are bought; a top-ranked company with no price at D cannot be bought and is journalled
`not_bought` ("no price at D"), so stage (d) can fetch those symbols first; a held company that delists is valued at
its last price on or before D if it was a takeover (`distress` false), otherwise at zero; journal outcomes use the panel
label for (company, D) when it exists, otherwise a distress exit or a 30% fall in month-end prices within 12 months;
the return test for a dropped feature (E3) trains a shadow model with the feature on examples known before the
36-month review window and scores it on that window. Consequence of the fixed rules worth knowing before stage (d):
with a 10,000 start, a 2% floor and T-bill yields near zero in 2010-2015, the risk budget is about 200-300, so the
replay can hold only one company at a time for years; the floor yardstick (index at a 40% charge) can hold about 2.5
times as much risk. Changing that is William's decision (section 10).

Before stage (d), 2 Jan 2027 (written before any replay has run; no result exists to be influenced). Three things kept (d)
from being the run this design describes. (1) `public_float` and `market_series` were empty, because the two commands were
never added to a workflow; both are in `run-step` now and `public_float` is filled. (2) Rule 2.3 says to retrain on main's
panel, but main gained the `sec_float` labels on 26 Dec and `invest-ml replay` did not. It now reads the same labels as
main, and section 7 item 4 no longer holds as written. (3) The as-of layer would have treated a `sec_float` label as a
delisting. It now counts as known only once the second of its two yearly reports was filed (`outcome_known_on`), and the
journal, which fills an outcome in on the day its year ends, never uses one; a test fails if it does. No portfolio rule,
model setting or threshold changes. Still open: real prices after March 2018 for the companies the replay would hold, so
results after that date can't be read until they are fetched.

## 10. Changing these rules

Any change after the first full run (d) is decided from development-period results (2010-2021) only, written up in
`docs/EXPERIMENTS.md` before re-running, counted as a new try, and reported with the try count in every replay report.
Rules may be made stricter or more correct at night (NIGHTLY "Allowed at night" item 2); anything else needs William.
