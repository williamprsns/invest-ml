# Testing strategies every night

William, 26 Dec 2026: at least five strategies a night, each one learning from those before it, and the Investing model page on AISS Team updated every time one finishes. Paper tests only, no orders, ever.

## For each strategy, one at a time

1. **Read what came before.** Every `strategies/*.json` and `*.result.json`, tries 1 to 5 in `docs/EXPERIMENTS.md`, and the rows on the page. Say what the last few taught.
2. **Write the next one down** as `strategies/<4-digit number>-<name>.json`, the next free number. `why` says what earlier result it comes from, why it should work, and what would show it is wrong. `learned_from` lists those strategies. One idea each. Commit it to main and push BEFORE running, so the idea is on record before its result.
3. **Run it.** Push the same commit to branch `strategy/<file name without .json>`. The `strategy` workflow takes about ten minutes. Read the `STRATEGY_RESULT` line in the run's log (`gh run view <id> --log`), and the `CHECK strategy 3` line: it should stay near 14.9% a year (12.4% before commodity and currency funds were left out on 1 Jan 2027, 12.2% before the June share counts of 31 Dec 2026, 13.5% before missing results were filled in on 30 Dec 2026, 15.3% before the data fix of 28 Dec). If it moves by over a point, the data changed: find out why before trusting the result.
4. **Audit it** with `backtest-audit`: look-ahead, missing outcomes, one lucky year, a few companies making all the gain, data slips.
5. **Record it** in `strategies/<same name>.result.json` (the full result plus `"audit"`, `"lesson"` and the run id) and push to main. In the same commit save its purchases and sales, which the same run prints: `gh run view <id> --log | python -m invest_ml.trades save` writes `strategies/trades/<n>.json`. The strategy's pop-up on the Investing model page reads that file from main, so without it the pop-up has no trades. Check it says `saved [<n>]`.
6. **Update the page at once**, before designing the next: in Supabase project jrbsnwbtlmacrakzwfmp run `select public.record_investing_strategy('<json>'::jsonb)`. Fields: `n`, `name`, `rule`, `verdict` (`pass` or `fail`), `rate`, `spy`, `worst` (a sentence), `period`, `note` (what happened, in plain words), `years` (always: copy the `years` list from the result file as it is, so the page can draw its graph and make it the main one if it is the best so far), `lesson_title` and `lesson` (only if it taught something new). Calling it again for the same number replaces that row. If a run crashes for good, record it as a failed row that says so; never leave it out.
7. Log a checkpoint `strategy <n>: <verdict>` in `claude_archive.overnight_log`, then start the next.

Log `finished <date>` only once five strategies are recorded on the page. If 06:30 UK comes first, log `strategies <n> of 5` instead, so the 07:47 catch-up runs the rest.

After every training run, also call `select public.record_investing_runs('[...]'::jsonb)` with its row of `invest_ml.model_runs`, and check for gaps, as "Every run on the Investing page" in `docs/NIGHTLY.md` says.

## Results before and after the data fix

William approved the data fix on 28 Dec 2026: accounts dated by their own report, operating cash read from its second tag, and company sizes filed in thousands put right. Each result file from strategy 3 on now holds the result on corrected data, with the first recorded one under `before_data_fix`. Compare strategies on the corrected figures only. Re-judging them was not a new try. Audits and lessons written before the fix describe the old data, so check them against the corrected figures before building on them. Strategies 1, 2, 4 and 5 were not re-run.

On 30 Dec 2026 missing results of listed companies were filled in, on William's answer of 29 Dec ("fix the data gap first"). Every result file from strategy 6 on was judged again, with the figure before it under `before_missing_results_fix`. Best so far is still strategy 29, now 24.9%. Strategy 31 shows 25.0%, but its lead is made of filing errors: with the three checked against real prices put right it makes 22.6% against 24.2% for 29 (its `audit_30_dec`). Compare a new strategy with 29 the same way.

On 31 Dec 2026 the lab branch was merged on William's yes of 30 Dec (June share counts, filing speed, research spending, money paid in advance, tax paid). Every result file from 6 on was judged again (run 52885979739), with the figure before under `before_june_shares_fix`; it repeats run 52788405434 exactly. Not new tries. Best so far is still 29, now 24.1%; 31 is still the only pass, now 23.0%.

Later on 31 Dec 2026 the biggest gains and losses of 29 and 31 were checked against real June prices (`audit_31_dec` in their result files). 29 makes 22.4% and is still the best so far. 31 makes 20.1% and is ahead of the S&P 500 in only 4 of 8 years, so it is no longer a confirmed pass, and none of the 49 is. Compare a new strategy with 29 on both footings.

On 1 Jan 2027 commodity and currency funds were left out of the lab, on William's yes of 31 Dec. Every result file from 6 to 49 was judged again (run 53076200651), with the figure before under `before_funds_fix`; it repeats the without-funds figures of run 53019239311 exactly. Not new tries. Formula strategies moved by 0.5 of a point at most, model-picked ones by up to 2.0 (26: 8.5 to 6.5; 27: 13.6 to 11.1; 41: 9.3 to 10.8). 29 is still the best so far at 24.1% (22.4% with real prices). The same night the past-holdings price change and the selling and head office figure were merged on his yes.

## Next ideas (29 Dec 2026, updated 31 Dec)

Tried on 31 Dec at night: 44 to 48 (filing earlier than usual, research for the share price, most tax for the profit, customers paying ahead, research for sales). 45 passed the lab's bar but not its audit; the rest failed. Tried on 30 Dec at night: 39 to 43 (cheapest for their spare cash, buybacks, the model's own ranking, profits most backed by cash, least debt), all fails; none of them is worth a tweak. Tried on 29 Dec: 31 to 36 at night (29's rule within industries, directors buying, holding longer, gross profit on capital, slow capital growth, gross profit within industries), 37 and 38 by day (shares that never had a bad year, good companies whose shares had fallen). Take these first, one at a time:

1. ~~If William agrees, merge `feat/2026-12-30-lab-tax-paid`.~~ Merged 31 Dec 2026. It holds all of `feat/2026-12-30-lab-combined` (June share counts, a data fix; filing speed; research spending; money paid in advance) and tax paid over reported profit. If he agrees only to the joined branch, merge that one. Then judge every strategy again with a `trades/<date>` branch and check it matches the "fresh" figures of run 52754139748. Not new tries. `CHECK strategy 3` should then read 12.4%.
2. ~~Only after that merge: good companies that filed their yearly accounts earlier than their own habit (`days_to_file_change` lowest, above-average return on capital, spare cash). Companies tend to publish good news early and bad news late. Yardstick strategy 15. A file that uses the figure would break main's tests before the merge, so don't write it down on main until then.~~ Tried as 44 on 31 Dec: fail.
3. ~~Also only after that merge: companies with spare cash, the 30 that spend the most on research for the value of their shares (`research_to_value`). It tests directly the reason given for 23, 25, 29, 31 and 34, and was published on data from before 1996. Yardsticks: strategy 34 and the average company. Read the industry split first, because the list will lean to health and technology.~~ Tried as 45 on 31 Dec: passed the lab's bar at 22.3% but failed its audit (18.6% with real prices). 48 (research for sales) then showed the edge was buying research cheaply.
4. ~~If William agrees, a forward paper portfolio of strategy 31, the only full pass.~~ Withdrawn 31 Dec: with real prices it does not pass.
5. ~~Also only after that merge: companies with spare cash, the 30 whose advance payments from customers rose most in the year for the size of their sales (`paid_ahead_rise`). Yardsticks: strategy 24 and the average company. Watch June 2019, when many more companies began to state the figure.~~ Tried as 47 on 31 Dec: fail, its lead was all technology.
6. ~~Also only after that merge: companies with a profit and spare cash, the 30 that paid the most tax for their reported profit (`tax_paid_to_profit`, leaving out figures above 1). Published on data from before 2002. Yardsticks: strategy 42 and the average company. Read the industry split, because about a third of the companies with the figure are banks and other finance. The takeover fix (`exp/2026-12-30-takeover-reasons`) was dropped on 30 Dec by its own rule: don't run it again without William.~~ Tried as 46 on 31 Dec: fail, below the average company.
7. ~~Companies with spare cash, the 30 whose yearly report changed its wording least compared with their own industry (`wording_same`, `within_industry`).~~ Merged on William's yes and tried as 49 on 31 Dec: fail, 15.9%; a little picking, no industry bet, could be luck. Don't try the mirror image as a strategy: most companies held would be the average company, which makes 12.2%.
8. After those, a new idea learnt from these results. The tweaks left of 23, 25, 29, 31 and 34 are not new ideas, and 37 and 38 close off share values a year or more old. Learnt on 31 Dec: research earned more only when bought cheaply (45 against 48), tired high-tax companies lost (46), and advance payments only picked an industry (47). A gain above +100% in the lab is wrong often enough to move a strategy across the bar, so check every big winner of a strategy near the top against real prices before believing it, and consider a lab fix (a written-down rule for treating gains above +100% with no price to confirm them) before more strategies are tested.
9. ~~If William agrees, `feat/2026-12-31-held-prices`: January's free price allowance goes to past holdings first, so big winners can be checked against real prices. Apply its migration before merging. A second price taken from the reports themselves was tried instead on 31 Dec and dropped (`docs/EXPERIMENTS.md`): don't repeat it.~~ Merged 1 Jan 2027 with its migration, before the monthly price job.
10. ~~Only once `feat/2026-12-31-lab-overhead` is merged with William's yes: companies with spare cash, the 30 that spend the most on selling and head office for the value of their shares, compared with their own industry (`overhead_to_value`, `within_industry`). Its figure met all four conditions of its check. It tests outside technology the reading left by 29, 45 and 48, that spending on the future is worth buying when the market prices it low. Yardsticks: 45, 39 and the average company. The full reading is in `docs/EXPERIMENTS.md` on that branch.~~ Merged 1 Jan 2027 and tried as 50: fail, 16.7%, tired brands; the reading holds for research and share pay only.
11. ~~Commodity and currency funds in the lab: fix built and checked on 31 Dec, `feat/2026-12-31-lab-no-funds`, both conditions met, waits for William. After merging, judge every strategy again; `CHECK strategy 3` should then read 14.9%. No formula strategy moves by more than 0.5 of a point, but model-picked ones move by up to 2.5, so don't read anything into gaps of that size between them.~~ Merged and every strategy judged again, 1 Jan 2027.
12. William agreed on 31 Dec: real June prices from the SEC's free lists of undelivered shares. The reading is set in `docs/EXPERIMENTS.md` (31 Dec). It could check most holdings without the Tiingo allowance or item 9's new table.

## What a strategy may use

The lab (`strategy_lab.py`) reads the file, so nobody writes new code to make an idea look good. A file sets: how companies are scored (`rank` next year's return, chance to `double`, chance to `avoid_fall`, or a `formula` of known figures), the filters, how many companies, equal or size weights, how long to hold (1 to 4 years), and how much sits in an S&P 500 fund (`index_share`) or a Treasury-bill ETF (`safe_share`). If an idea needs a new setting, add it to the lab with a test, on a branch, before writing the strategy. The data is yearly, so holding for less than a year can't be tested here.

## The bar, fixed on 26 Dec 2026 before strategy 6 was run

A strategy passes only if all of these hold in the learning years (decisions June 2013 to June 2020), after dealing costs of 0.3% each way:

1. It beats the S&P 500 a year, dividends included.
2. It beats the average company.
3. It is ahead of the S&P 500 in at least 5 of the 8 years.
4. No year is worse than -10%.
5. Its companies beat 20,000 random baskets by more than luck explains. The bar is 1 - 0.05 / (number of strategies tried so far), so it gets harder with every try. That is the price of trying many.

## Never

1. Load, look at or quote years after June 2021 for a strategy. They have been used three times already. A pass earns a place in a forward paper portfolio, once William says yes, and nothing more.
2. Loosen the bar, or re-run a failed idea with small tweaks until it passes. Two strategies that differ only in a number (30 names instead of 25) are the same idea.
3. Say a strategy is good because it is the best of many. Always give the count of tries with the result.
4. Fill in a result by hand or estimate one. If it didn't run, say so.

Known limits: returns come from company filings once a year, so falls inside a year are hidden; tax is not included; and eight years is short, whatever the bar.

## Purchases and sales

`strategies/trades/<n>.json` lists every company a strategy held: when it was bought and sold, the prices, the return and what it made on £10,000. It shows what a test did and never changes a result. Read the trades of the best strategies before designing the next one. To print them all again (say, once more real prices are held), push main to a branch `trades/<date>`, then save from that run's log; each `CHECK strategy` line must show a gap of zero. Strategies 1, 3, 4 and 5 come from the holdings their own runs printed (`strategies/early-holdings.json`), and strategy 2 was worked out again from daily SPY prices on 28 Dec 2026 (9.6% a year, as recorded). Prices are real June closes where we hold them, otherwise the public value per share in the company's report.
