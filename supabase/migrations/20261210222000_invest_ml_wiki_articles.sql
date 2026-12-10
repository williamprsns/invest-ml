-- Wikipedia articles whose daily page views measure public attention to each theme (free, since July 2015).
-- Chosen in Dec 2026, so there is some hindsight in the choice; see README.
alter table invest_ml.themes add column if not exists wiki_articles text[];
-- (seed values applied in the same migration on the live database; see git history for the list)
