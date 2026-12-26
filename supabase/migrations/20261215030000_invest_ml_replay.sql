-- Time-machine replay from 2010 (docs/REPLAY.md, stage b, 15 Dec 2026).
-- Paper only: a notional portfolio, never William's balances, positions or personal details.
-- Public company data only. Server-side access only, like the rest of invest_ml.

-- Public float from each 10-K cover page (dei:EntityPublicFloat), first-reported value only.
-- Defines the replay universe at each date without needing a price, so delisted companies count.
create table invest_ml.public_float (
  cik          integer not null references invest_ml.companies (cik) on delete cascade,
  float_date   date not null,               -- the date the float was measured (cover page "as of")
  value_usd    numeric not null,
  filed_on     date not null,               -- first 10-K that reported it; usable from this date only
  form         text not null,
  primary key (cik, float_date)
);
create index public_float_filed_idx on invest_ml.public_float (filed_on);

-- Market-wide monthly series the replay needs: FRED DTB3 (3-month T-bill yield, percent) and SPY
-- (adjusted month-end close). value_date is the observation date; a value is usable from that date.
create table invest_ml.market_series (
  series      text not null check (series in ('DTB3', 'SPY')),
  value_date  date not null,
  value       numeric not null,
  source      text not null,
  primary key (series, value_date)
);

create table invest_ml.replay_runs (
  id            bigint generated always as identity primary key,
  started_at    timestamptz not null default now(),
  finished_at   timestamptz,
  git_sha       text not null,
  rules         jsonb not null,              -- the frozen rule block the run used (docs/REPLAY.md)
  kind          text not null check (kind in ('replay', 'yardstick_baseline', 'yardstick_random', 'live')),
  seed          integer,
  status        text not null default 'running' check (status in ('running', 'succeeded', 'failed')),
  summary       jsonb,
  notes         text
);

-- One row per company per decision. Outcome columns are filled only once the 12 months have passed.
create table invest_ml.replay_decisions (
  run_id              bigint not null references invest_ml.replay_runs (id) on delete cascade,
  decided_on          date not null,
  cik                 integer not null references invest_ml.companies (cik) on delete cascade,
  action              text not null check (action in ('buy', 'hold', 'sell', 'not_bought')),
  reason              text not null,         -- rule 3.5 or 3.6a-c
  predicted_risk      numeric,
  risk_rank           integer,
  model_trained_on    date,
  contributions       jsonb,                 -- feature -> change in predicted risk at its training median
  recorded_at         timestamptz not null default now(),
  outcome_known_on    date,
  return_12m          numeric,
  severe_fall         boolean,
  misleading_feature  text,
  primary key (run_id, decided_on, cik)
);

create table invest_ml.replay_positions (
  run_id      bigint not null references invest_ml.replay_runs (id) on delete cascade,
  month_end   date not null,
  cik         integer not null references invest_ml.companies (cik) on delete cascade,
  units       numeric not null,
  value_usd   numeric not null,
  price_source text,
  primary key (run_id, month_end, cik)
);

create table invest_ml.replay_monthly (
  run_id        bigint not null references invest_ml.replay_runs (id) on delete cascade,
  month_end     date not null,
  value_usd     numeric not null,
  safe_usd      numeric not null,
  risky_usd     numeric not null,
  floor_usd     numeric not null,
  risk_budget   numeric not null,
  costs_usd     numeric not null default 0,
  warm_up       boolean not null default false,
  below_floor   boolean not null default false,
  primary key (run_id, month_end)
);

create table invest_ml.replay_feature_reviews (
  run_id        bigint not null references invest_ml.replay_runs (id) on delete cascade,
  review_on     date not null,
  feature       text not null,
  importance    numeric,
  ci_low        numeric,
  ci_high       numeric,
  decision      text not null check (decision in ('keep', 'drop', 'return', 'stay_out')),
  primary key (run_id, review_on, feature)
);

do $$
declare t text;
begin
  foreach t in array array['public_float','market_series','replay_runs','replay_decisions',
                           'replay_positions','replay_monthly','replay_feature_reviews']
  loop
    execute format('alter table invest_ml.%I enable row level security', t);
    execute format('revoke all on invest_ml.%I from anon, authenticated', t);
    execute format('create policy "no client select" on invest_ml.%I for select to anon, authenticated using (false)', t);
    execute format('create policy "no client insert" on invest_ml.%I for insert to anon, authenticated with check (false)', t);
    execute format('create policy "no client update" on invest_ml.%I for update to anon, authenticated using (false) with check (false)', t);
    execute format('create policy "no client delete" on invest_ml.%I for delete to anon, authenticated using (false)', t);
    execute format('create policy "writer select" on invest_ml.%I for select to invest_ml_writer using (true)', t);
    execute format('create policy "writer insert" on invest_ml.%I for insert to invest_ml_writer with check (true)', t);
    execute format('create policy "writer update" on invest_ml.%I for update to invest_ml_writer using (true) with check (true)', t);
    execute format('create policy "writer delete" on invest_ml.%I for delete to invest_ml_writer using (true)', t);
    execute format('grant select, insert, update, delete on invest_ml.%I to invest_ml_writer', t);
    execute format('grant all on invest_ml.%I to service_role', t);
  end loop;
end $$;

grant usage on sequence invest_ml.replay_runs_id_seq to invest_ml_writer;
