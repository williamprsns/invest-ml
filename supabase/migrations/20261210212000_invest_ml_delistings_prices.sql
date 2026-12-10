-- Free survivorship handling: why each company left the market (from SEC filings),
-- how price-source tickers map to SEC companies, and a log of rate-limited fetches.

create table invest_ml.delistings (
  cik            integer primary key references invest_ml.companies (cik) on delete cascade,
  delisted_on    date not null,
  reason         text not null check (reason in ('bankruptcy','exchange_removal','acquired','voluntary','unknown')),
  distress       boolean,               -- true = counts as a severe fall; null = unclear, excluded from labels
  evidence       jsonb not null default '[]'::jsonb,  -- the filings the reason rests on
  updated_at     timestamptz not null default now()
);

create table invest_ml.price_ticker_map (
  source       text not null,            -- 'stooq', 'wiki', 'tiingo'
  ticker       text not null,
  cik          integer not null references invest_ml.companies (cik) on delete cascade,
  first_date   date,
  last_date    date,
  method       text not null,            -- 'sec_ticker', 'name_and_date'
  confidence   numeric check (confidence between 0 and 1),
  primary key (source, ticker, cik)
);
create index price_ticker_map_cik_idx on invest_ml.price_ticker_map (cik);

create table invest_ml.source_fetches (
  source      text not null,
  key         text not null,
  fetched_at  timestamptz not null default now(),
  status      text not null check (status in ('ok','empty','failed')),
  primary key (source, key)
);

alter table invest_ml.prices_monthly add column if not exists ticker text;

do $$
declare t text;
begin
  foreach t in array array['delistings','price_ticker_map','source_fetches']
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
