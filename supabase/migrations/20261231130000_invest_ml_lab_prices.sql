-- Real month-end prices of companies the paper strategies held, used only to check strategy results.
-- Kept out of prices_monthly on purpose: labels read that table, and which companies a strategy happened to pick
-- must never decide which companies the risk model learns from. Nothing after June 2021 may be stored.

create table invest_ml.lab_prices (
  cik         integer not null references invest_ml.companies (cik) on delete cascade,
  month_end   date not null check (month_end <= date '2021-06-30'),
  close_adj   numeric not null check (close_adj > 0),
  source      text not null,
  ticker      text not null,
  primary key (cik, month_end, source)
);

alter table invest_ml.lab_prices enable row level security;
revoke all on invest_ml.lab_prices from anon, authenticated;
create policy "no client select" on invest_ml.lab_prices for select to anon, authenticated using (false);
create policy "no client insert" on invest_ml.lab_prices for insert to anon, authenticated with check (false);
create policy "no client update" on invest_ml.lab_prices for update to anon, authenticated using (false) with check (false);
create policy "no client delete" on invest_ml.lab_prices for delete to anon, authenticated using (false);
create policy "writer select" on invest_ml.lab_prices for select to invest_ml_writer using (true);
create policy "writer insert" on invest_ml.lab_prices for insert to invest_ml_writer with check (true);
create policy "writer update" on invest_ml.lab_prices for update to invest_ml_writer using (true) with check (true);
create policy "writer delete" on invest_ml.lab_prices for delete to invest_ml_writer using (true);
grant select, insert, update, delete on invest_ml.lab_prices to invest_ml_writer;
grant all on invest_ml.lab_prices to service_role;
