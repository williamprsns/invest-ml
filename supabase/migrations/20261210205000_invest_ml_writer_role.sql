-- Dedicated login for the GitHub Actions pipelines, limited to the invest_ml schema.
-- It has no password until William sets one (generated and stored in Infisical, project "Invest ML"),
-- so it cannot log in before then. It cannot read or change anything outside invest_ml.

do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'invest_ml_writer') then
    create role invest_ml_writer login noinherit;
  end if;
end $$;

alter role invest_ml_writer set search_path = invest_ml;
alter role invest_ml_writer set statement_timeout = '15min';

grant usage on schema invest_ml to invest_ml_writer;
grant select, insert, update, delete on all tables in schema invest_ml to invest_ml_writer;
grant usage, select on all sequences in schema invest_ml to invest_ml_writer;
alter default privileges in schema invest_ml grant select, insert, update, delete on tables to invest_ml_writer;
alter default privileges in schema invest_ml grant usage, select on sequences to invest_ml_writer;

-- RLS is on for every invest_ml table; give this role explicit full-access policies.
do $$
declare t text;
begin
  foreach t in array array['companies','themes','theme_attention','fundamentals','filings_text',
                           'company_theme_exposure','prices_monthly','labels','model_runs','scores','ingest_log']
  loop
    execute format('create policy "writer select" on invest_ml.%I for select to invest_ml_writer using (true)', t);
    execute format('create policy "writer insert" on invest_ml.%I for insert to invest_ml_writer with check (true)', t);
    execute format('create policy "writer update" on invest_ml.%I for update to invest_ml_writer using (true) with check (true)', t);
    execute format('create policy "writer delete" on invest_ml.%I for delete to invest_ml_writer using (true)', t);
  end loop;
end $$;
