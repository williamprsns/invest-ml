-- invest_ml: data and outputs for William's disruption / severe-fall risk model.
-- Public company information only. Never store account balances, positions or personal data here.
-- Access is server-side only (service role from GitHub Actions, postgres from Claude's Supabase connector).
-- anon and authenticated are denied everything, by grants and by explicit RLS policies.

create schema if not exists invest_ml;
revoke all on schema invest_ml from anon, authenticated;
comment on schema invest_ml is 'Disruption risk model (repo williamprsns/invest-ml). Public company data only.';

-- Companies in scope, including delisted ones (needed to avoid survivorship bias).
create table invest_ml.companies (
  cik          integer primary key,
  ticker       text,
  name         text not null,
  exchange     text,
  sic          text,
  sector       text,
  is_active    boolean not null default true,
  delisted_on  date,
  updated_at   timestamptz not null default now()
);
create index companies_ticker_idx on invest_ml.companies (ticker);

-- Long-term themes the model tracks.
create table invest_ml.themes (
  id           smallint generated always as identity primary key,
  slug         text not null unique,
  name         text not null,
  description  text,
  gdelt_query  text not null,          -- query used to count news attention
  filing_terms text[] not null,        -- terms counted in 10-K text and risk factors
  active       boolean not null default true,
  created_at   timestamptz not null default now()
);

-- Weekly news attention per theme.
create table invest_ml.theme_attention (
  theme_id        smallint not null references invest_ml.themes (id) on delete cascade,
  week_start      date not null,
  source          text not null default 'gdelt',
  article_count   integer,
  share_of_news   numeric,             -- article_count / all articles that week, if available
  tone            numeric,             -- average tone, negative = hostile coverage
  fetched_at      timestamptz not null default now(),
  primary key (theme_id, week_start, source)
);

-- Annual fundamentals, point-in-time: filed_on is when the market could first see them.
create table invest_ml.fundamentals (
  cik               integer not null references invest_ml.companies (cik) on delete cascade,
  fiscal_year       integer not null,
  period_end        date not null,
  filed_on          date not null,
  revenue           numeric,
  gross_profit      numeric,
  operating_income  numeric,
  net_income        numeric,
  cfo               numeric,
  capex             numeric,
  sbc               numeric,
  total_debt        numeric,
  cash              numeric,
  equity            numeric,
  shares_diluted    numeric,
  source            text not null default 'sec_companyfacts',
  primary key (cik, fiscal_year)
);
create index fundamentals_filed_on_idx on invest_ml.fundamentals (filed_on);

-- Text signals from each annual report: how much the wording changed, and theme mentions.
create table invest_ml.filings_text (
  accession       text primary key,
  cik             integer not null references invest_ml.companies (cik) on delete cascade,
  form            text not null,
  filed_on        date not null,
  fiscal_year     integer,
  sim_prev_full   numeric,             -- cosine similarity with last year's 10-K (1 = unchanged)
  sim_prev_risk   numeric,             -- same, risk factors section only
  risk_words      integer,
  theme_mentions  jsonb not null default '{}'::jsonb,  -- {theme_slug: mentions per 10k words}
  processed_at    timestamptz not null default now()
);
create index filings_text_cik_filed_idx on invest_ml.filings_text (cik, filed_on);

-- Company exposure to each theme at a point in time.
create table invest_ml.company_theme_exposure (
  cik            integer not null references invest_ml.companies (cik) on delete cascade,
  theme_id       smallint not null references invest_ml.themes (id) on delete cascade,
  as_of          date not null,
  mention_rate   numeric,              -- from filings_text
  direction      smallint check (direction in (-1, 0, 1)),  -- hurts / unclear / helps (judgement)
  revenue_share  numeric check (revenue_share between 0 and 1),
  method         text not null,        -- 'filing_text', 'judgement', ...
  notes          text,
  primary key (cik, theme_id, as_of)
);
create index cte_theme_idx on invest_ml.company_theme_exposure (theme_id);

-- Month-end adjusted prices, for labels. Must include delisted companies' final months.
create table invest_ml.prices_monthly (
  cik        integer not null references invest_ml.companies (cik) on delete cascade,
  month_end  date not null,
  close_adj  numeric not null,
  source     text not null,
  primary key (cik, month_end)
);

-- What actually happened in the 12 months after each as_of date (the training target).
create table invest_ml.labels (
  cik               integer not null references invest_ml.companies (cik) on delete cascade,
  as_of             date not null,
  fwd_return_12m    numeric,
  max_drawdown_12m  numeric,
  severe_fall       boolean,           -- drawdown worse than -30%, or delisted for distress
  revenue_decel     boolean,           -- revenue growth fell by more than 10 points
  primary key (cik, as_of)
);

-- Each training run, with out-of-sample results against a simple baseline.
create table invest_ml.model_runs (
  id                  bigint generated always as identity primary key,
  started_at          timestamptz not null default now(),
  finished_at         timestamptz,
  git_sha             text,
  target              text not null default 'severe_fall',
  train_from          date,
  train_to            date,
  test_from           date,
  test_to             date,
  metrics             jsonb,
  baseline_metrics    jsonb,
  feature_importance  jsonb,
  status              text not null default 'running' check (status in ('running','succeeded','failed','rejected')),
  notes               text
);

-- Latest scores per company, read by invest-evaluate and the nightly email.
create table invest_ml.scores (
  cik            integer not null references invest_ml.companies (cik) on delete cascade,
  as_of          date not null,
  model_run_id   bigint not null references invest_ml.model_runs (id) on delete cascade,
  p_severe_fall  numeric not null check (p_severe_fall between 0 and 1),
  top_drivers    jsonb not null default '[]'::jsonb,
  primary key (cik, as_of, model_run_id)
);
create index scores_run_idx on invest_ml.scores (model_run_id);

-- Job log for the GitHub Actions pipelines.
create table invest_ml.ingest_log (
  id           bigint generated always as identity primary key,
  job          text not null,
  started_at   timestamptz not null default now(),
  finished_at  timestamptz,
  rows_written integer,
  status       text not null default 'running' check (status in ('running','succeeded','failed')),
  error        text
);

-- RLS on every table, with explicit deny policies for client roles on each command.
do $$
declare t text;
begin
  foreach t in array array['companies','themes','theme_attention','fundamentals','filings_text',
                           'company_theme_exposure','prices_monthly','labels','model_runs','scores','ingest_log']
  loop
    execute format('alter table invest_ml.%I enable row level security', t);
    execute format('revoke all on invest_ml.%I from anon, authenticated', t);
    execute format('create policy "no client select" on invest_ml.%I for select to anon, authenticated using (false)', t);
    execute format('create policy "no client insert" on invest_ml.%I for insert to anon, authenticated with check (false)', t);
    execute format('create policy "no client update" on invest_ml.%I for update to anon, authenticated using (false) with check (false)', t);
    execute format('create policy "no client delete" on invest_ml.%I for delete to anon, authenticated using (false)', t);
  end loop;
end $$;

grant usage on schema invest_ml to service_role;
grant all on all tables in schema invest_ml to service_role;
grant usage, select on all sequences in schema invest_ml to service_role;

-- Starting themes. Queries are deliberately simple; refine after the first backtest.
insert into invest_ml.themes (slug, name, description, gdelt_query, filing_terms) values
 ('ai_substitution', 'AI replacing knowledge and service work', 'Generative AI doing work customers currently pay people or software for',
  '("generative AI" OR "AI agents" OR chatbot) (jobs OR replace OR automation)', array['generative ai','artificial intelligence','large language model','chatgpt','automation']),
 ('ai_frontier', 'New frontier AI model releases', 'Capability jumps in leading AI models',
  '("new AI model" OR GPT OR Claude OR Gemini OR "frontier model")', array['foundation model','large language model','ai model']),
 ('quantum', 'Quantum computing', 'Progress towards useful quantum computers, incl. cryptography risk',
  '("quantum computing" OR "quantum computer" OR qubit)', array['quantum']),
 ('war_conflict', 'War and armed conflict', 'Wars and military escalation',
  '(war OR invasion OR "military strike" OR escalation)', array['war','armed conflict','hostilities','military action']),
 ('defence_spending', 'Defence spending', 'Government defence budgets and rearmament',
  '("defence spending" OR "defense spending" OR rearmament OR "military budget")', array['defense spending','defence spending','military budget']),
 ('us_china', 'US-China decoupling', 'Tariffs, export controls and supply-chain separation',
  '(tariffs OR "export controls" OR decoupling) China', array['tariff','export control','china']),
 ('interest_rates', 'Interest rates', 'Central bank rate path',
  '("interest rates" OR "rate hike" OR "rate cut") (Fed OR "Bank of England" OR ECB)', array['interest rate']),
 ('stablecoins', 'Stablecoins and tokenised money', 'Banks and payments moving onto stablecoins',
  '(stablecoin OR "tokenized deposits" OR "tokenised deposits")', array['stablecoin','digital asset','tokeniz']),
 ('climate_regulation', 'Climate regulation', 'Carbon pricing and emissions rules',
  '("carbon tax" OR "emissions rules" OR "net zero" OR "carbon price")', array['climate','emissions','carbon']),
 ('ageing', 'Ageing populations', 'Demographic change in rich countries',
  '("ageing population" OR "aging population" OR "birth rate")', array['aging population','demographic']),
 ('higher_ed_disruption', 'Disruption of higher education', 'Online/AI learning, credential value and student lending rules',
  '("higher education" OR "online degree" OR "student loans") (AI OR enrollment OR regulation)', array['enrollment','title iv','online learning','artificial intelligence']),
 ('glp1', 'GLP-1 weight-loss drugs', 'Effects on food, drink, medical devices and insurers',
  '(GLP-1 OR Ozempic OR Wegovy OR Mounjaro)', array['glp-1','obesity','weight loss']);
