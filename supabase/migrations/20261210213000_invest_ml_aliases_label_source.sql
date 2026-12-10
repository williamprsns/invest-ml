-- Former names help match old price series to SEC companies; label_source records where each label came from.
alter table invest_ml.companies add column if not exists aliases text[];
alter table invest_ml.labels add column if not exists label_source text;
