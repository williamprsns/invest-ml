-- Stooq refuses automated downloads (Dec 2026); reject its rows so any stale job using it stops.
alter table invest_ml.source_fetches add constraint source_fetches_no_stooq check (source <> 'stooq') not valid;
