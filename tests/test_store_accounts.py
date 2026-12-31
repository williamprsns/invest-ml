from invest_ml import cli


class Cur:
    rowcount = 2

    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, args=None):
        self.log.append((" ".join(sql.split()), args))


class Conn:
    def __init__(self):
        self.log = []

    def cursor(self):
        return Cur(self.log)


def test_years_an_older_parser_left_behind_are_dropped_for_the_companies_read(monkeypatch):
    monkeypatch.setattr(cli.db, "upsert", lambda conn, table, rows, key: len(rows))
    c = Conn()
    rows = [{"cik": 5, "fiscal_year": 2015}, {"cik": 5, "fiscal_year": 2016}, {"cik": 7, "fiscal_year": 2016}]
    assert cli._store_accounts(c, rows) == 3
    sql, args = c.log[0]
    assert sql.startswith("delete from invest_ml.fundamentals f where f.cik = any(%s) and not exists")
    assert args == [[5, 7], [5, 5, 7], [2015, 2016, 2016]]


def test_nothing_parsed_deletes_nothing(monkeypatch):
    monkeypatch.setattr(cli.db, "upsert", lambda conn, table, rows, key: 0)
    c = Conn()
    cli._store_accounts(c, [])
    assert c.log == []
