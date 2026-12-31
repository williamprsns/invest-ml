"""Every purchase and sale behind a strategy's result, for the Investing model page on AISS Team.

Shows what a test already did; it never changes a result. One file a strategy: strategies/trades/<n>.json.

  python -m invest_ml.trades replay            print the trades of every strategy again (branch trades/**)
  gh run view <id> --log | python -m invest_ml.trades save     write the files from a run's log
  gh run view <id> --log | python -m invest_ml.trades corrected <run id>     after an approved data fix only: put each
      strategy's result on the new data in its result file, and keep the old one there under "before_data_fix"
"""

from __future__ import annotations

import base64
import glob
import gzip
import json
import pathlib
import re
import sys

import pandas as pd

OUT = pathlib.Path("strategies/trades")
EARLY = pathlib.Path("strategies/early-holdings.json")
START, CHUNK = 10_000.0, 8_000
# A value per share outside this is nearly always a share count filed in thousands, so it isn't shown as a price.
PRICE_LOW, PRICE_HIGH = 0.5, 2_000.0
GONE = {"acquired", "distress", "unclear"}  # left the market during the year


def june_prices(conn) -> dict:
    """{(cik, year): month-end June price}, adjusted for splits and dividends, where we hold a real one."""
    from . import config, dataset

    p = dataset._read(conn, f"""select distinct on (cik, month_end) cik, extract(year from month_end)::int as year, close_adj
        from {config.SCHEMA}.prices_monthly where extract(month from month_end) = 6 and month_end >= '2013-01-01'
        order by cik, month_end, source""")
    return {(int(r.cik), int(r.year)): float(r.close_adj) for r in p.itertuples()}


def tidy(name: str) -> str:
    """'IDEXX LABORATORIES INC /DE' reads better as 'Idexx Laboratories Inc'."""
    name = re.sub(r"\s*[/\\][A-Za-z ]{2,8}[/\\]?\s*$", "", name).strip()
    if name != name.upper():
        return name
    small = {"Of": "of", "And": "and", "The": "the", "Llc": "LLC", "Plc": "PLC", "Usa": "USA", "Us": "US"}
    words = [w[:1].upper() + w[1:].lower() if len(w.strip(".,")) > 1 else w for w in name.split()]
    return " ".join(small.get(w, w) if i else w for i, w in enumerate(words))


def _num(v, digits=4):
    return None if v is None or pd.isna(v) else round(float(v), digits)


def build(n: int, book: list[dict], totals: list[float], comp: pd.DataFrame, prices: dict, share: float | list[float] = 1.0,
          still_open: bool = False) -> dict:
    """book: [{"year", "held": frame of cik, w, ret, div_ret, kind, known_on, start_value}], one a year, in order.
    totals: the strategy's recorded yearly returns. share: the part of the pot in companies."""
    pots = [START]
    for t in totals:
        pots.append(pots[-1] * (1 + t))
    done: list[dict] = []
    held: dict[int, dict] = {}
    for i, b in enumerate(book):
        y, part = b["year"], share[i] if isinstance(share, list) else share
        now = {int(r["cik"]): r for r in b["held"].to_dict("records")}
        for c in [c for c in held if c not in now]:
            done.append(held.pop(c))
        for c, r in now.items():
            p = held.get(c)
            if p is None:
                known = comp.loc[c] if c in comp.index else {}
                p = held[c] = {"cik": c, "name": tidy(r.get("name") or known.get("name") or f"Company {c}"),
                               "ticker": known.get("ticker") if isinstance(known.get("ticker"), str) else None,
                               "from": y, "value": r.get("start_value"), "years": []}
            ret = None if pd.isna(r["ret"]) else float(r["ret"])
            div = 0.0 if pd.isna(r.get("div_ret", 0.0)) else float(r.get("div_ret", 0.0))
            p["years"].append({"y": y, "w": _num(100 * part * r["w"], 2), "r": _num(ret), "d": _num(div), "k": r["kind"],
                               "gain": _num(pots[i] * part * r["w"] * ((ret or 0.0) + div), 0)})
            if r["kind"] in GONE:
                k = r.get("known_on")
                p["left"] = None if k is None or pd.isna(k) else (pd.Timestamp(k) - pd.Timedelta(days=30)).date().isoformat()
                p["end"] = r["kind"]
                done.append(held.pop(c))
    last = book[-1]["year"] + 1
    for p in held.values():
        done.append({**p, "end": "open"})
    out = [_close(p, prices, last, still_open) for p in done]
    out.sort(key=lambda p: (p["from"], -(p["gain"] or 0)))
    return {"n": n, "first": book[0]["year"], "last": last, "pots": [round(p) for p in pots], "live": still_open, "trades": out}


def _close(p: dict, prices: dict, last: int, still_open: bool) -> dict:
    ys = p["years"]
    to = ys[-1]["y"] + 1
    priced = all(y["r"] is not None for y in ys)
    total = price = 1.0
    for y in ys:
        total *= 1 + (y["r"] or 0) + y["d"]
        price *= 1 + (y["r"] or 0)
    end = p.get("end", "sold")
    a, b = prices.get((p["cik"], p["from"])), prices.get((p["cik"], to))
    real = bool(a and b and end not in GONE)
    if real:
        bought, sold = a, b
    else:
        v = p["value"]
        ok = v is not None and not pd.isna(v) and PRICE_LOW <= v <= PRICE_HIGH
        bought, sold = (v, v * price if priced else None) if ok else (None, None)
    return {"name": p["name"], "ticker": p["ticker"], "from": p["from"], "to": to, "end": end, "left": p.get("left"),
            "bought": _num(bought, 2), "sold": _num(sold, 2), "price": "market" if real else "filing" if bought else None,
            "market": _num(b / a - 1) if real else None, "ret": _num(total - 1) if priced else None,
            "gain": sum(y["gain"] for y in ys), "years": ys}


def show(t: dict) -> None:
    raw = base64.b64encode(gzip.compress(json.dumps(t, separators=(",", ":")).encode(), mtime=0)).decode()
    parts = [raw[i:i + CHUNK] for i in range(0, len(raw), CHUNK)]
    for i, x in enumerate(parts):
        print(f"STRATEGY_TRADES {t['n']} {i + 1}/{len(parts)} {x}")


def read_log(text: str) -> list[dict]:
    got: dict[int, dict[int, str]] = {}
    size: dict[int, int] = {}
    for n, i, of, x in re.findall(r"STRATEGY_TRADES (\d+) (\d+)/(\d+) ([A-Za-z0-9+/=]+)", text):
        got.setdefault(int(n), {})[int(i)] = x
        size[int(n)] = int(of)
    for n, parts in got.items():
        if len(parts) != size[n]:
            raise ValueError(f"strategy {n}: {len(parts)} of {size[n]} parts in the log")
    return [json.loads(gzip.decompress(base64.b64decode("".join(p[i] for i in sorted(p))))) for p in got.values()]


def save(text: str) -> list[int]:
    OUT.mkdir(parents=True, exist_ok=True)
    found = read_log(text)
    for t in found:
        (OUT / f"{t['n']}.json").write_text(json.dumps(t, separators=(",", ":")) + "\n")
    return [t["n"] for t in found]


OLD = ("rate", "worst", "best", "years_ahead", "beat_random", "verdict", "bar", "years", "run")


def corrected(text: str, run: int, folder: pathlib.Path = OUT.parent) -> list[int]:
    """Result files on corrected data. The first recorded result is kept, and never overwritten by a later fix."""
    done = []
    for line in re.findall(r"RESULT_AGAIN (\{.*\})", text):
        new = json.loads(line)
        f = next(f for f in folder.glob(f"{new['n']:04d}-*.result.json"))
        was = json.loads(f.read_text())
        before = was.get("before_data_fix") or {k: was[k] for k in OLD if k in was}
        f.write_text(json.dumps({**was, **new, "run": run, "before_data_fix": before}, indent=2) + "\n")
        done.append(new["n"])
    return done


def early(panel: pd.DataFrame, comp: pd.DataFrame, prices: dict) -> list[dict]:
    """Strategies 1, 3, 4 and 5 ran before the lab. Their holdings are the ones their own runs printed, not a re-run;
    the panel only adds what those logs left out (dividends for 5, leaving dates, value per share)."""
    look = panel.assign(year=panel["as_of"].dt.year)[["cik", "year", "div_ret", "known_on", "start_value"]]
    out = []
    for s in json.loads(EARLY.read_text()):
        h = pd.DataFrame(s["held"], columns=["year", "cik", "name", "ret", "div_own", "kind", "w"])
        h = h.merge(look, on=["cik", "year"], how="left")
        h["div_ret"] = pd.to_numeric(h["div_own"]).fillna(h["div_ret"])
        book = [{"year": int(y), "held": g} for y, g in h.groupby("year")]
        out.append(build(s["n"], book, s["totals"], comp, prices, s.get("share", 1.0), s.get("live", False)))
    return out


def replay() -> None:
    from . import db, policy, strategy_lab

    conn = db.connect()
    conn.read_only = True
    panel, tb, comp, _, _ = policy.load(conn, strategy_lab.LAST_DECISION)
    panel = strategy_lab.add_lab_fields(panel, strategy_lab.all_specs())  # strategies 31, 32 and 36 need them
    prices = june_prices(conn)
    print("ACCOUNTS_AGE " + json.dumps(strategy_lab.accounts_age(panel)))
    for t in early(panel, comp, prices):
        show(t)
    for f in sorted(glob.glob("strategies/0*.json")):
        done = pathlib.Path(f.replace(".json", ".result.json"))
        if f.endswith(".result.json") or not done.exists():
            continue
        spec, was = strategy_lab.check_spec(json.load(open(f))), json.loads(done.read_text())
        res = strategy_lab.replay(spec, panel, tb, spec["n"])
        gaps = [abs(a["total"] - b["total"]) for a, b in zip(res["years"], was["years"], strict=True)]
        print(f"CHECK strategy {spec['n']}: recorded {was['rate']}, now {res['rate']}, largest yearly gap {max(gaps):.6f}")
        print("RESULT_AGAIN " + json.dumps({k: v for k, v in res.items() if k not in ("book", "holdings", "concentration")},
                                           default=float))
        share = 1 - spec["index_share"] - spec["safe_share"]
        show(build(spec["n"], res["book"], [y["total"] for y in res["years"]], comp, prices, share))


if __name__ == "__main__":
    if sys.argv[1:] == ["save"]:
        print("saved", save(sys.stdin.read()))
    elif sys.argv[1:2] == ["corrected"]:
        print("corrected", corrected(sys.stdin.read(), int(sys.argv[2])))
    else:
        replay()
