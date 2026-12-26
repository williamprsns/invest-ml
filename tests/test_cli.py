"""Every command in the parser has a handler. The other tests never import cli.py."""

from contextlib import nullcontext

import pytest

from invest_ml import cli

COMMANDS = {"companies": "companies", "fundamentals": "fundamentals", "attention": "attention", "filings": "filings",
            "train": "train", "tune": "tune", "delistings": "delistings", "prices": "prices", "labels": "labels",
            "public-float": "public_float", "market-series": "market_series", "replay": "replay"}


@pytest.mark.parametrize("command", COMMANDS)
def test_command_reaches_its_handler(monkeypatch, command):
    called = []
    monkeypatch.setattr(cli.db, "connect", lambda: nullcontext(None))
    monkeypatch.setattr(cli, f"cmd_{COMMANDS[command]}", lambda conn, args: called.append(args.cmd))
    cli.main([command, *(["--source", "tiingo"] if command == "prices" else [])])
    assert called == [command]
