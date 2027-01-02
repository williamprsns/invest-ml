"""Every command in the parser has a handler. The other tests never import cli.py."""

import pathlib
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


def test_the_data_the_replay_reads_can_be_fetched_by_a_job():
    """public_float and market_series stayed empty from 26 Dec 2026 because no workflow could run their commands."""
    steps = (pathlib.Path(__file__).parents[1] / ".github/workflows/run-step.yml").read_text()
    assert all(f"- {command}\n" in steps for command in ("public-float", "market-series"))
