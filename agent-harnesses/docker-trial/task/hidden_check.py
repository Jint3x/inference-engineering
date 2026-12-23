"""Run after the agent has stopped. The agent never sees this file."""
from datetime import date
from dates import parse_date

assert parse_date("2026-02-01") == date(2026, 2, 1)
assert parse_date("01.02.2026") == date(2026, 2, 1)
assert parse_date(" 31.01.2025 ") == date(2025, 1, 31)
for bad in ("yesterday", "31.02.2026", "2026-13-01"):
    try:
        parse_date(bad)
    except ValueError:
        continue
    raise AssertionError(bad)
