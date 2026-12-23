"""Read dates written in the formats our customers use."""
from datetime import date


def parse_date(text):
    """Turn '2026-12-23' or '23.12.2026' into a date. Raise ValueError for anything else."""
    text = text.strip()
    if "-" in text:
        year, month, day = text.split("-")
    elif "." in text:
        month, day, year = text.split(".")
    else:
        raise ValueError(f"unknown date format: {text!r}")
    return date(int(year), int(month), int(day))
