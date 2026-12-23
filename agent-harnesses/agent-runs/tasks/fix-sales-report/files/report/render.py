"""Turning totals into text."""


def money(amount):
    return f"{amount:,.2f}"


def table(rows):
    """Two columns: names on the left, amounts on the right."""
    rows = [(name, money(amount)) for name, amount in rows]
    left = max((len(name) for name, _ in rows), default=0)
    right = max((len(amount) for _, amount in rows), default=0)
    return "\n".join(f"{name:<{left}}  {amount:>{right}}" for name, amount in rows)
