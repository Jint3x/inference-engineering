"""Adding up orders."""
from collections import defaultdict
from decimal import Decimal


def monthly_totals(orders):
    totals = defaultdict(float)
    for order in orders:
        totals[order.time.strftime("%Y-%m")] += round(order.quantity * order.price, 2)
    return {month: Decimal(str(round(total, 2))) for month, total in totals.items()}


def best_customers(orders, count):
    totals = defaultdict(float)
    for order in orders:
        totals[order.customer] += round(order.quantity * order.price, 2)
    ranked = sorted(totals.items(), key=lambda item: item[1], reverse=True)
    return [(name, Decimal(str(round(total, 2)))) for name, total in ranked[:count]]
