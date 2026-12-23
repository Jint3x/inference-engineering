import argparse

from . import best_customers, monthly_totals, read_orders
from .render import table

parser = argparse.ArgumentParser(prog="report")
parser.add_argument("file")
parser.add_argument("--top", type=int, default=5, help="how many customers to list")
options = parser.parse_args()

orders = read_orders(options.file)
print("Totals per month")
print(table(monthly_totals(orders).items()))
print()
print("Best customers")
print(table(best_customers(orders, options.top)))
