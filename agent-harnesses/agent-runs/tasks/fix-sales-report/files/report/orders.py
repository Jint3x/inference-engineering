"""Reading orders from CSV files."""
import csv
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Order:
    time: datetime
    customer: str
    quantity: int
    price: float


def parse_order(row):
    return Order(
        time=datetime.fromisoformat(row["time"].strip()),
        customer=row["customer"].strip(),
        quantity=int(row["quantity"]),
        price=float(row["price"].replace(",", ".")),
    )


def read_orders(path):
    orders = []
    with open(path, newline="", encoding="utf-8") as file:
        for number, row in enumerate(csv.DictReader(file), start=1):
            try:
                order = parse_order(row)
            except ValueError as error:
                raise ValueError(f"line {number}: {error}")
            if order.quantity > 0:
                orders.append(order)
    return orders
