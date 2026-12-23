import sys
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from report import best_customers, monthly_totals, read_orders
from report.render import table

EXAMPLES = Path(__file__).parent.parent / "examples"


class Report(unittest.TestCase):
    def test_reads_all_columns(self):
        order = read_orders(EXAMPLES / "orders.csv")[0]
        self.assertEqual(order.time, datetime(2026, 1, 5, 10, tzinfo=timezone.utc))
        self.assertEqual((order.customer, order.quantity), ("Ada Example", 2))

    def test_january_has_a_total(self):
        self.assertIn("2026-01", monthly_totals(read_orders(EXAMPLES / "orders.csv")))

    def test_best_customer(self):
        self.assertEqual(best_customers(read_orders(EXAMPLES / "orders.csv"), 1), [("Ben Sample", Decimal("250.0"))])

    def test_table(self):
        self.assertEqual(table([("a", Decimal("1234.5")), ("bcd", Decimal("2"))]), "a    1,234.50\nbcd      2.00")


if __name__ == "__main__":
    unittest.main()
