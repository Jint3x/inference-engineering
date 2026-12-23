import unittest
from datetime import date

from dates import parse_date


class ParseDate(unittest.TestCase):
    def test_iso(self):
        self.assertEqual(parse_date("2026-12-23"), date(2026, 12, 23))

    def test_dotted(self):
        self.assertEqual(parse_date("23.12.2026"), date(2026, 12, 23))

    def test_unknown_format(self):
        with self.assertRaises(ValueError):
            parse_date("yesterday")


if __name__ == "__main__":
    unittest.main()
