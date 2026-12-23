# Sales report

Reads orders from CSV files and prints totals per month and the best customers.

    python3 -m report examples/orders.csv --top 3

## Input

A CSV file in UTF-8, with or without a byte order mark, with a header line. The order of the columns does not matter, and other
columns are ignored. Spaces around column names and values are ignored.

| Column | Example | Meaning |
|---|---|---|
| `time` | `2026-01-31T23:30:00-05:00` | when the order was placed, ISO 8601 with an offset or `Z` |
| `customer` | `Ada Example` | upper and lower case don't matter, and neither do extra spaces between the words |
| `quantity` | `3` | a whole number, negative for a refund |
| `price` | `19.99` | price of one piece. A decimal comma is allowed: `19,99` |

Fields are separated by commas or, in some exports, by semicolons. Empty lines are skipped. Any other line that can't be read
stops the report with a `ValueError` that names the line number in the file, counting the header as line 1.

## Rules

- An order counts for the month in which it was placed **in UTC**.
- An amount is quantity times price. Amounts are added up exactly and rounded only for printing: to cents, with half a cent
  rounded away from zero (0.125 becomes 0.13, and -0.125 becomes -0.13).
- Refunds reduce the total of their month and of their customer.
- Months are listed from the earliest to the latest. A month without orders is not listed.
- The best customers are listed by total, highest first. With equal totals, they are in alphabetical order without regard to case.
- A customer is shown the way the name was written in their first order in the file, with single spaces.

## Code

`monthly_totals(orders)` returns a dict from `"2026-01"` to a `Decimal`, `best_customers(orders, count)` a list of
`(name, Decimal)`, and `read_orders(path)` a list of `Order`. Run the tests with `python3 -m unittest discover tests`.
