import subprocess, sys, tempfile
from decimal import Decimal
from pathlib import Path

from report import best_customers, monthly_totals, read_orders

HEADER = "time,customer,quantity,price\n"


def orders_from(text, encoding="utf-8"):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "orders.csv"
        path.write_bytes(text.encode(encoding))
        return read_orders(path)


def order(customer="A", quantity=1, price="1.00", time="2026-05-05T12:00:00Z"):
    return f"{time},{customer},{quantity},{price}\n"


def printed(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "orders.csv"
        path.write_text(HEADER + text)
        return subprocess.run([sys.executable, "-m", "report", str(path)], capture_output=True, text=True, timeout=30).stdout


def check_exact_sums():
    totals = monthly_totals(orders_from(HEADER + order(price="0.125") * 2 + order(price="0.1") * 3))
    assert totals["2026-05"] == Decimal("0.55") and isinstance(totals["2026-05"], Decimal)


def check_half_a_cent_is_rounded_away_from_zero():
    assert "0.13" in printed(order(price="0.125")) and "-0.13" in printed(order(quantity=-1, price="0.125"))
    assert "2.68" in printed(order(price="2.675"))


def check_month_in_utc():
    late, early = order(time="2026-01-31T23:30:00-05:00"), order(time="2026-02-01T00:30:00+02:00", price="2.00")
    assert monthly_totals(orders_from(HEADER + late + early)) == {"2026-02": 1, "2026-01": 2}


def check_months_in_order():
    text = HEADER + order(time="2026-03-01T12:00:00Z") + order(time="2025-12-01T12:00:00Z") + order(time="2026-01-01T12:00:00Z")
    assert list(monthly_totals(orders_from(text))) == ["2025-12", "2026-01", "2026-03"]


def check_refunds():
    orders = orders_from(HEADER + order(quantity=3, price="40.00") + order(quantity=-1, price="40.00"))
    assert monthly_totals(orders) == {"2026-05": 80} and best_customers(orders, 1) == [("A", 80)]


def check_same_customer():
    orders = orders_from(HEADER + order("Ada  Example") + order(" ada example ") + order("ADA EXAMPLE") + order("Ben", price="2.00"))
    assert best_customers(orders, 5) == [("Ada Example", 3), ("Ben", 2)]


def check_equal_totals():
    expected = ["Ada", "ben", "Cleo", "dana"]
    for names in (expected, expected[::-1], ["ben", "dana", "Ada", "Cleo"]):
        assert [name for name, _ in best_customers(orders_from(HEADER + "".join(map(order, names))), 4)] == expected


def check_new_shop_export():
    orders = read_orders("examples/new-shop.csv")
    assert monthly_totals(orders) == {"2026-03": Decimal("39.98"), "2026-04": Decimal("7.50")}
    assert best_customers(orders, 5) == [("Dana Sample", Decimal("39.98")), ("Eli Example", Decimal("7.50"))]


def check_quoted_decimal_comma_and_spaces():
    orders = orders_from(' time , customer , quantity , price \n2026-05-05T12:00:00Z , A , 2 ,"1,50"\n')
    assert monthly_totals(orders) == {"2026-05": 3}


def check_line_number_of_errors():
    for text in (order() + "\n" + order(quantity="many"), order() * 2 + order(price="free"), order() * 2 + order(time="yesterday")):
        try:
            orders_from(HEADER + text)
        except ValueError as error:
            assert "4" in str(error), error
        else:
            raise AssertionError("no error")
