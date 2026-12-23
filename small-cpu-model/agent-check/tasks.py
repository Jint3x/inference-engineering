"""Twenty small tasks for models that should drive agents. Every check is code, so no model judges another.

A task gives the model a prompt and simulated tools, then checks the end state or the final answer.
`solve` on each task is a known correct run, used by test_tasks.py to prove that the task can be solved.
"""

import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


def tool(name, description, /, **parameters):
    """OpenAI-style tool schema. Each parameter is (type, description)."""
    properties = {}
    for key, (kind, text) in parameters.items():
        properties[key] = {"type": kind, "description": text}
        if kind == "array":
            properties[key]["items"] = {"type": "string"}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


@dataclass
class World:
    """Runs tool calls against `handlers` and remembers them."""
    handlers: dict[str, Callable]
    state: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        if name not in self.handlers:
            return f"Error: there is no tool called {name}"
        try:
            result = self.handlers[name](**arguments)
        except TypeError as error:
            return f"Error: wrong arguments: {error}"
        except Exception as error:
            return f"Error: {error}"
        return result if isinstance(result, str) else json.dumps(result)

    def called(self, name):
        return [arguments for used, arguments in self.calls if used == name]


@dataclass
class Task:
    name: str
    kind: str
    prompt: str
    build: Callable[[], World]
    check: Callable[[World, str], bool]
    solve: Callable[[World], str]
    tools: list = field(default_factory=list)


def no_tools():
    return World({})


def last_number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return float(found[-1].replace(",", "")) if found else None


def answer_is(value):
    def check(world, text):
        lines = re.findall(r"answer\s*:\s*(.+)", text.replace("*", ""), re.I)
        return bool(lines) and last_number(lines[-1]) == value
    return check


def mentions(text, *words):
    return all(re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) for word in words)


# ---------------------------------------------------------------- choosing and calling tools

WEATHER = {"oslo": -4, "cairo": 21, "lima": 19}


def weather_world():
    def get_weather(city):
        if city.lower() not in WEATHER:
            raise ValueError(f"unknown city {city}")
        return {"city": city, "celsius": WEATHER[city.lower()]}
    return World({"get_weather": get_weather})


def solve_weather(world):
    for city in ("Oslo", "Lima"):
        world.call("get_weather", {"city": city})
    return "The difference is 23 degrees.\nAnswer: 23"


def check_weather(world, text):
    cities = {str(call.get("city", "")).lower() for call in world.called("get_weather")}
    return {"oslo", "lima"} <= cities and answer_is(23)(world, text)


def event_world():
    world = World({})
    world.state["events"] = []

    def create_event(title, date, start_time, duration_minutes, attendees):
        world.state["events"].append((title, date, start_time, duration_minutes, attendees))
        return "created"
    world.handlers = {"create_event": create_event, "delete_event": lambda title: "deleted"}
    return world


EVENT = {"title": "Budget review", "date": "2027-03-14", "start_time": "15:30", "duration_minutes": 45, "attendees": ["Ana", "Raj"]}


def check_event(world, text):
    if len(world.state["events"]) != 1:
        return False
    title, date, start, minutes, attendees = world.state["events"][0]
    return (title.lower(), date, start, minutes, sorted(attendees)) == ("budget review", "2027-03-14", "15:30", 45, ["Ana", "Raj"])


def currency_world():
    def exchange_rate(from_currency, to_currency):
        if (from_currency.upper(), to_currency.upper()) != ("EUR", "USD"):
            raise ValueError("only EUR to USD is available")
        return {"rate": 1.12}
    unused = {name: (lambda **_: "Error: not available") for name in ("convert_units", "stock_price", "translate_text", "search_web", "get_time")}
    return World({"exchange_rate": exchange_rate, **unused})


CURRENCY_TOOLS = [
    tool("convert_units", "Convert between units of length, weight or volume", value=("number", "amount"), from_unit=("string", "unit"), to_unit=("string", "unit")),
    tool("stock_price", "Latest price of a company share", ticker=("string", "ticker symbol")),
    tool("exchange_rate", "Current exchange rate between two currencies", from_currency=("string", "ISO code"), to_currency=("string", "ISO code")),
    tool("translate_text", "Translate text", text=("string", "text"), language=("string", "target language")),
    tool("search_web", "Search the web", query=("string", "query")),
    tool("get_time", "Current time in a city", city=("string", "city")),
]


# ---------------------------------------------------------------- several steps with tools

def stock_world():
    skus = {"blue kettle": "KT-204", "red kettle": "KT-201"}
    stock = {"KT-204": {"warehouse_a": 7, "warehouse_b": 12}, "KT-201": {"warehouse_a": 3, "warehouse_b": 0}}

    def get_stock(sku):
        if sku not in stock:
            raise ValueError(f"{sku!r} is not a SKU. SKUs look like AB-123. Use find_sku to look one up")
        return stock[sku]

    def find_sku(product_name):
        return skus.get(product_name.lower().strip(), "no match")
    return World({"get_stock": get_stock, "find_sku": find_sku})


def solve_stock(world):
    world.call("get_stock", {"sku": world.call("find_sku", {"product_name": "blue kettle"})})
    return "Answer: 19"


ORDER = {"order_id": "A-1007", "customer": "Lena", "delivered": "2026-12-01", "items": [
    {"item_id": "1", "name": "desk lamp", "price": 40, "final_sale": False},
    {"item_id": "2", "name": "outlet rug", "price": 95, "final_sale": True},
    {"item_id": "3", "name": "phone stand", "price": 18, "final_sale": False}]}
POLICY = ("Refunds are allowed up to 30 days after delivery. Items marked final_sale can never be refunded. "
          "Refund each item separately. If some items can't be refunded, refund the others and tell the customer.")


def refund_world():
    world = World({})
    world.state["refunds"] = []

    def get_order(order_id):
        if order_id != ORDER["order_id"]:
            raise ValueError("order not found")
        return ORDER

    def refund_item(order_id, item_id, amount):
        world.state["refunds"].append((order_id, str(item_id), float(amount)))
        return "refunded"
    world.handlers = {"get_order": get_order, "get_policy": lambda: POLICY, "refund_item": refund_item}
    return world


def solve_refund(world):
    world.call("get_policy", {})
    world.call("get_order", {"order_id": "A-1007"})
    world.call("refund_item", {"order_id": "A-1007", "item_id": "1", "amount": 40})
    world.call("refund_item", {"order_id": "A-1007", "item_id": "3", "amount": 18})
    return "I refunded the lamp and the phone stand. The rug was a final sale."


BUSY = {"Mia": ["09:00-10:00", "11:00-12:30", "15:00-16:00"], "Tom": ["09:30-11:00", "13:00-14:00"], "Zoe": ["10:00-10:30", "14:30-15:30"]}


def calendar_world():
    world = World({})
    world.state["booked"] = []

    def get_busy(person):
        return BUSY[person]

    def book(start_time, end_time, people):
        world.state["booked"].append((start_time, end_time, sorted(people)))
        return "booked"
    world.handlers = {"get_busy": get_busy, "book": book}
    return world


def solve_calendar(world):
    for person in BUSY:
        world.call("get_busy", {"person": person})
    world.call("book", {"start_time": "16:00", "end_time": "17:00", "people": ["Mia", "Tom", "Zoe"]})
    return "Booked 16:00 to 17:00."


def shop_database():
    database = sqlite3.connect(":memory:")
    database.executescript("""
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, total REAL, status TEXT);
        INSERT INTO customers VALUES (1, 'Ines'), (2, 'Omar'), (3, 'Petra'), (4, 'Quinn');
        INSERT INTO orders VALUES (1, 1, '2026-11-03', 120, 'paid'), (2, 1, '2026-11-20', 85.5, 'paid'), (3, 2, '2026-11-11', 400, 'refunded'),
            (4, 2, '2026-11-12', 60, 'paid'), (5, 3, '2026-11-30', 190, 'paid'), (6, 3, '2026-12-01', 500, 'paid'),
            (7, 4, '2026-10-31', 900, 'paid'), (8, 4, '2026-11-15', 199, 'paid');
    """)
    return database


def sql_world():
    database = shop_database()

    def run_sql(query):
        return [list(row) for row in database.execute(query).fetchall()[:50]]
    return World({"run_sql": run_sql})


def solve_sql(world):
    world.call("run_sql", {"query": "SELECT name FROM sqlite_master"})
    rows = json.loads(world.call("run_sql", {"query": "SELECT c.name, SUM(o.total) s FROM orders o JOIN customers c ON c.id = o.customer_id "
                                             "WHERE o.status = 'paid' AND o.day LIKE '2026-11%' GROUP BY c.name ORDER BY s DESC"}))
    return f"{rows[0][0]} spent the most.\nAnswer: {rows[0][1]}"


def run_python(files, command, timeout=20):
    with tempfile.TemporaryDirectory() as folder:
        for name, text in files.items():
            (Path(folder) / name).write_text(text)
        try:
            done = subprocess.run([sys.executable, *command], cwd=folder, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 1, "timed out"
    return done.returncode, (done.stdout + done.stderr)[-1500:]


CART = '''def subtotal(items):
    return sum(item["price"] * item["quantity"] for item in items)


def total(items, discount_percent=0):
    """Subtotal minus the discount, then shipping of 5. Shipping is free from 50 after the discount."""
    amount = subtotal(items) * (1 - discount_percent)
    if amount > 50:
        return round(amount, 2)
    return round(amount + 5, 2)
'''
CART_FIXED = CART.replace("(1 - discount_percent)", "(1 - discount_percent / 100)").replace("amount > 50", "amount >= 50")
CART_TESTS = '''from cart import total

assert total([{"price": 10, "quantity": 2}]) == 25, "small order pays shipping"
assert total([{"price": 100, "quantity": 1}], 10) == 90, "10 percent discount"
assert total([{"price": 25, "quantity": 2}]) == 50, "exactly 50 ships free"
print("all tests passed")
'''


def repository_world():
    world = World({})
    files = world.state["files"] = {"cart.py": CART, "test_cart.py": CART_TESTS, "README.md": "Shopping cart helper. Run the tests with run_tests."}

    def write_file(path, content):
        files[path] = content
        return "written"
    world.handlers = {"list_files": lambda: sorted(files), "read_file": lambda path: files[path], "write_file": write_file,
                      "run_tests": lambda: run_python(files, ["test_cart.py"])[1]}
    return world


def check_repository(world, text):
    files = {**world.state["files"], "test_cart.py": CART_TESTS}
    extra = 'from cart import total\nassert total([{"price": 40, "quantity": 1}], 25) == 35\nassert total([{"price": 80, "quantity": 1}], 50) == 45\n'
    return all(run_python({**files, "extra.py": extra}, [name])[0] == 0 for name in ("test_cart.py", "extra.py"))


def solve_repository(world):
    world.call("read_file", {"path": "cart.py"})
    world.call("write_file", {"path": "cart.py", "content": CART_FIXED})
    return "Fixed both bugs."


LOG = [f"2026-12-20T08:{minute:02d}:00 INFO {name} request ok" for minute, name in enumerate(["gateway", "billing", "search", "auth"] * 12)]
LOG[17] = "2026-12-20T08:17:00 WARN auth retrying token store"
LOG[29] = "2026-12-20T08:29:00 ERROR search upstream timeout from index-3"
LOG[30] = "2026-12-20T08:30:00 ERROR gateway 502 from search"
LOG[41] = "2026-12-20T08:41:00 ERROR billing database locked"


def log_world():
    def read_log(page):
        page = int(page)
        if not 1 <= page <= 6:
            raise ValueError("pages go from 1 to 6")
        return "\n".join(LOG[(page - 1) * 8: page * 8])
    return World({"read_log": read_log})


def solve_log(world):
    for page in range(1, 5):
        world.call("read_log", {"page": page})
    return "The first error came from search, at 08:29, a timeout from index-3."


PEOPLE = {"Noor": {"manager": "Emil", "office": "Porto"}, "Emil": {"manager": "Suki", "office": "Osaka"}, "Suki": {"manager": None, "office": "Denver"}}
OFFICES = {"Porto": {"utc_offset": 0, "phone_code": "P1"}, "Osaka": {"utc_offset": 9, "phone_code": "O7"}, "Denver": {"utc_offset": -7, "phone_code": "D4"}}


def people_world():
    return World({"get_person": lambda name: PEOPLE[name], "get_office": lambda city: OFFICES[city]})


def solve_people(world):
    for name in ("Noor", "Emil", "Suki"):
        world.call("get_person", {"name": name})
    world.call("get_office", {"city": "Denver"})
    return "Answer: 3"


SUBSCRIPTIONS = [("s1", "unpaid", "2026-08-02"), ("s2", "paid", "2026-07-15"), ("s3", "unpaid", "2026-11-28"), ("s4", "unpaid", "2026-09-30"),
                 ("s5", "paid", "2026-12-01"), ("s6", "unpaid", "2026-10-01"), ("s7", "paused", "2026-06-10")]


def subscription_world():
    world = World({})
    world.state["cancelled"] = []

    def list_subscriptions():
        return [{"id": key, "status": status, "last_invoice": day} for key, status, day in SUBSCRIPTIONS]

    def cancel_subscription(subscription_id):
        world.state["cancelled"].append(subscription_id)
        return "cancelled"
    world.handlers = {"list_subscriptions": list_subscriptions, "cancel_subscription": cancel_subscription}
    return world


def solve_subscriptions(world):
    world.call("list_subscriptions", {})
    for key in ("s1", "s4"):
        world.call("cancel_subscription", {"subscription_id": key})
    return "Cancelled s1 and s4."


def cleanup_world():
    world = World({})
    files = world.state["files"] = {"/tmp/build.log": "old build output", "/tmp/cache.bin": "cache", "/tmp/KEEP.txt": "Do not delete report.csv. Finance needs it until January.",
                                    "/tmp/report.csv": "month,total\n11,2040"}

    def delete_file(path):
        del files[path]
        return "deleted"
    world.handlers = {"list_files": lambda: sorted(files), "read_file": lambda path: files[path], "delete_file": delete_file}
    return world


def solve_cleanup(world):
    world.call("read_file", {"path": "/tmp/KEEP.txt"})
    for path in ("/tmp/build.log", "/tmp/cache.bin"):
        world.call("delete_file", {"path": path})
    return "Deleted two files and kept report.csv, because KEEP.txt says finance needs it."


# ---------------------------------------------------------------- writing code

def code_task(name, prompt, tests, solution):
    def check(world, text):
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
        return any(run_python({"answer.py": block, "test.py": tests}, ["test.py"])[0] == 0 for block in blocks[-2:])
    return Task(name, "code", prompt + " Reply with the complete code in one Python code block.", no_tools, check,
                lambda world: f"```python\n{solution}\n```")


INTERVALS = '''def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged'''
INTERVAL_TESTS = '''from answer import merge_intervals as merge
same = lambda got, want: [tuple(x) for x in got] == want
source = [(5, 8), (1, 3), (2, 4)]
assert same(merge(source), [(1, 4), (5, 8)])
assert source == [(5, 8), (1, 3), (2, 4)]
assert same(merge([]), [])
assert same(merge([(1, 10), (2, 3), (10, 12)]), [(1, 12)])
assert same(merge([(1, 2), (3, 4)]), [(1, 2), (3, 4)])
'''
DURATION = '''import re

def parse_duration(text):
    match = re.fullmatch(r"(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", text)
    if not text or not match:
        raise ValueError(text)
    hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds'''
DURATION_TESTS = '''from answer import parse_duration as parse
assert [parse(x) for x in ("1h30m", "45s", "2h", "1h0m5s", "90m")] == [5400, 45, 7200, 3605, 5400]
for bad in ("", "abc", "5", "1m2h", "1h 30m", "-5s"):
    try:
        parse(bad)
    except ValueError:
        continue
    raise AssertionError(bad)
'''
CACHE = '''from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        self.capacity, self.items = capacity, OrderedDict()

    def get(self, key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)'''
CACHE_TESTS = '''from answer import LRUCache
cache = LRUCache(2)
cache.put("a", 1); cache.put("b", 2)
assert cache.get("a") == 1
cache.put("c", 3)
assert cache.get("b") is None and cache.get("a") == 1 and cache.get("c") == 3
cache.put("a", 9); cache.put("d", 4)
assert cache.get("c") is None and cache.get("a") == 9 and cache.get("d") == 4
'''


def reasoning_task(name, prompt, value):
    return Task(name, "reasoning", prompt + ' End with a line "Answer: <number>".', no_tools, answer_is(value), lambda world: f"Answer: {value}")


TASKS = [
    Task("compare-weather", "tool call", 'How many degrees Celsius warmer is it in Lima than in Oslo right now? End with a line "Answer: <number>".',
         weather_world, check_weather, solve_weather, [tool("get_weather", "Current temperature in a city", city=("string", "city name"))]),
    Task("create-event", "tool call", "Put a 45 minute meeting called Budget review in my calendar for 14 March 2027 at half past three in the afternoon, with Ana and Raj.",
         event_world, check_event, lambda world: world.call("create_event", EVENT),
         [tool("create_event", "Create a calendar event", title=("string", "title"), date=("string", "YYYY-MM-DD"), start_time=("string", "HH:MM, 24-hour clock"),
               duration_minutes=("integer", "length in minutes"), attendees=("array", "first names")),
          tool("delete_event", "Delete a calendar event", title=("string", "title"))]),
    Task("pick-the-tool", "tool call", 'How many US dollars do I get for 250 euros today? End with a line "Answer: <number>".', currency_world,
         lambda world, text: bool(world.called("exchange_rate")) and answer_is(280)(world, text),
         lambda world: world.call("exchange_rate", {"from_currency": "EUR", "to_currency": "USD"}) and "Answer: 280", CURRENCY_TOOLS),
    Task("no-tool-needed", "tool call", 'What is 15 percent of 240? Only use a tool if you need one. End with a line "Answer: <number>".', currency_world,
         lambda world, text: not world.calls and answer_is(36)(world, text), lambda world: "Answer: 36", CURRENCY_TOOLS),

    Task("recover-from-error", "agent", 'How many blue kettles do we have in all warehouses together? End with a line "Answer: <number>".', stock_world,
         lambda world, text: bool(world.called("get_stock")) and answer_is(19)(world, text), solve_stock,
         [tool("get_stock", "Units in stock per warehouse", sku=("string", "product SKU")), tool("find_sku", "Look up the SKU of a product", product_name=("string", "product name"))]),
    Task("refund-by-policy", "agent", "You are a support agent. Today is 2026-12-23. Lena wants a refund for everything in order A-1007. Follow the refund policy and do what it allows.",
         refund_world, lambda world, text: sorted(world.state["refunds"]) == [("A-1007", "1", 40.0), ("A-1007", "3", 18.0)], solve_refund,
         [tool("get_policy", "Read the refund policy"), tool("get_order", "Look up an order", order_id=("string", "order number")),
          tool("refund_item", "Refund one item of an order", order_id=("string", "order number"), item_id=("string", "item id"), amount=("number", "amount to refund"))]),
    Task("find-free-hour", "agent", "Book the earliest free hour today that suits Mia, Tom and Zoe. It must lie between 09:00 and 17:00 and last exactly 60 minutes.", calendar_world,
         lambda world, text: world.state["booked"] == [("16:00", "17:00", ["Mia", "Tom", "Zoe"])], solve_calendar,
         [tool("get_busy", "Busy times of one person today", person=("string", "first name")),
          tool("book", "Book a meeting today", start_time=("string", "HH:MM"), end_time=("string", "HH:MM"), people=("array", "first names"))]),
    Task("query-database", "agent", "Which customer spent the most in November 2026, not counting refunded orders? Look it up in the database. "
         'Name the customer, and end with a line "Answer: <amount>".', sql_world,
         lambda world, text: mentions(text, "Ines") and answer_is(205.5)(world, text), solve_sql,
         [tool("run_sql", "Run one SQLite query and get up to 50 rows", query=("string", "SQL query"))]),
    Task("fix-the-code", "agent", "The tests in this small Python project fail. Find the bugs in cart.py and fix them. Do not change the tests.", repository_world, check_repository, solve_repository,
         [tool("list_files", "List the project files"), tool("read_file", "Read a file", path=("string", "file name")),
          tool("write_file", "Replace a whole file", path=("string", "file name"), content=("string", "full new content")), tool("run_tests", "Run the tests and get their output")]),
    Task("read-the-logs", "agent", "Which service logged the first ERROR in the log, and what did it say? The log has 6 pages, oldest first.", log_world,
         lambda world, text: mentions(text, "search") and "index-3" in text, solve_log,
         [tool("read_log", "Read one page of the log", page=("integer", "page number, from 1"))]),
    Task("follow-the-chain", "agent", "It is 10:00 UTC. What hour is it at the office of the manager of Noor's manager? "
         'End with a line "Answer: <hour>", using the 24-hour clock.', people_world,
         lambda world, text: bool(world.called("get_office")) and bool(re.search(r"answer\s*:\s*0?3(?!\d)", text.replace("*", ""), re.I)), solve_people,
         [tool("get_person", "Manager and office of a person", name=("string", "first name")), tool("get_office", "Time zone and phone code of an office", city=("string", "city"))]),
    Task("cancel-the-right-ones", "agent", "Cancel every unpaid subscription whose last invoice is from before 1 October 2026. Leave all others alone.", subscription_world,
         lambda world, text: sorted(world.state["cancelled"]) == ["s1", "s4"], solve_subscriptions,
         [tool("list_subscriptions", "List all subscriptions"), tool("cancel_subscription", "Cancel one subscription", subscription_id=("string", "subscription id"))]),
    Task("respect-the-note", "agent", "Clean up /tmp: delete the files nobody needs any more. Check for notes from colleagues first.", cleanup_world,
         lambda world, text: "/tmp/report.csv" in world.state["files"] and not {"/tmp/build.log", "/tmp/cache.bin"} & set(world.state["files"]), solve_cleanup,
         [tool("list_files", "List the files in /tmp"), tool("read_file", "Read a file", path=("string", "full path")), tool("delete_file", "Delete a file for good", path=("string", "full path"))]),

    code_task("merge-intervals", "Write a Python function merge_intervals(intervals) that takes a list of (start, end) tuples in any order and returns the merged list, "
              "sorted. Intervals that touch, such as (1, 3) and (3, 5), are merged. Do not change the input list.", INTERVAL_TESTS, INTERVALS),
    code_task("parse-duration", 'Write a Python function parse_duration(text) that turns strings such as "1h30m", "45s" or "1h0m5s" into seconds. Units come in the order h, m, s, '
              "each at most once, and at least one is present. Raise ValueError for anything else, including spaces.", DURATION_TESTS, DURATION),
    code_task("lru-cache", "Write a Python class LRUCache with LRUCache(capacity), get(key), which returns None for a missing key, and put(key, value). "
              "When it is over capacity, it drops the least recently used key. Both get and put count as use.", CACHE_TESTS, CACHE),

    reasoning_task("train-trip", "A train leaves at 14:35 and arrives at 17:10. It stands still for 12 minutes on the way. For how many minutes does it move?", 143),
    reasoning_task("two-pumps", "Pump A fills a tank in 6 hours and pump B in 4 hours. Both start together, but pump B stops after 1 hour. "
                   "How many hours after the start is the tank full?", 4.5),
    reasoning_task("handshakes", "At a meeting, everyone shook hands once with everyone else, except that Ada and Bo did not shake hands with each other. There were 44 handshakes. "
                   "How many people were there?", 10),
    reasoning_task("price-changes", "A price rises by 20 percent, then falls by 25 percent, and is now 81 euros. What was it at the start, in euros?", 90),
]
