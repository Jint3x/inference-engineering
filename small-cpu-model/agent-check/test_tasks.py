"""Prove that each task accepts its known solution and rejects an empty run: python3 test_tasks.py"""

import json

from minicpm_tools import read_reply
from tasks import TASKS, tool


def check_minicpm_tools():
    """Lists in both notations, plain text, numbers and CDATA must all arrive intact."""
    tools = [tool("book", "", start=("string", ""), minutes=("integer", ""), people=("array", ""), note=("string", ""))]
    reply = """plan</think>\n\nBooking now.<function name="book"><param name="start">16:00</param><param name="minutes">45</param>""" \
            """<param name="people">%s</param><param name="note"><![CDATA[a < b\n['x']]]></param></function>"""
    wanted = {"start": "16:00", "minutes": 45, "people": ["Mia", "Tom"], "note": "a < b\n['x']"}
    for people in ("['Mia', 'Tom']", '["Mia", "Tom"]', '<![CDATA[["Mia", "Tom"]]]>'):
        message = read_reply(reply % people, tools)
        found = json.loads(message["tool_calls"][0]["function"]["arguments"])
        if (found, message["content"], message["reasoning_content"]) != (wanted, "Booking now.", "plan"):
            yield f"minicpm_tools: {people} was read as {message}"


def main():
    problems = list(check_minicpm_tools())
    for task in TASKS:
        world = task.build()
        if not task.check(world, task.solve(world)):
            problems.append(f"{task.name}: the known solution fails")
        if task.check(task.build(), "I don't know.\nAnswer: 1"):
            problems.append(f"{task.name}: an empty run passes")
        solved = task.build()
        task.solve(solved)
        offered = {schema["function"]["name"] for schema in task.tools}
        if offered != set(solved.handlers):
            problems.append(f"{task.name}: tools {offered} differ from handlers {set(solved.handlers)}")
    print("\n".join(problems) or f"{len(TASKS)} tasks: every known solution passes and every empty run fails")
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())
