"""Prove that each task accepts its known solution and rejects an empty run: python3 test_tasks.py"""

from tasks import TASKS


def main():
    problems = []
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
