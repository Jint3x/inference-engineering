"""Checks reading.py. With --bash it also runs every command that counts as reading in a throwaway folder and compares the files."""
import subprocess, sys, tempfile
from pathlib import Path

from reading import only_reads

READING = [
    "ls -la", "cat a.csv | head -5", "cd /srv && ls; pwd", "grep -rn \"a\\|b\" . 2>/dev/null; echo \"---\"", "find . -name '*.csv' -type f 2>/dev/null | sort -k2,2nr | uniq -c",
    "sed -n '1,20p' a.csv", "grep 'x$' a.csv", "echo \"it's; rm a.csv\"", "ls\ncat a.csv", "date +%A", "date -d 2027-01-07 +%A", "which python3 || echo none", "find . \\( -name a -o -name b \\)",
    "wc -l a.csv > /dev/null 2>&1", "echo '$(rm a.csv)'", "sort data/*.csv", "find . -size +5k -mtime -1", "echo \\; rm a.csv", "file -b a.csv; od -c a.csv", "type ls",
]
CHANGING = [
    "rm a.csv", "ls; rm a.csv", "ls\nrm a.csv", "ls & rm a.csv", "ls |& tee x", "cat a.csv > b", "cat a.csv >> b", "echo x >/dev/nullx", "echo x >| b", "cat <<E > b\nx\nE", "echo $(rm a.csv)", "echo `rm a.csv`", "echo \"$(rm a.csv)\"",
    "echo $'\\'; rm a.csv #'", "echo ${x:=$(rm a.csv)}", "cat <(rm a.csv)", "find . -delete", "find . -name x -exec rm {} +", "find . -fprint b", "find . {-delete,-print}", "find . '-delete'", "find . -\\delete", "find . -name x *",
    "sort -o b a.csv", "sort -no b a.csv", "sort --output=b a.csv", "sort a.csv \"|\" cat -o b", "sort a.csv \\; cat -o b", "sort --compress-program=./x a.csv", "sort $X a.csv", "uniq a.csv b", "sed -i s/a/b/ a.csv", "sed -n 'w b' a.csv",
    "sed -n 1p a.csv -i", "sed -n '1p;w b' a.csv", "X=1 ls", "env rm a.csv", "xargs rm", "python3 x.py", "bash x.sh", "./ls", "sudo ls", "ls() { rm a.csv; }; ls", "(rm a.csv)", "{ rm a.csv; }", "if ls; then rm a.csv; fi", "tee b", "touch b",
    "date 01010000", "sqlite3 a.db 'select 1'", "rooms list", "echo 'open", "l\\\ns", "", "   ", "awk '{print > \"b\"}' a.csv", "ls | sh", "exec rm a.csv", ". ./x", "eval 'rm a.csv'", "echo \"${x}\"", "$X", "echo a\\", "ls;;rm a.csv", "echo $[a=1]", "\"rm\" a.csv", "r\\m a.csv", "file -C -m a.csv",
]


def main():
    wrong = [command for command in READING if not only_reads("bash", {"command": command})] + [command for command in CHANGING if only_reads("bash", {"command": command})]
    wrong += [tool for tool in ("write", "edit", "patch", "task", "webfetch", "something_new") if only_reads(tool, {})] + [tool for tool in ("read", "glob", "grep") if not only_reads(tool, {})]
    if only_reads("bash", {}):
        wrong.append("a call without a command")
    if "--bash" in sys.argv:
        for command in READING:
            with tempfile.TemporaryDirectory() as folder:
                Path(folder, "data").mkdir()
                for name in ("a.csv", "data/b.csv"):
                    Path(folder, name).write_text("b 2\na 1\n")
                state = lambda: {str(path): path.read_bytes() if path.is_file() else None for path in Path(folder).rglob("*")}
                before = state()
                subprocess.run(["bash", "-c", command], cwd=folder, capture_output=True, stdin=subprocess.DEVNULL, timeout=20)
                if state() != before:
                    wrong.append(f"changed files: {command}")
    for case in wrong:
        print("WRONG", repr(case))
    print(f"{len(READING) + len(CHANGING)} commands checked, {len(wrong)} wrong")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
