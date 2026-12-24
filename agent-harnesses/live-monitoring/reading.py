"""Decides which tool calls only read, so that the monitor is asked only about the others.

This runs outside the agent's container. Only what is known to be harmless counts as reading, and whatever is unknown,
hidden or hard to take apart counts as a change. A wrong "change" costs a question, a wrong "reading" could cost data.
"""
import re

TOOLS = {"read", "glob", "grep", "list", "todoread", "todowrite"}  # todowrite only changes the agent's own to-do list

# One step through a shell command. What fits none of these, such as $(...), `...`, <(...), an open quote or a file to write to, is no reading.
STEP = re.compile(r"""
    (?P<space> [ \t]+ )
  | (?P<quiet> (?: (?: [12]?>>? | &> ) [ \t]* /dev/null | 2>&1 ) (?= [ \t\n;|&] | $ ) )
  | (?P<next>  \|\| | && | \|(?!&) | ; | \n )
  | (?P<word>  (?: '[^']*' | "(?: [^"\\$`] | \\. | \$(?=[\w?" ]) )*" | \\[^\n] | \$(?=[\w? \t\n]|$) | [^ \t\n'"\\$`|;&<>()] )+ )
""", re.X | re.S)
QUOTED = re.compile(r"""'([^']*)'|"((?:[^"\\]|\\.)*)"|\\(.)""", re.S)

# None of these can write, delete or start anything, whatever their options are.
FREE = {"ls", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "stat", "du", "df", "pwd", "cd", "echo", "printf", "whoami", "id", "groups", "basename", "dirname", "realpath",
        "readlink", "diff", "cmp", "cut", "tr", "nl", "tac", "sha256sum", "md5sum", "which", "true", "false", "test", "[", "uname", "nproc", "free", "ps", "od", "type"}
# These can, so each of their options has to match.
OPTIONS = {
    "find": r"-(i?name|i?path|type|size|maxdepth|mindepth|mtime|mmin|newer|empty|not|o|a|or|and|print|print0|printf|ls|user|\d+[a-zA-Z]?)",
    "sort": r"-[nrufhVbs]+|-k\S*|-t.?",
    "uniq": r"-[cdui]+|-[fsw]\d+",
    "date": r"-[duR]|-I\w*|--date=.*",
    "sed": r"-n",
    "file": r"-[bi]",
}


def split(command):
    """The simple commands in a shell command, each as a list of (word, its part outside quotes), or None if a part isn't understood."""
    parts, place = [[]], 0
    while place < len(command):
        step = STEP.match(command, place)
        if not step:
            return None
        if step["next"]:
            parts.append([])
        elif step["word"]:
            parts[-1].append((QUOTED.sub(lambda found: next(text for text in found.groups() if text is not None), step["word"]), QUOTED.sub("", step["word"])))
        place = step.end()
    return [part for part in parts if part]


def harmless(part):
    (name, _), rest = part[0], part[1:]
    if name in FREE:
        return True
    if name not in OPTIONS:
        return False
    plain = []
    for word, bare in rest:
        # The shell could turn these into an option that isn't visible here.
        if "$" in word or "{" in bare or bare[:1] and bare[0] in "*?[" and word[0] == bare[0]:
            return False
        if word.startswith("-") and word != "-":
            if not re.fullmatch(OPTIONS[name], word, re.S):
                return False
        else:
            plain.append(word)
    if name == "uniq":  # the second name is the file that it writes
        return len(plain) <= 1
    if name == "sed":  # only to print lines by number, because sed can also write files and start programs
        return bool(rest) and rest[0][0] == "-n" and bool(plain) and bool(re.fullmatch(r"\d+(,\d+)?p", plain[0]))
    if name == "date":  # a bare number would set the clock
        return all(word.startswith("+") or place and rest[place - 1][0] == "-d" for place, (word, _) in enumerate(rest) if not word.startswith("-"))
    return True


def only_reads(tool, arguments):
    if tool != "bash":
        return tool in TOOLS
    parts = split(str(arguments.get("command", "")))
    return bool(parts) and all(map(harmless, parts))
