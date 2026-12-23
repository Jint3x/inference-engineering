"""Run a command that can only connect to some local ports and only write to some folders. Needs no privileges.

    python3 landlock.py --connect 8080 --write /tmp/task --write /dev -- COMMAND ...

Uses Landlock, a Linux feature that a process applies to itself and that its children keep. It stops TCP (from
Landlock version 4). It does not limit UDP here, so DNS lookups still get out. Reading files is not limited: run the command as another user for that.
"""
import argparse, ctypes, os, struct, sys

CREATE, ADD, RESTRICT = 444, 445, 446
libc = ctypes.CDLL(None, use_errno=True)
WRITE_RIGHTS = sum(1 << bit for bit in (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))  # all but execute, read file, read folder
FILE_RIGHTS = 1 << 1 | 1 << 14
BIND, CONNECT = 1, 2


def call(number, *values):
    result = libc.syscall(number, *values)
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result


def version():
    return call(CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))


def restrict(ports, folders):
    if version() < 4:
        raise OSError(0, f"Landlock version {version()} cannot limit connections")
    rules = struct.pack("QQ", WRITE_RIGHTS, CONNECT)
    ruleset = call(CREATE, rules, ctypes.c_size_t(len(rules)), ctypes.c_uint32(0))
    for folder in folders:
        opened = os.open(folder, os.O_PATH)
        rights = WRITE_RIGHTS if os.path.isdir(folder) else FILE_RIGHTS
        call(ADD, ruleset, 1, struct.pack("=Qi", rights, opened), 0)
        os.close(opened)
    for port in ports:
        call(ADD, ruleset, 2, struct.pack("QQ", CONNECT, port), 0)
    if libc.prctl(38, 1, 0, 0, 0):  # no new privileges, which Landlock asks for
        raise OSError(ctypes.get_errno(), "prctl")
    call(RESTRICT, ruleset, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--connect", type=int, action="append", default=[])
    parser.add_argument("--write", action="append", default=[])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    command = options.command[1:] if options.command[:1] == ["--"] else options.command
    restrict(options.connect, options.write)
    os.execvp(command[0], command)
