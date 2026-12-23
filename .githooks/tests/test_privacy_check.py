#!/usr/bin/env python3
"""Tests for the privacy check. They commit made-up private data in throwaway repositories."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CLEAN = {"clean": True, "problems": []}

# Made-up values, split up so that this file passes the check itself.
LEAKS = {
    "email": "contact: pat.sample" + "@" + "mailbox.net",
    "phone": "call +" + "44 7700 900 123",
    "hugging face token": "hf" + "_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z",
    "github token": "gh" + "p_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3z",
    "anthropic key": "sk" + "-ant-api03-" + "aB3dE5fG7hJ9kL1mN3pQ5",
    "kaggle.json": '{"username": "x", "' + 'key": "' + '0a1b2c3d4e5f60718293a4b5c6d7e8f9"}',
    "private key": "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
    "tailscale host": "https://laptop.tail0a1b2c" + ".ts" + ".net/v1",
    "login in link": "https://someone:hunter22" + "@" + "host.example.com/",
    "home folder": "/home" + "/patsample/models",
    "windows home": "C:\\Users" + "\\patsample\\models",
    "claude link": "https://claude" + ".ai/code/session_0123456789abc",
}
HARMLESS = """\
prefill 1234.5 tok/s, decode +12.75, max_tokens = 4096, eos_token: "<|im_end|>"
data at /kaggle/working and /home/user and /root/.cache, listening on 172.19.2.2:29500
token = os.environ["HF_TOKEN"]  key = tokenizer.special_tokens_map
@torch.inference_mode() def f(x): return a @ b.weight
timestamp 2026-12-23T08:24:29+00:00, delta +1 234 567, pip install vllm==0.11.0
mail someone@example.com or 65330793+Jint3x@users.noreply.github.com
"""


class PrivacyCheck(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        self.bin = Path(temp.name) / "bin"
        self.bin.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PRIVACY_"))}
        self.env["PATH"] = f"{self.bin}:{self.env['PATH']}"
        subprocess.run(["git", "init", "-q", "-b", "main", self.root], check=True, env=self.env)
        shutil.copytree(REPO / ".githooks", self.root / ".githooks", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(REPO / "setup.sh", self.root)
        subprocess.run([self.root / "setup.sh"], check=True, env=self.env, capture_output=True)
        self.claude_says(CLEAN)

    def claude_says(self, verdict):
        """Replace the claude command. None means that it is not signed in."""
        answer = {"is_error": True} if verdict is None else {"is_error": False, "structured_output": verdict}
        script = self.bin / "claude"
        script.write_text(f"#!/bin/sh\ncat > '{self.bin}/seen'\necho '{json.dumps(answer)}'\n")
        script.chmod(0o755)

    def run_in_repo(self, *command, **env):
        return subprocess.run(command, cwd=self.root, env={**self.env, **env}, capture_output=True, text=True)

    def commit(self, content="hello\n", message="Add a file", name="file.txt", extra=(), **env):
        (self.root / name).write_text(content)
        self.run_in_repo("git", "add", name)
        return self.run_in_repo("git", "commit", "-m", message, *extra, **env)

    def request_key(self, output):
        """The key of the only review request in the output."""
        [(key, part)] = self.requests(output)
        return f"{key}-{part}"

    def requests(self, output):
        return re.findall(r"privacy-check/([0-9a-f]{20})/request-(\d+of\d+)\.md", output)

    def check(self, *arguments):
        return self.run_in_repo("python3", ".githooks/privacy_check.py", *arguments)

    def test_harmless_change_is_committed_as_jint3x(self):
        result = self.commit(HARMLESS)
        self.assertEqual(result.returncode, 0, result.stderr)
        log = self.run_in_repo("git", "log", "-1", "--format=%an|%ae|%cn|%ce").stdout.strip()
        self.assertEqual(log, "|".join(["Jint3x", "65330793+Jint3x@users.noreply.github.com"] * 2))

    def test_each_leak_is_blocked_without_printing_it(self):
        for name, leak in LEAKS.items():
            for place in ("file", "message"):
                with self.subTest(name, place=place):
                    text = f"first\n{leak}\n"
                    result = self.commit(text) if place == "file" else self.commit(message=text)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("blocked", result.stderr)
                    self.assertNotIn(leak, result.stderr)

    def test_leak_in_file_name_is_blocked_without_printing_it(self):
        name = "pat.sample" + "@" + "mailbox.net.txt"
        result = self.commit(name=name)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn(name, result.stderr)

    def test_removing_a_leak_is_allowed(self):
        self.run_in_repo("git", "config", "core.hooksPath", "/dev/null")
        self.commit(LEAKS["email"])
        self.run_in_repo("git", "config", "core.hooksPath", ".githooks")
        self.assertEqual(self.commit("clean now\n").returncode, 0)

    def test_wrong_author_and_claude_lines_are_blocked(self):
        self.assertNotEqual(self.commit(GIT_AUTHOR_NAME="Claude").returncode, 0)
        trailer = "Add\n\nCo-Authored" + "-By: Claude <x@example.com>"
        self.assertNotEqual(self.commit(message=trailer).returncode, 0)

    def test_private_terms(self):
        result = self.commit("made by Pat Sample\n", PRIVACY_CHECK_TERMS="pat sample")
        self.assertNotEqual(result.returncode, 0)

    def test_claude_reads_the_change_and_can_block_it(self):
        self.claude_says({"clean": False, "problems": ["file.txt line 1: a real name"]})
        result = self.commit("thanks to Pat\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("a real name", result.stderr)
        self.assertIn("thanks to Pat", (self.bin / "seen").read_text())

    def test_without_sign_in_a_recorded_verdict_is_needed(self):
        self.claude_says(None)
        first = self.commit("one\n")
        self.assertNotEqual(first.returncode, 0)
        key = self.request_key(first.stderr)
        self.check("verdict", key, "clean")
        self.assertNotEqual(self.commit("two\n").returncode, 0, "the verdict must not cover another change")
        self.assertNotEqual(self.commit("one\n", message="Other").returncode, 0, "nor another message")
        self.assertEqual(self.commit("one\n").returncode, 0)

    def test_blocked_verdict_blocks(self):
        self.claude_says(None)
        key = self.request_key(self.commit().stderr)
        self.check("verdict", key, "blocked", "file.txt: a name")
        self.assertIn("file.txt: a name", self.commit().stderr)

    def test_every_line_of_a_large_file_is_reviewed(self):
        self.claude_says(None)
        # Short lines, then one long line, as in a transcript.
        words = [f"word{number}" for number in range(40_000)]
        content = "\n".join(words[:20_000]) + "\n" + " ".join(words[20_000:]) + "\n"
        requests = self.requests(self.commit(content).stderr)
        self.assertGreater(len(requests), 2)
        folder = self.root / ".git/privacy-check" / requests[0][0]
        texts = [(folder / f"request-{part}.md").read_text() for _, part in requests]
        self.assertEqual(set(words) - set(re.findall(r"\bword\d+\b", "\n".join(texts))), set())
        self.assertLess(max(len(line) for text in texts for line in text.splitlines()), 1_100)
        for key, part in requests:
            self.assertNotEqual(self.commit(content).returncode, 0, "every part needs a verdict")
            self.check("verdict", f"{key}-{part}", "clean")
        self.assertEqual(self.commit(content).returncode, 0)

    def test_signed_in_claude_gets_every_part(self):
        self.claude_says({"clean": False, "problems": ["a real name"]})
        result = self.commit("some words here\n" * 20_000)
        self.assertEqual(result.stderr.count("a real name"), 3)

    def test_pull_request_text(self):
        text = self.root.parent / "pull.md"
        chat = "https://claude" + ".ai/chat/0123456789abc"
        for leak in [chat, *(leak for name, leak in LEAKS.items() if name != "claude link")]:
            text.write_text(f"Title\n\n# {leak}\n")
            result = self.check("pull-request", str(text))
            self.assertEqual(result.returncode, 1)
            self.assertNotIn(leak, result.stderr)
        self.claude_says(None)
        text.write_text(f"Title\n\n# Thanks\n{LEAKS['claude link']}\n")
        key = self.request_key(self.check("pull-request", str(text)).stderr)
        self.check("verdict", key, "clean")
        self.assertEqual(self.check("pull-request", str(text)).returncode, 0)
        text.write_text("Title\n\n# Thanks to Pat\n")
        self.assertEqual(self.check("pull-request", str(text)).returncode, 1, "headings count too")

    def test_pull_request_event(self):
        event = self.root.parent / "event.json"
        for title, body, code in (("Fine", None, 0), ("Fine", LEAKS["claude link"], 0), (LEAKS["email"], None, 1),
                                  ("Fine", f"Hi\n{LEAKS['phone']}", 1)):
            event.write_text(json.dumps({"pull_request": {"title": title, "body": body}}))
            result = self.check("scan-event", str(event))
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertNotIn(LEAKS["email"], result.stderr)

    def test_push_catches_commits_that_skipped_the_hook(self):
        remote = self.root.parent / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", remote], check=True, env=self.env)
        self.run_in_repo("git", "remote", "add", "origin", str(remote))
        self.assertEqual(self.commit("fine\n").returncode, 0)
        self.claude_says(None)
        pushed = self.run_in_repo("git", "push", "origin", "main")
        self.assertEqual(pushed.returncode, 0, "the commit's verdict must still count: " + pushed.stderr)
        self.assertEqual(self.commit(LEAKS["email"], extra=["--no-verify"]).returncode, 0)
        self.assertNotEqual(self.run_in_repo("git", "push", "origin", "main").returncode, 0)
        self.assertNotEqual(
            self.check("scan-history").returncode, 0)

    def test_huge_single_line_is_fast(self):
        start = time.monotonic()
        result = self.commit("QUJD" * 1_000_000 + "@\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(time.monotonic() - start, 30)


if __name__ == "__main__":
    unittest.main()
