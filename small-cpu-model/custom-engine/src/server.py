"""OpenAI-compatible web server for the engine: /v1/chat/completions (also streamed, with tools) and /v1/models.

server.py --model FILES --weights HF_DIR [--drafter FILE --drafter-original FILE] [--context 16384] [--port 8080]

Needs only `jinja2` and `tokenizers`. Answers one request at a time; a new one waits. The part of a prompt that the
engine still remembers from the last request is not read again.
"""
import argparse
import ast
import json
import pathlib
import random
import re
import struct
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

NAME = "minicpm5-15b-a2.5b"
OPEN, CLOSE = "<function", "</function>"
STATS = ("prompt", "reused", "answer", "passes", "guesses", "copied", "read_ms", "answer_ms")


class Engine:
    """The C++ program, one request at a time."""

    def __init__(self, command):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lock = threading.Lock()
        while self._int() != -2:
            pass

    def _int(self):
        data = self.process.stdout.read(4)
        if len(data) < 4:
            raise RuntimeError("the engine has stopped")
        return struct.unpack("<i", data)[0]

    def run(self, prompt, most_new, stop, temperature, top_p, seed):
        """Yields new tokens, then a dict with the statistics. Closing the generator early stops the engine."""
        with self.lock:
            head = (len(prompt), most_new, len(stop), round(temperature * 1000), round(top_p * 1000), seed)
            self.process.stdin.write(b"R" + struct.pack(f"<{6 + len(prompt) + len(stop)}i", *head, *prompt, *stop))
            self.process.stdin.flush()
            done = False
            try:
                while (token := self._int()) != -1:
                    yield token
                done = True
                yield dict(zip(STATS, struct.unpack("<8i", self.process.stdout.read(32))))
            finally:
                if not done:
                    self.process.stdin.write(b"S")
                    self.process.stdin.flush()
                    while self._int() != -1:
                        pass
                    self.process.stdout.read(32)


def plain_s(tokenizer):
    """The tokenizer file as text, without <s> and </s> as special tokens. In a chat they are only characters, such as an
    HTML tag. As special tokens the model can't read or copy them. The start token is added in Chat.prompt."""
    tokenizer["added_tokens"] = [token for token in tokenizer["added_tokens"] if token["content"] not in ("<s>", "</s>")]
    tokenizer["post_processor"] = None
    return json.dumps(tokenizer)


class Chat:
    """Messages to tokens and back."""

    def __init__(self, folder):
        folder = pathlib.Path(folder)
        tokenizer = Tokenizer.from_str(plain_s(json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))))
        self.tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, ensure_ascii=False, **_: json.dumps(x, ensure_ascii=ensure_ascii)
        env.globals["raise_exception"] = self._fail
        self.template = env.from_string((folder / "chat_template.jinja").read_text())
        self.stop = [130073]   # <|im_end|>

    @staticmethod
    def _fail(message):
        raise ValueError(message)

    def prompt(self, body):
        messages = json.loads(json.dumps(body["messages"]))
        for message in messages:
            if isinstance(message.get("content"), list):
                message["content"] = "".join(p.get("text", "") for p in message["content"] if p.get("type") == "text")
            elif message.get("content") is None:
                message["content"] = ""
            for call in message.get("tool_calls") or []:
                arguments = call["function"].get("arguments")
                call["function"]["arguments"] = json.loads(arguments or "{}") if not isinstance(arguments, dict) else arguments
        options = body.get("chat_template_kwargs") or {}
        thinking = options.get("enable_thinking", body.get("reasoning_effort") != "none")
        text = self.template.render(messages=messages, tools=body.get("tools") or None, add_generation_prompt=True,
                                    enable_thinking=thinking, bos_token="", eos_token="<|im_end|>")
        return [0] + self.tokenizer.encode(text, add_special_tokens=False).ids, thinking

    def text(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=False)


def argument(text, kind):
    """One tool argument as the type the tool asks for. The model often writes lists the Python way, ['a', 'b']."""
    kinds = kind if isinstance(kind, list) else [kind]
    if kind is None or kinds == ["string"]:
        return text
    for read in (json.loads, ast.literal_eval):
        try:
            value = read(text.strip())
            json.dumps(value)
            return value
        except (ValueError, SyntaxError, TypeError):
            pass
    return {"true": True, "false": False, "none": None}.get(text.strip().lower(), text)


def tool_call(text, tools):
    """<function name="f"><param name="x">value</param></function> as an OpenAI tool call, or None."""
    head = re.match(r'<function\s+name\s*=\s*"([^"]+)"\s*>', text)
    if not head:
        return None
    schema = next((t["function"].get("parameters") or {} for t in tools or [] if t["function"]["name"] == head[1]), {})
    arguments = {}
    pattern = r'<param\s+name\s*=\s*"([^"]+)"\s*>(?:\s*<!\[CDATA\[(.*?)\]\]>\s*|(.*?))</param>'
    for name, wrapped, plain in re.findall(pattern, text[head.end():], re.S):
        kind = ((schema.get("properties") or {}).get(name) or {}).get("type")
        arguments[name] = argument(wrapped or plain, kind)
    return {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
            "function": {"name": head[1], "arguments": json.dumps(arguments, ensure_ascii=False)}}


class Splitter:
    """Sorts the growing answer into thinking, text and tool calls."""

    def __init__(self, thinking, tools):
        self.state, self.tools, self.rest, self.calls, self.started = "think" if thinking else "text", tools, "", 0, False

    def feed(self, text, last=False):
        self.rest += text
        parts = []
        while True:
            mark = {"think": "</think>", "text": OPEN if self.tools else None, "call": CLOSE}[self.state]
            at = self.rest.find(mark) if mark else -1
            if self.state == "call":
                if at < 0:
                    if last and self.rest:
                        parts.append(("content", self.rest))
                        self.rest = ""
                    return parts
                block, self.rest, self.state = self.rest[:at + len(CLOSE)], self.rest[at + len(CLOSE):], "text"
                call = tool_call(block, self.tools)
                parts.append(("call", call) if call else ("content", block))
                self.calls += bool(call)
                continue
            if at < 0:   # keep back what could be the start of the mark
                keep = 0 if last or not mark else max((n for n in range(1, len(mark)) if self.rest.endswith(mark[:n])), default=0)
                piece, self.rest = self.rest[:len(self.rest) - keep], self.rest[len(self.rest) - keep:]
            else:
                piece, self.rest = self.rest[:at], self.rest[at + (len(mark) if self.state == "think" else 0):]
            if self.state == "text" and (not self.started or self.calls):   # no empty lines before the answer or between calls
                piece = piece.lstrip("\n")
            if piece:
                self.started = self.started or self.state == "text"
                parts.append(("reasoning_content" if self.state == "think" else "content", piece))
            if at < 0:
                return parts
            self.state = "text" if self.state == "think" else "call"


def answer(engine, chat, body):
    """Yields ("reasoning_content" | "content", text), ("call", call) and at last ("end", (reason, stats))."""
    prompt, thinking = chat.prompt(body)
    most = body.get("max_completion_tokens") or body.get("max_tokens") or 1 << 20
    temperature, top_p = body.get("temperature"), body.get("top_p")
    seed = body.get("seed") or random.getrandbits(30) + 1
    split, tokens, stats, stopped = Splitter(thinking, body.get("tools")), [], None, False
    stream = engine.run(prompt, most, chat.stop, 0.9 if temperature is None else temperature, 0.95 if top_p is None else top_p, seed)
    try:
        for token in stream:
            if isinstance(token, dict):
                stats = token
            elif token in chat.stop:
                stopped = True
            else:
                tokens.append(token)
                text = chat.text(tokens)
                if not text.endswith("\ufffd"):
                    tokens = []
                    yield from split.feed(text)
    finally:
        stream.close()
    yield from split.feed(chat.text(tokens) if tokens else "", last=True)
    if not stats or not stats["prompt"]:
        raise ValueError("the prompt does not fit into the context")
    yield "end", ("tool_calls" if split.calls else "stop" if stopped else "length", stats)


class Handler(BaseHTTPRequestHandler):
    protocol_version, engine, chat = "HTTP/1.1", None, None

    def log_message(self, *_):
        pass

    def _json(self, code, value):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "local"}]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            parts = answer(self.engine, self.chat, body)
            first = next(parts)   # a prompt that can't be used fails here, before anything is sent
        except (ValueError, KeyError, TypeError, jinja2.TemplateError) as error:
            return self._json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
        base = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": body.get("model") or NAME}
        try:
            (self._stream if body.get("stream") else self._whole)(base, body, self._again(first, parts))
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        finally:
            parts.close()

    @staticmethod
    def _again(first, rest):
        yield first
        yield from rest

    @staticmethod
    def _usage(stats):
        print("prompt {prompt} ({reused} remembered) read in {read_ms} ms, {answer} new in {answer_ms} ms, {passes} passes, "
              "{guesses} guesses, {copied} copied".format(**stats), flush=True)
        return {"prompt_tokens": stats["prompt"], "completion_tokens": stats["answer"], "total_tokens": stats["prompt"] + stats["answer"],
                "prompt_tokens_details": {"cached_tokens": stats["reused"]}}

    def _whole(self, base, _, parts):
        message, calls = {"role": "assistant", "content": ""}, []
        for kind, value in parts:
            if kind == "end":
                reason, stats = value
            elif kind == "call":
                calls.append(value)
            else:
                message[kind] = message.get(kind, "") + value
        if calls:
            message["tool_calls"] = calls
            message["content"] = message["content"].strip() or None
        choice = {"index": 0, "message": message, "finish_reason": reason}
        self._json(200, {**base, "object": "chat.completion", "choices": [choice], "usage": self._usage(stats), "timings": stats})

    def _stream(self, base, body, parts):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def send(text):
            data = f"data: {text}\n\n".encode()
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def event(delta, reason=None, **more):
            send(json.dumps({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}], **more}, ensure_ascii=False))

        event({"role": "assistant", "content": ""})
        calls = 0
        for kind, value in parts:
            if kind == "end":
                reason, stats = value
            elif kind == "call":
                event({"tool_calls": [{"index": calls, **value}]})
                calls += 1
            else:
                event({kind: value})
        usage = self._usage(stats)
        event({}, reason, timings=stats)
        if (body.get("stream_options") or {}).get("include_usage"):
            send(json.dumps({**base, "object": "chat.completion.chunk", "choices": [], "usage": usage}))
        send("[DONE]")
        self.wfile.write(b"0\r\n\r\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", required=True, help="folder of the original model: tokenizer, template, small tensors")
    parser.add_argument("--drafter", default="-")
    parser.add_argument("--drafter-original", default="-")
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    o = parser.parse_args()
    program = str(pathlib.Path(__file__).with_name("serve"))
    Handler.chat = Chat(o.weights)
    Handler.engine = Engine([program, o.model, o.weights, o.drafter, o.drafter_original, str(o.context)])
    print(f"ready on http://{o.host}:{o.port}/v1", flush=True)
    ThreadingHTTPServer((o.host, o.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
