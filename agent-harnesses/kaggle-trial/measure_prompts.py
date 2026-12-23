"""How many tokens does each agent send before any work starts?

Starts a stand-in for the model server that saves every request and answers "done", runs each agent once with
the prompt "hello", and counts tokens with a running llama-server's tokenizer:

    python3 measure_prompts.py --harnesses DIR --tokenizer http://127.0.0.1:8100
"""
import argparse, http.server, json, subprocess, tempfile, threading, urllib.request
from pathlib import Path

from trial import claude_command, opencode_command

requests = []


def sse(reply, events):
    for name, data in events:
        reply.write((f"event: {name}\n" if name else "").encode() + f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n".encode())


class StandIn(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        if "/messages" in self.path:
            message = {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "local", "stop_reason": None,
                       "usage": {"input_tokens": 1, "output_tokens": 1}}
            events = [{"type": "message_start", "message": message},
                      {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
                      {"type": "content_block_stop", "index": 0},
                      {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                      {"type": "message_stop"}]
            sse(self.wfile, [(event["type"], event) for event in events])
        else:
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "local"}
            sse(self.wfile, [(None, {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "done"}}]}),
                             (None, {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}), (None, "[DONE]")])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harnesses", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    options = parser.parse_args()

    def tokens(value):
        body = json.dumps({"content": json.dumps(value, ensure_ascii=False)}).encode()
        request = urllib.request.Request(f"{options.tokenizer}/tokenize", body, {"content-type": "application/json"})
        return len(json.load(urllib.request.urlopen(request))["tokens"])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    folder = options.harnesses.resolve()
    for label, build, name in (("claude, 4 tools", claude_command, "claude"), ("claude, all tools", claude_command, "claude"), ("opencode", opencode_command, "opencode")):
        requests.clear()
        with tempfile.TemporaryDirectory() as home:
            Path(home).chmod(0o777)
            command = build(str(folder / name), Path(home), "hello", server.server_port)
            if label.endswith("all tools"):
                command = command[:command.index("--tools")]
            subprocess.run(["chmod", "-R", "a+rwX", home], check=True)
            subprocess.run(command, cwd=home, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
        main_request = max(requests, key=lambda body: len(json.dumps(body)))
        parts = {part: tokens(main_request[part]) for part in ("tools", "system", "messages") if main_request.get(part)}
        print(json.dumps({"harness": label, "tools_offered": len(main_request.get("tools", [])), **parts, "total": sum(parts.values())}), flush=True)


if __name__ == "__main__":
    main()
