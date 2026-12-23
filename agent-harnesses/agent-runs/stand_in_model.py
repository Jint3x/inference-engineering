"""A stand-in for the model, for quick tests of the job. It asks OpenCode to run the commands listed in the prompt, one
per turn: every line that starts with "$ "."""
import http.server, json, sys


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["content-length"])))["messages"]
        asked = [message["content"] for message in messages if message["role"] == "user"][0]
        text = asked if isinstance(asked, str) else "\n".join(part.get("text", "") for part in asked)
        commands = [line[2:].strip().rstrip('"') for line in text.splitlines() if line.startswith("$ ")]
        step = sum(message["role"] == "tool" for message in messages)
        if step < len(commands):
            call = {"index": 0, "id": f"call{step}", "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": commands[step], "description": "step", "timeout": 1800000})}}
            deltas = [({"role": "assistant", "tool_calls": [call]}, None), ({}, "tool_calls")]
        else:
            deltas = [({"role": "assistant", "content": "All commands ran."}, None), ({}, "stop")]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for delta, reason in deltas:
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "local", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
