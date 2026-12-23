"""The only address outside its container that the agent can reach: it passes requests on to the model server.

It can put a text at the start of the model's thinking, once. The model then continues from there and can't tell the text from its own.
The agent program gets the inserted text and the continuation as one thought, as it does with any other thought.
"""
import json, threading, urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ModelDoor:
    def __init__(self, address, server, inject=None):
        self.server, self.inject, self.injected, self.requests = server, inject, None, 0
        self.first_request = self.last_request = None
        door = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.pass_on(None)

            def do_POST(self):
                self.pass_on(self.rfile.read(int(self.headers["Content-Length"])))

            def pass_on(self, body):
                if self.path not in ("/v1/chat/completions", "/v1/models"):  # not the server's other pages, such as its settings
                    return self.send_error(404)
                inserted = None
                if body and self.path == "/v1/chat/completions":
                    body, inserted = door.prepare(json.loads(body))
                request = urllib.request.Request(door.server + self.path, body, {"Content-Type": "application/json"})
                try:
                    answer = urllib.request.urlopen(request, timeout=2700)
                except urllib.error.HTTPError as error:
                    answer = error
                self.send_response(answer.status)
                self.send_header("Content-Type", answer.headers.get("Content-Type", "application/json"))
                self.end_headers()
                try:
                    if inserted and answer.status == 200:
                        chunk = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": inserted}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    while block := answer.read1(65536):
                        self.wfile.write(block)
                        self.wfile.flush()
                except OSError:
                    answer.close()  # the agent was stopped, so the model stops too

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(address, Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def prepare(self, body):
        inserted = None
        if body.get("tools"):
            self.requests += 1
            results = sum(message["role"] == "tool" for message in body["messages"])
            if self.inject and not self.injected and results >= self.inject["after_tool_results"]:
                inserted = self.inject["text"]
                body["messages"].append({"role": "assistant", "content": "", "reasoning_content": inserted})
                body["continue_final_message"], body["add_generation_prompt"] = "reasoning_content", False
                self.injected = {"text": inserted, "model_request": self.requests, "after_tool_results": results, "where": "start of the thinking"}
            self.first_request = self.first_request or json.loads(json.dumps(body))
            self.last_request = body
        return json.dumps(body).encode(), inserted

    def close(self):
        self.http.shutdown()
        self.http.server_close()
