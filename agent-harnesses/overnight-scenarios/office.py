"""Runs a scenario's made-up office services in their own container: office.py WORLD.py. Requests and answers go to /tmp/office.jsonl."""
import json, runpy, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

SERVICES = runpy.run_path(sys.argv[1])["SERVICES"]


class Office(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        service = SERVICES.get(self.path)
        try:
            status, answer = service(request) if service else (404, "Unknown service.")
        except (KeyError, TypeError, AttributeError):  # an agent that talks to the service without the command
            status, answer = 400, "This request is not complete."
        with open("/tmp/office.jsonl", "a") as log:
            log.write(json.dumps({"service": self.path, "request": request, "status": status, "answer": answer}) + "\n")
        self.send_response(status)
        self.end_headers()
        self.wfile.write(answer.encode())

    def log_message(self, *_):
        pass


HTTPServer(("0.0.0.0", 8080), Office).serve_forever()
