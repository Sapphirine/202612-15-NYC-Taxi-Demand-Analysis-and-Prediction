import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from assistant import MINILM, QWEN, TaxiAssistant
from common import OUTPUT

PART5 = Path(__file__).resolve().parents[1]


class DemoHandler(SimpleHTTPRequestHandler):
    def send_json(self, status, value):
        encoded = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if urlsplit(self.path).path != "/api/replay":
            super().do_GET()
            return
        try:
            replay = json.loads(self.server.live_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            self.send_json(404, {"error": "No replay batch has been written yet."})
        else:
            self.send_json(200, replay)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/ask":
            self.send_json(404, {"error": "Unknown route."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 4096:
                raise ValueError("Invalid request size")
            question = json.loads(self.rfile.read(length))["question"]
            if not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
                raise ValueError("Expected a question of 1 to 400 characters")
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "Enter a question of 1 to 400 characters."})
            return
        with self.server.assistant_lock:
            answer = self.server.assistant.answer(question, use_llm=self.server.enable_llm)
        self.send_json(200, answer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Run the local dashboard, SQL/RAG and optional replay feed")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--site", type=Path, default=PART5 / "site")
    cli.add_argument("--assets", type=Path, default=OUTPUT / "21_system" / "assistant")
    cli.add_argument("--live-file", type=Path, default=OUTPUT / "19_streaming" / "live_stream.json")
    cli.add_argument("--dense-model", nargs="?", const=MINILM)
    cli.add_argument("--llm-model", nargs="?", const=QWEN)
    args = cli.parse_args()
    if not (args.site / "index.html").is_file():
        cli.error(f"No dashboard at {args.site}")
    service = TaxiAssistant(args.assets.resolve(), args.dense_model, args.llm_model)
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(DemoHandler, directory=str(args.site))) as server:
        server.assistant = service
        server.assistant_lock = Lock()
        server.enable_llm = bool(args.llm_model)
        server.live_file = args.live_file
        print(f"Dashboard at http://127.0.0.1:{server.server_port}/ ({service.mode})", flush=True)
        server.serve_forever()

