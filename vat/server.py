"""Local HTTP UI/API. Run with python -m vat."""
import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit, parse_qs

from .engine import Config, FUNCTIONS, Game

WEB = Path(__file__).resolve().parent / "web"


class Store:
    def __init__(self, log_dir):
        self.games = {}
        self.log_dir = Path(log_dir)
        self.lock = RLock()

    def save(self, game):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / (game.id + ".json")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(game.export(), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)


def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload, status=200, content_type="application/json; charset=utf-8", filename=None):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlsplit(self.path)
            route = parsed.path
            try:
                with store.lock:
                    if route == "/api/options":
                        return self.reply({"defaults": Config().__dict__, "functions": FUNCTIONS})
                    if route in ("/api/state", "/api/export"):
                        game = store.games.get(parse_qs(parsed.query).get("id", [""])[0])
                        if not game:
                            return self.reply({"error": "Task not found. Start a new task; the server may have restarted."}, 404)
                        if route == "/api/state":
                            return self.reply(game.public_state())
                        record = game.export()
                        if parse_qs(parsed.query).get("format", [""])[0] == "csv":
                            output = StringIO(newline="")
                            fields = ["task_id", "participant", "seed", "wording", "function", "variables", "initial_trials", "total_trials", "price_mode", "price_schedule", "correct_reward", "wrong_reward", "guaranteed_reward", "step", "time", "action", "revealed_before", "revealed_after", "price", "cumulative_cost", "pair", "outcome", "correct", "true_pair", "net_reward"]
                            writer = csv.DictWriter(output, fieldnames=fields)
                            writer.writeheader()
                            c, r = record["config"], record["result"]
                            for event in record["events"]:
                                row = {key: c[key] for key in ("participant", "seed", "wording", "function", "variables", "initial_trials", "total_trials", "price_mode", "correct_reward", "wrong_reward", "guaranteed_reward")}
                                row.update({key: event.get(key, "") for key in ("step", "time", "action", "revealed_before", "revealed_after", "price", "cumulative_cost")})
                                row.update(task_id=game.id, price_schedule=json.dumps(record["prices"]), pair=json.dumps(event.get("pair")), outcome=r["outcome"], correct=r["correct"], true_pair=json.dumps(r["true_pair"]), net_reward=r["net_reward"])
                                writer.writerow(row)
                            return self.reply(output.getvalue().encode("utf-8-sig"), content_type="text/csv; charset=utf-8", filename=f"vat-{game.id}.csv")
                        return self.reply(record, filename=f"vat-{game.id}.json")
                assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
                if route in assets:
                    name, mime = assets[route]
                    return self.reply((WEB / name).read_bytes(), content_type=mime + "; charset=utf-8")
                return self.reply({"error": "Not found."}, 404)
            except ValueError as error:
                self.reply({"error": str(error)}, 400)

        def do_POST(self):
            # Restrict mutations to same-origin browser requests or direct API clients.
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self.reply({"error": "Cross-origin requests are not allowed."}, 403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32768:
                    raise ValueError("Request must contain 1–32768 bytes of JSON.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Request must be an object.")
                with store.lock:
                    if self.path == "/api/new":
                        game = Game(Config.parse(data))
                        store.games[game.id] = game
                        return self.reply(game.public_state(), 201)
                    if self.path == "/api/action":
                        game = store.games.get(data.get("id"))
                        if game is None:
                            return self.reply({"error": "Task not found."}, 404)
                        state = game.act(data.get("move"))
                        if game.result:
                            try:
                                store.save(game)
                            except OSError:
                                state["save_warning"] = "Automatic log save failed. Download JSON to preserve this task."
                        return self.reply(state)
                    return self.reply({"error": "Not found."}, 404)
            except (ValueError, TypeError) as error:
                return self.reply({"error": str(error)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Local interactive Variable Attribution Task")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(Store(args.log_dir)))
    print(f"Resource Rationality Lab: http://127.0.0.1:{server.server_port}", flush=True)
    print("Local pilot server. Completed tasks are saved in " + str(Path(args.log_dir).resolve()), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
