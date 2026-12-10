"""
The avocado explorer's local server: the page (web/), the 3D parts (build/web/), and the knowledge base answering
KnowRob entity queries live (explorer_kb.py over avokb.py: krrood, open world and declared closure; loaded in a
background thread, about 4 s; the views also show the preparation's pieces).

Routes:
  GET  /                      the explorer page
  GET  /api/status            the knowledge base: loading, ready or failed
  GET  /api/questions         queries.json with the recorded check of each question (build/answers.json)
  GET  /api/answers           build/answers.json (the recorded answers: the Explain chapters read them)
  POST /api/ask {query}       one KnowRob entity query: both worlds and the view commands
  GET  /api/sdt/layers        the SDT tab (sdt_api.py): the twin's levels
  GET  /api/sdt/automaton     the scene-graph template as a hybrid automaton (collapsed to preparation modes)
  POST /api/sdt/laws {consts, limit}   material functions and seed release, computed by the twin's modules

    ~/.virtualenvs/cramera-assist/bin/python avocado_explorer/server.py [--port 8774]
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import avokb  # noqa: E402
import explorer_kb  # noqa: E402

ROOTS = [HERE / "web", HERE / "build/web"]
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("text/javascript", ".js")


class KB:
    def __init__(self, live: bool = False):
        self.live = live
        self.kb, self.error, self.loaded_s = None, None, None
        self.lock = threading.Lock()
        import krrood.ontomatic.knowrob_queries.engine  # noqa: F401  (imported here, in the main thread)
        import krrood.ontomatic.owl_import.knowledge_base  # noqa: F401
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t0 = time.time()
        try:
            kb = explorer_kb.ExplorerKB(live=self.live)
            self.kb, self.loaded_s = kb, round(time.time() - t0, 1)
        except BaseException as e:  # noqa: BLE001 - shown on the page
            self.error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"

    def status(self):
        s = "ready" if self.kb else ("failed" if self.error else "loading")
        out = dict(state=s, error=self.error, loaded_s=self.loaded_s, engine="krrood KnowRobQueryEngine")
        f = avokb.BUILD / "kb_summary.json"
        if f.exists():
            out["kb"] = json.loads(f.read_text())
        return out

    def ask(self, query: str, scene: bool = False):
        if not self.kb:
            st = self.status()
            return dict(query=query, status="NOT_READY", message=st["state"] + (": " + st["error"] if st["error"] else ""),
                        columns=[], open=None, closed=None, view=[])
        with self.lock:
            return self.kb.ask(query, scene=scene)


def make_handler(kb: KB):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                return self._json(kb.status())
            if path == "/api/questions":
                return self._json(avokb.questions())
            if path in ("/api/sdt/layers", "/api/sdt/automaton", "/api/sdt/laws"):
                import sdt_api
                try:
                    f = dict(layers=sdt_api.layers, automaton=sdt_api.automaton, laws=sdt_api.laws)[path.rsplit("/", 1)[1]]
                    return self._json(f())
                except Exception as e:  # noqa: BLE001 - reported to the tab
                    return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)
            if path == "/api/answers":
                f = avokb.BUILD / "answers.json"
                return self._json(json.loads(f.read_text()) if f.exists() else dict(questions=[], missing=True))
            rel = "explorer.html" if path in ("/", "") else path.lstrip("/")
            for root in ROOTS:
                f = (root / rel).resolve()
                if f.is_file() and root.resolve() in f.parents:
                    return self._send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?", 1)[0] == "/api/sdt/laws":
                n = int(self.headers.get("Content-Length") or 0)
                import sdt_api
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                    return self._json(sdt_api.laws(body.get("consts"), float(body.get("limit", 1.0))))
                except Exception as e:  # noqa: BLE001 - reported to the tab
                    return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)
            if self.path.split("?", 1)[0] != "/api/ask":
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json(dict(error="not JSON"), 400)
            q = str(body.get("query") or "").strip()
            if not q:
                return self._json(dict(error="missing query"), 400)
            try:
                return self._json(kb.ask(q, scene=bool(body.get("scene"))))
            except Exception as e:  # noqa: BLE001 - a query the engine cannot take is an answer, not a crash
                return self._json(dict(query=q, status="REJECTED", message=f"{type(e).__name__}: {e}", columns=[],
                                       open=None, closed=None, view=[]))
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8774)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--live", action="store_true", help="also load the lab's live A-box (build/avocado-live.ttl)")
    a = ap.parse_args()
    kb = KB(live=a.live)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(kb))
    print(f"avocado explorer: open http://{a.host}:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
