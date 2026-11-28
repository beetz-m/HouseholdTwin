"""
The `avocado-knowrob` plugin of the cramera viewer: a KnowRob pane in the scene page of the avocado lab's scenes (the
live kitchen and its recordings). A KnowRob entity query (euROBIN D6.2 syntax with the studio's sugars) is answered
over the avocado knowledge base (HouseholdTwin avocado_explorer: the OWL module generated from the twin) by krrood,
in both worlds (open, declared closure); its visualization goals (show, focus, label) act on the kitchen scene's own
bodies: the avocado's pieces, the knife, the spoon, the board, the PR2's grippers.

Routes (below /api/plugins/avocado-knowrob/):
  GET  status            the knowledge base's state (loading, ready, failed)
  GET  questions         the competency questions by chapter, with their recorded check against the SPARQL gold
  POST ask {query}       one query: both worlds and the view commands, each with the body-name patterns that show it
  GET  designators       the lab's action designators (entity syntax, roles with their body patterns, task model)
  GET  designators/state the live lab's state: availability, running designator, log, execution monitoring
  POST designators/perform {name}   perform a designator in the live lab
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from cramera.exceptions import ViewerError
from cramera.http.messages import HttpMethod, Request, Response
from cramera.plugins import PluginRoute, ViewerPlugin

WEB = Path(__file__).parent / "web"
EXPLORER = Path(os.environ.get("AVOCADO_EXPLORER_DIR", Path(__file__).resolve().parents[4] / "avocado_explorer"))


@dataclass
class BadRequest(ViewerError):
    reason: str

    def status(self):
        return HTTPStatus.BAD_REQUEST

    def message(self):
        return self.reason


class KBService:
    """the avocado knowledge base, loaded in a background thread (about 3 s; built first if its Turtle is missing)"""

    def __init__(self):
        self.kb, self.error, self.loaded_s = None, None, None
        self.lock = threading.Lock()
        sys.path.insert(0, str(EXPLORER))
        sys.path.insert(0, str(EXPLORER.parent))
        # krrood imported here, in the viewer's thread: importing it from a loader thread races with other plugins
        import krrood.entity_query_language.factories  # noqa: F401
        import krrood.ontomatic.knowrob_queries.closure  # noqa: F401
        import krrood.ontomatic.knowrob_queries.engine  # noqa: F401
        import krrood.ontomatic.owl_import.class_generation  # noqa: F401
        import krrood.ontomatic.owl_import.knowledge_base  # noqa: F401
        import rdflib  # noqa: F401
        import avokb
        self.layer = avokb
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        t0 = time.time()
        try:
            if not (self.layer.BUILD / "avocado-abox.ttl").exists():
                import build_kb
                build_kb.build()
            self.kb, self.loaded_s = self.layer.AvocadoKB(), round(time.time() - t0, 1)
        except BaseException as e:  # noqa: BLE001 - shown in the pane
            self.error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"

    def status(self) -> dict:
        state = "ready" if self.kb else ("failed" if self.error else "loading")
        out = dict(state=state, error=self.error, loaded_s=self.loaded_s)
        f = self.layer.BUILD / "kb_summary.json"
        if f.exists():
            out["kb"] = json.loads(f.read_text())
        return out

    def questions(self) -> dict:
        q = self.layer.questions()
        checked = {}
        f = self.layer.BUILD / "answers.json"
        if f.exists():
            rec = json.loads(f.read_text())
            checked = {a["id"]: dict(agree=a["agree"], open=(a["open"] or {}).get("status"),
                                     closed=(a["closed"] or {}).get("status")) for a in rec["questions"]}
        by_id = {x["id"]: x for x in q["questions"]}
        chapters = [dict(id=c["id"], title=c["title"],
                         questions=[dict(id=i, level=by_id[i]["level"], text=by_id[i]["text"], why=by_id[i]["why"],
                                         query=self.layer.formatted(by_id[i]["query"]), checked=checked.get(i))
                                    for i in c["questions"]])
                    for c in q["chapters"]]
        return dict(chapters=chapters, prefixes=q["prefixes"])

    def ask(self, query: str) -> dict:
        if not self.kb:
            st = self.status()
            return dict(query=query, status="NOT_READY", message=st["state"] + (": " + st["error"] if st["error"] else ""),
                        columns=[], open=None, closed=None, view=[])
        with self.lock:
            try:
                return self.kb.ask(query, scene=True)
            except Exception as e:  # noqa: BLE001 - a query the engine cannot take is an answer, not a crash
                return dict(query=query, status="REJECTED", message=f"{type(e).__name__}: {e}", columns=[], open=None,
                            closed=None, view=[])


class AvocadoKnowRobPlugin(ViewerPlugin):
    def __init__(self, service: KBService | None = None):
        self.service = service or KBService()
        self._designators = None

    def designators(self):
        if self._designators is None:
            from .designators import Designators
            views = self.service.kb.views if self.service.kb else self.service.layer.Views()
            self._designators = Designators(views, self.service.layer.questions()["prefixes"])
        return self._designators

    def name(self):
        return "avocado-knowrob"

    def version(self):
        return "0.1.0"

    def web_directory(self):
        return WEB

    def module(self):
        return "index.js"

    def routes(self, context):
        return [PluginRoute(HttpMethod.GET, "status", lambda r: Response.of_json(self.service.status())),
                PluginRoute(HttpMethod.GET, "questions", lambda r: Response.of_json(self.service.questions())),
                PluginRoute(HttpMethod.POST, "ask", self._ask),
                PluginRoute(HttpMethod.GET, "designators", lambda r: Response.of_json(self.designators().library())),
                PluginRoute(HttpMethod.GET, "designators/state", lambda r: Response.of_json(self.designators().state())),
                PluginRoute(HttpMethod.POST, "designators/perform", self._perform)]

    def _perform(self, request: Request) -> Response:
        b = request.json() or {}
        return Response.of_json(self.designators().perform(str(b.get("name") or "")))

    def _ask(self, request: Request) -> Response:
        b = request.json() or {}
        query = str(b.get("query") or "").strip()
        if not query:
            raise BadRequest("missing query")
        return Response.of_json(self.service.ask(query))
