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
  GET  structure         the lab's intentional, realization and causal structure, the live questions of each pane, and
                         which version the knowledge base has loaded (live A-box: avocado_explorer/live_kb.py)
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


class Sidecar:
    """one krrood process answering over the knowledge base (avocado_explorer/server.py), on a free port"""

    def __init__(self, live: bool):
        import socket
        import subprocess
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            self.port = sk.getsockname()[1]

        def die_with_parent():          # the sidecar ends when the viewer ends
            try:
                import ctypes
                import signal
                ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        cmd = [sys.executable, "-I", str(EXPLORER / "server.py"), "--port", str(self.port)] + (["--live"] if live else [])
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=die_with_parent)
        self.url = f"http://127.0.0.1:{self.port}"

    def call(self, path, body=None, timeout=60):
        import urllib.request
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def wait_ready(self, limit_s=120) -> dict:
        t0 = time.time()
        while time.time() - t0 < limit_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the knowledge-base process ended (exit {self.proc.returncode})")
            try:
                st = self.call("/api/status", timeout=2)
                if st.get("state") == "ready":
                    return st
                if st.get("state") == "failed":
                    raise RuntimeError(st.get("error") or "failed")
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError("the knowledge-base process did not get ready")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()          # SIGTERM is ignored in the krrood process (a library handler); it holds no state
            self.proc.wait(timeout=5)


class KBService:
    """the avocado knowledge base in a krrood sidecar process (avocado_explorer/server.py): a fresh process per live
    version (krrood slows down when one process builds knowledge base after knowledge base), switched to when ready;
    the viewer itself never imports krrood"""

    def __init__(self):
        self.error, self.loaded_s = None, None
        self.lock = threading.Lock()
        self.current = None
        sys.path.insert(0, str(EXPLORER))
        sys.path.insert(0, str(EXPLORER.parent))
        import avokb
        self.layer = avokb
        self.structure, self.live_version, self.structure_error = None, None, None
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self):
        t0 = time.time()
        try:
            if not (self.layer.BUILD / "avocado-abox.ttl").exists():
                import build_kb
                build_kb.build()
            self._switch(Sidecar(live=self.layer.LIVE_FILE.exists()))
            self.loaded_s = round(time.time() - t0, 1)
        except BaseException as e:  # noqa: BLE001 - shown in the pane
            self.error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
        threading.Thread(target=self._follow_lab, daemon=True).start()

    def _switch(self, sidecar):
        sidecar.wait_ready()
        with self.lock:
            old, self.current = self.current, sidecar
        if old is not None:
            old.stop()

    def _follow_lab(self):
        """poll the lab's structure; on a new version write the live A-box and start a fresh knowledge-base process"""
        import urllib.request
        import live_kb
        lab = f"http://127.0.0.1:{os.environ.get('AVOCADO_PANEL_PORT', '8773')}"
        while True:
            try:
                with urllib.request.urlopen(lab + "/api/structure", timeout=3) as r:
                    st = json.loads(r.read())
                if "error" in st:
                    self.structure_error = st["error"]
                elif st.get("version") != self.live_version:
                    self.structure = st                       # shown at once; the knowledge base follows
                    try:
                        live_kb.write(st, self.layer.LIVE_FILE)
                        self._switch(Sidecar(live=True))
                        self.live_version, self.structure_error = st["version"], None
                    except Exception as e:  # noqa: BLE001 - retried at the next poll; the error is shown
                        self.structure_error = f"knowledge base not updated: {type(e).__name__}: {e}"
                        traceback.print_exc()
            except Exception as e:  # noqa: BLE001 - no lab (a recording): the static knowledge base stays
                if self.structure is None:
                    self.structure_error = f"no live lab: {e}"
            time.sleep(2.0)

    def status(self) -> dict:
        state = "ready" if self.current else ("failed" if self.error else "loading")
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
        with self.lock:
            sc = self.current
        if sc is None:
            st = self.status()
            return dict(query=query, status="NOT_READY", message=st["state"] + (": " + st["error"] if st["error"] else ""),
                        columns=[], open=None, closed=None, view=[])
        try:
            return sc.call("/api/ask", dict(query=query, scene=True))
        except Exception as e:  # noqa: BLE001 - a query the engine cannot take is an answer, not a crash
            return dict(query=query, status="REJECTED", message=f"{type(e).__name__}: {e}", columns=[], open=None,
                        closed=None, view=[])


LIVE_QUESTIONS = {
    "intention": [
        ("Which goals must the mission bring about, and how likely does the plan make them?",
         "entity(G, [a, 'GoalBound', ['effectName', E], ['minProbability', Min], ['predictedProbability', P]]), show(G, green), label(G, E)"),
        ("Which risks must it prevent, and which strategy keeps each under its bound?",
         "entity(R, [a, 'RiskBound', ['effectName', E], ['maxProbability', Max], ['isPreventedBy', S]]), entity(S, [['setting', V]]), show(R, amber), label(R, E)"),
        ("Which bounds does the chosen plan miss?",
         "entity(B, [a, 'ViolatedBound', ['effectName', E], ['predictedProbability', P]]), show(B, red), label(B, E)"),
        ("Which safety rules apply, and do they hold?",
         "entity(R, [a, 'SafetyRule', ['effectName', E], ['isMet', M]]), show(R, red), label(R, E)"),
        ("Which strategies protect the flesh?",
         "entity(S, [a, 'Strategy', ['prevents', R], ['setting', V]]), entity(R, [['threatens', P]]), entity(P, [a, 'EdiblePart']), show(S, green), label(P, V)"),
    ],
    "realization": [
        ("What is the chosen plan, and how many plans were compared?",
         "entity(P, [a, 'PlanChoice', ['planText', T], ['comparedPlans', N], ['feasiblePlans', F]]), show(P, blue)"),
        ("Which parameters are set from the belief, and from which belief?",
         "entity(X, [a, 'PhaseParameter', ['valueText', V], ['chosenFrom', B]]), show(B, blue), label(B, V)"),
        ("Which guards constrain the motions, and against which risk?",
         "entity(G, [a, 'Guard', ['guardPrevents', R], ['limitText', T]]), entity(R, [['effectName', E]]), show(R, red), label(R, E)"),
    ],
    "causal": [
        ("What does the robot believe about the avocado?",
         "entity(B, [a, 'BeliefVariable', ['mean', M], ['sd', SD], ['unitText', U], ['beliefAbout', P]]), show(B, blue), label(P, M)"),
        ("Which risks depend on the ripeness, and how sure is the robot about it?",
         "entity(B, [a, 'BeliefVariable', ['estimates', 'inst:ripeness_stage'], ['mean', M], ['sd', SD]]), entity(R, [a, 'RiskBound', ['riskDependsOn', 'inst:ripeness_stage'], ['effectName', E]]), show(R, red), label(R, E)"),
        ("Which causal laws decide which risks, in which tissue?",
         "entity(L, [a, 'CausalLaw', ['lawEffect', R], ['lawAffects', P]]), entity(R, [['effectName', E]]), show(L, amber), label(P, E)"),
        ("What state is the avocado in?",
         "entity(S, [a, 'StateAttribute', ['stateValue', V], ['stateOf', P]]), show(S, blue), label(P, V)"),
    ],
}


class AvocadoKnowRobPlugin(ViewerPlugin):
    def __init__(self, service: KBService | None = None):
        self.service = service or KBService()
        self._designators = None

    def designators(self):
        if self._designators is None:
            from .designators import Designators
            views = self.service.layer.Views()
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
                PluginRoute(HttpMethod.POST, "designators/perform", self._perform),
                PluginRoute(HttpMethod.GET, "structure", lambda r: Response.of_json(self._structure()))]

    def _structure(self) -> dict:
        s = self.service
        q = {pane: [dict(text=t, query=s.layer.formatted(qq)) for t, qq in items] for pane, items in LIVE_QUESTIONS.items()}
        return dict(structure=getattr(s, "structure", None), loaded=getattr(s, "live_version", None),
                    error=getattr(s, "structure_error", None), questions=q,
                    live_ns=s.layer.questions()["prefixes"]["live"], inst_ns=s.layer.questions()["prefixes"]["inst"])

    def _perform(self, request: Request) -> Response:
        b = request.json() or {}
        return Response.of_json(self.designators().perform(str(b.get("name") or "")))

    def _ask(self, request: Request) -> Response:
        b = request.json() or {}
        query = str(b.get("query") or "").strip()
        if not query:
            raise BadRequest("missing query")
        return Response.of_json(self.service.ask(query))
