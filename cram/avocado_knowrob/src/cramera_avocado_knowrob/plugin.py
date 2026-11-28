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
  GET  perception/samples           test images (a photo, rendered halves, a pitted fruit) as data URLs
  POST perception/analyze {image, mode, designator}   perceive an image (cram/avocado_perception.py): image only, or
                         guided by the designator and the lab's intentional and causal structure
  POST perception/ask {id, mode, designator, question}  a free-text question about the analysed image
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
        self.scenario, self.scenario_name = None, None      # a shown recording's scenario, merged into the live A-box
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
                if "error" not in st:
                    if self.scenario is not None and not st.get("scenario"):
                        st["scenario"] = self.scenario        # the recording shown in the Scenario pane (plan W3)
                    st["version"] = f"{st.get('version')}+{self.scenario_name if self.scenario is not None else ''}"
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
                PluginRoute(HttpMethod.GET, "structure", lambda r: Response.of_json(self._structure())),
                PluginRoute(HttpMethod.GET, "theory", lambda r: Response.of_json(self._theory())),
                PluginRoute(HttpMethod.GET, "aicor", lambda r: Response.of_json(self._aicor())),
                PluginRoute(HttpMethod.GET, "mined", lambda r: Response.of_json(self._mined())),
                PluginRoute(HttpMethod.GET, "vignette", self._vignette),
                PluginRoute(HttpMethod.POST, "mined/review", self._review),
                PluginRoute(HttpMethod.GET, "physics", lambda r: Response.of_json(self._physics())),
                PluginRoute(HttpMethod.GET, "perception/samples", lambda r: Response.of_json(self._samples())),
                PluginRoute(HttpMethod.POST, "perception/analyze", self._analyze),
                PluginRoute(HttpMethod.POST, "perception/ask", self._perception_ask)]

    # %% perception

    SAMPLES = [("photo: whole Hass", "inbox/avocado_on_burlap.jpg"),          # renders of the twin, copied (1000 px)
               ("render: halves after the twist", "cram/avocado_knowrob/samples/render_halves.jpg"),
               ("render: seed in its half", "cram/avocado_knowrob/samples/render_seed_in_half.jpg"),
               ("render: pitted, seed coat left", "cram/avocado_knowrob/samples/render_pitted_coat_left.jpg")]

    def _samples(self) -> list:
        import base64
        import cv2
        out = []
        for label, rel in self.SAMPLES:
            f = EXPLORER.parent / rel
            img = cv2.imread(str(f))
            if img is None:
                continue
            s = 900.0 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=min(s, 1.0), fy=min(s, 1.0), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            out.append(dict(label=label, image="data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()))
        return out

    def _perception(self):
        sys.path.insert(0, str(EXPLORER.parent / "cram"))
        import avocado_perception
        return avocado_perception

    def _analyze(self, request: Request) -> Response:
        import base64
        import hashlib
        b = request.json() or {}
        data = str(b.get("image") or "")
        if "," not in data:
            raise BadRequest("image: a data URL")
        raw = base64.b64decode(data.split(",", 1)[1])
        if len(raw) > 20_000_000:
            raise BadRequest("image too large (20 MB)")
        iid = hashlib.sha1(raw).hexdigest()[:16]
        d = self.service.layer.BUILD / "perception"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{iid}.img"
        path.write_bytes(raw)
        mode = "guided" if b.get("mode") == "guided" else "image"
        des = str(b.get("designator") or "") or None
        try:
            res = self._perception().perceive(str(path), mode, des, self.service.structure if mode == "guided" else None)
        except Exception as e:  # noqa: BLE001 - shown in the pane
            return Response.of_json(dict(error=f"{type(e).__name__}: {e}", id=iid))
        res["id"] = iid
        self._last = getattr(self, "_last", {})
        self._last[(iid, mode, des)] = res
        return Response.of_json(res)

    def _perception_ask(self, request: Request) -> Response:
        b = request.json() or {}
        key = (str(b.get("id")), "guided" if b.get("mode") == "guided" else "image", str(b.get("designator") or "") or None)
        res = getattr(self, "_last", {}).get(key)
        if res is None:
            raise BadRequest("analyse the image first")
        return Response.of_json(self._perception().ask(str(b.get("question") or ""), res))

    def _structure(self) -> dict:
        s = self.service
        q = {pane: [dict(text=t, query=s.layer.formatted(qq)) for t, qq in items] for pane, items in LIVE_QUESTIONS.items()}
        return dict(structure=getattr(s, "structure", None), loaded=getattr(s, "live_version", None),
                    error=getattr(s, "structure_error", None), questions=q,
                    live_ns=s.layer.questions()["prefixes"]["live"], inst_ns=s.layer.questions()["prefixes"]["inst"])

    def _vignette(self, request: Request) -> Response:
        """The ten-scene scenario of a recording (scene.json 'vignette', written by cram/avocado_vignette_run.py)."""
        from urllib.parse import parse_qs
        name = (parse_qs(request.query).get("scene") or [""])[0]
        if not name or "/" in name or ".." in name:
            return Response.of_json(dict(error="no scene given (open a recording: ?scene=vignette_...)"))
        f = EXPLORER.parent / "cram" / "cramera_data_lab" / "scenes" / name / "scene.json"
        if not f.is_file():
            return Response.of_json(dict(error=f"no recording {name}"))
        d = json.loads(f.read_text())
        if not d.get("vignette"):
            return Response.of_json(dict(error=f"{name} is not a scenario run (cram/avocado_lab.sh --do vignette)"))
        robot = d.get("robotVariant", "pr2")
        sm = EXPLORER.parent / "cram" / "cramera_data_lab" / f"self_model_{robot}.json"
        me = json.loads(sm.read_text()) if sm.is_file() else {}
        self.service.scenario = dict(
            scenes=[dict(id=r["id"], title=r["title"], verdict=r["verdict"], note=r.get("note", ""),
                         facts=r.get("facts", [])[:12], lines=r.get("lines", [])) for r in d["vignette"]],
            route=d.get("vignetteRoute") or dict(chosen=None, reason=None, probs=None, limits=None),
            commitments=me.get("commitments", []), handled=me.get("handled", []),
            applied=(d.get("vignetteRoute") or {}).get("applied"))
        self.service.scenario_name = name            # the knowledge base follows within a few seconds
        return Response.of_json(dict(scene=name, robot=d.get("robotVariant", "pr2"), task=d.get("task"),
                                     vignette=d["vignette"], endEffectorTerms=d.get("endEffectorTerms", {})))

    def _theory(self) -> dict:
        """The axioms and their live audit from the lab (cram/avocado_theory_live.py); without a running lab, the axioms
        and the stored audit only."""
        import urllib.request
        lab = f"http://127.0.0.1:{os.environ.get('AVOCADO_PANEL_PORT', '8773')}"
        try:
            with urllib.request.urlopen(lab + "/api/theory", timeout=4) as r:
                return dict(json.loads(r.read()), live=True)
        except Exception as e:  # noqa: BLE001 - no lab: the static part
            try:
                import importlib
                T = importlib.import_module("cram.avocado_theory_live")
                d = T.TheoryAudit.theory(type("Static", (), {"k": None, "steps": []})())
            except Exception as e2:  # noqa: BLE001
                return dict(error=f"no lab ({type(e).__name__}) and no theory module ({type(e2).__name__}: {e2})")
            return dict(d, live=False, note="the lab is not running: axioms and the stored audit only")

    def _aicor(self) -> dict:
        """The AICOR account of the meal (cram/avocado_aicor.py) with the lab's live episode; without a lab, the static
        account (no decision, no verdicts)."""
        import urllib.request
        lab = f"http://127.0.0.1:{os.environ.get('AVOCADO_PANEL_PORT', '8773')}"
        try:
            with urllib.request.urlopen(lab + "/api/aicor", timeout=8) as r:
                return dict(json.loads(r.read()), from_lab=True)
        except Exception as e:  # noqa: BLE001
            try:
                sys.path.insert(0, str(EXPLORER.parent / "cram"))
                import avocado_aicor
                return dict(avocado_aicor.account(None), from_lab=False)
            except Exception as e2:  # noqa: BLE001
                return dict(error=f"no lab ({type(e).__name__}) and no account ({type(e2).__name__}: {e2})")

    # %% knowledge mined from biology and health sources, with the review gate (knowledge/mined/)

    MINED = "knowledge/mined/avocado_candidates.json"
    MINED_MORE = ("knowledge/mined/end_effector_candidates.json",)   # robotics sources (TW-05), same review gate
    REVIEWS = "knowledge/mined/reviews.json"

    def _candidates(self) -> list:
        root = EXPLORER.parent
        out = []
        for rel in (self.MINED,) + self.MINED_MORE:
            if (root / rel).is_file():
                out += json.loads((root / rel).read_text())["candidates"]
        return out

    def _mined(self) -> dict:
        root = EXPLORER.parent
        f, r = root / self.MINED, root / self.REVIEWS
        if not f.is_file():
            return dict(error=f"no candidates: {self.MINED} is missing")
        d = json.loads(f.read_text())
        d["candidates"] = self._candidates()
        return dict(d, reviews=json.loads(r.read_text()) if r.is_file() else {})

    def _review(self, request: Request) -> Response:
        """One reviewer decision (accept / reject / check / undecided) with a note, kept in knowledge/mined/reviews.json
        (committed with the repository; accepted candidates enter the register and the knowledge base by a later,
        separate step, never automatically)."""
        b = request.json() or {}
        cid, decision = str(b.get("id") or ""), str(b.get("decision") or "")
        ids = {c["id"] for c in self._candidates()}
        if cid not in ids or decision not in ("accept", "reject", "check", "undecided"):
            return Response.of_json(dict(ok=False, message="unknown candidate or decision"))
        r = EXPLORER.parent / self.REVIEWS
        with self._review_lock:
            reviews = json.loads(r.read_text()) if r.is_file() else {}
            if decision == "undecided":
                reviews.pop(cid, None)
            else:
                reviews[cid] = dict(decision=decision, note=str(b.get("note") or "")[:500],
                                    at=time.strftime("%Y-%m-%d %H:%M"))
            r.write_text(json.dumps(reviews, indent=1, sort_keys=True))
        return Response.of_json(dict(ok=True, reviews=reviews))

    _review_lock = threading.Lock()

    # %% physics simulation results (Isaac Sim FEM squeeze; test_reports/)

    def _physics(self) -> dict:
        f = EXPLORER.parent / "test_reports/avocado_squeeze.json"
        if not f.is_file():
            return dict(error="test_reports/avocado_squeeze.json is missing (scripts/sim_avocado_squeeze.py writes it)")
        return dict(fem=json.loads(f.read_text()))

    def _perform(self, request: Request) -> Response:
        b = request.json() or {}
        return Response.of_json(self.designators().perform(str(b.get("name") or "")))

    def _ask(self, request: Request) -> Response:
        b = request.json() or {}
        query = str(b.get("query") or "").strip()
        if not query:
            raise BadRequest("missing query")
        return Response.of_json(self.service.ask(query))
