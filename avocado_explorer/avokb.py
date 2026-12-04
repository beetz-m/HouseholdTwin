"""
The avocado explorer's knowledge layer: the avocado module (build/avocado-*.ttl, from build_kb.py) loaded into
krrood's OWL importer, a KnowRob entity query engine answering in both worlds (open, declared closure), and the
visualization predicates of a query turned into commands on the avocado's part meshes:

    show(X)            light part X up                  show(X, Colour)   ... in red, amber, green, blue or grey
    focus(X)           move the camera onto X           label(X, Text)    put Text (quoted or a variable) on X
    cut(Plane)         open the fruit: none | halves | quarter (a view directive, no variable)
    highlight(X)       = show(X) (the nacelle explorer's name)
    highlight(X, Role) light X in the colour of its role in a structural change: created, kept, reshaped, removed,
                       broken, remnant, food (or a colour)
    state(C)           draw piece configuration C (change_kb.py): its pieces in the fruit's frame, drawn apart
    animate(T)         play structural change T: the old configuration's pieces move into the new one, removed
                       pieces fade, the broken bonds' pieces flash; ends in the new configuration

X is an individual of the knowledge base. A part shows as its own mesh (avo:viewKey) or, for a group without a mesh
(Mesocarp, Seed, ...), as the meshes of its parts. A step, outcome, measurement or process is shown through the parts
it is linked to (actsOn, damages / leavesOn, isPropertyOf, affects).

Used by run_queries.py (answers checked against independent SPARQL golds), the server and the static export, so all
three read one source. Needs krrood with the OWL importer and knowrob_queries (the assist stack:
~/.virtualenvs/cramera-assist).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
FILES = [BUILD / "avocado-tbox.ttl", BUILD / "avocado-abox.ttl"]
CLOSURE = BUILD / "avocado-closure.ttl"
# the explorer's structural changes (change_kb.py) live in files of their own, loaded only by the explorer
# (explorer_kb.py): the lab's decision knowledge base (cram/avocado_designators.py) rebuilds avokb per decision, and
# 400 changes made each rebuild slow (benchmark 2026-12-04: 95 s -> 85 min per fruit)
CHANGE_FILES = [BUILD / "avocado-change-abox.ttl"]
EXPLORER_CLOSURE = BUILD / "avocado-closure-explorer.ttl"
LIVE_FILE = BUILD / "avocado-live.ttl"      # the lab's live structures (live_kb.py), when a lab runs
COLOURS = {"red", "amber", "green", "blue", "grey"}
VIZ = {"show": (1, 2), "focus": (1,), "label": (2,), "cut": (1,), "highlight": (1, 2),   # highlight = show (nacelle)
       "state": (1,), "animate": (1,)}
ROLES = {"created": "green", "kept": "grey", "reshaped": "amber", "removed": "red", "broken": "red",
         "remnant": "amber", "food": "green"}           # highlight(X, Role): the role's colour, named in the legend
CUTS = {"none", "halves", "quarter"}


def questions() -> dict:
    return json.loads((HERE / "queries.json").read_text())


def short(v) -> str:
    s = str(v)
    if s.startswith("http") and ("#" in s or "/" in s[8:]):
        tail = s.rsplit("#", 1)[-1] if "#" in s else s.rsplit("/", 1)[-1]
        return tail[len("status_"):].replace("_", "-") if tail.startswith("status_") else tail
    return s


# ------------------------------------------------------------------------------------------------ visualization goals
class VizRejected(ValueError):
    pass


@dataclass
class Directive:
    name: str
    args: list[str]


def _split_top(s: str) -> list[str]:
    """split at top-level commas (outside brackets, parentheses and quotes)"""
    out, depth, cur, q = [], 0, "", None
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = None
            continue
        if ch in "'\"":
            q = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def split(query: str) -> tuple[str, list[Directive]]:
    """the query's conjuncts that are visualization goals, and the rest (the core query the engine answers)"""
    core, dirs = [], []
    for c in _split_top(query.strip().rstrip(".")):
        m = re.fullmatch(r"(show|focus|label|cut|highlight|state|animate)\((.*)\)", c, re.S)
        if not m:
            core.append(c)
            continue
        args = _split_top(m.group(2))
        if len(args) not in VIZ[m.group(1)]:
            raise VizRejected(f"{m.group(1)}/{len(args)}: takes {' or '.join(map(str, VIZ[m.group(1)]))} arguments")
        dirs.append(Directive("show" if m.group(1) == "highlight" else m.group(1), args))
    if not core:
        raise VizRejected("the query has no entity goal")
    return ", ".join(core), dirs


def _value(arg: str, row: dict):
    a = arg.strip()
    if a[:1] in "'\"":
        v = a[1:-1]
        pre = v.split(":", 1)[0]
        prefixes = questions()["prefixes"]
        return prefixes[pre] + v.split(":", 1)[1] if ":" in v and pre in prefixes else v
    if a[:1].isupper() or a[:1] == "_":
        return row.get(a)
    return a


def apply(directives: list[Directive], rows: list[dict]) -> list[dict]:
    out = []
    for d in directives:
        if d.name == "cut":
            plane = _value(d.args[0], {})
            if plane not in CUTS:
                raise VizRejected(f"cut/1: one of {', '.join(sorted(CUTS))}")
            out.append(dict(op="cut", target=None, plane=plane))
            continue
        for row in rows or [{}]:
            vals = [_value(a, row) for a in d.args]
            if any(v is None for v in vals):
                continue
            cmd = dict(op=d.name, target=vals[0])
            if d.name == "show" and len(vals) == 2:
                c2 = short(vals[1])
                if c2 in ROLES:
                    cmd["role"], c2 = c2, ROLES[c2]
                if c2 not in COLOURS:
                    raise VizRejected(f"show/2: unknown colour or role {vals[1]!r} (one of "
                                      f"{', '.join(sorted(COLOURS | set(ROLES)))})")
                cmd["colour"] = c2
            if d.name == "label":
                cmd["text"] = fmt(vals[1])
                if d.args[1].strip()[:1].isupper():
                    cmd["var"] = d.args[1].strip()
            if cmd not in out:
                out.append(cmd)
    return out


def formatted(query: str) -> str:
    """the query in the canonical indented form of the WindVRB knowledge UI (kql.format_source); unchanged if it
    does not parse there"""
    try:
        import kql
        return kql.format_source(query)
    except Exception:  # noqa: BLE001 - krrood may still accept what kql's grammar does not
        return query


def fmt(v) -> str:
    s = short(v)
    try:
        x = float(s)
        return f"{x:.3g}" if abs(x) < 1000 else f"{x:.0f}"
    except ValueError:
        return s.replace("_", " ")


# ------------------------------------------------------------------------------------------------ the part meshes of X
class Views:
    """which meshes show an individual (rdflib over the same Turtle: a lookup, not reasoning)"""

    LINKS = ["actsOn", "damages", "leavesOn", "isPropertyOf", "affects", "aboutPart", "isValueOf"]
    SCENE_LINKS = LINKS + ["usesInstrument", "threatens", "concernsPart", "beliefAbout", "stateOf", "lawAffects",
                           "prevents", "guardPrevents", "chosenFrom", "isPhaseOf", "estimates"]

    def __init__(self, live=None, files=None):
        from rdflib import Graph, Namespace
        self.g = Graph()
        for f in (files or FILES) + ([live] if live else []):
            self.g.parse(f)
        self.AVO = Namespace(questions()["prefixes"]["avo"])

    def meshes(self, iri: str, depth: int = 0) -> list[str]:
        from rdflib import URIRef
        s = URIRef(iri)
        own = [str(o) for o in self.g.objects(s, self.AVO.viewKey)]
        if own:
            return own
        kids = list(self.g.objects(s, self.AVO.hasDirectPart))
        if kids:
            return [k for c in kids for k in self.meshes(str(c), depth + 1)]
        if depth:
            return []
        out = []
        for p in self.LINKS:
            for o in self.g.objects(s, self.AVO[p]):
                out += self.meshes(str(o), depth + 1)
        if not out:           # an outcome favoured by a hidden property: the property's part
            for o in self.g.objects(s, self.AVO.isFavouredBy):
                out += self.meshes(str(o), 0)
        return list(dict.fromkeys(out))

    def scene_bodies(self, iri: str) -> list[str]:
        """the CRAMERA kitchen's body-name patterns that show an individual (avo:sceneBody), else those of the
        individuals it is linked to, nearest first (up to three links: a step shows the parts it acts on and the
        instruments it uses, an outcome the parts it damages, a strategy the tissue of the risk it prevents, a phase
        parameter the part of the belief it was chosen from ...)"""
        from rdflib import URIRef
        frontier, seen = [URIRef(iri)], {URIRef(iri)}
        for _ in range(4):
            out = [str(o) for s in frontier for o in self.g.objects(s, self.AVO.sceneBody)]
            if out:
                return list(dict.fromkeys(out))
            nxt = []
            for s in frontier:
                for p in self.SCENE_LINKS + ["isFavouredBy"]:
                    for o in self.g.objects(s, self.AVO[p]):
                        if o not in seen:
                            seen.add(o)
                            nxt.append(o)
            frontier = nxt
        return []


# ------------------------------------------------------------------------------------------------ the engine
class AvocadoKB:
    def __init__(self, live: bool = False, files=None, closure=None):
        from krrood.ontomatic.knowrob_queries.closure import DeclaredClosure
        from krrood.ontomatic.knowrob_queries.engine import KnowRobQueryEngine, WorldAnswer
        from krrood.ontomatic.owl_import.class_generation import OntologyIndividual
        from krrood.ontomatic.owl_import.knowledge_base import OntologyKnowledgeBase

        class Engine(KnowRobQueryEngine):
            def shown_value(self, value):          # full IRIs: the views resolve them; the page shows them short
                if isinstance(value, OntologyIndividual):
                    return value.iri
                return super().shown_value(value)

        WorldAnswer.maximum_shown_undetermined = 10_000
        base, closure = list(files or FILES), closure or CLOSURE
        missing = [f for f in base + [closure] if not f.exists()]
        if missing:
            raise SystemExit(f"missing {', '.join(map(str, missing))}: run avocado_explorer/build_kb.py")
        q = questions()
        self.prefixes = q["prefixes"]
        files = base + ([LIVE_FILE] if live and LIVE_FILE.exists() else [])
        self.live = live and LIVE_FILE.exists()
        self.kb = OntologyKnowledgeBase.from_files([str(f) for f in files])
        self.engine = Engine(self.kb, self.prefixes, q["default_namespace"], closure=DeclaredClosure.from_turtle(closure))
        self.views = Views(LIVE_FILE if self.live else None, files=base)

    def ask(self, query: str, maximum_rows: int = 500, scene: bool = False) -> dict:
        """scene: the view commands name the CRAMERA kitchen's body patterns ("bodies") instead of the explorer's meshes;
        cut/1 is left out (the kitchen shows the avocado's pieces as the run left them)"""
        try:
            core, directives = split(query)
        except VizRejected as e:
            return dict(query=query, status="REJECTED", message=f"visualization: {e}", columns=[], open=None, closed=None, view=[])
        a = self.engine.answer(core, maximum_rows=maximum_rows)

        def world(w):
            if w is None:
                return None
            return dict(status=w.status.value, rows=[[str(v) for v in r] for r in w.rows],
                        undetermined=[[str(v) for v in r] for r in w.undetermined_rows])

        out = dict(query=query, formatted=formatted(query), core=core, status=a.status.value, message=a.message, columns=list(a.columns),
                   open=world(a.open_world), closed=world(a.declared_closure), ms=a.elapsed_milliseconds, view=[])
        decided = out["closed"] or out["open"]
        if directives:
            rows = [dict(zip(out["columns"], r)) for r in (decided["rows"] if decided else [])]
            try:
                cmds = apply(directives, rows)
            except VizRejected as e:
                out["message"] = f"visualization: {e}"
                cmds = []
            if scene:
                cmds = [c for c in cmds if c["op"] not in ("cut", "state", "animate")]
            for c in cmds:
                if c["op"] in ("state", "animate"):          # the page draws them from build/web/changes.json
                    c["name"] = short(c["target"])
                    continue
                if c["target"] is not None:
                    c["name"] = short(c["target"])
                    if scene:
                        c["bodies"] = self.views.scene_bodies(c["target"])
                    else:
                        c["meshes"] = self.views.meshes(c["target"])
            out["view"] = cmds
            out["unshown"] = sorted({c["name"] for c in cmds if c.get("target") and c["op"] not in ("state", "animate")
                                     and not c.get("bodies" if scene else "meshes")})
        for w in ("open", "closed"):
            if out.get(w):
                out[w]["shown"] = [[fmt(v) for v in r] for r in out[w]["rows"]]
                out[w]["shown_undetermined"] = [[fmt(v) for v in r] for r in out[w]["undetermined"]]
        return out
