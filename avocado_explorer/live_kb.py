"""
The live A-box: the lab's current intentional, realization and causal structure (cram/avocado_structure.py, served by
the lab at /api/structure) as individuals of the avocado module's T-box (build_kb.py: Mission, GoalBound, RiskBound,
SafetyRule, Strategy, Objective, PlanChoice, Decision, MotionPhase, PhaseParameter, Guard, BeliefVariable,
StateAttribute, CausalLaw), linked to the static knowledge base (outcomes, parts, hidden properties, steps).

Inverses are asserted, as in build_kb.py (krrood infers no inverse of a property without asserted values).

    write(structure, path)  -> path of the Turtle file
"""
from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

AVO = Namespace("https://aicor.knowledge/household/avocado#")
INST = Namespace("https://aicor.knowledge/household/food/avocado_4#")
LIVE = Namespace("https://aicor.knowledge/household/food/avocado_4/live#")


def graph(st: dict) -> Graph:
    g = Graph()
    g.bind("avo", AVO), g.bind("inst", INST), g.bind("live", LIVE)

    def ind(i, cls, label=None):
        g.add((LIVE[i], RDF.type, AVO[cls]))
        if label:
            g.add((LIVE[i], AVO.label_text, Literal(label)))
        return LIVE[i]

    def lit(s, p, v, dt=None):
        if v is not None:
            g.add((s, AVO[p], Literal(v, datatype=dt) if dt else Literal(v)))

    def rel(s, p, o, inv=None):
        g.add((s, AVO[p], o))
        if inv:
            g.add((o, AVO[inv], s))

    I, R, C = st["intention"], st["realization"], st["causal"]
    m = ind("mission", "Mission", I["mission"]["label"])
    lit(m, "servings", I["mission"]["servings"])
    for b in I["goals"]:
        n = ind(b["id"], "GoalBound", b["text"])
        rel(m, "hasGoalBound", n, "isGoalBoundOf")
        lit(n, "effectName", b["effect"]), lit(n, "minProbability", float(b["min"]), XSD.double)
        lit(n, "predictedProbability", b["predicted"], XSD.double if b["predicted"] is not None else None)
        if b["met"] is not None:
            lit(n, "isMet", bool(b["met"]), XSD.boolean)
        if b["outcome"]:
            rel(n, "concernsOutcome", INST[b["outcome"]])
        for p in b["parts"]:
            rel(n, "concernsPart", INST[p])
        lit(n, "auditStatus", b.get("audit")), lit(n, "observedText", b.get("observed"))
    for b in I["risks"]:
        n = ind(b["id"], "SafetyRule" if b["hard"] else "RiskBound", b["text"])
        rel(m, "hasRiskBound", n, "isRiskBoundOf")
        lit(n, "effectName", b["effect"]), lit(n, "maxProbability", float(b["max"]), XSD.double)
        lit(n, "predictedProbability", b["predicted"], XSD.double if b["predicted"] is not None else None)
        if b["met"] is not None:
            lit(n, "isMet", bool(b["met"]), XSD.boolean)
        if b["outcome"]:
            rel(n, "concernsOutcome", INST[b["outcome"]])
        for p in b["parts"]:
            rel(n, "threatens", INST[p])
        for h in b["depends"]:
            rel(n, "riskDependsOn", INST[h])
        lit(n, "auditStatus", b.get("audit")), lit(n, "observedText", b.get("observed"))
    for s in I["strategies"]:
        n = ind(s["id"], "Strategy", s["text"])
        lit(n, "dimension", s["dimension"]), lit(n, "setting", s["setting"])
        for r in s["risks"]:
            rel(LIVE[r], "isPreventedBy", n, "prevents")
        rel(n, "realizedIn", LIVE["plan"])
    o = ind("objective", "Objective", I["objective"]["text"])
    rel(m, "hasObjective", o)
    if I.get("decision"):
        d = ind("decision", "Decision", I["decision"]["chosen"])
        lit(d, "reason", I["decision"]["why"])
        rel(m, "hasDecision", d)
    p = ind("plan", "PlanChoice", R["plan"]["text"])
    lit(p, "planText", R["plan"]["text"])
    lit(p, "utility", R["plan"]["utility"], XSD.double if R["plan"]["utility"] is not None else None)
    if R["plan"].get("compared") is not None:
        lit(p, "comparedPlans", int(R["plan"]["compared"]), XSD.integer)
        lit(p, "feasiblePlans", int(R["plan"]["feasible"] or 0), XSD.integer)
    rel(m, "hasChosenPlan", p)
    for d in R["designators"]:
        step = INST[d["step"]]
        for ph in d["phases"]:
            n = ind(ph["id"], "MotionPhase", ph["text"])
            lit(n, "phaseIndex", int(ph["index"]), XSD.integer)
            rel(step, "hasPhase", n, "isPhaseOf")
            for prm in ph["params"]:
                q = ind(prm["id"], "PhaseParameter", f"{prm['name']} = {prm['value']}")
                lit(q, "valueText", str(prm["value"]))
                rel(n, "hasParameter", q)
                for b in prm["belief"]:
                    rel(q, "chosenFrom", LIVE[b])
            for gd in ph["guards"]:
                q = ind(gd["id"], "Guard", gd["text"])
                lit(q, "limitText", gd["text"])
                rel(n, "hasGuard", q)
                if gd["risk"]:
                    rel(q, "guardPrevents", LIVE[gd["risk"]])
    for b in C["belief"]:
        n = ind(b["id"], "BeliefVariable", b["variable"])
        for k in ("mean", "sd", "p05", "p95"):
            lit(n, k, b[k], XSD.double if b[k] is not None else None)
        lit(n, "unitText", b["unit"])
        if b["hidden"]:
            rel(n, "estimates", INST[b["hidden"]])
        rel(n, "beliefAbout", INST[b["part"]])
    for s in C["state"]:
        n = ind(s["id"], "StateAttribute", f"{s['attribute']} = {s['value']}")
        lit(n, "stateValue", s["value"])
        rel(n, "stateOf", INST[s["part"]])
    for law in C["laws"]:
        n = ind(law["id"], "CausalLaw", law["text"])
        lit(n, "lawText", law["text"])
        for h in law["inputs"]:
            rel(n, "lawInput", INST[h])
        for r in law["risks"]:
            rel(n, "lawEffect", LIVE[r])
        for p in law["parts"]:
            rel(n, "lawAffects", INST[p])
    sc = st.get("scenario")
    if sc:                                            # the scenario's scenes, utterances, route decision, commitments
        D = XSD.double
        for r in sc["scenes"]:
            n = ind(f"scene_{r['id']}", "ScenarioScene", f"{r['id']}. {r['title']}")
            rel(m, "hasScene", n, "isSceneOf")
            lit(n, "sceneIndex", int(r["id"][1:]), XSD.integer), lit(n, "verdict", r["verdict"])
            lit(n, "simplification", r.get("note") or None)
            for f in r.get("facts", []):
                g.add((n, AVO.sceneFact, Literal(f)))
            for j, ln in enumerate(r.get("lines", [])):
                u = ind(f"utt_{r['id']}_{j}", "Utterance", f"{ln['who']}: {ln['text']}")
                lit(u, "speaker", ln["who"]), lit(u, "utteranceText", ln["text"])
                rel(n, "hasUtterance", u, "isUtteranceOf")
        rt = sc.get("route") or {}
        if rt.get("probs") or rt.get("chosen"):
            d = ind("route_decision", "RouteDecision", f"route: {rt.get('chosen') or 'declined'}")
            lit(d, "routeChosen", rt.get("chosen") or "declined"), lit(d, "routeReason", rt.get("reason"))
            pr = rt.get("probs") or {}
            for key, plan in (("Halving", "halve"), ("Quartering", "quarter")):
                if plan in pr:
                    lit(d, f"pTorn{key}", float(pr[plan]["torn"]), D), lit(d, f"pStuck{key}", float(pr[plan]["stuck"]), D)
            if (rt.get("limits") or {}).get("twist") is not None:
                lit(d, "twistTorqueCapNm", float(rt["limits"]["twist"]), D)
            rel(LIVE["scene_S3"], "hasRouteDecision", d, "isRouteDecisionOf")
        for j, c in enumerate(sc.get("commitments", [])):
            n = ind(f"commitment_{j}", "Commitment", f"{c['action']} for stage {c['lo']}..{c['hi']}")
            lit(n, "commitmentAction", c["action"]), lit(n, "commitmentReason", c.get("why"))
            lit(n, "stageLow", float(c["lo"]), D), lit(n, "stageHigh", float(c["hi"]), D)
            if sc.get("applied") == c:
                rel(LIVE["scene_S4"], "appliesCommitment", n, "isAppliedIn")
        for j, h in enumerate(sc.get("handled", [])):
            n = ind(f"handled_{j}", "ExperienceRecord", f"stage {h['stage']}: {h['outcome']}")
            lit(n, "handledStage", float(h["stage"]), D), lit(n, "handledOutcome", h["outcome"])
    for i in list(g.subjects(RDF.type, None)):
        if str(i).startswith(str(LIVE)) and (i, RDFS.label, None) not in g:
            g.add((i, RDFS.label, Literal(str(i).rsplit("#", 1)[-1])))
    return g


def write(st: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# generated by avocado_explorer/live_kb.py from the lab's /api/structure (edit the generator)\n"
                    + graph(st).serialize(format="turtle"))
    return path
