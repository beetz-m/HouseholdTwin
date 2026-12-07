"""The decision vocabulary of the avocado preparation in the knowledge base (plan W2/W3): what the robot's designator
resolution asks KnowRob, and the definitions from which KnowRob infers the answers.

The robot's services compute facts (mental simulation: route probabilities; the belief: the bruise risk of a force,
the belief mass beyond its experience; perception: seed coat visible) and assert them with the comparison against
their bound (the knowledge layer has no numeric facets). Since 2026-12-06 the comparison is THREE-VALUED
(docs/KRR_SEMANTICS.md §6, krr/): a certified verdict is asserted as true or false, an undetermined one is not asserted
at all (open world) and a ProjectedAtom individual records estimate, interval, draws and level, so "not admissible"
is concluded only for refuted options and the KB can say which atoms the robot could not decide. The DECISIONS are DL definitions over these
facts, classified by krrood, and the designators are resolved by KnowRob entity queries over the defined classes:

  AdmissibleRoute       = RouteOption and withinStuckBound value true and withinTornBound value true
  InadmissibleRoute     = RouteOption and (withinStuckBound value false or withinTornBound value false)
  UndeterminedAtom      = ProjectedAtom and verdict value "undetermined"
  AdmissibleSqueeze     = SqueezeForceOption and withinBruiseBound value true
  NovelFruit            = FruitBelief and beyondExperience value true
  ApplicableCommitment  = Commitment and coversBelievedStage value true
  PieceToScrape         = AvocadoPiece and seedCoatVisible value true and scrapePassesLeft value true
  PieceToWithhold       = AvocadoPiece and seedCoatVisible value true and scrapePassesLeft value false
  AskWorthyVariable     = RequestVariable and changesPlan value true
  BruisedPiece          = AvocadoPiece and bruised value true

Classes and IRIs in the avocado namespace (avo:); individuals in the live namespace. Written into the live A-box file
by avocado_explorer/live_kb.py (section 'decisions' of the lab's structure).
"""
from __future__ import annotations

from rdflib import BNode, Graph, Literal, Namespace
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

AVO = Namespace("https://aicor.knowledge/household/avocado#")
LIVE = Namespace("https://aicor.knowledge/household/food/avocado_4/live#")

CLASSES = [  # (class, superclass, comment)
    ("DecisionEntity", "StructureEntity", "An element of the robot's designator resolution: options it computed, "
                                          "beliefs, commitments, pieces."),
    ("RouteOption", "DecisionEntity", "A way to open the fruit (halve / quarter) with its imagined outcome."),
    ("SqueezeForceOption", "DecisionEntity", "A squeeze force with its bruise risk under the belief."),
    ("GripForceOption", "DecisionEntity", "A grip force of one instrument with its bruise risk under the belief."),
    ("FruitBelief", "DecisionEntity", "The robot's belief about the fruit at decision time."),
    ("AvocadoPiece", "DecisionEntity", "A piece of the fruit in the kitchen now (whole, half, quarter, slice, seed)."),
    ("RequestVariable", "DecisionEntity", "An open variable of the person's request."),
    ("ProjectedAtom", "DecisionEntity", "A computable atom (a projected probability compared with a bound) as "
                                        "evaluated under the belief: estimate, confidence interval, draws, verdict."),
]
DATA = [  # (property, domain, range)
    ("routeName", "RouteOption", XSD.string), ("routeRank", "RouteOption", XSD.integer),
    ("pTorn", "RouteOption", XSD.double), ("pStuck", "RouteOption", XSD.double),
    ("withinStuckBound", "RouteOption", XSD.boolean), ("withinTornBound", "RouteOption", XSD.boolean),
    ("forceN", "SqueezeForceOption", XSD.double), ("pBruise", "SqueezeForceOption", XSD.double),
    ("withinBruiseBound", "SqueezeForceOption", XSD.boolean),
    ("gripForceN", "GripForceOption", XSD.double), ("gripInstrument", "GripForceOption", XSD.string),
    ("pGripBruise", "GripForceOption", XSD.double), ("withinGripBruiseBound", "GripForceOption", XSD.boolean),
    ("believedStage", "FruitBelief", XSD.double), ("pBeyondExperience", "FruitBelief", XSD.double),
    ("beyondExperience", "FruitBelief", XSD.boolean), ("coversBelievedStage", "Commitment", XSD.boolean),
    ("pieceTag", "AvocadoPiece", XSD.string), ("pieceKind", "AvocadoPiece", XSD.string),
    ("containsSeed", "AvocadoPiece", XSD.boolean), ("seedCoatVisible", "AvocadoPiece", XSD.boolean),
    ("scrapePassesLeft", "AvocadoPiece", XSD.boolean), ("bruised", "AvocadoPiece", XSD.boolean),
    ("variableName", "RequestVariable", XSD.string), ("changesPlan", "RequestVariable", XSD.boolean),
    ("atomPredicate", "ProjectedAtom", XSD.string), ("atomSubject", "ProjectedAtom", XSD.string),
    ("verdict", "ProjectedAtom", XSD.string), ("atomEstimate", "ProjectedAtom", XSD.double),
    ("atomLower", "ProjectedAtom", XSD.double), ("atomUpper", "ProjectedAtom", XSD.double),
    ("atomBound", "ProjectedAtom", XSD.double), ("atomDraws", "ProjectedAtom", XSD.integer),
    ("atomLevel", "ProjectedAtom", XSD.double), ("atomLooks", "ProjectedAtom", XSD.integer),
    ("atomKind", "ProjectedAtom", XSD.string), ("beliefVersion", "ProjectedAtom", XSD.string),
    ("undeterminedReason", "ProjectedAtom", XSD.string), ("atomDrawsNeeded", "ProjectedAtom", XSD.integer),
]
DEFINED = [
    ("AdmissibleRoute", "A route whose imagined P(stuck) and P(torn) stay within the mission's bounds.",
     ("and", "RouteOption", ("value", "withinStuckBound", True), ("value", "withinTornBound", True))),
    ("InadmissibleRoute", "A route certified to exceed a bound: P(stuck) or P(torn) above it even at the optimistic "
                          "end of the interval.",
     ("and", "RouteOption", ("or", ("value", "withinStuckBound", False), ("value", "withinTornBound", False)))),
    ("UndeterminedAtom", "A computable atom the robot's evaluation could not decide at its confidence level.",
     ("and", "ProjectedAtom", ("value", "verdict", "undetermined"))),
    ("AdmissibleSqueeze", "A squeeze force whose bruise risk under the belief stays within its bound.",
     ("and", "SqueezeForceOption", ("value", "withinBruiseBound", True))),
    ("AdmissibleGrip", "A grip force whose bruise risk under the belief is certified within its bound (the twist "
                       "and lift torque limits rest on the largest one).",
     ("and", "GripForceOption", ("value", "withinGripBruiseBound", True))),
    ("NovelFruit", "A fruit the robot believes more likely than not to lie beyond what it has handled.",
     ("and", "FruitBelief", ("value", "beyondExperience", True))),
    ("ApplicableCommitment", "A commitment whose stage range covers the believed stage of this fruit.",
     ("and", "Commitment", ("value", "coversBelievedStage", True))),
    ("PieceToScrape", "A pitted piece with seed coat seen in the cavity and scraping passes left.",
     ("and", "AvocadoPiece", ("value", "seedCoatVisible", True), ("value", "scrapePassesLeft", True))),
    ("PieceToWithhold", "A piece with seed coat still seen after the last scraping pass.",
     ("and", "AvocadoPiece", ("value", "seedCoatVisible", True), ("value", "scrapePassesLeft", False))),
    ("AskWorthyVariable", "A request variable whose values lead to different plans.",
     ("and", "RequestVariable", ("value", "changesPlan", True))),
    ("BruisedPiece", "A piece the robot knows to be bruised.", ("and", "AvocadoPiece", ("value", "bruised", True))),
    ("SeedHoldingPiece", "A piece that still holds the seed.", ("and", "AvocadoPiece", ("value", "containsSeed", True))),
]


def tbox(g: Graph) -> Graph:
    for c, sup, com in CLASSES:
        g.add((AVO[c], RDF.type, OWL.Class)), g.add((AVO[c], RDFS.subClassOf, AVO[sup]))
        g.add((AVO[c], RDFS.comment, Literal(com)))
    for p, dom, rng in DATA:
        g.add((AVO[p], RDF.type, OWL.DatatypeProperty)), g.add((AVO[p], RDFS.domain, AVO[dom]))
        g.add((AVO[p], RDFS.range, rng))

    def expr(e):
        if isinstance(e, str):
            return AVO[e]
        if e[0] == "value":
            r = BNode()
            g.add((r, RDF.type, OWL.Restriction)), g.add((r, OWL.onProperty, AVO[e[1]]))
            g.add((r, OWL.hasValue, Literal(e[2], datatype=XSD.string) if isinstance(e[2], str) else Literal(e[2])))
            return r
        n = BNode()
        g.add((n, RDF.type, OWL.Class))
        Collection(g, (lst := BNode()), [expr(x) for x in e[1:]])
        g.add((n, OWL.intersectionOf if e[0] == "and" else OWL.unionOf, lst))
        return n

    for name, com, e in DEFINED:
        g.add((AVO[name], RDF.type, OWL.Class)), g.add((AVO[name], RDFS.comment, Literal(com)))
        g.add((AVO[name], RDFS.subClassOf, AVO["DecisionEntity"] if name != "ApplicableCommitment" else
               AVO["Commitment"]))
        g.add((AVO[name], OWL.equivalentClass, expr(e)))
    return g


def abox(g: Graph, d: dict) -> Graph:
    """``d``: the 'decisions' section of the lab's structure (cram/avocado_designators.py: facts())."""
    def ind(i, cls, label):
        g.add((LIVE[i], RDF.type, AVO[cls])), g.add((LIVE[i], AVO.label_text, Literal(label)))
        g.add((LIVE[i], RDFS.label, Literal(label)))
        return LIVE[i]

    def lit(s, p, v, dt):
        if v is not None:
            g.add((s, AVO[p], Literal(v, datatype=dt)))

    B, I, Dd, S = XSD.boolean, XSD.integer, XSD.double, XSD.string
    opt = lambda v: None if v is None else bool(v)     # noqa: E731 - None = undetermined: asserted as nothing
    for r in d.get("routes", []):
        n = ind(f"route_{r['name']}", "RouteOption", f"route: {r['name']}")
        lit(n, "routeName", r["name"], S), lit(n, "routeRank", int(r["rank"]), I)
        num = lambda v: None if v is None else float(v)   # noqa: E731 - not yet evaluated (demand-driven, §10)
        lit(n, "pTorn", num(r["torn"]), Dd), lit(n, "pStuck", num(r["stuck"]), Dd)
        lit(n, "withinStuckBound", opt(r["stuck_ok"]), B), lit(n, "withinTornBound", opt(r["torn_ok"]), B)
    for f in d.get("grips", []):
        n = ind(f"grip_{f['instrument']}_{f['F']:g}N".replace(".", "_"), "GripForceOption",
                f"grip {f['instrument']} {f['F']:g} N")
        lit(n, "gripForceN", float(f["F"]), Dd), lit(n, "gripInstrument", f["instrument"], S)
        lit(n, "pGripBruise", None if f["p"] is None else float(f["p"]), Dd)
        lit(n, "withinGripBruiseBound", opt(f["ok"]), B)
    for f in d.get("forces", []):
        n = ind(f"squeeze_{f['F']:g}N".replace(".", "_"), "SqueezeForceOption", f"squeeze {f['F']:g} N")
        lit(n, "forceN", float(f["F"]), Dd), lit(n, "pBruise", None if f["p"] is None else float(f["p"]), Dd)
        lit(n, "withinBruiseBound", opt(f["ok"]), B)
    if d.get("belief"):
        b = d["belief"]
        n = ind("fruit_belief", "FruitBelief", f"believed stage {b['stage']:.2f}")
        lit(n, "believedStage", float(b["stage"]), Dd), lit(n, "pBeyondExperience", float(b["p_beyond"]), Dd)
        lit(n, "beyondExperience", opt(b["beyond"]), B)
    for j, c in enumerate(d.get("commitments", [])):
        n = LIVE[f"commitment_{j}"]                       # the scenario's commitment individuals (live_kb.py)
        g.add((n, RDF.type, AVO["Commitment"])), g.add((n, AVO.label_text, Literal(c.get("action", "commitment"))))
        lit(n, "coversBelievedStage", opt(c["covers"]), B)
        lit(n, "commitmentAction", c.get("action"), S), lit(n, "commitmentReason", c.get("why"), S)
        lit(n, "stageLow", c.get("lo"), Dd), lit(n, "stageHigh", c.get("hi"), Dd)
    for p in d.get("pieces", []):
        n = ind(f"piece_{p['tag']}", "AvocadoPiece", p["tag"])
        lit(n, "pieceTag", p["tag"], S), lit(n, "pieceKind", p["kind"], S)
        for key, prop in (("seed", "containsSeed"), ("coat_seen", "seedCoatVisible"), ("passes_left", "scrapePassesLeft"),
                          ("bruised", "bruised")):
            if p.get(key) is not None:
                lit(n, prop, bool(p[key]), B)
    for j, a in enumerate(d.get("atoms", [])):          # krr.ProjectedAtom.as_dict(), every verdict incl. undetermined
        n = ind(f"atom_{a['predicate']}_{a['subject']}", "ProjectedAtom",
                f"{a['predicate']}({a['subject']}): {a['verdict']}")
        for prop, key, dt in (("atomPredicate", "predicate", S), ("atomSubject", "subject", S), ("verdict", "verdict", S),
                              ("atomEstimate", "estimate", Dd), ("atomLower", "lo", Dd), ("atomUpper", "hi", Dd),
                              ("atomBound", "bound", Dd), ("atomDraws", "n", I), ("atomLevel", "alpha", Dd),
                              ("atomLooks", "looks", I), ("atomKind", "kind", S), ("beliefVersion", "belief_version", S),
                              ("undeterminedReason", "reason", S), ("atomDrawsNeeded", "n_needed", I)):
            lit(n, prop, None if a.get(key) == "" else a.get(key), dt)   # no reason for a definite atom
    for v in d.get("request", []):
        n = ind(f"request_{v['name']}", "RequestVariable", f"request: {v['name']}")
        lit(n, "variableName", v["name"], S), lit(n, "changesPlan", bool(v["changes"]), B)
    return g
