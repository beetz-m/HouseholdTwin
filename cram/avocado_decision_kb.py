"""The decision vocabulary of the avocado preparation in the knowledge base (plan W2/W3): what the robot's designator
resolution asks KnowRob, and the definitions from which KnowRob infers the answers.

The robot's services compute facts (mental simulation: route probabilities; the belief: the bruise risk of a force,
the belief mass beyond its experience; perception: seed coat visible) and assert them with the comparison against
their bound as booleans (the knowledge layer has no numeric facets). The DECISIONS are DL definitions over these
facts, classified by krrood, and the designators are resolved by KnowRob entity queries over the defined classes:

  AdmissibleRoute       = RouteOption and withinStuckBound value true and withinTornBound value true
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
    ("FruitBelief", "DecisionEntity", "The robot's belief about the fruit at decision time."),
    ("AvocadoPiece", "DecisionEntity", "A piece of the fruit in the kitchen now (whole, half, quarter, slice, seed)."),
    ("RequestVariable", "DecisionEntity", "An open variable of the person's request."),
]
DATA = [  # (property, domain, range)
    ("routeName", "RouteOption", XSD.string), ("routeRank", "RouteOption", XSD.integer),
    ("pTorn", "RouteOption", XSD.double), ("pStuck", "RouteOption", XSD.double),
    ("withinStuckBound", "RouteOption", XSD.boolean), ("withinTornBound", "RouteOption", XSD.boolean),
    ("forceN", "SqueezeForceOption", XSD.double), ("pBruise", "SqueezeForceOption", XSD.double),
    ("withinBruiseBound", "SqueezeForceOption", XSD.boolean),
    ("believedStage", "FruitBelief", XSD.double), ("pBeyondExperience", "FruitBelief", XSD.double),
    ("beyondExperience", "FruitBelief", XSD.boolean), ("coversBelievedStage", "Commitment", XSD.boolean),
    ("pieceTag", "AvocadoPiece", XSD.string), ("pieceKind", "AvocadoPiece", XSD.string),
    ("containsSeed", "AvocadoPiece", XSD.boolean), ("seedCoatVisible", "AvocadoPiece", XSD.boolean),
    ("scrapePassesLeft", "AvocadoPiece", XSD.boolean), ("bruised", "AvocadoPiece", XSD.boolean),
    ("variableName", "RequestVariable", XSD.string), ("changesPlan", "RequestVariable", XSD.boolean),
]
DEFINED = [
    ("AdmissibleRoute", "A route whose imagined P(stuck) and P(torn) stay within the mission's bounds.",
     ("and", "RouteOption", ("value", "withinStuckBound", True), ("value", "withinTornBound", True))),
    ("AdmissibleSqueeze", "A squeeze force whose bruise risk under the belief stays within its bound.",
     ("and", "SqueezeForceOption", ("value", "withinBruiseBound", True))),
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
            g.add((r, OWL.hasValue, Literal(e[2])))
            return r
        n = BNode()
        g.add((n, RDF.type, OWL.Class))
        Collection(g, (lst := BNode()), [expr(x) for x in e[1:]])
        g.add((n, OWL.intersectionOf, lst))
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
    for r in d.get("routes", []):
        n = ind(f"route_{r['name']}", "RouteOption", f"route: {r['name']}")
        lit(n, "routeName", r["name"], S), lit(n, "routeRank", int(r["rank"]), I)
        lit(n, "pTorn", float(r["torn"]), Dd), lit(n, "pStuck", float(r["stuck"]), Dd)
        lit(n, "withinStuckBound", bool(r["stuck_ok"]), B), lit(n, "withinTornBound", bool(r["torn_ok"]), B)
    for f in d.get("forces", []):
        n = ind(f"squeeze_{f['F']:g}N".replace(".", "_"), "SqueezeForceOption", f"squeeze {f['F']:g} N")
        lit(n, "forceN", float(f["F"]), Dd), lit(n, "pBruise", float(f["p"]), Dd)
        lit(n, "withinBruiseBound", bool(f["ok"]), B)
    if d.get("belief"):
        b = d["belief"]
        n = ind("fruit_belief", "FruitBelief", f"believed stage {b['stage']:.2f}")
        lit(n, "believedStage", float(b["stage"]), Dd), lit(n, "pBeyondExperience", float(b["p_beyond"]), Dd)
        lit(n, "beyondExperience", bool(b["beyond"]), B)
    for j, c in enumerate(d.get("commitments", [])):
        n = LIVE[f"commitment_{j}"]                       # the scenario's commitment individuals (live_kb.py)
        g.add((n, RDF.type, AVO["Commitment"])), g.add((n, AVO.label_text, Literal(c.get("action", "commitment"))))
        lit(n, "coversBelievedStage", bool(c["covers"]), B)
        lit(n, "commitmentAction", c.get("action"), S), lit(n, "commitmentReason", c.get("why"), S)
        lit(n, "stageLow", c.get("lo"), Dd), lit(n, "stageHigh", c.get("hi"), Dd)
    for p in d.get("pieces", []):
        n = ind(f"piece_{p['tag']}", "AvocadoPiece", p["tag"])
        lit(n, "pieceTag", p["tag"], S), lit(n, "pieceKind", p["kind"], S)
        for key, prop in (("seed", "containsSeed"), ("coat_seen", "seedCoatVisible"), ("passes_left", "scrapePassesLeft"),
                          ("bruised", "bruised")):
            if p.get(key) is not None:
                lit(n, prop, bool(p[key]), B)
    for v in d.get("request", []):
        n = ind(f"request_{v['name']}", "RequestVariable", f"request: {v['name']}")
        lit(n, "variableName", v["name"], S), lit(n, "changesPlan", bool(v["changes"]), B)
    return g
