"""
How manipulation actions change the avocado's structure, in the knowledge base: what build_kb.py adds from the
scene-graph template (food/avocado_sgt.py; package assets/food/<instance>/sgt/changes.json, written by
scripts/build_avocado_sgt.py, --changes-only for this file alone).

  PieceConfiguration   a configuration of pieces and bonds the L3 action axioms can reach (the template's state with
                       the damage fluents set aside); its fluents, whether it is the start
  ConfiguredPiece      a rigid body of a configuration: its meshes (the explorer's piece meshes, "<piece>/<tissue>"), its
                       mass, edible mass, whether it may be served, the fruit parts it holds
  InterfaceBond        a bond holding two pieces of a configuration together (a breakable fixed joint in the simulator):
                       its kind (the force-dynamics module's bond classes), its torque and force capacity, the step
                       that breaks it
  StructuralChange     what one action with one outcome branch does to the structure: from and to configuration, the
                       pieces it creates, removes, keeps and reshapes, the bonds it breaks and forms, the material it
                       discards (the peel)
  PieceDerivation      a new piece's share of an old piece's material (shared mass over the twin's anatomical label
                       field): the lineage that says a slice was cut from a half

The visualization goals for these (avokb.py): state(C) draws configuration C, animate(T) plays change T (the pieces of
the old configuration move into the new one, what is removed fades, broken bonds flash), highlight(X, Role) colours X by
its role in a change (created, kept, reshaped, removed, broken, remnant, food).

Nothing here renames anything of build_kb.py or prep_kb.py; every class and property is new (PitQuarter is the step
the template added on 2026-12-04: the seed is levered out of the last quarter).
"""
from __future__ import annotations

import json
from pathlib import Path

from rdflib import RDF, RDFS, Literal
from rdflib.namespace import XSD

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHANGES = ROOT / "assets/food/avocado_4/sgt/changes.json"
DUL_SIT = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Situation"
DUL_OBJ = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#PhysicalObject"
DUL_EVENT = "http://www.ontologydesignpatterns.org/ont/dul/DUL.owl#Event"

CLASSES = [
    ("PieceConfiguration", DUL_SIT, "A configuration of pieces and bonds the action axioms can reach: what lies on the "
     "board and what still holds together, damage set aside.", "food/avocado_sgt.py configuration"),
    ("ConfiguredPiece", DUL_OBJ, "A rigid body of a configuration (a piece of the scene graph).",
     "food/avocado_sgt.py build_state"),
    ("InterfaceBond", DUL_SIT, "Two pieces of a configuration held together at an interface (the seed and the flesh, "
     "an uncut bridge); a breakable fixed joint in the simulator.", "food/avocado_sgt.py bond_capacity"),
    ("StructuralChange", DUL_EVENT, "What one step with one outcome does to the structure: the configuration before "
     "and after, the pieces created, removed, kept and reshaped, the bonds broken and formed.",
     "scripts/build_avocado_sgt.py structural_changes"),
    ("PieceDerivation", "StructureEntity", "A new piece's share of an old piece's material (shared mass over the "
     "fruit's anatomical label field).", "scripts/build_avocado_sgt.py structural_changes"),
    ("PitQuarter", "RemoveSeed", "Lever the seed out of the last quarter, which came off the seed with the seed in it "
     "(added 2026-12-04: without it the quartering route serves the seed).", "food/avocado_vignette.py pit_quarter"),
]
DISJOINT = [["PieceConfiguration", "ConfiguredPiece", "InterfaceBond", "StructuralChange", "PieceDerivation"]]

OBJECT_PROPERTIES = [   # (property, domain, range, characteristics, inverse, superproperty, comment)
    ("hasConfiguredPiece", "PieceConfiguration", "ConfiguredPiece", [], "isConfiguredPieceOf", None,
     "A body of the configuration (declared complete)."),
    ("hasBond", "PieceConfiguration", "InterfaceBond", [], "isBondOf", None, "A bond of the configuration (declared complete)."),
    ("bondJoins", "InterfaceBond", "ConfiguredPiece", [], "isJoinedBy", None, "One of the two pieces the bond holds together."),
    ("brokenByStep", "InterfaceBond", "PreparationStep", [], "breaksBondOf", None, "The step whose load breaks the bond."),
    ("holdsPart", "ConfiguredPiece", "FruitPart", [], "isHeldBy", None, "A part of the fruit the piece holds (declared complete)."),
    ("changeFrom", "StructuralChange", "PieceConfiguration", ["functional"], "isLeftByChange", None, "The configuration the change starts from."),
    ("changeTo", "StructuralChange", "PieceConfiguration", ["functional"], "isReachedBy", None, ""),
    ("byStep", "StructuralChange", "PreparationStep", ["functional"], "causesChange", None,
     "The step that makes the change (a step's changes are declared complete)."),
    ("createsPiece", "StructuralChange", "ConfiguredPiece", [], None, None, "A piece that exists after the change, not before."),
    ("removesPiece", "StructuralChange", "ConfiguredPiece", [], None, None, "A piece that exists before the change, not after."),
    ("keepsPiece", "StructuralChange", "ConfiguredPiece", [], None, None, "A piece the change leaves as it was."),
    ("reshapesPiece", "StructuralChange", "ConfiguredPiece", [], None, None,
     "A piece that stays but gains or loses material (seed-coat sheets left in the cavity, torn flesh on the seed)."),
    ("breaksBond", "StructuralChange", "InterfaceBond", [], None, None, "A bond of the old configuration the change breaks."),
    ("formsBond", "StructuralChange", "InterfaceBond", [], None, None, "A bond of the new configuration the change makes."),
    ("hasDerivation", "StructuralChange", "PieceDerivation", [], "isDerivationOf", None, ""),
    ("derivedPiece", "PieceDerivation", "ConfiguredPiece", ["functional"], None, None, "The new piece."),
    ("sourcePiece", "PieceDerivation", "ConfiguredPiece", ["functional"], None, None, "The old piece it takes material from."),
]
DATA_PROPERTIES = [   # (property, domain, range)
    ("configKey", "PieceConfiguration", XSD.string), ("configFluent", "PieceConfiguration", XSD.string),
    ("isStartConfiguration", "PieceConfiguration", XSD.boolean), ("pieceCount", "PieceConfiguration", XSD.integer),
    ("peeledCount", "PieceConfiguration", XSD.integer),
    ("pieceName", "ConfiguredPiece", XSD.string), ("configMesh", "ConfiguredPiece", XSD.string),
    ("massGrams", "ConfiguredPiece", XSD.double), ("edibleGrams", "ConfiguredPiece", XSD.double),
    ("mayBeServed", "ConfiguredPiece", XSD.boolean), ("pieceRole", "ConfiguredPiece", XSD.string),
    ("bondKind", "InterfaceBond", XSD.string), ("torqueCapacityNm", "InterfaceBond", XSD.double),
    ("forceCapacityN", "InterfaceBond", XSD.double),
    ("outcomeBranch", "StructuralChange", XSD.string), ("stepArgument", "StructuralChange", XSD.string),
    ("discardedGrams", "StructuralChange", XSD.double), ("changeId", "StructuralChange", XSD.string),
    ("sharedGrams", "PieceDerivation", XSD.double),
    ("changeCount", "PreparationStep", XSD.integer),
]
STEP_OF = {"CutRoundSeed": "cut_round_seed", "TwistApart": "twist_apart", "RemoveSeed": "remove_seed",
           "PeelSeedCoat": "peel_seed_coat", "QuarterRoundSeed": "quarter_cut", "LiftQuarter": "lift_quarter",
           "SlicePiece": "slice_piece", "PeelSkin": "peel_skin", "PitQuarter": "pit_quarter",
           "SqueezeTest": "squeeze_test"}
GROUP_PART = {"skin": "exocarp", "flesh": "mesocarp", "endocarp": "endocarp", "testa": "seed_coat", "seed_core": "seed"}
PHRASE = [("Whole(Avocado)", "whole"), ("PartlyScored(Avocado)", "partly scored"), ("Scored(Avocado)", "scored"),
          ("Apart(HalfA,HalfB)", "halves apart"), ("TornFlesh(HalfB)", "half b torn"), ("SeedIn(HalfA)", "seed in half a"),
          ("SeedOut(HalfA)", "pitted"), ("TestaIn(Cavity)", "coat sheets in the cavity"),
          ("PartlyQuartered(Avocado)", "partly quartered"), ("Quartered(Avocado)", "quartered"),
          ("SeedIn(Q4)", "seed in quarter 4"), ("SeedOut(Q4)", "quarter 4 pitted"),
          ("Sliced(HalfA)", "half a sliced"), ("Sliced(HalfB)", "half b sliced")]


def data():
    return json.loads(CHANGES.read_text()) if CHANGES.exists() else None


def config_label(fluents) -> str:
    f = set(fluents)
    words = [w for k, w in PHRASE if k in f]
    if "Whole(Avocado)" in f and ("Scored(Avocado)" in f or "PartlyScored(Avocado)" in f or "Quartered(Avocado)" in f):
        words.remove("whole")
    lifted = sorted(x[8:10] for x in f if x.startswith("Lifted("))
    if lifted:
        words.append(("quarters " + ", ".join(q[1] for q in lifted) + " lifted") if len(lifted) < 4 else "quarters lifted")
    peeled = sorted(x[7:9] for x in f if x.startswith("Peeled(Q"))
    if peeled:
        words.append("quarters " + ", ".join(q[1] for q in peeled) + " peeled")
    for h in ("A", "B"):                     # slices are named by their half (HalfA_Slice1 .. HalfB_Slice4)
        js = sorted(x.split("_Slice")[1][0] for x in f if x.startswith(f"Peeled(Half{h}_Slice"))
        if js:
            words.append(f"half {h.lower()} slices " + ", ".join(js) + " peeled")
    return ", ".join(words) or "whole"


def ids(ch):
    """stable individual names: configurations cfg01.. (the start first, then by piece count and key), changes by
    their order in the file"""
    keys = sorted(ch["configurations"], key=lambda k: (k != ch["initial"], len(ch["configurations"][k]["pieces"]), k))
    return {k: f"cfg{i + 1:02d}" for i, k in enumerate(keys)}


def add_abox(A, INST, AVO):
    ch = data()
    if ch is None:
        return dict(configurations=0, changes=0, note=f"{CHANGES} missing: run scripts/build_avocado_sgt.py --changes-only")
    cid = ids(ch)

    def ind(name, cls, label=None, comment=None):
        s = INST[name]
        A.add((s, RDF.type, AVO[cls]))
        A.add((s, RDFS.label, Literal(label or name.replace("_", " "))))
        if comment:
            A.add((s, RDFS.comment, Literal(comment)))
        return s

    pq = ind("pit_quarter", "PitQuarter", label="pit the last quarter",
             comment="Lever the seed out of the last quarter (it came off the seed with the seed in it).")
    A.add((pq, AVO.stepIndex, Literal(11, datatype=XSD.integer)))
    for part in ("seed", "endocarp", "flesh_inner"):
        A.add((pq, AVO.actsOn, INST[part]))
    A.add((pq, AVO.usesInstrument, INST.spoon))
    piece_iri, bond_iri = {}, {}
    for key, cfg in ch["configurations"].items():
        c = ind(cid[key], "PieceConfiguration", label=config_label(cfg["fluents"]))
        A.add((c, AVO.configKey, Literal(key)))
        A.add((c, AVO.isStartConfiguration, Literal(key == ch["initial"])))
        A.add((c, AVO.pieceCount, Literal(len(cfg["pieces"]), datatype=XSD.integer)))
        A.add((c, AVO.peeledCount, Literal(sum(1 for f in cfg["fluents"] if f.startswith("Peeled(")), datatype=XSD.integer)))
        for f in cfg["fluents"]:
            A.add((c, AVO.configFluent, Literal(f)))
        for p in cfg["pieces"]:
            s = ind(f"{cid[key]}_{p['name']}", "ConfiguredPiece", label=p["name"],
                    comment=f"{p['name']} in the configuration '{config_label(cfg['fluents'])}'")
            piece_iri[(key, p["name"])] = s
            A.add((c, AVO.hasConfiguredPiece, s))
            A.add((s, AVO.pieceName, Literal(p["name"])))
            A.add((s, AVO.massGrams, Literal(round(p["mass_g"], 2), datatype=XSD.double)))
            A.add((s, AVO.edibleGrams, Literal(round(p["intent"]["edible_g"], 2), datatype=XSD.double)))
            A.add((s, AVO.mayBeServed, Literal(bool(p["intent"]["servable"]))))
            A.add((s, AVO.pieceRole, Literal(p["intent"]["role"])))
            for mp, parts in p["meshes"]:
                for part in parts:
                    A.add((s, AVO.configMesh, Literal(f"{mp}/{part}")))
            for g, grams in p["tissue_g"].items():
                if grams > 0.05:
                    A.add((s, AVO.holdsPart, INST[GROUP_PART[g]]))
        for b in cfg["bonds"]:
            s = ind(f"{cid[key]}_bond_{b['name']}", "InterfaceBond", label=f"{b['a']}–{b['b']}",
                    comment=f"{b['kind']} between {b['a']} and {b['b']}; broken by {b['breaks_by']}")
            bond_iri[(key, b["name"])] = s
            A.add((c, AVO.hasBond, s))
            A.add((s, AVO.bondKind, Literal(b["kind"])))
            A.add((s, AVO.torqueCapacityNm, Literal(round(b["torque_cap_Nm"], 4), datatype=XSD.double)))
            A.add((s, AVO.forceCapacityN, Literal(round(b["force_cap_N"], 3), datatype=XSD.double)))
            A.add((s, AVO.brokenByStep, INST[STEP_OF[b["breaks_by"]]]))
            for n in (b["a"], b["b"]):
                A.add((s, AVO.bondJoins, piece_iri[(key, n)]))
    for chg in ch["changes"]:
        arg = " ".join(f"{k}={v}" for k, v in sorted(chg["args"].items()))
        s = ind(chg["id"], "StructuralChange",
                label=f"{chg['token']}{(' ' + arg) if arg else ''} → {chg['branch']}",
                comment=f"{config_label(ch['configurations'][chg['frm']]['fluents'])} → "
                        f"{config_label(ch['configurations'][chg['to']]['fluents'])}")
        A.add((s, AVO.changeId, Literal(chg["id"])))
        A.add((s, AVO.changeFrom, INST[cid[chg["frm"]]])), A.add((s, AVO.changeTo, INST[cid[chg["to"]]]))
        A.add((s, AVO.byStep, INST[STEP_OF[chg["token"]]]))
        A.add((s, AVO.outcomeBranch, Literal(chg["branch"])))
        if arg:
            A.add((s, AVO.stepArgument, Literal(arg)))
        A.add((s, AVO.discardedGrams, Literal(chg["discarded_g"], datatype=XSD.double)))
        for n in chg["created"]:
            A.add((s, AVO.createsPiece, piece_iri[(chg["to"], n)]))
        for n in chg["kept"]:
            A.add((s, AVO.keepsPiece, piece_iri[(chg["to"], n)]))
        for n in chg["reshaped"]:
            A.add((s, AVO.reshapesPiece, piece_iri[(chg["to"], n)]))
        for n in chg["removed"]:
            A.add((s, AVO.removesPiece, piece_iri[(chg["frm"], n)]))
        for n in chg["broken"]:
            A.add((s, AVO.breaksBond, bond_iri[(chg["frm"], n)]))
        for n in chg["formed"]:
            A.add((s, AVO.formsBond, bond_iri[(chg["to"], n)]))
        for i, d in enumerate(chg["lineage"]):
            if d["piece"] in chg["kept"]:
                continue                                   # a kept piece derives from itself: no lineage to state
            dv = ind(f"{chg['id']}_d{i + 1}", "PieceDerivation", label=f"{d['piece']} from {d['from_piece']}")
            A.add((s, AVO.hasDerivation, dv))
            A.add((dv, AVO.derivedPiece, piece_iri[(chg["to"], d["piece"])]))
            A.add((dv, AVO.sourcePiece, piece_iri[(chg["frm"], d["from_piece"])]))
            A.add((dv, AVO.sharedGrams, Literal(d["shared_g"], datatype=XSD.double)))
    # how many structural changes each step makes (a count, so a question can ask for steps with none without a
    # negation over an unbound variable, which krrood refuses)
    counts = {}
    for chg in ch["changes"]:
        counts[STEP_OF[chg["token"]]] = counts.get(STEP_OF[chg["token"]], 0) + 1
    for step in set(STEP_OF.values()):                     # not scoop: the template has no scooping (unknown, not 0)
        A.add((INST[step], AVO.changeCount, Literal(counts.get(step, 0), datatype=XSD.integer)))
    write_web(ch, cid, INST)
    return dict(configurations=len(ch["configurations"]), changes=len(ch["changes"]))


def add_closure(A, complete, INST, AVO):
    """Declared complete: a configuration's pieces and bonds, a piece's parts, a change's effects, a step's changes."""
    for c in A.subjects(RDF.type, AVO.PieceConfiguration):
        complete(c, AVO.hasConfiguredPiece, list(A.objects(c, AVO.hasConfiguredPiece)))
        complete(c, AVO.hasBond, list(A.objects(c, AVO.hasBond)))
    for p in A.subjects(RDF.type, AVO.ConfiguredPiece):
        complete(p, AVO.holdsPart, list(A.objects(p, AVO.holdsPart)))
    for s in A.subjects(RDF.type, AVO.StructuralChange):
        for prop in ("createsPiece", "removesPiece", "keepsPiece", "reshapesPiece", "breaksBond", "formsBond"):
            complete(s, AVO[prop], list(A.objects(s, AVO[prop])))
    steps = {s for c in ("SqueezeTest", "CutRoundSeed", "TwistApart", "RemoveSeed", "PeelSeedCoat", "Scoop", "QuarterCut",
                         "LiftQuarter", "SliceInSkin", "PeelSkin", "PitQuarter") for s in A.subjects(RDF.type, AVO[c])}
    for s in steps:
        complete(s, AVO.causesChange, list(A.subjects(AVO.byStep, s)))
    pq = INST.pit_quarter                                  # the new step's relations, as build_kb declares its steps'
    complete(pq, AVO.actsOn, list(A.objects(pq, AVO.actsOn)))
    complete(pq, AVO.usesInstrument, list(A.objects(pq, AVO.usesInstrument)))


def write_web(ch, cid, INST):
    """build/web/changes.json: what the page draws for state(C) and animate(T), keyed by the individuals' IRIs."""
    out = dict(configs={}, changes={})
    for key, cfg in ch["configurations"].items():
        out["configs"][str(INST[cid[key]])] = dict(key=key, label=config_label(cfg["fluents"]), pieces=[
            dict(name=p["name"], meshes=[f"{mp}/{part}" for mp, parts in p["meshes"] for part in parts], dir=p["dir"],
                 servable=p["intent"]["servable"]) for p in cfg["pieces"]],
            bonds=[dict(name=b["name"], a=b["a"], b=b["b"], kind=b["kind"]) for b in cfg["bonds"]])
    for chg in ch["changes"]:
        out["changes"][str(INST[chg["id"]])] = dict(
            id=chg["id"], frm=str(INST[cid[chg["frm"]]]), to=str(INST[cid[chg["to"]]]), token=chg["token"],
            branch=chg["branch"], created=chg["created"], removed=chg["removed"], kept=chg["kept"],
            reshaped=chg["reshaped"], broken=chg["broken"], formed=chg["formed"],
            parent={d["piece"]: max((x for x in chg["lineage"] if x["piece"] == d["piece"]),
                                    key=lambda x: x["shared_g"])["from_piece"] for d in chg["lineage"]})
    (HERE / "build/web").mkdir(parents=True, exist_ok=True)
    (HERE / "build/web/changes.json").write_text(json.dumps(out))
    import sdt_api                                       # the SDT tab's recorded copy follows the same changes.json
    sdt_api.export(HERE / "build/web")
