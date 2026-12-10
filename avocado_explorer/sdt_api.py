"""The explorer's SDT tab: the avocado's semantic digital twin explained level by level (docs/AVOCADO_SDT_LEVEL.md).

Two kinds of content, labelled on the page:
- KNOWLEDGE: the explorer's own facts (the knowledge base, the template's configurations and changes, keyed by the
  same IRIs the KnowRob answers use, so the 3D goals state(C) and animate(T) draw them);
- COMPUTED: curves and probabilities computed live by the twin's modules (food/avocado_materials.py, the register),
  never a copy of a law.

    layers()                 the SDT's levels: module, what it is for, register status mix
    automaton()              the scene-graph template as a hybrid automaton, collapsed to preparation modes
    laws(consts, limit)      material functions and seed release over ripeness, strength and energy view
    export(out)              writes sdt_layers.json, sdt_automaton.json, sdt_laws.json beside the page (static copy)

Status: SIMULATION.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cram"))
CHANGES = ROOT / "assets/food/avocado_4/sgt/changes.json"
WEB_CHANGES = HERE / "build/web/changes.json"

LAYERS = [
    ("register", "Parameter register", "food/params.py", "every number with its status and source; one draw is one fruit"),
    ("anatomy", "Anatomy and parts", "food/avocado.py", "14 tissues on a 1 mm label field; the part tree from skin to embryo"),
    ("usd", "USD part graph", "food/usd_partgraph.py", "every part a prim with SDT identity; belief and truth layers"),
    ("schema", "Discrete schema", "food/schema.py", "attributes, states and actions plans and queries talk about"),
    ("materials", "Material functions", "food/avocado_materials.py", "stiffness, flesh strength and toughness, the interface's softening"),
    ("laws", "Process laws", "food/avocado_process.py", "cut, twist, quarter, spoon, bruise, grasp: what each action does"),
    ("template", "Hybrid automaton", "food/avocado_sgt.py", "modes, flows, guards and resets a simulator runs"),
    ("render", "Rendering", "scripts/*_abs_render.py", "expected images for analysis by synthesis (Mitsuba, Cycles, Isaac)"),
    ("perception", "Perception atoms", "food/avocado_colour.py", "ripeness from colour, seed coat, torn cavity: three-valued"),
    ("belief", "Belief", "food/avocado_belief.py", "4000 candidate fruit, 16 observation models, the release form"),
    ("node", "SDT node in CRAM", "cram/avocado_sdt.py", "competence questions, imagination, monitoring, route atoms"),
    ("emulation", "Emulation", "food/avocado_emulation.py", "a hidden fruit and the belief, every action's branch predicted"),
]
EDGES = [("register", "anatomy"), ("anatomy", "usd"), ("register", "materials"), ("materials", "laws"),
         ("usd", "template"), ("laws", "template"), ("usd", "render"), ("render", "perception"),
         ("perception", "belief"), ("laws", "belief"), ("belief", "node"), ("template", "emulation"),
         ("node", "emulation"), ("schema", "template")]


def layers():
    from food import params as PR
    st = collections.Counter(v[2] for v in PR.AVOCADO.values())
    return dict(layers=[dict(id=i, name=n, module=m, role=r) for i, n, m, r in LAYERS], edges=EDGES,
                register=dict(entries=len(PR.AVOCADO), status=dict(st)), label="KNOWLEDGE")


# ---------------------------------------------------------------------------------------------- the hybrid automaton
def _mode(cfg):
    P = collections.Counter(f.split("(")[0] for f in cfg["fluents"])
    if P["Quartered"]:
        geo = f"quarters, {P['Lifted']} lifted"
    elif P["Apart"]:
        geo = "halves"
    elif P["PartlyScored"]:
        geo = "partly scored"
    elif P["Scored"]:
        geo = "scored"
    else:
        geo = "whole"
    food = [p for p in cfg["pieces"] if p["name"] != "Seed"]
    pe = P["Peeled"]
    peel = "none" if pe == 0 else ("all" if pe >= len(food) else "some")
    return dict(geometry=geo, sliced=P["Sliced"], seed="in" if P["SeedIn"] else "out", peeled=peel,
                torn=P["TornFlesh"] > 0, testa=P["TestaIn"] > 0)


def _mode_key(m):
    return f"{m['geometry']}|{m['sliced']}|{m['seed']}|{m['peeled']}"


def _mode_label(m):
    parts = [m["geometry"]]
    if m["sliced"]:
        parts.append(f"{m['sliced']} half sliced" if m["sliced"] == 1 else f"{m['sliced']} halves sliced")
    parts.append("seed " + m["seed"])
    if m["peeled"] != "none":
        parts.append(f"peeled: {m['peeled']}")
    return ", ".join(parts)


def automaton():
    from food import avocado_sgt as T
    ch = json.loads(CHANGES.read_text())
    web = json.loads(WEB_CHANGES.read_text()) if WEB_CHANGES.exists() else dict(configs={}, changes={})
    iri_of_cfg = {v["key"]: k for k, v in web["configs"].items()}
    iri_of_chg = {v["id"]: k for k, v in web["changes"].items()}
    cfgs = ch["configurations"]
    modes, members = {}, collections.defaultdict(list)
    for key, c in cfgs.items():
        m = _mode(c)
        k = _mode_key(m)
        members[k].append(key)
        modes.setdefault(k, dict(id=k, label=_mode_label(m), **{x: m[x] for x in ("geometry", "sliced", "seed", "peeled")},
                                 n_torn=0, n_testa=0))
        modes[k]["n_torn"] += m["torn"]
        modes[k]["n_testa"] += m["testa"]
    start = _mode_key(_mode(cfgs[ch["initial"]]))
    edges = {}
    for c in ch["changes"]:
        a, b = _mode_key(_mode(cfgs[c["frm"]])), _mode_key(_mode(cfgs[c["to"]]))
        e = edges.setdefault((a, b, c["token"]), dict(frm=a, to=b, token=c["token"], mode=T.TOKENS.get(c["token"], {}).get("mode", "?"),
                                                    law=T.TOKENS.get(c["token"], {}).get("law", ""), branches=collections.Counter(),
                                                    changes=[], bonds=[]))
        e["branches"][c["branch"]] += 1
        if len(e["changes"]) < 12:
            e["changes"].append(dict(iri=iri_of_chg.get(c["id"]), id=c["id"], branch=c["branch"],
                                     created=c["created"], removed=c["removed"], broken=c["broken"]))
        for bn in c["broken"]:
            bond = next((x for x in cfgs[c["frm"]]["bonds"] if x["name"] == bn), None)
            if bond:
                e["bonds"].append((bond["kind"], bond["torque_cap_Nm"], bond["force_cap_N"]))
    # depth from the start (breadth first over the collapsed graph)
    depth, frontier = {start: 0}, [start]
    out = collections.defaultdict(set)
    for (a, b, _t) in edges:
        if a != b:
            out[a].add(b)
    while frontier:
        nxt = []
        for a in frontier:
            for b in out[a]:
                if b not in depth:
                    depth[b] = depth[a] + 1
                    nxt.append(b)
        frontier = nxt
    nodes = []
    for k, m in modes.items():
        rep = members[k][0]
        pieces = cfgs[rep]["pieces"]
        nodes.append(dict(m, depth=depth.get(k, 0), n=len(members[k]),
                          configs=[dict(key=x, iri=iri_of_cfg.get(x)) for x in members[k][:40]],
                          flow=dict(pieces=len(pieces), mass_g=round(sum(p["mass_g"] for p in pieces), 1),
                                    servable=sum(1 for p in pieces if p.get("intent", {}).get("servable")),
                                    bonds=len(cfgs[rep]["bonds"]))))
    E = []
    for e in edges.values():
        caps = collections.defaultdict(list)
        for kind, tq, fc in e["bonds"]:
            caps[kind].append(tq)
        E.append(dict(frm=e["frm"], to=e["to"], token=e["token"], mode=e["mode"], law=e["law"],
                      branches=dict(e["branches"]), n=sum(e["branches"].values()), changes=e["changes"],
                      bonds={k: dict(n=len(v), torque_cap_Nm=[round(min(v), 3), round(max(v), 3)]) for k, v in caps.items()},
                      loop=e["frm"] == e["to"]))
    return dict(instance=ch["instance"], start=start, nodes=sorted(nodes, key=lambda n: (n["depth"], n["label"])),
                edges=E, totals=dict(configurations=len(cfgs), changes=len(ch["changes"]), modes=len(nodes)),
                label="KNOWLEDGE (scene-graph template, changes.json)")


# --------------------------------------------------------------------------------------------- laws and release
def laws(consts=None, limit=1.0, n=600):
    from food import avocado_belief as AB
    from food import avocado_materials as MAT
    import avocado_sdt_view as SV
    consts = {k: float(v) for k, v in (consts or {}).items() if k in SV.EDITABLE + ["interface_toughness_unripe",
                                                                                      "interface_toughness_ripe",
                                                                                      "crack_deflection_ratio"]}
    S = SV.S_GRID
    cur = SV.curves(consts)
    h = 0.0147                                                      # the register fruit's median flesh layer (m)
    gsi = MAT.interface_toughness(S, 1.0, consts)
    gf = MAT.flesh_toughness(S)
    cur.update(energy_tau_si_kPa=(MAT.energy_strength(S, gsi, h) / 1e3).tolist(),
               energy_tau_f_kPa=(MAT.energy_strength(S, gf, h) / 1e3).tolist(),
               G_si_J_m2=gsi.tolist(), G_f_J_m2=gf.tolist(), E_MPa=np.asarray(MAT.E(S), float).tolist())
    P = AB.AvocadoBelief.prior(n=n, seed=3).particles
    A, r = AB.seed_half_interface(P)
    rng = np.random.default_rng(0)
    U_si = np.exp(MAT.SIGMA_SI * rng.normal(size=n))
    U_f = np.exp(MAT.SIGMA_F * rng.normal(size=n))
    hh = AB.layer_thickness(P)
    out = {}
    for form in ("strength", "energy"):
        rows = dict(clean=[], torn=[], stuck=[], T_median=[])
        for st in S[::2]:
            along, tau = MAT.crack_vec(np.full(n, st), U_si, U_f, np.full(n, form == "energy"), "twist", hh, consts or None)
            T = tau * A * r
            stuck = T > limit
            rows["clean"].append(float(np.mean(~stuck & along)))
            rows["torn"].append(float(np.mean(~stuck & ~along)))
            rows["stuck"].append(float(np.mean(stuck)))
            rows["T_median"].append(float(np.median(T)))
        out[form] = rows
    return dict(curves=cur, release=dict(stage=S[::2].tolist(), limit_Nm=limit, n_fruit=n, **out),
                constants=SV.constants(consts), label="COMPUTED (food/avocado_materials.py)")


def export(out=HERE / "build/web"):
    out.mkdir(parents=True, exist_ok=True)
    (out / "sdt_layers.json").write_text(json.dumps(layers()))
    (out / "sdt_automaton.json").write_text(json.dumps(automaton(), default=float))
    (out / "sdt_laws.json").write_text(json.dumps(laws(), default=float))
    return out


if __name__ == "__main__":
    o = export()
    a = json.loads((o / "sdt_automaton.json").read_text())
    print(f"sdt: {a['totals']} -> {o}")
