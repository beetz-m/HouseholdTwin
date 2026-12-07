"""Entities, lineage and mass of the avocado's pieces, read off the scene-graph template (SDT core plan, phase 1).

The template (food/avocado_sgt.py) has rigid BODIES held by breakable BONDS; the L3 axioms have ENTITIES (EC3b: the
fruit, its halves, quarters, slices). The abstraction that relates them (docs/ABSTRACTION_LEDGER.md, A-entity):

    an entity is a connected component of the bond graph over the bodies

so a scored fruit (two halves and the seed, bonded) is one entity, the avocado; after a clean twist the half still
bonded to the seed is one entity and the other half another; unlifted quarters held by the seed are the remainder;
the last lifted quarter carries the seed. Material is the template's 1 mm label grid: every body is a voxel region,
an entity the union of its bodies' voxels.

    entities(inst, G, S)                 the entities of fluent state S: name, bodies, voxel mask, mass
    transition(inst, G, S, S2, token)    what one step did: created / ended / persisting entities, lineage
                                         (derivedFrom = the earlier entity sharing most of the new entity's voxels),
                                         masses before and after, material removed by group, and the checks
                                         EC28 (material owned), EC29 (an entity ends only by division), EC30 (parent
                                         existed), EC31 (mass conserved up to the declared removal of the token)
    l3_names(ents)                       the entity names the L3 rule would give (for the agreement check)

Declared removals (the only way material may leave the entities): PeelSkin removes skin, PeelSeedCoat removes seed coat
(testa). Everything else must be conserved voxel for voxel.
"""
from __future__ import annotations

import numpy as np

from food import avocado_sgt as T

REMOVES = {"PeelSkin": {"skin"}, "PeelSeedCoat": {"testa"}}

# Read and write sets of the template's update rules (food/avocado_sgt.apply), over the TemplateState cells besides the
# L3 fluents (which every rule writes through its branch's add and remove sets). Every rule also reads the hidden
# fruit (the register draw and the stage). Declared here, checked on every simulated step (a write outside the set is
# a frame violation, EC33); the read sets define the cones of influence for transfer (meta-theorem T3).
RULES = {
    "SqueezeTest": dict(reads=set(), writes=set()),
    "CutRoundSeed": dict(reads=set(), writes={"covered_deg"}),
    "QuarterRoundSeed": dict(reads=set(), writes={"covered2_deg"}),
    "TwistApart": dict(reads={"covered_deg"}, writes={"torn_chunks"}),
    "RemoveSeed": dict(reads=set(), writes={"testa_remnant"}),
    "PeelSeedCoat": dict(reads={"testa_remnant"}, writes={"testa_remnant"}),
    "LiftQuarter": dict(reads={"covered_deg", "covered2_deg"}, writes=set()),
    "PitQuarter": dict(reads=set(), writes=set()),
    "SlicePiece": dict(reads={"torn_chunks"}, writes=set()),
    "PeelSkin": dict(reads=set(), writes=set()),
}
CELLS = ("covered_deg", "covered2_deg", "torn_chunks", "testa_remnant")

# EC7 (a piece is acted on only while it exists) needs every action's patient. Actions on a named piece carry it in
# their arguments; the others act on a piece implied by the action: the fruit (squeeze, cuts, twist, and the first three
# quarter lifts, which act on the remainder; the fourth acts on Q4) or the seed-holding half. Found missing 2026-12-07 by fault injection
# (tools/fault_injection.py, F1): the chronicle evaluator checked EC7 only for steps with a piece argument.
IMPLICIT_PATIENT = {"SqueezeTest": "Avocado", "Waiting": "Avocado", "CutRoundSeed": "Avocado",
                    "QuarterRoundSeed": "Avocado", "TwistApart": "Avocado", "LiftQuarter": "Avocado",
                    "RemoveSeed": "HalfA"}


def patients(token, at, S=frozenset()):
    """The pieces an action token acts on in state S (EC7). PeelSeedCoat acts on the cavity's host: TestaIn(Cavity)
    names a place, not a piece; the cavity is in HalfA until HalfA is sliced, then in HalfA's slices (the template's
    slice regions carry the seed coat; ledger A-cavity-host)."""
    if token == "PeelSeedCoat":
        return [f"HalfA_Slice{j}" for j in range(1, 5)] if "Sliced(HalfA)" in S else ["HalfA"]
    if token == "PitQuarter":
        return [f"Q{at['k']}"]
    if token == "LiftQuarter" and at.get("k") == 4:       # the third lift divided the remainder into Q3 and Q4 (EC3b)
        return ["Q4"]
    if at.get("piece"):
        return [at["piece"]]
    return [IMPLICIT_PATIENT[token]] if token in IMPLICIT_PATIENT else []


def frame_check(ts, new, token):
    """The TemplateState cells a step changed, and those outside the token's declared write set."""
    changed = {c for c in CELLS if getattr(ts, c) != getattr(new, c)}
    return changed, changed - RULES[token]["writes"]


def _components(names, bonds):
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, _ in bonds:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    comps = {}
    for n in names:
        comps.setdefault(find(n), []).append(n)
    return [sorted(c) for c in comps.values()]


def _entity_name(bodies):
    """The L3 name of a component (see the module docstring)."""
    flesh = [b for b in bodies if b != "Seed"]
    if not flesh:
        return "Seed"
    if len(flesh) == 1:
        return flesh[0]
    if all(b.startswith("Q") for b in flesh) or set(flesh) == {"HalfA", "HalfB"}:
        return "Avocado"                     # bonded halves or bonded unlifted quarters: the fruit (remainder)
    return "+".join(flesh)                   # unexpected: reported by the agreement check


def entities(inst, G, S):
    pieces, bonds = T.configuration(S, inst)
    masks = {p.name: T.region_mask(G, inst, p.region) for p in pieces}
    w = G["rho"] * G["dv"] * 1e3              # g per voxel
    out = []
    for comp in _components([p.name for p in pieces], bonds):
        m = np.zeros(len(w), bool)
        for b in comp:
            m |= masks[b]
        out.append(dict(name=_entity_name(comp), bodies=comp, mask=m, mass_g=float(w[m].sum())))
    return out


def l3_names(ents):
    """Entity names as L3 counts them (slices by their half; the seed is not an L3 piece)."""
    return {e["name"] for e in ents if e["name"] != "Seed"}


def _key(e):
    return (e["name"], tuple(e["bodies"]))


def transition(inst, G, S, S2, token):
    before, after = entities(inst, G, S), entities(inst, G, S2)
    w = G["rho"] * G["dv"] * 1e3
    ub = np.zeros(len(w), bool)
    ua = np.zeros(len(w), bool)
    for e in before:
        ub |= e["mask"]
    for e in after:
        ua |= e["mask"]
    removed = ub & ~ua
    created_mat = ua & ~ub
    removed_by_group = {g: float(w[removed & (G["group"] == g)].sum()) for g in np.unique(G["group"][removed])}
    kb = {_key(e): e for e in before}
    ka = {_key(e): e for e in after}
    persisting = [k for k in ka if k in kb and np.array_equal(ka[k]["mask"], kb[k]["mask"])]
    changed_same_name = [k for k in ka if k in kb and k not in persisting]
    created = [k for k in ka if k not in kb]
    ended = [k for k in kb if k not in ka]
    lineage = {}
    for k in created + changed_same_name:
        m = ka[k]["mask"]
        ov = [(int((m & kb[j]["mask"]).sum()), j) for j in kb]
        n, j = max(ov) if ov else (0, None)
        lineage["/".join(k[1])] = dict(entity=k[0], derived_from=None if j is None or n == 0 else j[0],
                                       parent_bodies=None if j is None else list(j[1]), shared_voxels=n)
    # EC29: every ended entity's material went to entities derived from it, or was removed as declared
    ended_ok = []
    for k in ended:
        m = kb[k]["mask"]
        heirs = [ka[c]["mask"] for c in created + changed_same_name
                 if lineage["/".join(ka[c]["bodies"])]["derived_from"] == k[0]]
        covered = np.zeros(len(w), bool)
        for h in heirs:
            covered |= h
        ended_ok.append(bool(np.all(covered[m] | removed[m])))
    allowed = REMOVES.get(token, set())
    bad_removal = {g: v for g, v in removed_by_group.items() if g not in allowed and v > 0}
    mb, ma = float(w[ub].sum()), float(w[ua].sum())
    return dict(
        token=token, before=sorted(e["name"] for e in before), after=sorted(e["name"] for e in after),
        created=[k[0] for k in created], ended=[k[0] for k in ended], lineage=lineage,
        mass_before_g=mb, mass_after_g=ma, removed_g=removed_by_group,
        EC28_owned=not created_mat.any() and not bad_removal,
        EC29_division=all(ended_ok),
        EC30_parent_existed=all(v["derived_from"] is not None for v in lineage.values()),
        EC31_mass=abs(mb - ma - sum(removed_by_group.values())) < 1e-6 and not bad_removal,
        undeclared_removal_g=bad_removal)
