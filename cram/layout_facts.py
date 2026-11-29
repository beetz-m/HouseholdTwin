"""Layout facts for the scene-arrangement knowledge base (stage 1 of the layout optimisation, workbench
scene_principles.optimisation): per template variant and GARMI design, the items with their role, zone, footprint,
height, support and using hand; measured reach of each pick point; gaps between items; sight lines from the head camera
and what occludes them; the order of heights outwards (heuristic P12). Writes data/layout_facts.json, which the
ontology's knowledge-base generator reads (it never recomputes geometry).

Inputs: cram/scene_templates.py (positions), data/garmi_reach_bws.json (reach, collision avoidance on; right arm from
above is the only valid map so far), data/garmi_camera_pose.json (camera at the working stance). Heights and footprints
of the small items are DESIGN values of the template (ILLUSTRATIVE where marked).

Variants: CT1 as designed, plus two ABLATIONS that each drop one heuristic, so the knowledge base has violations to
classify: CT1-noP11 (the earlier 0.34 x 0.24 m board, long side in depth) and CT1-noP12 (tool-changer stations moved
in front, beside the board).

    python3 cram/layout_facts.py
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_templates as ST  # noqa: E402

ROOT = HERE.parent
REACH = json.loads((ROOT / "data/garmi_reach_bws.json").read_text())
CAM = json.loads((ROOT / "data/garmi_camera_pose.json").read_text())
TOP = REACH["counter_top"]
cam_xyz = next(iter(CAM["cameras"].values()))["xyz"]
CAMERA = (cam_xyz[0], cam_xyz[1], cam_xyz[2] - TOP)          # height above the counter
WORK = tuple(REACH["board"])
SIGHT_MARGIN = 0.005                                         # an item occludes when it rises 5 mm above the line
BOARD_BUDGET = dict(  # P11 space budget (DERIVED from the twin's models; workbench scene_principles P11)
    across_min_m=0.45, depth_min_m=0.30, hold_and_cut_across_m=0.25, quarters_area_m=[0.175, 0.15],
    seed_place_m=[0.04, 0.04], planner_margin_m=0.015, status="DERIVED (estimates, not measured)")
GAP_MIN = 0.05                                               # P4: gap between objects (planner margin, workbench)

# kind, role, footprint (rect (dx, dy) or circle r), height of the top above its support's top, status
ITEM = {
    "board": ("CuttingBoard", "WorkSurface", None, None, "DESIGN"),
    "avocado": ("Avocado", "Ingredient", ("circle", 0.0325), 0.065, "SOURCED (instance avocado_4, lying)"),
    "seed_drop": ("SeedPlace", "ResultPlace", ("circle", 0.02), 0.04, "ILLUSTRATIVE (seed diameter)"),
    "knife_holder": ("ToolHolder", "ToolHome", None, None, "DESIGN"),
    "spoon_holder": ("ToolHolder", "ToolHome", None, None, "DESIGN"),
    "knife": ("Knife", "Tool", ("rect", 0.03, 0.24), 0.02, "ILLUSTRATIVE (handle height)"),
    "spoon": ("Spoon", "Tool", ("rect", 0.04, 0.18), 0.02, "ILLUSTRATIVE"),
    "plate": ("Plate", "ServingPlace", None, 0.015, "DESIGN"),
    "half_aside": ("AvocadoHalf", "StagedResult", ("rect", 0.09, 0.07), 0.05, "ILLUSTRATIVE"),
    "lemon": ("Lemon", "Ingredient", ("circle", 0.03), 0.06, "SOURCED-VERIFY (lemon diameter ~6 cm)"),
}
SUPPORT = {"avocado": "board", "seed_drop": "board", "knife": "knife_holder", "spoon": "spoon_holder"}
STATION_TOP = 0.17          # post + slot + coupled-tool height (P12 text; ILLUSTRATIVE until the station is modelled)
HAND_FOR = {  # design -> item -> hand that uses it (P6); the holding hand is the left one in every design
    "hybrid": dict(avocado="left", knife="right", spoon="right", seed_drop="right", plate="right", half_aside="left",
                   lemon="right", probe="right", gripper="right"),
    "toolchanger": dict(avocado="left", knife="right", spoon="right", seed_drop="right", plate="right",
                        half_aside="left", lemon="right", probe="right", gripper="right", finray="left"),
    "hands": dict(avocado="left", knife="right", spoon="right", seed_drop="right", plate="right", half_aside="left",
                  lemon="right"),
}


def variants():
    base = copy.deepcopy(ST.TEMPLATES["CT1_dual_arm_prep"])
    no11 = copy.deepcopy(base)
    no11["board"]["size"] = (0.34, 0.24, 0.04)
    no12 = copy.deepcopy(base)
    for d in no12["overlays"].values():
        for t, (z, dx, dy) in list(d.items()):
            d[t] = ("tool_zone_right" if dy < 0 else "staging_left", -0.08, (-0.30 if dy < 0 else 0.30)
                    + (0.0 if t != "gripper" else -0.10))
    return {"CT1": (base, "as designed"), "CT1-noP11": (no11, "ablation: the earlier small board (0.34 x 0.24 m, long "
            "side in depth)"), "CT1-noP12": (no12, "ablation: tool-changer stations in front beside the board")}


def footprint(name, t, places, slots):
    """(kind, centre x, y, params) in world x/y"""
    if name == "board":
        d, w, _ = t["board"]["size"]
        return ("rect", WORK[0], WORK[1], (d, w))
    if name.endswith("_holder"):
        x, y, _ = places[name]
        hs = t["holder"]["size"]
        return ("rect", x, y, (hs[0], hs[1]))
    if name == "plate":
        x, y, _ = places[name]
        return ("circle", x, y, (t["plate"]["radius"],))
    if name in slots:
        x, y = slots[name]
        p = t["station"]["post"]
        return ("rect", x, y, (p[0], p[1]))
    if name == "avocado":
        return ("circle", WORK[0], WORK[1], (ITEM[name][2][1],))
    x, y, _ = places[name]
    f = ITEM[name][2]
    return ("circle", x, y, (f[1],)) if f[0] == "circle" else ("rect", x, y, (f[1], f[2]))


def inside(fp, x, y):
    k, cx, cy, p = fp
    if k == "circle":
        return math.hypot(x - cx, y - cy) <= p[0]
    return abs(x - cx) <= p[0] / 2 and abs(y - cy) <= p[1] / 2


def gap(a, b):
    """smallest distance between two footprints (rect/circle), 0 if they overlap (negative: overlap depth, approx)"""
    def rect_box(f):
        k, cx, cy, p = f
        return (cx - p[0] / 2, cx + p[0] / 2, cy - p[1] / 2, cy + p[1] / 2) if k == "rect" else None
    if a[0] == "circle" and b[0] == "circle":
        return math.hypot(a[1] - b[1], a[2] - b[2]) - a[3][0] - b[3][0]
    if a[0] == "circle":
        a, b = b, a
    x0, x1, y0, y1 = rect_box(a)
    if b[0] == "circle":
        dx = max(x0 - b[1], 0, b[1] - x1)
        dy = max(y0 - b[2], 0, b[2] - y1)
        return math.hypot(dx, dy) - b[3][0]
    u0, u1, v0, v1 = rect_box(b)
    dx = max(u0 - x1, x0 - u1)
    dy = max(v0 - y1, y0 - v1)
    return math.hypot(max(dx, 0), max(dy, 0)) if (dx > 0 or dy > 0) else max(dx, dy)


_GEN_REACH = None


def reach(arm, x, y):
    """one reach model for the facts and the scene generator (cram/scene_generator.Reach: the counter-height sweep's
    map of the chosen lift, the full-counter map outside its grid)"""
    global _GEN_REACH
    if os.environ.get("FACTS_REACH", "generator") == "generator":
        if _GEN_REACH is None:
            import scene_generator as SG
            _GEN_REACH = SG.Reach(TOP)
        import scene_generator as SG
        st, shift = _GEN_REACH.status(arm, x, y), 0.0
        if st != "reachable":                  # natural full-body motion: a base step along the counter counts only
            for sh in SG.BASE_SHIFTS:          # if it makes the item reachable (the generator's rule)
                if sh != 0.0 and _GEN_REACH.status(arm, x, y - sh) == "reachable":
                    st, shift = "reachable", sh
                    break
        return dict(status={"reachable": "reachable", "unreachable": "not reachable",
                            "unknown": "outside the measured grid"}[st], grid_point=None, base_shift_m=shift,
                    measured=f"SIMULATION (planner, collision avoidance on; map {_GEN_REACH.tag}, the full-counter map "
                             f"outside its grid; shared with cram/scene_generator.py)")
    pts = [p for p in REACH["points"] if p["arm"] == arm and p["orient"] == "from above"]
    best = min(pts, key=lambda p: math.hypot(p["x"] - x, p["y"] - y))
    d = math.hypot(best["x"] - x, best["y"] - y)
    if d > 0.075:
        return dict(status="outside the measured grid", grid_point=None)
    return dict(status="reachable" if best["ok"] else "not reachable", grid_point=[best["x"], best["y"]],
                grid_distance_m=round(d, 3), measured="SIMULATION (Giskard, collision avoidance on, grid 0.1 m, "
                "nearest grid point)")


def build(name, t, design):
    L = ST.layout.__wrapped__(t, design) if hasattr(ST.layout, "__wrapped__") else None
    wx, wy = WORK
    places = {k: (wx + dx, wy + dy, h) for k, (_, dx, dy, h, _) in t["places"].items()}
    slots = {k: (wx + dx, wy + dy) for k, (_, dx, dy) in t["overlays"].get(design, {}).items()}
    zone_of = {k: z for k, (z, *_rest) in t["places"].items()}
    zone_of.update({k: z for k, (z, _, _) in t["overlays"].get(design, {}).items()})
    zone_of["avocado"] = "work_place"
    names = ["board", "avocado"] + [k for k in t["places"] if k != "board"] + list(slots)
    items = {}
    for n in names:
        fp = footprint(n, t, places, slots)
        if n in slots:
            kind, role, h, status = f"{n.capitalize()}Module", "ToolChangerStation", STATION_TOP, "ILLUSTRATIVE"
            sup = None
        else:
            kind, role, _, h, status = ITEM[n]
            if n == "board":
                h = t["board"]["size"][2]
            elif n.endswith("_holder"):
                h = t["holder"]["size"][2]
            sup = SUPPORT.get(n)
        base = items[sup]["top_m"] if sup else 0.0
        top = round(base + h, 3)
        it = dict(kind=kind, role=role, zone=zone_of.get(n), footprint=dict(shape=fp[0], x=round(fp[1], 3),
                  y=round(fp[2], 3), size=[round(v, 3) for v in fp[3]]), top_m=top, rests_on=sup,
                  hand=HAND_FOR[design].get(n), status=status,
                  distance_from_work_place_m=round(math.hypot(fp[1] - wx, fp[2] - wy), 3))
        if it["hand"]:
            it["reach"] = {"right": reach("right", fp[1], fp[2]), "left": reach("left", fp[1], fp[2])}
        items[n] = it
    fps = {n: footprint(n, t, places, slots) for n in names}
    return relations(name, design, names, items, fps, wx, wy)


PERCEIVE = {}
_pf = ROOT / "data/capability/perceive_mid.json"          # the facts' stance: counter 0.90 m, lift MID
if _pf.is_file():
    PERCEIVE = {(round(v["x"], 3), round(v["y"], 3), round(v["z"], 3)): v
                for v in json.loads(_pf.read_text())["voxels"]}


STEP_BACK_MAX = 0.15        # P2 with natural base motion: the robot may step back this far to look (scene generator)


def head_view(x, y, top_m):
    """the perceivability map at the item's top (in the field of some head pose, not hidden by the robot's own body),
    from the working stance or after the smallest step back (0.05 m steps up to STEP_BACK_MAX: the map read at x + s)"""
    if not PERCEIVE:
        return None
    first = None
    for sb in (0.0, 0.05, 0.10, 0.15):
        v = _head_view_at(x + sb, y, top_m)
        first = first or v
        if v.get("in_view") and not v.get("self_occluded"):
            return dict(v, step_back_m=sb)
    return dict(first, step_back_m=None)


def _head_view_at(x, y, top_m):
    z = TOP + max(top_m, 0.02)
    k = min(PERCEIVE, key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2 + 4 * (q[2] - z) ** 2)
    if abs(k[0] - x) > 0.026 or abs(k[1] - y) > 0.026:
        return dict(in_view=None, self_occluded=None, examine=None, inspect=None, note="outside the map")
    v = PERCEIVE[k]
    return dict(in_view="pan" in v, self_occluded=bool(v.get("self_occluded")), examine=bool(v.get("examine")),
                inspect=bool(v.get("inspect")), voxel=list(k))


def relations(name, design, names, items, fps, wx, wy):
    # gaps between items that do not rest on one another
    gaps = []
    for a, b in itertools.combinations(names, 2):
        if items[a]["rests_on"] == b or items[b]["rests_on"] == a or "board" in (a, b) and (
                items[a]["rests_on"] == "board" or items[b]["rests_on"] == "board"):
            continue
        g = gap(fps[a], fps[b])
        gaps.append(dict(a=a, b=b, gap_m=round(g, 3), below_margin=g < GAP_MIN - 1e-6))
    # sight lines from the camera to each item's top centre
    sight = []
    for n in names:
        tx, ty, tz = fps[n][1], fps[n][2], items[n]["top_m"]
        occ = []
        for o in names:
            if o == n or items[n]["rests_on"] == o or items[o]["rests_on"] == n:
                continue
            for i in range(1, 200):
                s = i / 200
                x, y = CAMERA[0] + s * (tx - CAMERA[0]), CAMERA[1] + s * (ty - CAMERA[1])
                z = CAMERA[2] + s * (tz - CAMERA[2])
                if inside(fps[o], x, y) and items[o]["top_m"] > z + SIGHT_MARGIN:
                    occ.append(o)
                    break
        hv = head_view(tx, ty, tz)
        by_robot = bool(hv and hv.get("step_back_m") is None and hv.get("in_view") is not None)
        sight.append(dict(target=n, occluded_by=occ, visible=not occ and not by_robot, head_view=hv,
                          hidden_by_robot=by_robot,
                          depression_deg=round(math.degrees(math.atan2(CAMERA[2] - tz, math.hypot(tx - CAMERA[0],
                                                                                                  ty - CAMERA[1]))), 1)))
    # P12: a taller item nearer the work place than a lower one in the same direction (left / right / back)
    def side(n):
        dy = fps[n][2] - wy
        return "left" if dy > 0.25 else "right" if dy < -0.25 else "centre"
    order = []
    for a, b in itertools.permutations([n for n in names if n != "board" and items[n]["rests_on"] != "board"], 2):
        A, B = items[a], items[b]
        if side(a) == side(b) and A["distance_from_work_place_m"] + 0.05 < B["distance_from_work_place_m"] and \
                A["top_m"] > B["top_m"] + 0.03 and not items[b]["rests_on"] == a:
            order.append(dict(taller_inner=a, lower_outer=b, side=side(a)))
    return dict(variant=name, design=design, items=items, gaps=gaps, sight_lines=sight, height_order_violations=order)


out = dict(generated_by="cram/layout_facts.py (edit the generator)", camera_above_counter=CAMERA,
           camera_status=CAM["status"], counter_top=TOP, work_place=WORK, gap_min_m=GAP_MIN,
           reach_source="data/garmi_reach_bws.json", variants={}, layouts=[])
for vname, (t, desc) in variants().items():
    d_, w_, _ = t["board"]["size"]
    out["variants"][vname] = dict(description=desc, board_size=t["board"]["size"], board_zones=t["board"]["zones"],
                                  board_budget=dict(BOARD_BUDGET, across_ok=w_ >= BOARD_BUDGET["across_min_m"],
                                                    depth_ok=d_ >= BOARD_BUDGET["depth_min_m"],
                                                    long_side_across=w_ >= d_))
    for design in ("hybrid", "toolchanger", "hands"):
        out["layouts"].append(build(vname, t, design))
ROLE_MAP = {"Container": "ServingPlace", "WastePlace": "ResultPlace", "Supply": "Ingredient"}


def build_generated(path):
    """a layout made by cram/scene_generator.py (same counter and stance as the facts), as facts of a variant
    GEN-<tasks>: zones derived from the position relative to its board (DERIVED), the planner's reach as for CT1"""
    G = json.loads(path.read_text())
    if "counter" not in G or "items" not in G:          # scene checks and scenario results live beside the layouts
        return None, None
    if abs(G["counter"]["top"] - TOP) > 1e-6 or G["working_height"]["lift"] != "MID":
        return None, None
    b = G["items"]["board"]
    wx, wy = b["x"], b["y"]
    items, fps = {}, {}
    for n, it in G["items"].items():
        fp = (it["shape"], it["x"], it["y"], tuple(it["size"]))
        dx, dy = it["x"] - wx, it["y"] - wy
        zone = ("work_place" if n == "board" or it.get("rests_on") == "board" else "tool_zone_right" if dy < -0.25
                else "staging_left" if dy > 0.25 else "supply_back" if dx > 0.18 else "free_front" if dx < -0.16
                else "work_place")
        hand = it["hand"] if it["hand"] in ("left", "right") else None
        e = dict(kind=it["kind"], role=ROLE_MAP.get(it["role"], it["role"]), zone=zone,
                 footprint=dict(shape=fp[0], x=fp[1], y=fp[2], size=list(fp[3])), top_m=it["top_m"],
                 rests_on=it.get("rests_on"), hand=hand, status="DESIGN (generated; zone DERIVED)",
                 distance_from_work_place_m=round(math.hypot(dx, dy), 3))
        if hand:
            e["reach"] = {"right": reach("right", fp[1], fp[2]), "left": reach("left", fp[1], fp[2])}
        items[n], fps[n] = e, fp
    names = list(items)
    vname = "GEN-" + "+".join(G["tasks"])
    L = relations(vname, G["design"], names, items, fps, wx, wy)
    L["generated_from"] = str(path.relative_to(ROOT))
    d_, w_ = b["size"]
    var = dict(description=f"generated by cram/scene_generator.py for {', '.join(G['tasks'])}",
               board_size=(d_, w_, 0.04), board_zones=ST.TEMPLATES["CT1_dual_arm_prep"]["board"]["zones"],
               board_budget=dict(BOARD_BUDGET, across_ok=w_ >= BOARD_BUDGET["across_min_m"],
                                 depth_ok=d_ >= BOARD_BUDGET["depth_min_m"], long_side_across=w_ >= d_))
    return vname, (var, L)


for f in sorted((ROOT / "data/scenes").glob("*.json")):
    if f.stem.endswith("_check"):
        continue
    vname, r = build_generated(f)
    if r:
        out["variants"].setdefault(vname, r[0])
        out["layouts"].append(r[1])
out["zones"] = ST.ZONES
(ROOT / "data/layout_facts.json").write_text(json.dumps(out, indent=1))
for L in out["layouts"]:
    unreach = [n for n, i in L["items"].items() if i.get("reach", {}).get("right", {}).get("status") not in
               (None, "reachable") and i["hand"] == "right"]
    print(f"{L['variant']:10s} {L['design']:11s} items {len(L['items']):2d}  gaps<5cm "
          f"{sum(g['below_margin'] for g in L['gaps']):2d}  occluded {sum(not s['visible'] for s in L['sight_lines'])}"
          f"  P12 violations {len(L['height_order_violations'])}  right-hand items out of reach {unreach}")
