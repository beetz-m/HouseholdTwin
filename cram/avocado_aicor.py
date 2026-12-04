"""The avocado meal preparation in the AICOR framework, drawn in the manipmap graphical language.

AICOR's scientific object is the robot-world manipulation system RWMS = ME ⇄ [B ⇄ W]: a manipulation executive coupled
to a body-world system. It is assessed against a manipulation problem (MP), which is not part of it. Claims are entries
"[ME] solves [MP] on [BWS]" with a status (proven, corroborated, undecided, conjecture, refuted) and their evidence;
an episode is one bounded run, which can witness or refute, never establish a class-level claim on its own.
(Definitions: ~/ResearchSpace/foundation/okf/aicor/L1-okf-knowledge-base/bundle/concepts/robot-world-manipulation-
system.md, body-world-system.md, manipulation-executive.md, digital-body-world-system.md, manipulation-problem-class.md,
manipulation-episode.md, competence-claim.md.)

For the avocado this module states, from the twin's own code where it can:
  rwms()      the RWMS: the executive (avocado agent + CRAM plans, with its control program and operating-system
              services mapped to the code), the BWS (PR2 with knife, spoon and board ⋈ a Hass avocado in the kitchen,
              with the couplings per phase) and the digital BWS it uses (the SDT, the process model, expected
              observations, recordings)
  problems()  the meal "guacamole now" as a composition of six manipulation problems, one per phase. Their lanes are
              the mission's goal and guard bounds of cram/avocado_agent.py (achieve P >= bound, prevent P <= bound;
              hard = safety, bound 0). Lanes the mission does not bound (scored all round, blade in the cut plane,
              the ripeness decision) are realization-level: enforced by the plan, labelled as such.
  entries()   the registered avocado entries (ManipulationVRB records E7-E10, vendored in
              knowledge/aicor/avocado_entries.json) plus the model entry of the axiom audit; all layer 1 (simulation)
  account(k)  all of it plus the live episode of the lab: each lane's predicted probability against its bound
              (the decision) and, after execution, the verdict (achieved / missed / prevented / occurred)
SVG renderers draw each part in the graphical language (aicor_glyphs.py, vendored from ManipulationVRB): the scope
frame [B ⋈ W] with its coupling, achieve diamonds, maintain bars, prevent bands, executives, model boxes, statement
boxes whose line style is the claim status.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import aicor_glyphs as G  # noqa: E402
from html import escape as E  # noqa: E402

ENTRIES_FILE = ROOT / "knowledge/aicor/avocado_entries.json"
AUDIT_FILE = ROOT / "theory/results/axiom_audit.json"

# %% the robot-world manipulation system

ROBOT = __import__("os").environ.get("AVOCADO_ROBOT", "hybrid")
BODY = {   # B of [B ⋈ W] per robot variant (user decision 2026-11-28: compare GARMI variants at a single countertop)
    "pr2": ["PR2 (kinematic)", "big knife in the right gripper", "spoon on the counter", "cutting board"],
    "hybrid": ["GARMI upper body, compact omni base", "left: Fin Ray soft gripper", "right: tool changer + rack",
               "(probe, knife, spoon, gripper module)"],
    "toolchanger": ["GARMI upper body, compact omni base", "tool changers on both arms", "rack: Fin Ray module, probe,",
                    "knife, spoon, gripper module"],
    "hands": ["GARMI upper body, compact omni base", "two five-finger dexterous hands", "(Fourier 6-DoF)",
              "knife and spoon grasped"],
}
WORLD = {"pr2": ["one Hass avocado (hidden:", "ripeness, seed size,", "seed-coat side, bruise)", "IAI apartment kitchen"]}
WORLD_COUNTER = ["one Hass avocado (hidden:", "ripeness, seed size,", "seed-coat side, bruise)",
                 "one countertop: board, tools, lemon"]


def rwms():
    return dict(
        me=dict(name="Avocado executive", rows=["avocado agent + CRAM plans", "chance-constrained decisions", "over the fruit's lifetime"],
                control_program=[
                    ("task objects and missions", "cram/avocado_agent.py: Mission, Bound (goals P >= min, guards P <= max, hard = safety)"),
                    ("beliefs", "food/avocado_belief.py: particle belief over the hidden fruit (ripeness, seed, seed-coat side)"),
                    ("models and mental simulation", "cram/avocado_sdt.py: imagined avocados drawn from the belief, run through the process model"),
                    ("plans and decisions", "cram/avocado_agent.py: PlanOption, decide() (feasible under every bound, best value), plan_hold()"),
                    ("monitors and repair", "cram/avocado_sdt.py: monitor_* (expected / unexpected / surprising); goal watch, re-cut, coat peeling"),
                    ("abstention", "refuses when no plan keeps the hard safety bounds (no knife strike, gripper clear of the blade)"),
                    ("history and accountability", "audit() of every effect after the run; recordings in CRAMERA; the live axiom audit"),
                ],
                os_services=[
                    ("task management", "cram/avocado_kitchen.py: command queue, refusals, missions"),
                    ("observation to percept", "SDT monitors, squeeze stiffness, cut / twist / spoon outcomes; cram/avocado_perception.py for images"),
                    ("action-token realization", "action designators -> cram/avocado_motions.py -> Giskard motions on the "
                     + ("PR2" if ROBOT == "pr2" else "GARMI arms (base standing still); tool exchange as its own step")),
                ]),
        bws=dict(
            b=BODY.get(ROBOT, BODY["pr2"]),
            w=WORLD.get(ROBOT, WORLD_COUNTER),
            coupling="contact and cutting of blade, spoon and gripper on skin, flesh and seed; ripening and browning over time",
            boundary="task-relative: the fruit's parts and the tools in contact; the kitchen only for reach and collisions"),
        digital=dict(rows=["digital BWS: the avocado SDT", "USD part graph + belief layer", "process model (executable prediction)",
                           "expected observations, recordings"],
                     parts=[("scene graph", "CRAM world + SDT node (cram/avocado_world.py, cram/avocado_sdt.py)"),
                            ("executable prediction", "food/avocado_process.py reduced-order mechanics on imagined fruit; FEM-calibrated squeeze stiffness"),
                            ("expected observation", "the imagined distribution each monitor places the measurement in"),
                            ("traces", "CRAMERA recordings, the agent's audits, the live axiom audit")],
                     authority="the physical avocado remains the authority; here the 'physical' fruit is itself a hidden simulated instance (layer 1)"),
        assessed_against="[MP] Guacamole now (and its six phase problems)")


# %% the manipulation problems of the meal

def _mission():
    import avocado_agent as AG
    return AG, AG.mission("guacamole_now")


PHASES = [
    dict(id="mp_probe", name="Probe ripeness without bruising", designator="SqueezeTest",
         b=["PR2 gripper as a plate", "force-limited squeeze"], w=["whole Hass avocado", "flesh modulus by ripeness"],
         coupling="Hertz contact of the pads on skin and flesh; bruise above a force ratio of the penetrometer force (FEM-calibrated stiffness)",
         lanes=[("achieve", "ripeness known well enough to decide", None, "realization"), ("prevent", "bruise", "bruise", None)]),
    dict(id="mp_store", name="Keep it whole until it should be cut", designator="Waiting",
         b=["counter or fridge"], w=["whole avocado ripening", "rate x Q10 of the storage"],
         coupling="ripening and decline over time, temperature-dependent (Q10 rule)",
         lanes=[("maintain", "whole until the planned cut", None, "realization"), ("prevent", "spoiled", "spoiled", None)]),
    dict(id="mp_halve", name="Cut round the seed", designator="CutRoundSeed",
         b=["knife, flat in the cut plane", "left gripper holding the neck"], w=["whole avocado on the board", "seed of believed size"],
         coupling="blade cutting skin and flesh, stopped at the seed; holding hand beside the cut plane",
         lanes=[("achieve", "scored all round", None, "realization"), ("maintain", "blade in the cut plane", None, "realization"),
                ("prevent", "blade_near_hand", "blade_near_hand", None)]),
    dict(id="mp_separate", name="Twist the halves apart", designator="TwistApart",
         b=["both grippers on the halves", "torque-limited twist"], w=["scored avocado", "flesh adhering to the seed"],
         coupling="torsion of the scored fruit; the flesh releases at the seed or tears (ripeness-dependent)",
         lanes=[("achieve", "halves_apart", "halves_apart", None), ("achieve", "flesh_intact", "flesh_intact", None),
                ("prevent", "torn", "torn", None)]),
    dict(id="mp_pit", name="Remove the seed, clean the cavity", designator="RemoveSeed",
         b=["spoon (no knife strike)", "gripper holding the half"], w=["half with the seed", "seed coat on seed or flesh side"],
         coupling="spoon lever under the seed; the seed coat stays with the flesh when it adheres there",
         lanes=[("achieve", "seed_out", "seed_out", None), ("achieve", "cavity_clean", "cavity_clean", None),
                ("prevent", "hazard", "hazard", None), ("prevent", "gouge", "gouge", None), ("prevent", "testa_left", "testa_left", None)]),
    dict(id="mp_serve", name="Serve fresh, keep the rest", designator="Serve / keep",
         b=["plate, lemon, fridge"], w=["cut halves", "exposed flesh browning"],
         coupling="browning of the cut face, dE = k sqrt(t), slowed by lemon and cold; eating quality over the ripe window",
         lanes=[("achieve", "edible_at_service", "edible_at_service", None), ("achieve", "fresh_at_service", "fresh_at_service", None),
                ("prevent", "browned", "browned", None), ("prevent", "spoiled", "spoiled", None)]),
]


def problems():
    AG, m = _mission()
    bound = {b.effect: ("goal", b) for b in m.goals} | {b.effect: ("guard", b) for b in m.guards}
    out = []
    for ph in PHASES:
        lanes = []
        for kind, label, effect, level in ph["lanes"]:
            if effect is not None:
                _, b = bound[effect]
                text = AG.EFFECTS[effect][1]
                btxt = ("P = 0 (safety)" if b.hard else f"P ≤ {b.p:g}") if kind == "prevent" else f"P ≥ {b.p:g}"
                lanes.append(dict(k=kind, effect=effect, t=text, bound=btxt, level="mission"))
            else:
                lanes.append(dict(k=kind, effect=None, t=label, bound="by the plan", level="realization"))
        out.append(dict(ph, lanes=lanes))
    meal = dict(id="mp_meal", name=m.label, mission=m.name,
                text="make guacamole from one Hass avocado now, safely, with clean halves and fresh flesh",
                parts=[p["id"] for p in PHASES], servings=m.servings)
    return dict(meal=meal, phases=out)


# %% entries

def entries():
    data = json.loads(ENTRIES_FILE.read_text()) if ENTRIES_FILE.is_file() else dict(entries=[], lineage=[])
    out = list(data["entries"])
    if AUDIT_FILE.is_file():
        a = json.loads(AUDIT_FILE.read_text())
        bad = a["pre_violations"] + a["branch_mismatches"] + a["guard_mismatches"] + a["frame_violations"]
        out.append(dict(id="EM1", kind="model", me="process model (digital BWS)", mp="satisfy the action axioms (precondition, guarded branch, frame)",
                        scope="[[B PR2] ⋈ [W simulated Hass avocados, 5 ripeness classes]]", pred="Model of the axioms",
                        status="corroborated" if bad == 0 else "refuted",
                        evidence=f"{a['steps']} steps of {a['episodes']} episodes, {bad} violations; {a['counterexamples']} counterexamples show the relations alone do not determine outcomes",
                        premises="the abstraction alpha; the axioms of theory/axioms.py", layer2="none"))
    return dict(entries=out, lineage=data.get("lineage", []), source=data.get("source", ""))


# %% the live episode

def live(k):
    """Each lane's decision (predicted P against its bound) and verdict, from the lab's structure."""
    if k is None:
        return None
    import avocado_structure
    st = avocado_structure.structure(k)
    i = st["intention"]
    by = {g["effect"]: g for g in i["goals"]} | {r["effect"]: r for r in i["risks"]}
    lanes = {e: dict(predicted=g.get("predicted"), met=g.get("met"), audit=g.get("audit")) for e, g in by.items()}
    dec = i.get("decision") or {}
    return dict(lanes=lanes, decision=dec.get("chosen") if isinstance(dec, dict) else dec, integrity=k.integrity(),
                mission=(i.get("mission") or {}).get("label") if isinstance(i.get("mission"), dict) else i.get("mission"),
                episode=bool(k.agent and k.agent.audits))


def account(k=None):
    acc = dict(rwms=rwms(), problems=problems(), entries=entries(), live=live(k))
    acc["svg"] = dict(rwms=rwms_svg(acc["rwms"]), meal=meal_svg(acc["problems"], acc["live"]),
                      phases={p["id"]: mp_svg(p["id"], p, acc["live"]) for p in acc["problems"]["phases"]},
                      entries=entries_svg(acc["entries"]["entries"]))
    return acc


# %% drawing (manipmap graphical language)

def rwms_svg(r):
    W, H = 660, 330
    b = []
    # the executive, coupled both ways to the scoped body-world system
    b.append(G.executive(10, 70, 178, 92, r["me"]["rows"], 10.8))
    b.append(G.text(99, 58, "ME", "t", 13, "middle", 700, mono=True))
    b.append(G.rel("rw", "M186 104H236", "supports"))
    b.append(G.rel("rw", "M236 128H186", "supports"))
    b.append(G.text(211, 96, "acts", "q", 10, "middle"))
    b.append(G.text(211, 146, "observes", "q", 10, "middle"))
    # [B ⋈ W]
    bl = [ln for x in r["bws"]["b"] for ln in textwrap.wrap(x, 24)][:5]
    wl = [ln for x in r["bws"]["w"] for ln in textwrap.wrap(x, 26)][:5]
    rows = max(len(bl), len(wl))
    bh = 30 + 15 * rows
    b.append(G.scope(242, 50, 404, bh + 54, tick=9, width=1.8))
    b.append(f'<rect x="254" y="62" width="170" height="{bh}" rx="6" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.2"/>')
    b.append(G.text(264, 80, "B", "t", 13, weight=700))
    b += [G.text(278, 80 + 15 * j, ln, "t", 11.5) for j, ln in enumerate(bl)]
    b.append(f'<rect x="462" y="62" width="174" height="{bh}" rx="6" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.2"/>')
    b.append(G.text(472, 80, "W", "t", 13, weight=700))
    b += [G.text(490, 80 + 15 * j, ln, "t", 11.5) for j, ln in enumerate(wl)]
    cy = 62 + bh / 2
    b += [f'<path d="M424 {cy}H436M450 {cy}H462" stroke="var(--g-line)" stroke-width="1.2"/>', G.bowtie(443, cy, 6)]
    for j, ln in enumerate(textwrap.wrap("⋈ " + r["bws"]["coupling"], 62)[:2]):
        b.append(G.text(254, 62 + bh + 18 + 14 * j, ln, "q", 11))
    b.append(G.text(444, 40, "BWS", "t", 13, "middle", 700, mono=True))
    # the digital BWS the executive uses (model, not the system)
    my = 62 + bh + 72
    b.append(G.model(14, my, 300, 82, r["digital"]["rows"], 11.5))
    b.append(G.rel("rw", f"M99 164V{my - 2}", "uses"))
    b.append(G.text(106, (164 + my) / 2 + 4, "uses model", "q", 10))
    b.append(G.rel("rw", f"M314 {my + 30}H440V{62 + bh + 40}", "uses"))
    b.append(G.text(320, my + 24, "represents (task-relevant)", "q", 10))
    # assessed against the problem: not a part of the RWMS
    b.append(G.statement(456, my + 10, 190, 60, "plain", ["[MP] " + "Guacamole now", "assessed against,", "not part of the RWMS"], 11.5))
    b.append(f'<path d="M546 {62 + bh + 54}V{my + 8}" stroke="var(--g-line)" stroke-width="1.2" stroke-dasharray="2 3"/>')
    # the RWMS frame around ME and BWS
    b.insert(0, f'<rect x="6" y="28" width="648" height="{bh + 84}" rx="10" fill="none" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>')
    b.append(G.text(14, 20, "RWMS = ME ⇄ [B ⇄ W]", "t", 13, weight=700, mono=True))
    H = my + 96
    return G.svg("rw", W, H, "".join(b), "The avocado robot-world manipulation system")


LIVE_MARK = {"achieved": ("✓", "var(--good)"), "prevented": ("✓", "var(--good)"),
             "missed": ("✗", "var(--crit)"), "occurred": ("✗", "var(--crit)")}


def _lane_live(ln, lv):
    """(mark, colour, text) for one lane in the live episode."""
    if not lv or not ln.get("effect"):
        return None
    s = lv["lanes"].get(ln["effect"]) or {}
    pre = f"P = {s['predicted']:.2f}" if s.get("predicted") is not None else ""
    if s.get("audit") in LIVE_MARK:
        m, c = LIVE_MARK[s["audit"]]
        return m, c, f"{pre} · {s['audit']}" if pre else s["audit"]
    if s.get("predicted") is not None:
        return ("●" if s.get("met") else "○"), ("var(--good)" if s.get("met") else "var(--crit)"), f"P = {s['predicted']:.2f}"
    return None


def mp_svg(uid, mp, lv=None):
    """One scoped manipulation problem: [B ⋈ W] frame with its coupling, then the problem's lanes with their bounds
    (achieve: diamond at the end; maintain: bar; prevent: red dashed band) and, live, the decision and the verdict."""
    W = 600
    b = [G.text(12, 20, f"{mp['name']}  ·  {mp['designator']}", "t", 13.5, weight=700)]
    bl = [ln for x in mp["b"] for ln in textwrap.wrap(x, 30)][:4]
    wl = [ln for x in mp["w"] for ln in textwrap.wrap(x, 30)][:4]
    rows = max(len(bl), len(wl))
    bh = 26 + 15 * rows
    y0 = 30
    b.append(f'<rect x="22" y="{y0 + 12}" width="250" height="{bh}" rx="6" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.2"/>')
    b.append(G.text(32, y0 + 29, "B", "t", 13, weight=700))
    b += [G.text(46, y0 + 29 + 15 * j, ln, "t", 11.5) for j, ln in enumerate(bl)]
    b.append(f'<rect x="316" y="{y0 + 12}" width="262" height="{bh}" rx="6" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.2"/>')
    b.append(G.text(326, y0 + 29, "W", "t", 13, weight=700))
    b += [G.text(346, y0 + 29 + 15 * j, ln, "t", 11.5) for j, ln in enumerate(wl)]
    cy = y0 + 12 + bh / 2
    b += [f'<path d="M272 {cy}H286M302 {cy}H316" stroke="var(--g-line)" stroke-width="1.2"/>', G.bowtie(294, cy, 6)]
    yc = y0 + 12 + bh + 17
    cl = textwrap.wrap("⋈ " + mp["coupling"], 82)[:2]
    b += [G.text(22, yc + 14 * j, ln, "q", 11) for j, ln in enumerate(cl)]
    y1 = yc + 14 * len(cl)
    b.insert(1, G.scope(8, y0, W - 16, y1 - y0, tick=8, width=1.6))
    b.append(G.rel(uid, f"M300 {y1}V{y1 + 14}", "supports"))
    y2 = y1 + 16
    lanes = mp["lanes"]
    h2 = 34 + 22 * len(lanes) + 22
    b.append(G.scope(8, y2, W - 16, h2, tick=8, width=1.6))
    b.append(G.text(22, y2 + 22, "[MP]", "t", 12.5, weight=700, mono=True))
    if lv:
        b.append(G.text(W - 22, y2 + 22, "live: decision · verdict", "q", 10, "end"))
    xa, L = 378, 120
    for k, ln in enumerate(lanes):
        y = y2 + 44 + 22 * k
        word = {"achieve": "must reach", "maintain": "must hold", "prevent": "never", "kpi": "minimize"}[ln["k"]]
        lab = ln["t"] if len(ln["t"]) <= 38 else ln["t"][:37] + "…"
        b += [G.text(22, y + 4, word, "q", 10.5), G.text(88, y + 4, lab, "t", 11.5),
              G.text(xa - 8, y + 4, ln["bound"], "q", 10, "end", mono=True)]
        if ln["k"] == "achieve":
            b.append(G.achieve(xa, y, L))
        elif ln["k"] == "maintain":
            b.append(G.maintain(xa, y, L))
        else:
            b.append(G.prevent(xa, y, L))
        mk = _lane_live(ln, lv)
        if mk:
            b.append(f'<text x="{xa + L + 18}" y="{y + 5}" font-size="14" font-weight="700" fill="{mk[1]}">{E(mk[0])}</text>')
            b.append(G.text(xa + L + 32, y + 4, mk[2], "q", 10, mono=True))
    yt = y2 + 44 + 22 * len(lanes) - 6
    b += [f'<path d="M{xa} {yt}H{xa + L}" stroke="var(--g-line)" stroke-width="1"/>',
          G.text(xa, yt + 12, "start", "q", 9.5, "middle", mono=True), G.text(xa + L, yt + 12, "end", "q", 9.5, "end", mono=True)]
    H = y2 + h2 + 8
    return G.svg(uid, W, H, "".join(b), mp["name"])


def meal_svg(pr, lv=None):
    """The meal as a composition of the phase problems: the meal [MP] composes the framed phase problems, done in the
    numbered order (sequence arrows)."""
    meal, ph = pr["meal"], pr["phases"]
    W, bw, bh, gap, top, rg = 660, 196, 74, 20, 104, 30
    b = [G.statement(180, 8, 300, 50, "plain", [f"[MP] {meal['name']}", "one Hass avocado, served now"], 12)]
    b.append(G.diamond(330, 62, 6))
    b.append(G.rel("ml", f"M330 68V{top - 14}", "supports"))
    b.append(G.text(338, 86, "composes", "q", 10.5))
    xs = [24 + i * (bw + gap) for i in range(3)]
    pos = []
    for i, p in enumerate(ph):
        r, c = divmod(i, 3)
        x, y = xs[c], top + r * (bh + rg)
        pos.append((x, y))
        marks = [m for m in (_lane_live(ln, lv) for ln in p["lanes"]) if m]
        ok = sum(m[0] in "✓●" for m in marks)
        bad = sum(m[0] in "✗○" for m in marks)
        b.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="3" fill="var(--paper)" stroke="var(--g-line)" stroke-width="1.3"/>')
        nm = textwrap.wrap(f"{i + 1}. {p['name']}", 27)[:2]
        b += [G.text(x + 10, y + 18 + 14 * j, ln, "t", 11.5, weight=700) for j, ln in enumerate(nm)]
        b.append(G.text(x + 10, y + 50, p["designator"], "q", 10.5, mono=True))
        b.append(G.text(x + 10, y + 65, f"{len(p['lanes'])} lanes" + (f" · ✓ {ok}" if ok else "") + (f" · ✗ {bad}" if bad else ""), "q", 10.5))
    for i in range(len(ph) - 1):
        (x0, y0), (x1, y1) = pos[i], pos[i + 1]
        if y0 == y1:
            b.append(G.rel("ml", f"M{x0 + bw} {y0 + bh / 2}H{x1 - 2}", "supports"))
        else:                      # end of a row: down and back to the next row's first box
            ym = y0 + bh + rg / 2
            b.append(G.rel("ml", f"M{x0 + bw / 2} {y0 + bh}V{ym}H{x1 + bw / 2}V{y1 - 2}", "supports"))
    yb = top + 2 * (bh + rg) - rg
    b.insert(0, G.scope(12, top - 10, W - 24, yb - top + 20, tick=8, width=1.6))
    b.append(G.text(20, yb + 28, "Keep whole (2) applies only when the decision stores the fruit before cutting.", "q", 10.5))
    return G.svg("ml", W, yb + 38, "".join(b), f"{meal['name']} as a composition of manipulation problems")


def entries_svg(ents):
    W, rh = 660, 102
    b = []
    for i, e in enumerate(ents):
        y = 6 + i * rh
        st = e["status"]
        ev = textwrap.wrap(e["evidence"] or "", 74)[:2]
        b.append(G.statement(8, y, 490, rh - 10, st if st in G.STATUS_STYLE else "plain",
                             [f"{e['id']} · {e['me']}"[:64], f"solves {e['mp']}"[:72], f"on {e['scope']}"[:72]] + ev, 11))
        b.append(G.text(510, y + 22, st, "t", 12, weight=700))
        b.append(G.text(510, y + 40, e.get("pred", ""), "q", 10.5))
        b.append(G.text(510, y + 56, "layer 1 (simulation)" if e.get("layer2") in (None, "none") else "layer 2", "q", 10.5))
    return G.svg("en", W, 6 + len(ents) * rh, "".join(b), "Registered avocado entries")


if __name__ == "__main__":
    a = account()
    print(len(a["problems"]["phases"]), "phases;", len(a["entries"]["entries"]), "entries;",
          {k: len(v) if isinstance(v, str) else len(v) for k, v in a["svg"].items()})
