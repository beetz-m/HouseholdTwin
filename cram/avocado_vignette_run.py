"""The report's ten-scene breakfast scenario ("A robot agent that understands what it is doing", sections/01-vignette.tex)
run in the avocado lab, scene by scene, on the kitchen's own steps, beliefs and process models.

Each scene records its window (wall clock -> frames of the recording), what the robot says and hears, the decision it
takes and why, what it monitored, and the scene's verdict: SHOWN (the behaviour runs and is driven by the twin's
models), PARTLY (runs, with a named simplification) or NOT (cannot run yet: what is missing). The record goes into the
recording's scene.json ("vignette") and the CRAMERA Vignette pane.

Fruits (AVOCADO_FRUIT): lab (the instance, stage 2.96), firm (stage 2.0: scene 3 declines), soft (stage 4.9: scene 4
judges itself and slices). The person's answers are scripted (AVOCADO_PERSON, e.g. "format=halves,offer=wait"); the
robot asks only what changes its plan.

The robot's experience (self model) is kept in cram/cramera_data_lab/self_model.json: the ripeness range it has handled
and the commitments it announced ("with one like this I will slice from the start"), which the next fruit tests.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURPRISE_P = 0.2   # a bad outcome becomes a commitment only if the robot had judged it less probable than this
#                    (user decision 2026-12-04): halving accepts P(torn) <= 0.6, so most tears are within the
#                    accepted risk and say nothing new about fruit like this one; before, every tear made a
#                    +-0.4-stage commitment and two of them covered stages 2.56-4.31 (benchmark S3 0.60 -> 0.20)


def _surprised(k, outcome):
    """A bad outcome becomes a commitment only if the robot had judged it improbable AND observed it definitely: an
    undetermined look is acted on cautiously for this fruit (undetermined tear -> slices) but is not learned from. Before
    (2026-12-08) one undetermined tear look on an intact half made a commitment that rerouted 11 of the next 28 fruit
    (hybrid p3on, fruit 1002)."""
    if outcome == "torn" and (getattr(k, "tear_look", None) or {}).get("verdict") == "undetermined":
        return False
    p = ((getattr(k, "route_probs", None) or {}).get("halve") or {}).get(outcome)
    return p is None or p < SURPRISE_P


def _undetermined_tear(k):
    return (getattr(k, "tear_look", None) or {}).get("verdict") == "undetermined"


def self_model_path():
    """Per robot; the benchmark gives each run its own file (AVOCADO_SELF_MODEL)."""
    return Path(os.environ.get("AVOCADO_SELF_MODEL") or
                HERE / "cramera_data_lab" / f"self_model_{os.environ.get('AVOCADO_ROBOT', 'pr2')}.json")
FRUITS = {"lab": None, "firm": 2.0, "soft": 4.9}
EE_NAMES = {"gripper_module": "parallel gripper (30 N minimum grasp force)", "finray": "Fin Ray fingers (30 N minimum)",
            "pr2_gripper": "gripper", "hand": "hand"}
TITLES = {
    "S1": "The request", "S2": "Examining the fruit", "S3": "A firm avocado: whether to start at all",
    "S4": "An unusual avocado: judging itself", "S5": "Halving", "S6": "The halves tear", "S7": "Recovery",
    "S8": "Pit and seed coat", "S9": "Skin", "S10": "Serving, and accounting for it"}


# the request's open variables and the values a person might mean (S1); the robot asks about a variable only if the
# plan differs between its values (value of the question for the plan), before the first irreversible step
REQUEST_VARIABLES = {"format": ["halves", "slices"], "plate": ["white plate", "wooden board"], "portions": [1, 2]}


def plan_for(request):
    """The step sequence the robot would run for a request (the designators it would perform)."""
    steps = ["DetectingAvocado", "SqueezeTest", "CutRoundSeed"]
    if request.get("format") == "slices":
        steps += ["QuarterRoundSeed", "LiftQuarter", "PeelSkin", "SlicePiece"]
    else:
        steps += ["TwistApart", "RemoveSeed"]
    return steps + ["Serve"]                        # plate and portions change where and how much is served, not how


def questions_worth_asking(request):
    out = []
    for var, values in REQUEST_VARIABLES.items():
        if request.get(var) is not None:
            continue
        plans = {str(v): plan_for(dict(request, **{var: v})) for v in values}
        out.append((var, values, len({tuple(p) for p in plans.values()}) > 1))
    return out


def person_answers():
    out = {}
    for kv in os.environ.get("AVOCADO_PERSON", "format=halves,offer=wait").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k.strip()] = v.strip()
    return out


FORM_LOGODDS_CLIP = 5.0   # |log-odds| cap of the population belief about the release form (P 0.007): keeps ~0.7 % of
#                           the particles on the minority view so that the robot can still revise (ILLUSTRATIVE)


def population_energy_prior(me=None):
    """The robot's population belief that the energy view governs the seed release (hybrid mechanism, carried across
    fruit in the self model; the register's prior before the first fruit)."""
    me = load_self_model() if me is None else me
    rf = me.get("release_form")
    if not rf:
        import food.params as PR
        return float(PR.AVOCADO["release_form_prior_energy"][1])
    return float(1.0 / (1.0 + math.exp(-rf["logodds"])))


def update_population_form(me, node, fruit=""):
    """Add this fruit's evidence about the release form to the population belief: the log-likelihood ratio of the
    energy over the strength view accumulated by the belief at its form-informative contacts (twist outcome, torque,
    stuck, spoon force; avocado_belief.form_llr). A fruit without such contacts adds exactly 0 (until 2026-12-09 the
    posterior-minus-prior log-odds was used, which also accumulated resampling noise)."""
    if node is None or "energy_form" not in node.belief.particles:
        return None
    from food import avocado_belief as AB
    llr = float(node.belief.form_llr)                # only form-informative contacts (twist, spoon); 0 if none
    rf = me.setdefault("release_form", dict(logodds=AB.logit(population_energy_prior({})), fruits=0, history=[]))
    rf["logodds"] = float(np.clip(rf["logodds"] + llr, -FORM_LOGODDS_CLIP, FORM_LOGODDS_CLIP))
    rf["fruits"] += 1
    rf["history"].append(dict(fruit=fruit, llr=round(llr, 4), p_energy=round(1 / (1 + math.exp(-rf["logodds"])), 4)))
    return llr


def load_self_model():
    try:
        return json.loads(self_model_path().read_text())
    except (OSError, ValueError):
        return dict(handled=[], commitments=[])


def save_self_model(m):
    p = self_model_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=1))


class Scenes:
    """The scene log of one run."""

    def __init__(self, k):
        self.k, self.rows, self.cur = k, [], None

    def open(self, sid):
        self.close()
        if getattr(self.k, "physics", None) is not None:
            self.k.physics.step = sid
        self.cur = dict(id=sid, title=TITLES[sid], t0=time.time(), lines=[], facts=[], verdict="SHOWN", note="",
                        trace0=len(self.kr.trace) if getattr(self, "kr", None) is not None else 0)
        self.k.node and self.k.node.monitoring  # noqa: B018 (keeps the node alive in the log)
        return self.cur

    def say(self, text, who="robot"):
        self.cur["lines"].append(dict(who=who, text=text, t=time.time()))
        from avocado_kitchen import say as ksay
        ksay(f"{'ROBOT' if who == 'robot' else 'PERSON'}: {text}")
        if self.k.node is not None and who == "robot":
            self.k.node._answer(f"[{self.cur['id']}] what the robot says", text, "the scenario runner", "dialogue")

    def fact(self, text):
        self.cur["facts"].append(text)

    def mark(self, verdict, note):
        order = ["SHOWN", "PARTLY", "NOT"]
        if order.index(verdict) > order.index(self.cur["verdict"]):
            self.cur["verdict"] = verdict
        self.cur["note"] = (self.cur["note"] + "; " if self.cur["note"] else "") + note

    def close(self):
        if self.cur is not None:
            ph = getattr(self.k, "physics", None)
            if ph is not None:                         # the BWS invariant over this scene's simulated states
                s = ph.summary(self.cur["t0"], time.time())
                self.cur["physics"] = s
                if s["violations"]:
                    w = s["worst"][0]
                    self.mark("PARTLY", f"physics: {s['violations']} penetrations (worst {w['a']} in {w['b']} "
                                        f"{w['depth_mm']} mm during {w['step'] or 'a motion'})")
            kr = getattr(self, "kr", None)
            if kr is not None:                         # the KnowRob queries this scene's designators made
                self.cur["facts"] += self.DES.trace_text(kr, self.cur.get("trace0", 0))
                self.cur["knowrob_queries"] = len(kr.trace) - self.cur.get("trace0", 0)
            self.cur["t1"] = time.time()
            self.rows.append(self.cur)
            self.cur = None

    def skip(self, sid, why):
        self.open(sid)
        self.cur["verdict"] = "NOT REACHED"
        self.cur["note"] = why
        self.close()


def cavity_seen(k, S):
    """Is seed coat left in the cavity? With AVOCADO_PERCEPTION=robokudo the robot looks (RoboKudo through its head
    camera, cram/avocado_robokudo.py; needs AVOCADO_PART_COLLISION so the cavity's tissues are rendered); otherwise the
    process model's flag."""
    if os.environ.get("AVOCADO_PERCEPTION") == "robokudo":
        import avocado_robokudo as RK
        import avocado_kitchen as KM
        k.perform([KM.ParkArmsAction(arms=k.pr2.all_arms)])   # the arms out of the camera's view before looking
        r = RK.look(k, target="avocado_half_a_pitted")
        S.fact(f"RoboKudo look into the cavity: seed coat {'visible' if r['seed_coat_visible'] else 'not visible'} "
               f"({r.get('target_tissues', {}).get('seed coat', 0)} px on the pitted half; its tissues "
               f"{r.get('target_tissues')}; all avocado bodies {r['tissues']}); truth remnant {k.remnant:.2f}")
        k.looks = (getattr(k, "looks", None) or []) + [dict(seen=r["seed_coat_visible"], truth=k.remnant > 0.05)]
        return r["seed_coat_visible"]
    if os.environ.get("AVOCADO_COAT_LOOK") == "render":   # phase 3: a rendered look and the calibrated atom
        from pathlib import Path
        from food import avocado_colour as COL
        n = len(getattr(k, "looks", None) or []) + 1
        fseed = int(os.environ.get("AVOCADO_FRUIT_SEED") or 0)
        out = Path(os.environ.get("CRAMERA_DATA", "/tmp")) / f"cavity_{fseed}_{n}.png"
        shot = COL.render_cavity(k.remnant, fseed * 10 + n, out)
        q = COL.coat_fraction(out, str(out).replace(".png", "_height.npy"))
        v = COL.coat_verdict(q["q"])
        S.fact(f"looked into the cavity ({shot['kelvin']} K light): seed-coat pixels {q['coat_px']} of {q['half_px']} "
               f"(q {q['q']:.4f}) -> CoatVisible {v}")
        if v != "true":                               # the second look, the half turned round (docs/COAT_ABS.md: one
            out2 = out.with_name(out.stem + "_turned.png")   # look 0.883, either of two looks 1.0 detection, 0 false
            COL.render_cavity(k.remnant, fseed * 10 + n, out2, view_az=180.0)   # alarms; the turn is not a motion)
            q2 = COL.coat_fraction(out2, str(out2).replace(".png", "_height.npy"))
            v2 = COL.coat_verdict(q2["q"])
            S.fact(f"turned the half and looked again: seed-coat pixels {q2['coat_px']} (q {q2['q']:.4f}) -> "
                   f"CoatVisible {v2}")
            v = "true" if v2 == "true" else ("false" if v == "false" and v2 == "false" else "undetermined")
        if v == "undetermined":
            S.fact("CoatVisible undetermined after the looks: treated as visible, scrape once more")
        k.looks = (getattr(k, "looks", None) or []) + [dict(seen=v != "false", verdict=v, q=round(q["q"], 4),
                                                            truth=k.remnant > 0.05, remnant=round(k.remnant, 3))]
        return v != "false"
    return k.remnant > 0.05


def tear_seen(k, S, truth_torn):
    """Did the twist tear half B? Two rendered looks and the certified atom HalfTorn (docs/TEAR_ABS.md); undetermined
    is treated as torn (the gentler recovery: slices instead of ragged halves). Only chunk tears are modelled in the
    geometry: a torn uncut bridge has no chunks and is not visible here (recorded as a disagreement)."""
    from pathlib import Path
    from food import avocado_colour as COL
    chunks = ((getattr(k, "last_twist", None) and k.last_twist.truth) or {}).get("torn_chunks", [])
    fseed = int(os.environ.get("AVOCADO_FRUIT_SEED") or 0)
    r = COL.look_at_half_b(chunks, fseed, Path(os.environ.get("CRAMERA_DATA", "/tmp")))
    seen = r["verdict"] != "false"
    S.fact("looked at half B after the twist: " + "; ".join(f"view {x['view']} t {x['t']} -> {x['verdict']}"
                                                         for x in r["looks"]) + f" -> HalfTorn {r['verdict']}"
           + (" (undetermined: treated as torn)" if r["verdict"] == "undetermined" else ""))
    k.tear_look = dict(r, truth_torn=truth_torn, chunks=len(chunks), seen=seen, agrees=seen == truth_torn)
    return seen


def p_halving(node, wait_h=0.0, n=120):
    """Imagined outcome of halving now (cut round the seed, twist, spoon) over the belief."""
    r = node.imagine({"halve": "spoon"}, n=n, wait_h=wait_h)[0]
    return dict(torn=float(r.p_torn), stuck=float(r.p_stuck), clean=float(r.p_clean_halves), ok=float(r.p_success))


def run(k):
    """The scenario on the kitchen ``k`` (an AvocadoKitchen with a fresh fruit)."""
    S = Scenes(k)
    k.vignette = S.rows
    for a in ("decision_stage", "route_taken", "decision_limits", "truth_stage_at_decision", "belief_q05", "belief_q95",
              "experience_hi", "peel_ok", "peel_n", "peel_skin_left", "peel_flesh_over", "route_reason", "last_twist", "truth_stage_at_exam",
              "twist_monitor", "belief_sd_exam", "route_probs", "route_verdicts", "applied_commitment", "looks"):
        setattr(k, a, None)                          # per fruit (the benchmark runs many fruits in one kitchen)
    ans = person_answers()
    me = load_self_model()
    fruit = os.environ.get("AVOCADO_FRUIT", "lab")
    import avocado_designators as DES                # designators resolved by KnowRob (krrood) in this process
    kr = k.knowrob = DES.KnowRob(k)
    S.kr, S.DES = kr, DES

    # S1 the request ---------------------------------------------------------------------------------------------
    S.open("S1")
    S.say("Breakfast: an avocado on toast.", who="person")
    request = dict(dish="avocado on toast")
    S.fact("request: avocado on toast; open: " + ", ".join(REQUEST_VARIABLES))
    fmt = ans.get("format", "halves")
    qs = questions_worth_asking(request)
    for var, values, matters in qs:
        S.fact(f"{var} ({' / '.join(map(str, values))}): the plan " + ("differs" if matters else "is the same"))
    kr.assert_facts(request=[dict(name=v, changes=m) for v, _, m in qs])
    kr.refresh()
    worth = {DES.local(r[1]) for r in DES.ask_worthy_query().resolve(kr, "which request variables to ask about")}
    for var, values, matters in qs:
        if var in worth:
            S.say(" or ".join(str(v).capitalize() if i == 0 else str(v) for i, v in enumerate(values)) + "?")
            request[var] = ans.get(var, values[0])
            S.say(f"{str(request[var]).capitalize()}, please.", who="person")
    fmt = request.get("format", fmt)
    S.fact(f"asked before the first irreversible action (the cut); format: {fmt}")
    S.mark("PARTLY", "KnowRob infers which variables are worth asking (AskWorthyVariable), but whether a variable "
                     "changes the plan comes from a rule table (plan_for), not from planning over designators")

    # S2 examining -------------------------------------------------------------------------------------------------
    S.open("S2")
    k.do_detect()
    import avocado_sdt as SDT
    if os.environ.get("AVOCADO_PERCEPTION") == "robokudo":   # RoboKudo: detect, then examine -> the SDT node's belief
        import avocado_robokudo as RK
        for q in ("detect", "examine"):
            try:
                r = RK.query(k, k.rk_goal(q))
                S.fact(f"RoboKudo Query(query='{q}', obj.type='Avocado', obj.location='cutting_board') -> "
                       + r.text_result + ": " + "; ".join(f"{o.uid} {', '.join(o.attribute)}" for o in r.res))
            except Exception as e:  # noqa: BLE001 - perception failed: reported, the belief stays as it is
                S.fact(f"RoboKudo {q} failed: {type(e).__name__}: {str(e)[:120]}")
        S.mark("PARTLY", "RoboKudo detects and measures the fruit from rendered depth; the object's identity comes "
                         "from the rendered segmentation (an ideal classifier), the image has no textures")
    if os.environ.get("AVOCADO_COLOUR_LOOP") == "1":     # phase 3: colour in the loop (docs/COLOUR_ABS.md)
        S.fact("looked at the skin colour: " + k.look_colour())
    S.fact(f"after looking: {SDT.summary_line(k.node.belief)}")
    sd0 = k.node.belief.summary()["ripeness_stage"]["sd"]
    squeezes = 0
    while squeezes < 2:
        DES.register_squeeze(kr, k.node)                # S2 on demand: verdicts computed when the query asks
        kr.assert_facts(pieces=DES.piece_facts(k))
        kr.refresh()
        d = DES.squeeze_designator()
        g = d.resolve(kr)
        S.fact("designator " + d.text().replace("\n", " ") + f" -> {g}")
        force = g.get("force")
        if force is None:
            S.fact(f"KnowRob: no AdmissibleSqueeze for the {k.node.squeeze_instrument} (every force risks a bruise)")
            S.say("I will not press it: with this instrument any useful press could bruise it.")
            S.mark("PARTLY", "no bruise-safe squeeze with this end effector")
            break
        txt = k.do_squeeze(force=force)
        squeezes += 1
        S.fact(f"squeeze {squeezes} ({k.node.squeeze_instrument}): {txt}")
        sd = k.node.belief.summary()["ripeness_stage"]["sd"]
        if sd < 0.35 or squeezes == 2:
            break
        S.fact(f"ripeness still uncertain (sd {sd:.2f} > 0.35): pressing again")
    S.fact(f"ripeness sd {sd0:.2f} -> {k.node.belief.summary()['ripeness_stage']['sd']:.2f}")
    P_, w_ = k.node.belief.particles["ripeness_stage"], k.node.belief.weights
    o_ = np.argsort(P_)
    c_ = np.cumsum(w_[o_]) / np.sum(w_)
    k.belief_q05, k.belief_q95 = float(np.interp(0.05, c_, P_[o_])), float(np.interp(0.95, c_, P_[o_]))
    k.truth_stage_at_exam = float(k.truth.stage)
    k.belief_sd_exam = float(k.node.belief.summary()["ripeness_stage"]["sd"])
    st = k.node.belief.summary()["ripeness_stage"]
    S.say(f"It is about stage {st['mean']:.1f} of 5 (+-{st['sd']:.1f}); the pit is about "
          f"{k.node.belief.summary()['seed_length']['mean']:.0f} mm long.")

    # S3 whether to start: which plan clears the margin now, which after two days -----------------------------------
    S.open("S3")
    S.fact(f"the robot's own limits (end effectors, belief): {k.node.ee_limits}")
    k.decision_limits = dict(k.node.ee_limits or {})
    route = choose_route(k, S)
    if route is None:
        later_h, later_q = p_halving(k.node, wait_h=48.0), p_quartering(k.node, wait_h=48.0)
        S.fact(f"after two days on the counter: halving P(torn) {later_h['torn']:.2f}, P(stuck) {later_h['stuck']:.2f}"
               f"; quartering P(torn) {later_q['torn']:.2f}, P(stuck) {later_q['stuck']:.2f}")
        S.say(f"Cutting it now could {S.cur['cause']}. Shall I check again in two days, or make "
              "something else?")
        offer = ans.get("offer", "wait")
        S.say("Check again in two days." if offer == "wait" else "Make something else.", who="person")
        if offer != "wait":
            S.fact("declined; the fruit stays whole")
            S.close()
            for sid in ("S4", "S5", "S6", "S7", "S8", "S9"):
                S.skip(sid, "the person chose something else")
            return finish(k, S, me, fruit, fmt, "declined")
        k.advance_time(48.0, "counter")
        k.decision_limits = None
        if os.environ.get("AVOCADO_COLOUR_LOOP") == "1":
            S.fact("two days later, looked at the skin colour again: " + k.look_colour())
        if k.node.squeeze_force()[0] is not None:
            S.fact("two days later, pressed again: " + k.do_squeeze())
        route = choose_route(k, S)
        S.mark("PARTLY", "two days pass in simulation (no storage motion)")
        if route is None:
            S.say("Two days later it is still outside the margin. I keep it whole and check again tomorrow; for "
                  "breakfast today I suggest something else.")
            S.fact("declined again: no plan clears the margin after two days")
            S.close()
            for sid in ("S4", "S5", "S6", "S7", "S8", "S9"):
                S.skip(sid, "declined: the fruit stays whole")
            return finish(k, S, me, fruit, fmt, "declined")
        S.say("Two days later it is within the margin.")
    elif route == "quarter" and fmt == "halves":
        S.say(f"With a grip gentle enough not to bruise it, the halves could {S.cur['cause']}. Quartering "
              "needs a quarter of the twist, so I will quarter it and serve slices instead of halves.")
        S.fact("deviation from the request announced before the first cut")
    else:
        S.say("It is ripe enough to halve." if route == "halve" else "I will quarter it and slice the quarters.")

    # S4 judging itself --------------------------------------------------------------------------------------------
    S.open("S4")
    handled = [h["stage"] for h in me.get("handled", [])] + [2.5, 4.2]   # + seed experience (ILLUSTRATIVE range)
    lo, hi = min(handled), max(handled)
    k.experience_hi = hi
    k.truth_stage_at_decision = float(k.truth.stage)
    m = k.node.belief.summary()["ripeness_stage"]["mean"]
    k.decision_stage = m
    w = k.node.belief.weights
    p_softer = float(np.sum(w * (k.node.belief.particles["ripeness_stage"] > hi)) / np.sum(w))
    S.fact(f"belief mass beyond the softest fruit handled ({hi:.1f}): P = {p_softer:.2f}")
    commits = me.get("commitments", [])
    # S4 three-valued (2026-12-07): "beyond experience" = more than half the belief's mass past the softest stage
    # handled, certified by a weighted atom (interval from the effective sample size); undetermined is treated as
    # novel (cautious rule, author decision) and said with "may"
    from krr import Verdict, weighted_atom
    a_exp = weighted_atom("withinExperience", "fruit", p_softer, k.node.belief.ess(), 0.5)
    beyond = None if a_exp.verdict is Verdict.UNKNOWN else a_exp.verdict is Verdict.FALSE
    kr.store_atoms([a_exp])
    # commitments three-valued (2026-12-07): covers = more than half the belief's mass in the commitment's stage range,
    # a weighted atom on P(outside) against 0.5; undetermined -> applied (cautious rule: the commitments are gentler)
    st_p = k.node.belief.particles["ripeness_stage"]
    covers, hedged_commit = [], []
    for c in commits:
        p_out = float(np.sum(w * ~((st_p >= c["lo"]) & (st_p <= c["hi"]))) / np.sum(w))
        a_c = weighted_atom("withinCommitmentRange", f"commitment_{len(covers)}", p_out, k.node.belief.ess(), 0.5)
        kr.store_atoms([a_c])
        covers.append(None if a_c.verdict is Verdict.UNKNOWN else a_c.verdict is Verdict.TRUE)
        if covers[-1] is None:
            hedged_commit.append(len(covers) - 1)
    kr.assert_facts(belief=dict(stage=m, p_beyond=p_softer, beyond=beyond),
                    commitments=[dict(c, covers=cv) for c, cv in zip(commits, covers)])
    kr.refresh()
    novel = bool(DES.novelty_query().resolve(kr, "is this fruit beyond my experience?"))
    k.novel_hedged = beyond is None
    if beyond is None:
        S.fact(f"novelty undetermined (P {p_softer:.2f}, interval [{a_exp.lo:.2f}, {a_exp.hi:.2f}] around 0.5) -> treated "
               "as novel (cautious rule)")
        novel = True
    applicable = DES.commitment_query().resolve(kr, "which of my commitments apply to this fruit?")
    commit = None
    if applicable:                                    # the KnowRob answer, mapped back to the stored commitment
        j = int(DES.local(applicable[0][0]).rsplit("_", 1)[-1])
        commit = commits[j] if j < len(commits) else None
    elif hedged_commit:                               # undetermined coverage: applied (cautious rule), said so
        commit = commits[hedged_commit[0]]
        S.fact(f"commitment coverage undetermined -> applied (cautious rule): {commit}")
    method = "halve" if (fmt == "halves" and route == "halve") else "slice"
    k.route_reason = "grip" if route == "quarter" else None
    if novel:                                         # KnowRob: NovelFruit (belief mass beyond experience > 0.5)
        k.route_reason = "novel"
        S.say(f"This one {'may be' if k.novel_hedged else 'is probably'} softer than any I have handled "
              f"(P {p_softer:.2f} that it is past stage {hi:.1f}). "
              + ("Quartering is also the gentler way, so I keep to it, working slower." if route == "quarter" else
                 "It may tear, so I will quarter and slice it instead of halving, slower and gentler. That is not "
                 "what you asked for: halves would likely tear."))
        method = "slice"
        S.fact(f"out of experience: belief stage {m:.2f}, P(beyond {hi:.1f}) {p_softer:.2f}")
    elif commit is not None:
        S.say(f"Last time one like this tore ({commit['why']}); as I said then, I slice it from the start.")
        method = "slice"
        k.route_reason = "commitment"
        S.fact(f"commitment applied: {commit}")
        k.applied_commitment = commit
    else:
        S.fact(f"within experience (stage {m:.2f} in {lo:.1f}..{hi:.1f}); no commitment applies")
        S.say("I have handled fruit like this before.")
    if method == "slice" and fmt == "halves":
        S.fact("deviation from the request announced before the first cut")
    S.mark("PARTLY", "experience = the ripeness range handled (self_model.json); no other novelty cues")

    k.route_taken = "halve" if method == "halve" else "quarter"
    # S5 halving / slicing -----------------------------------------------------------------------------------------
    S.open("S5")
    if method == "halve":
        txt = S.DES.perform(k, S, "CutRoundSeed", lambda g: k.do_cut())
        S.fact("cut: " + txt)
        if k.integrity() == "partly_scored":
            S.fact("re-cut: " + k.do_cut())
        cut_events = k.node.monitoring[-1].measured if k.node.monitoring else ""
        S.fact(f"the blade met the pit and paused there (stop depths measured round the seed): {cut_events[:120]}")
        S.say("The blade is at the pit; turning the fruit and twisting gently.")
        S.mark("PARTLY", "cut and twist are kinematic motions; the pause at the pit is the process model's stop depth, "
                         "not a force-controlled stop")
        S.open("S6")
        txt = S.DES.perform(k, S, "TwistApart", lambda g: k.do_twist())
        rec = k.node.monitoring[-1]
        k.twist_monitor = dict(getattr(k.node, "last_monitor", {}) or {})   # the twist's (later monitors overwrite)
        S.fact(f"twist: {txt}")
        S.fact(f"twist monitor: predicted {rec.expected}; measured {rec.measured}; {rec.verdict}")
        tw = k.ee_terms.get("twist")
        if tw:
            S.fact(f"end-effector terms: {tw}")
        torn = k.integrity() == "halved_torn"
        if os.environ.get("AVOCADO_TEAR_LOOK") == "render" and k.integrity() in ("halved", "halved_torn"):
            torn = tear_seen(k, S, truth_torn=torn)          # phase 3: the robot looks instead of reading the truth
        stuck = k.integrity() in ("scored", "partly_scored")
        if stuck:
            S.say("They do not come apart with a grip that is safe for the flesh.")
            S.fact(f"stuck: the twist torque cap ({(tw or {}).get('T_max_Nm')} Nm) is below what the pit holds; a "
                   "harder grip would bruise (belief)")
            S.mark("PARTLY", "the scene's tear did not occur: the twist stalled under the bruise-safe grip")
        elif torn:
            lm = k.twist_monitor or {}
            higher = (lm.get("quantile") or 0.0) > 0.5
            S.fact(f"measured twist torque at quantile {lm.get('quantile')} of the imagined range")
            S.say("It tore. I stopped twisting. It held to the pit more firmly than I estimated."
                  if higher else "It tore; the flesh gave way before the pit let go.")
            S.fact(f"belief after the tear: {SDT.summary_line(k.node.belief)}")
            S.mark("PARTLY", "the tear is detected from the twist outcome and its torque quantile; the twist is not "
                             "stopped mid-motion by a force signal (no torque trace in the kinematic run)")
        else:
            S.say("The halves came apart cleanly.")
            S.mark("PARTLY", "no tear on this fruit: the scene's surprise did not occur")
        S.open("S7")
        if stuck:
            S.say("Same breakfast, different means: I cut it once more, across, and lift the quarters off one by one; "
                  "each needs a quarter of the twist.")
            S.fact(str(S.DES.perform(k, S, "QuarterRoundSeed", lambda g: slice_route(k, S, recut=True))))
            method = "recover_quarters"
        elif torn:
            S.say("Halves would come out ragged. Same breakfast, different means: I will cut the torn halves into "
                  "slices.")
            method = "recover_slices"
            S.fact("recovery chosen: slice the torn halves (keeps the goal 'avocado on toast', changes the means); "
                   "the pit and seed coat first (S8), then the slices")
        else:
            S.fact("no recovery needed")
            S.mark("PARTLY", "not needed on this fruit")
        S.open("S8")
        if method == "recover_quarters":
            S.fact("the pit stays on the last quarter and is lifted off with it (see S7)")
            S.mark("PARTLY", "no spoon on the quartering route")
        elif k.integrity() in ("halved", "halved_torn"):
            S.fact("spoon: " + str(S.DES.perform(k, S, "RemoveSeed", lambda g: k.do_spoon())))
            kr, DES = k.knowrob, S.DES
            passes, seen = 0, k.node.seed == "out" and cavity_seen(k, S)
            withhold = []
            while True:                                 # the look's result -> KnowRob -> which piece to scrape / withhold
                kr.assert_facts(pieces=DES.piece_facts(k, coat_seen=seen, passes_left=passes < 2))
                kr.refresh()
                d = DES.scrape_designator()
                g = d.resolve(kr)
                if g.get("object"):
                    S.fact("designator " + d.text().replace("\n", " ") + f" -> {g}")
                    S.fact("scraping: " + str(k.do_peel_coat()))
                    passes += 1
                    seen = cavity_seen(k, S)
                    continue
                withhold = DES.withhold_query().resolve(kr, "which piece must be set aside?")
                break
            if withhold:
                S.say("One piece still has seed coat on it; I set it aside.")
                S.fact(f"withheld: half_a (seed-coat remnant {k.remnant:.2f})")
            else:
                S.fact("cavity clean after the last look")
            if k.spoon_in_hand:
                k.put_spoon_back()
        else:
            S.mark("NOT", f"not reached: the fruit is {k.integrity()}")
    else:
        S.say("Quartering it round the pit, then lifting the quarters off one by one.")
        cut_done = False
        try:
            S.fact("first cut (planned motion): " + str(S.DES.perform(k, S, "CutRoundSeed", lambda g: k.do_cut())))
            cut_done = True
        except Exception as e:                       # noqa: BLE001 - a stalled motion is reported, the scenario goes on
            S.fact(f"first cut motion failed ({type(e).__name__}: {str(e)[:100]}); the cut is taken from the process "
                   "model without motion")
            S.mark("PARTLY", "the cut motion stalled (motion planner); the scene continues on the process model")
            S.say("My cutting motion stalled; I continue.")
        S.fact(str(S.DES.perform(k, S, "QuarterRoundSeed", lambda g: slice_route(k, S, recut=cut_done))))
        for sid in ("S6",):
            S.skip(sid, "no twist: the fruit is quartered, nothing can tear in a twist")
        S.open("S7")
        S.fact("recovery not needed: the fruit was sliced from the start")
        S.mark("PARTLY", "not needed")
        S.open("S8")
        S.fact("the pit came off with the quarters (see S5)")
        S.mark("PARTLY", "no spoon and no cavity look on the quartering route")
    if method == "recover_slices":                    # the recovery's slicing, after the pit (back in scene 7's record)
        S.close()
        s7 = next(r for r in S.rows if r["id"] == "S7")
        s7["trace0"] = len(k.knowrob.trace)           # only the slicing's queries belong to the reopened scene
        S.cur = s7
        S.rows.remove(s7)
        s7["facts"].append(str(S.DES.perform(k, S, "SlicePiece",
                                             lambda g: slice_pieces(k, S, ["avocado_half_b", "avocado_half_a_pitted"]))))
        S.close()
        S.rows.sort(key=lambda r: int(r["id"][1:]))

    # S9 skin ---------------------------------------------------------------------------------------------------------
    S.open("S9")
    S.fact(str(S.DES.perform(k, S, "PeelSkin", lambda g: peel(k, S, method, fmt)))
           if method != "halve" else peel(k, S, method, fmt))

    # S10 serve and account ------------------------------------------------------------------------------------------
    return finish(k, S, me, fruit, fmt, method)


def _vig():
    try:
        from food import avocado_vignette as V
        return V
    except ImportError:
        return None


def p_quartering(node, wait_h=0.0, n=80, seed=5):
    """Imagined outcome of quartering now (two cuts round the seed, lift the quarters off) over the belief, with the
    robot's own limits."""
    V = _vig()
    import avocado_sdt as SDT
    from food import avocado_process as PRC
    rng = np.random.default_rng(seed)
    w = node.belief.weights
    L = node.ee_limits or {}
    torn = stuck = 0
    for i in rng.choice(node.belief.n, n, p=w / w.sum()):
        avo = SDT.particle_avocado(node.belief, i, wait_h)
        st, plane = avo.p["ripeness_stage"], PRC.CutPlane(0.0, 360.0)
        c1 = PRC.cut_round_seed(avo, plane, rng, st, L.get("cut", 40.0))
        c2 = V.quarter_cut(avo, plane, rng, st, L.get("cut", 40.0)) if c1.ok else None
        if c2 is None or not c2.ok:
            stuck += 1
            continue
        outs = [V.pull_quarter(avo, rng, st, q, T_max=L.get("twist", 1.0), plane=plane, removed=tuple(range(q)))
                for q in range(3)]
        stuck += any(o.outcome == "stuck" for o in outs)
        torn += any(o.outcome == "torn" for o in outs)
    return dict(torn=torn / n, stuck=stuck / n)


def choose_route(k, S):
    """The plan that clears the margin now (halve first, then quarter), or None. Margin: P(stuck) <= 0.05 and
    P(torn) <= 0.6 (the mission's bounds on halves apart and torn flesh).

    Since 2026-12-06 (docs/KRR_SEMANTICS.md §6, §10) the bound comparisons are three-valued computable atoms that the
    knowledge base evaluates when the OpenAvocado designator's query needs them: sequential projection over the belief
    (fresh samples of 120 / 80 imagined fruit, doubled up to 4 looks, Clopper-Pearson at alpha / 2**look). A route is
    admissible only when both atoms are certified; an atom still undetermined after the last look is not asserted, and
    the policy treats that route as not admissible (safety default), saying so."""
    kr, DES = k.knowrob, S.DES
    extra = {}

    def count_halve(n, j):
        r = k.node.imagine({"halve": "spoon"}, n=n, seed=j)[0]
        extra["halve"] = dict(clean=float(r.p_clean_halves), ok=float(r.p_success))
        return {"withinStuckBound": (round(r.p_stuck * n), n), "withinTornBound": (round(r.p_torn * n), n)}

    def count_quarter(n, j):
        q = p_quartering(k.node, n=n, seed=5 + j)
        return {"withinStuckBound": (round(q["stuck"] * n), n), "withinTornBound": (round(q["torn"] * n), n)}

    DES.register_routes(kr, count_halve, count_quarter)
    kr.assert_facts(pieces=DES.piece_facts(k))
    kr.refresh()
    d = DES.open_designator()
    g = d.resolve(kr)                                 # the query triggers the projection of both routes
    A = kr.route_atoms
    ph = dict(torn=A["halve"]["withinTornBound"].estimate, stuck=A["halve"]["withinStuckBound"].estimate,
              **extra.get("halve", {}))
    pq = dict(torn=A["quarter"]["withinTornBound"].estimate, stuck=A["quarter"]["withinStuckBound"].estimate)
    k.route_probs = dict(halve=ph, quarter=pq)
    k.route_verdicts = {r: {p: a.as_dict() for p, a in A[r].items()} for r in A}

    def atom_text(a):
        return (f"{a.estimate:.2f} [{a.lo:.2f}, {a.hi:.2f}] n={a.n}, {a.verdict.value}")
    for r in ("halve", "quarter"):
        S.fact(f"imagined {'halving' if r == 'halve' else 'quartering'}: P(stuck) {atom_text(A[r]['withinStuckBound'])}"
               f" (bound 0.05); P(torn) {atom_text(A[r]['withinTornBound'])} (bound 0.6)")
    if "clean" in ph:
        S.fact(f"imagined halving: P(clean) {ph['clean']:.2f}")
    certified = lambda r: all(a.verdict.value == "true" for a in A[r].values())    # noqa: E731
    undetermined = [r for r in A if any(a.verdict.value == "undetermined" for a in A[r].values())]
    S.cur["cleared"] = certified("halve") or certified("quarter")

    def why(r):                                       # the bound that fails, in words of the right strength
        a_s, a_t = A[r]["withinStuckBound"], A[r]["withinTornBound"]
        if a_s.verdict.value == "false":
            return (f"{'most likely ' if a_s.estimate >= 0.5 else ''}not come apart (P {a_s.estimate:.2f}; I accept at "
                    "most 0.05)")
        if a_t.verdict.value == "false":
            return (f"{'most likely ' if a_t.estimate >= 0.5 else ''}tear the flesh (P {a_t.estimate:.2f}; I accept at "
                    "most 0.6)")
        u = a_s if a_s.verdict.value == "undetermined" else a_t
        what = "not come apart" if u is a_s else "tear the flesh"
        tail = (" - the fruit sits at my limit, only a measurement or your word can settle it" if u.reason == "belief"
                else f" - about {u.n_needed} imagined fruit would settle it" if u.reason == "budget" else "")
        return (f"perhaps {what}: I cannot tell whether the chance stays within my limit of {u.bound:g} "
                f"(between {u.lo:.2f} and {u.hi:.2f} after {u.n} imagined fruit{tail})")
    S.cur["cause"] = why("halve" if ph["torn"] + ph["stuck"] <= pq["torn"] + pq["stuck"] else "quarter")
    S.fact("designator " + d.text().replace("\n", " ") + f" -> {g}")
    if undetermined and not g.get("route"):
        reasons = {r: sorted({a.reason for a in A[r].values() if a.verdict.value == "undetermined"}) for r in undetermined}
        S.fact(f"policy: route(s) {undetermined} undetermined after refinement (reasons {reasons}: budget = more "
               "draws would decide, belief = at the bound, measure or ask) -> treated as not admissible (safety default)")
    route = g.get("route")
    if route == "quarter":
        S.cur["cause"] = why("halve")
    return route


def swap(k, old_tags, new_pieces, T=None):
    """Visual state: drop pieces, spawn new ones (same asset frame) at T (default: the whole fruit's pose)."""
    if T is None:
        T = k.T_whole
    for tag in old_tags:
        if tag in k.pieces:
            k.drop_piece(tag)
    for piece in new_pieces:
        k.add_piece(piece, T, f"avocado_{piece}", annotate=False)


def slice_route(k, S, recut=False):
    """Quarter the fruit (a second cut round the seed, perpendicular) and lift the quarters off the seed."""
    V = _vig()
    t = k.truth
    L = k.node.ee_limits or {}
    lines = []
    if not recut:
        c1 = t.cut_round_seed(L.get("cut", 40.0))
        lines.append(f"first cut: {c1.outcome}")
    try:                                             # the second cut as a planned motion (QuarterRoundSeedAction)
        lines.append(k.do_quarter_cut())
    except Exception as e:  # noqa: BLE001 - a stalled motion is reported; the process model goes on
        lines.append(f"quartering cut motion failed ({type(e).__name__}); process model only")
    out = t.log.add(V.quarter_cut(t.avo, t.plane, t.rng, t.stage, L.get("cut", 40.0)), "food/avocado_vignette.py", t.stage)
    lines.append(f"second cut (perpendicular): {out.outcome}")
    swap(k, [x for x in list(k.pieces) if x.startswith("avocado_")],
         [f"quarter_{q + 1}" for q in range(4)] + ["seed"])
    k.quarters = []
    for q in range(4):
        o = t.log.add(V.pull_quarter(t.avo, t.rng, t.stage, q, T_max=L.get("twist", 1.0), plane=t.plane,
                                     removed=tuple(range(q))), "food/avocado_vignette.py", t.stage, quarter=q + 1)
        k.quarters.append(o)
        k.node.perceive(__import__("food.avocado_tasks", fromlist=["x"]).observations(o))   # contact as measurement
        lines.append(f"quarter {q + 1}: {o.outcome} (T {o.measured.get('T_peak_Nm', 0):.3f} Nm)")
        if o.outcome == "torn":
            S.say(f"Quarter {q + 1} tore at the pit; the others come off one at a time.")
    k.node.integrity = "quartered"
    # the last quarter came off with the seed in it: pit it (L3 PitQuarter, added 2026-12-04); before, the seed was
    # set "out" here without any action, so the recorded quartering episodes served the seed (pi_seed, EC-T7)
    pq = t.log.add(V.pit_quarter(t.avo, t.rng, t.stage, L.get("spoon", 25.0)), "food/avocado_vignette.py", t.stage,
                   action="pit_quarter")
    k.pit_quarter = pq
    pq.action = "pit_quarter"
    k.node.perceive(__import__("food.avocado_tasks", fromlist=["x"]).observations(pq))
    lines.append(f"pit quarter 4: {pq.outcome} (F {pq.measured.get('F_peak_N', 0):.2f} N)")
    k.node.seed = "out" if pq.ok else "in_quarter"
    if not pq.ok:
        S.say("The seed stays stuck in the last quarter; I will not serve that quarter.")
    S.mark("PARTLY", "the second cut is a planned motion; the quarter lifts are not, and the outcomes come from "
                     "the process model (ILLUSTRATIVE laws)")
    k.sliced = "quarters"
    return "; ".join(lines)


def slice_pieces(k, S, tags):
    """Cut the (torn) halves into four slices each."""
    V = _vig()
    t = k.truth
    res = []
    try:                                             # the strokes as planned motions (SliceStrokesAction)
        res.append(k.do_slice_strokes([x for x in ("avocado_half_b", "avocado_half_a_pitted") if x in k.pieces]))
    except Exception as e:  # noqa: BLE001
        res.append(f"slicing motion failed ({type(e).__name__}); process model only")
    for tag, piece, prefix in (("avocado_half_b", "torn_half", "half_b"), ("avocado_half_a_pitted", "half", "half_a")):
        if tag not in k.pieces:
            continue
        T = k.pieces[tag].global_pose.to_np()
        o = t.log.add(V.slice_piece(t.avo, t.rng, t.stage, piece, 4, (k.node.ee_limits or {}).get("cut", 40.0)),
                      "food/avocado_vignette.py", t.stage, piece=piece)
        res.append(f"{prefix}: {o.outcome}, {o.measured.get('mean_thickness_mm', 0):.1f} mm slices")
        if o.outcome == "mashed":
            S.say(f"The {prefix.replace('_', ' ')} mashes under the knife; it is too soft for clean slices.")
        swap(k, [tag], [f"{prefix}_slice_{i + 1}" for i in range(4)], T)
    k.sliced = "slices"
    S.mark("PARTLY", "slicing strokes are planned motions; the slices' outcomes come from the process model "
                     "(ILLUSTRATIVE mash law)")
    return "sliced: " + "; ".join(res)


def peel(k, S, method, fmt):
    V = _vig()
    if method == "halve":
        S.mark("PARTLY", "halves are served in the skin: nothing to peel on this route")
        return "halves served in the skin"
    t = k.truth
    kind = "quarter" if getattr(k, "sliced", "") == "quarters" else "slice"
    try:                                             # the spoon between flesh and skin, as a planned motion
        tags = [x for x in k.pieces if x.startswith("avocado_quarter_") or "_slice_" in x][:4]
        S.fact(k.do_peel_path(tags))
        peel_motion = True
    except Exception as e:  # noqa: BLE001
        S.fact(f"peeling motion failed ({type(e).__name__}); process model only")
        peel_motion = False
    n = 4 if kind == "quarter" else 8
    lost, switches, ok = 0.0, 0, 0
    skin_seen, skin_left, flesh_over = 0, 0, 0
    regulated = os.environ.get("AVOCADO_PEEL", "regulated") != "fixed"
    if regulated:                                    # peeling as regulation (food/avocado_peel_control.py)
        from food import avocado_peel_control as PC
        B = k.node.belief
        bst = np.asarray(B.particles["ripeness_stage"], float)
        bsk = np.asarray(B.particles["skin_thickness"], float)
        bw = np.asarray(B.weights, float).copy()     # the peel's own copy: carried from piece to piece
        pared = alarms = 0
    for i in range(n):
        if regulated:
            r = t.log.add(PC.peel_regulated(t.avo, t.rng, bst, bsk, bw, t.stage, kind, plane=t.plane, k=i % 4,
                                            say=S.say), "food/avocado_peel_control.py", t.stage, action="peel_skin",
                          piece_index=i)
            if i == 0:
                u = r["plans"][0]["u"]
                S.say(f"Peeling {'with ' + u[0] if u[0] != 'strip' else f'the skin off at {u[1]:.0f} degrees'}; "
                      f"I expect {r['truth']['projected_p_clean']:.0%} of the {kind}s clean"
                      + ("." if r["plans"][0]["in_corridor"] else
                         ", which is below what I aim for: no peel parameters keep both skin and flesh loss in bounds."))
                S.fact(f"peel corridor (piece 1): {r['plans'][0]['corridor']}; chosen {u}")
            lost += r["truth"]["flesh_lost_ml"]
            ok += bool(r["ok"])
            pared += r["truth"]["patches_pared"]
            alarms += len(r["failures"])
            skin_seen += bool(r["truth"]["skin_patches"])       # left after paring, visible
            skin_left += bool(r["truth"]["skin_patches"])
            flesh_over += r["truth"]["flesh_lost_ml"] > V.P("peel_ok_loss_fraction") * r["truth"]["piece_flesh_ml"]
            switches += len(r["plans"]) - 1
            if kind == "quarter":
                swap(k, [f"avocado_quarter_{i + 1}"], [f"quarter_{i + 1}_peeled"])
            continue
        o = t.log.add(V.peel_skin(t.avo, t.rng, t.stage, kind, feedback=True, plane=t.plane, k=i % 4),
                      "food/avocado_vignette.py", t.stage, piece_index=i)
        lost += o.truth.get("flesh_lost_ml", 0.0)
        ok += bool(o.ok)
        skin_seen += any(o.measured.get("strip_broke", []))          # a broken strip leaves a visible patch
        skin_left += bool(o.truth.get("skin_patches"))
        flesh_over += o.truth.get("flesh_lost_ml", 0.0) > V.P("peel_ok_loss_fraction") * o.truth.get("piece_flesh_ml", 1e9)
        for sw in o.measured.get("switches", []):
            switches += 1
            S.say(f"Flesh is coming away on {kind} {i + 1} (segment {sw['segment'] + 1}): "
                  + ("lowering the angle." if sw["to"] != "spoon" else "finishing it with the spoon."))
        if kind == "quarter":
            swap(k, [f"avocado_quarter_{i + 1}"], [f"quarter_{i + 1}_peeled"])
    if regulated:
        S.fact(f"peel regulation: {pared} skin patches pared off, {alarms} failures detected, {switches} re-plans")
        if pared:
            S.say(f"The skin strip broke in places; I pared {pared} skin patches off with the knife.")
    k.peel_ok, k.peel_n = ok, n
    k.peel_skin_left, k.peel_flesh_over = skin_left, flesh_over
    if skin_seen:                                    # the account must not serve skin patches silently (S10)
        S.say(f"Skin is left on {skin_seen} of the {n} {kind}s: the skin strip broke, this fruit was not ripe enough "
              "to peel cleanly.")
    S.mark("PARTLY", "peeling runs on the process model with feedback (ILLUSTRATIVE laws); " + (
        "the spoon's path is a planned motion (the scoop path at each piece), the feedback does not yet change it"
        if peel_motion else "the peeling motion stalled") + ("; regulated: corridor, projection, monitoring, re-planning, "
        "patch paring (food/avocado_peel_control.py, ILLUSTRATIVE laws; the paring is not a planned motion)"
        if regulated else ""))
    return f"peeled {n} {kind}s from the stem end: {ok}/{n} clean, {switches} switches, flesh lost {lost:.1f} ml (truth)"


def finish(k, S, me, fruit, fmt, method):
    S.open("S10")
    m = getattr(k, "decision_stage", None) or (k.node.belief.summary()["ripeness_stage"]["mean"] if k.node else None)
    if method != "declined":
        browned = any(c.browned for c, _ in k.half_clocks.values()) if k.half_clocks else False
        S.fact(f"final look: browned {browned}; minutes since the first cut: emulated time")
        served = {"halve": "halves", "recover_slices": "slices", "slice": "quarters, peeled",
                  "recover_quarters": "quarters, sliced"}[method]
        S.say(f"Here is your avocado on toast: {served}.")
        why = {"halve": "as you asked.",
               "recover_slices": "I sliced instead of halving because the halves tore." + (
                   " With one like this I will slice from the start." if _surprised(k, "torn") else ""),
               "slice": "I quartered it instead of halving because " + (
                   ("it may have been softer than any I have handled." if getattr(k, "novel_hedged", False) else
                    "it was probably softer than any I have handled.") if getattr(k, "route_reason", None) == "novel"
                   else "one like this tore last time, and I said I would slice it from the start." if
                   getattr(k, "route_reason", None) == "commitment"
                   else "halves would not have come apart with a grip that keeps the flesh unbruised."),
               "recover_quarters": "I quartered it instead of halving because the halves would not twist apart "
                                   "with a grip that keeps the flesh unbruised." + (
                   " With one like this I will quarter it from the start." if _surprised(k, "stuck") else "")}[method]
        S.say(why)
        kr, DES = k.knowrob, S.DES
        kr.assert_facts(pieces=DES.piece_facts(k))
        kr.refresh()
        if DES.bruised_query().resolve(kr, "which pieces are bruised (for the account)?") or getattr(k, "bruise_hedged", False):
            hurt = [r for r, t in (k.ee_terms.get("twist") or {}).items()     # grips above the believed safe force
                    if isinstance(t, dict) and t.get("grip_N") is not None and t.get("grip_N", 0) > t.get("safe_N", 1e9)]
            cause = (f"my {' and '.join(EE_NAMES.get(k.ee_terms['twist'][r]['instrument'], r) for r in hurt)} cannot "
                     "grip as gently as this fruit needs" if hurt else "")
            S.say("One more thing: " + (cause + ", so " if cause else "") + "the flesh may show bruises in a day.")
            S.fact(f"bruise expected by the robot; truth bruised {k.bruised}: {k.ee_terms.get('twist')}")
        S.fact("account generated from the run's own events (decision, monitor verdicts, recovery)")
        p_out = None                                      # how probable the robot itself judged this outcome
        if method in ("recover_slices", "recover_quarters"):
            ph = (getattr(k, "route_probs", None) or {}).get("halve") or {}
            p_out = ph.get("torn" if method == "recover_slices" else "stuck")
        surprise = (p_out is None or p_out < SURPRISE_P) and not (method == "recover_slices" and _undetermined_tear(k))
        if method == "recover_slices" and m is not None and _undetermined_tear(k):
            S.fact("tear look undetermined: sliced to be safe, nothing learned for the next fruit (no commitment)")
        elif method in ("recover_slices", "recover_quarters") and m is not None and not surprise:
            S.say(f"I had expected that this might happen (P {p_out:.2f}, within the risk I accept), so I keep my plan "
                  "for the next one like this.")
            S.fact(f"outcome within the accepted risk (P {p_out:.2f} >= {SURPRISE_P}): recorded, no commitment")
        if method in ("recover_slices", "recover_quarters") and m is not None and surprise:
            c = dict(lo=round(m - 0.4, 2), hi=round(m + 0.4, 2), action="slice from the start",
                     why=f"halves {'tore' if method == 'recover_slices' else 'stuck'} at stage {m:.1f}" +
                         (f", which I had judged unlikely (P {p_out:.2f})" if p_out is not None else ""),
                     t=time.strftime("%Y-%m-%d %H:%M"))
            me.setdefault("commitments", []).append(c)
            S.fact(f"commitment stored for the next fruit: {c}")
    llr = update_population_form(me, k.node, fruit)       # the hybrid mechanism, learned across fruit
    if llr is not None:
        S.fact(f"release form: this fruit's evidence {llr:+.2f} (log-odds); the robot now believes the energy view "
               f"governs with P {population_energy_prior(me):.2f} ({me['release_form']['fruits']} fruit)")
    if m is not None and method != "declined":
        me.setdefault("handled", []).append(dict(stage=round(m, 2), fruit=fruit, outcome=method,
                                                t=time.strftime("%Y-%m-%d %H:%M")))
    save_self_model(me)
    S.mark("PARTLY", "the account is a template filled from the run's events; spoken text, not speech")
    S.close()
    v = [f"{r['id']}:{r['verdict']}" for r in S.rows]
    return "scenario: " + " ".join(v)
