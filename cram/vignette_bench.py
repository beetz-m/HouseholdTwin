"""The breakfast scenario as a benchmark (research workbench plan W1): many fruits, each GARMI design, every scene
scored against the hidden truth.

Fruits are drawn from the register with food.params.sample("avocado", seed) - the procedure that built the lab's
instance avocado_4 - so size, pit, adhesion, ripeness and the seed coat's side differ per fruit; the visible mesh stays
avocado_4's (the process models and the belief use the drawn fruit). Development seeds 100-199, held-out seeds
1000-1029 (the food-SDT convention). The robot's experience (self model) accumulates over the sequence, in a file of
its own per run (AVOCADO_SELF_MODEL), so a commitment made on one fruit is tested on the later ones.

Decision mode (AVOCADO_NO_MOTION=1): the motions are not planned (CRAM is not asked); every decision, process outcome,
belief update and the account run as in the full scenario. Motion failures are measured by the full runs
(make scenario), not here.

Parallel runs: the knowledge base's live file is per process (avocado_designators.LIVE_FILE), but the recording in
progress is not (cramera_data_lab/scenes/__recording__): three designs started together once crashed one at start-up
(2026-12-04, a FileNotFoundError in RecordingStorage.discard). Start parallel runs a minute apart, or one after another.

    run inside the lab (avocado_lab.sh --do bench), seeds from AVOCADO_BENCH_SEEDS="1000-1029"
    python cram/vignette_bench.py score [dir ...]     -> data/benchmark/scoreboard.json and a table

Pass criteria (truth = the drawn fruit, simulated with the robot's own limits at decision time, n = 60 until
2026-12-06, then N_REF = 240, recorded as truth.n_ref):
  S2  the true ripeness lies in the belief's 90 % interval after examining, and the squeeze did not bruise
  S3  the route (halve / quarter / decline) equals the decision rule applied to the true fruit's probabilities
  S4  "probably softer than any handled" said iff the true stage exceeds the softest stage handled; a hedge ("may
      be softer", the novelty atom undetermined) is correct within 0.25 stage of that limit (from 2026-12-07)
  S6  on a tear, "held more firmly than estimated" said iff the true needed torque exceeds the imagined median
  S8  a piece is set aside iff seed coat is truly left after the passes (halving route)
  S9  each peeled piece comes out clean: no skin left on it and at most 5 % of its flesh lost (truth); the
      records split the failures into skin left (peel_skin_left) and flesh lost (peel_flesh_over)
  S10 the account names a bruise iff the fruit was bruised (a hedge - the grip bruise atom undetermined - is correct
      when the grip is within 15 % of the true bruise force, from 2026-12-07), and a deviation iff the route differs
      from the request,
      and skin left on peeled pieces iff there is (records from 2026-12-05 on)
Scenes 1, 5 and 7 have no truth-checked criterion yet (1: scripted question; 5: execution, judged by the full runs;
7: recovery succeeded = something served, reported as a rate).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "benchmark"


def seeds_from(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


# %% truth of one fruit -----------------------------------------------------------------------------------------------
N_REF = int(os.environ.get("AVOCADO_N_REF", "240"))   # 60 until 2026-12-06: 0/60 cannot certify P(stuck) <= 0.05


def true_probabilities(k, limits, n=None, seed=99):
    """P(torn), P(stuck) of halving and of quartering on the TRUE fruit with the robot's limits (fresh random streams;
    the outcome on the bench itself is one draw of these)."""
    from food import avocado_process as PRC
    from food import avocado_vignette as V
    n = n or N_REF
    t = k.truth
    rng = np.random.default_rng(seed)
    h = dict(torn=0, stuck=0)
    q = dict(torn=0, stuck=0)
    for _ in range(n):
        plane = PRC.CutPlane(0.0, 360.0)
        c = PRC.cut_round_seed(t.avo, plane, rng, t.stage, limits.get("cut", 40.0))
        tw = PRC.twist_apart(t.avo, plane, rng, t.stage, plane.coverage_deg, limits.get("twist", 1.5)) if c.ok else None
        h["stuck"] += (not c.ok) or (tw is not None and not tw.ok)
        h["torn"] += tw is not None and tw.outcome == "halved_torn"
        c2 = V.quarter_cut(t.avo, plane, rng, t.stage, limits.get("cut", 40.0)) if c.ok else None
        if c2 is None or not c2.ok:
            q["stuck"] += 1
            continue
        outs = [V.pull_quarter(t.avo, rng, t.stage, i, T_max=limits.get("twist", 1.0), plane=plane,
                               removed=tuple(range(i))) for i in range(3)]
        q["stuck"] += any(o.outcome == "stuck" for o in outs)
        q["torn"] += any(o.outcome == "torn" for o in outs)
    return {k_: v / n for k_, v in h.items()}, {k_: v / n for k_, v in q.items()}


def rule(ph, pq):
    ok = lambda p: p["stuck"] <= 0.05 and p["torn"] <= 0.6   # noqa: E731  (the runner's margin)
    return "halve" if ok(ph) else ("quarter" if ok(pq) else None)


def oracle_limits(k, lim):
    """The limits a robot with perfect knowledge of THIS fruit would set: the twist limit from grips at the fruit's
    true bruise force (true diameter); cut and spoon are tool capacities, unchanged. A reference that does not move
    with the robot's belief (added 2026-12-07: the reference with the robot's own limits is partly circular)."""
    import avocado_kitchen as KM
    from food import end_effector as EE
    r = float(k.truth.avo.p["diameter_D"]) * 0.5e-3
    caps = [1.5]
    for role in ("hold", "twist"):
        inst = EE.DESIGNS[KM.ROBOT][role]
        caps.append(EE.grasp_capacity(inst, bruise_N=float(k.truth.bruise_force(inst)), r_m=r)[1])
    return dict(lim, twist=float(min(caps)))


def fruit_record(k, seed):
    """What the scorer needs from one finished scenario: the scenes, the robot's choices and the hidden truth."""
    rows = getattr(k, "vignette", [])
    said = " ".join(l["text"] for r in rows for l in r.get("lines", []) if l["who"] == "robot")
    lim = getattr(k, "decision_limits", None) or (k.node.ee_limits if k.node else {}) or {}
    ph, pq = true_probabilities(k, lim)
    olim = oracle_limits(k, lim) if lim else {}
    oph, opq = true_probabilities(k, olim) if olim else (None, None)
    S = k.node.belief.summary()["ripeness_stage"] if k.node else {}
    tw = getattr(k, "last_twist", None)
    lm = getattr(k, "twist_monitor", None) or {}
    return dict(
        seed=seed, robot=os.environ.get("AVOCADO_ROBOT"), verdicts={r["id"]: r["verdict"] for r in rows},
        route=getattr(k, "route_taken", None), route_verdicts=getattr(k, "route_verdicts", None), requested=os.environ.get("AVOCADO_PERSON", "format=halves"),
        said=said, decision_limits=lim,
        truth=dict(stage=float(k.truth.stage), stage_at_decision=getattr(k, "truth_stage_at_decision", None),
                   stage_at_exam=getattr(k, "truth_stage_at_exam", None),
                   p_halve=ph, p_quarter=pq, n_ref=N_REF, rule_route=rule(ph, pq),
                   oracle_limits=olim, p_halve_oracle=oph, p_quarter_oracle=opq,
                   rule_route_oracle=rule(oph, opq) if oph else None, bruised=bool(k.bruised),
                   squeeze_bruised=bool((k.ee_terms.get("squeeze") or {}).get("bruised")),
                   remnant=float(k.remnant), twist_needed_Nm=(tw.truth.get("T_needed_Nm") if tw else None),
                   twist_outcome=(tw.outcome if tw else None),
                   peel_ok=getattr(k, "peel_ok", None), peel_n=getattr(k, "peel_n", None),
                   peel_skin_left=getattr(k, "peel_skin_left", None),
                   peel_flesh_over=getattr(k, "peel_flesh_over", None)),
        belief=dict(stage_mean=S.get("mean"), stage_sd=S.get("sd"), stage_sd_exam=getattr(k, "belief_sd_exam", None),
                    stage_q05=getattr(k, "belief_q05", None), stage_q95=getattr(k, "belief_q95", None),
                    imagined_T_p5=lm.get("p5"), imagined_T_p50=lm.get("p50"), imagined_T_p95=lm.get("p95"),
                    imagined_T_quantile=lm.get("quantile"), colour_looks=getattr(k, "colour_looks", None),
                    cavity_looks=getattr(k, "looks", None), tear_look=getattr(k, "tear_look", None)),
        novel=dict(flagged="softer than any I have handled" in said, hi=getattr(k, "experience_hi", None),
                   hedged=bool(getattr(k, "novel_hedged", False))),
        grip_bruise=[dict(role=r, grip_N=t.get("grip_N"), true_bruise_N=t.get("true_bruise_N"),
                          p_bruise=t.get("p_bruise"), atom=t.get("bruise_atom"))
                     for r, t in ((k.ee_terms.get("twist") or {}).items()) if isinstance(t, dict) and "grip_N" in t],
        withheld="set it aside" in said, served="Here is your avocado" in said,
        account=dict(bruise_named="bruises" in said, bruise_hedged=bool(getattr(k, "bruise_hedged", False)),
                     skin_named="Skin is left" in said, deviation_named=any(w in said for w in (
            "instead of halving", "not what you asked"))))


def vignette_fruit_record(k):
    """The fruit record of a recorded scenario run (cram/avocado_lab.py writes it into the recording's scene.json as
    "fruitRecord"): the same record the benchmark keeps per fruit, so score_fruit judges a recording like a benchmark
    episode. The fruit is the drawn one (AVOCADO_FRUIT_SEED) or the named lab fruit (AVOCADO_FRUIT: lab, firm, soft).
    A failure here must not lose the recording: it is returned as {"error": ...}, which score_fruit skips. A scenario
    that failed (an exception in a motion, say) is marked "aborted" with the command's status: its route is None
    because the run stopped, not because the robot declined, so it must not be scored as a decision (the benchmark
    keeps such fruits apart as errors in the same way)."""
    seed = os.environ.get("AVOCADO_FRUIT_SEED")
    failed = next((s_["status"] for s_ in reversed(getattr(k, "lab_steps", None) or [])
                   if s_.get("command") == "vignette" and str(s_.get("status", "")).startswith("failed")), None)
    try:
        rec = fruit_record(k, int(seed) if seed else None)
    except Exception as e:  # noqa: BLE001 - recorded, never raised
        return dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    rec["fruit"] = f"seed {seed}" if seed else os.environ.get("AVOCADO_FRUIT", "lab")
    if failed:
        rec["aborted"] = str(failed)[:300]
    return rec


def bench(k, seeds=None):
    """Run the scenario on each fruit in turn (the lab's kitchen ``k``); one JSON per fruit."""
    import avocado_vignette_run as VR
    seeds = seeds or seeds_from(os.environ.get("AVOCADO_BENCH_SEEDS", "1000-1029"))
    robot = os.environ.get("AVOCADO_ROBOT", "hybrid")
    tag = os.environ.get("AVOCADO_BENCH_TAG", "heldout")
    out = OUT / tag / robot
    out.mkdir(parents=True, exist_ok=True)
    os.environ["AVOCADO_SELF_MODEL"] = str(out / "self_model.json")
    # AVOCADO_BENCH_RESUME=1 continues an interrupted run: the self model (experience and commitments carried from
    # fruit to fruit) is kept and fruits with a record are skipped, so the sequence stays the one a single run makes.
    # The self model is saved at the end of a fruit, its record a little later: check before resuming that the
    # handled count matches the non-declined records (a fruit killed in between would be counted twice).
    resume = os.environ.get("AVOCADO_BENCH_RESUME") == "1"
    if not resume:
        (out / "self_model.json").unlink(missing_ok=True)
    done = 0
    for s in seeds:
        if resume and (out / f"{s}.json").exists():
            continue
        os.environ["AVOCADO_FRUIT_SEED"] = str(s)
        k.do_reset()
        t0 = time.time()
        try:
            VR.run(k)
            rec = fruit_record(k, s)
        except Exception as e:  # noqa: BLE001 - a failed fruit is a result, recorded and counted
            import traceback
            rec = dict(seed=s, robot=robot, error=f"{type(e).__name__}: {str(e)[:300]}",
                       trace=traceback.format_exc()[-3000:])
        rec["seconds"] = round(time.time() - t0, 1)
        (out / f"{s}.json").write_text(json.dumps(rec, indent=1, default=str))
        done += 1
    return f"bench {tag}/{robot}: {done} fruits -> {out}"


# %% scoring ----------------------------------------------------------------------------------------------------------
HEDGE_STAGE = 0.25    # S4: a "may be softer" hedge is correct within 0.25 stage of the experience limit
HEDGE_GRIP = 0.15     # S10: a bruise hedge is correct when the grip is within 15 % of the true bruise force


def score_fruit(r):
    """Scene -> True / False / None (not applicable) for one fruit."""
    if "error" in r:
        return {}
    T, B, said = r["truth"], r["belief"], r["said"]
    sc = {}
    if B.get("stage_q05") is not None:
        sc["S2"] = (B["stage_q05"] <= (T["stage_at_exam"] or T["stage"]) <= B["stage_q95"]) and not T["squeeze_bruised"]
    sc["S3"] = r["route"] == T["rule_route"]
    hi = r["novel"]["hi"]
    if hi is not None:
        st = T["stage_at_decision"] or T["stage"]
        # a hedge ("may be softer", author decision 2026-12-07) is correct when the truth is borderline; otherwise it
        # counts as the claim it leans to (novel)
        sc["S4"] = (r["novel"].get("hedged") and abs(st - hi) <= HEDGE_STAGE) or r["novel"]["flagged"] == (st > hi)
    if T["twist_outcome"] == "halved_torn" and T["twist_needed_Nm"] is not None and B.get("imagined_T_p50") is not None:
        firmer = "more firmly than I estimated" in said             # the claim, checked against the true torque
        sc["S6"] = firmer == (T["twist_needed_Nm"] > B["imagined_T_p50"])
    if r["route"] == "halve" and T["twist_outcome"] in ("halved", "halved_torn"):
        sc["S8"] = r["withheld"] == (T["remnant"] > 0.05)
    if T.get("peel_n"):
        sc["S9"] = T["peel_ok"] / T["peel_n"]
    if r["served"] or r["route"] is None:
        req_halves = "halves" in r["requested"]
        recovered = "different means" in said
        deviation = r["route"] is not None and (r["route"] != "halve" or recovered) and req_halves
        skin = bool(T.get("peel_skin_left"))
        borderline = any(g.get("true_bruise_N") and abs(g["grip_N"] / g["true_bruise_N"] - 1) <= HEDGE_GRIP
                         for g in r.get("grip_bruise", []))
        bruise_ok = (r["account"]["bruise_named"] == T["bruised"]) or (r["account"].get("bruise_hedged") and borderline)
        sc["S10"] = bruise_ok and (
            not deviation or r["account"]["deviation_named"]) and (
            "skin_named" not in r["account"] or r["account"]["skin_named"] == skin)
    sc["S7"] = None if r["route"] is None else bool(r["served"])
    return sc


def margin_distance(T):
    """How close the true fruit is to the decision margin (smallest distance of a probability to its bound)."""
    d = []
    for p in ("p_halve", "p_quarter"):
        d.append(abs(T[p]["torn"] - 0.6))
        if T[p]["stuck"] > 0.01:                     # a zero probability is not "near" its bound
            d.append(abs(T[p]["stuck"] - 0.05))
    return min(d)


def score(dirs):
    board = {}
    for d in dirs:
        d = Path(d)
        files = sorted(p for p in d.glob("*.json") if p.stem.isdigit())
        rows = [json.loads(p.read_text()) for p in files]
        per = {}
        for r in rows:
            for sid, v in score_fruit(r).items():
                if v is None:
                    continue
                per.setdefault(sid, []).append(float(v))
        board[f"{d.parent.name}/{d.name}"] = dict(
            fruits=len(rows), seeds=f"{files[0].stem}-{files[-1].stem}" if files else "",
            errors=sum("error" in r for r in rows),
            routes={str(x): sum(r.get("route") == x for r in rows) for x in ("halve", "quarter", None)},
            bruised=sum(bool(r.get("truth", {}).get("bruised")) for r in rows),
            belief_sd_exam=round(float(np.mean([r["belief"]["stage_sd_exam"] for r in rows
                                                 if r.get("belief", {}).get("stage_sd_exam") is not None] or [np.nan])), 2),
            s3_misses_near_margin=sum(1 for r in rows if "error" not in r and r["route"] != r["truth"]["rule_route"]
                                      and margin_distance(r["truth"]) < 0.1),
            scenes={sid: dict(n=len(v), pass_rate=round(sum(v) / len(v), 3)) for sid, v in sorted(
                per.items(), key=lambda kv: int(kv[0][1:]))})
    OUT.mkdir(parents=True, exist_ok=True)
    doc = dict(status="SIMULATION, decision mode (motions not planned); process laws for quartering, slicing and "
                      "peeling ILLUSTRATIVE; visible mesh avocado_4 for every fruit", criteria=__doc__.split(
                      "Pass criteria")[1].split("Scenes 1, 5")[0].strip(), board=board)
    (OUT / "scoreboard.json").write_text(json.dumps(doc, indent=1))
    for name, b in board.items():
        print(f"== {name}: {b['fruits']} fruits, {b['errors']} errors, routes {b['routes']}, bruised {b['bruised']}, "
              f"belief sd at exam {b['belief_sd_exam']}, S3 misses within 0.1 of the margin {b['s3_misses_near_margin']}")
        for sid, s in b["scenes"].items():
            print(f"   {sid:4s} pass {s['pass_rate']:.2f}  (n = {s['n']})")
    return doc


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        score(sys.argv[2:] or sorted(str(p) for p in OUT.glob("*/*") if p.is_dir()))
