"""Run avocado preparation episodes in emulation mode on the scene-graph template, with a learned belief.

  1. world      law constants of a world (default: one draw from the causal model's prior: the laws are unknown to
                the robot) and hidden fruit drawn from it;
  2. learning   the robot's population belief learned over --learn earlier fruit (food/avocado_scm.Population);
  3. episodes   for each new fruit: look, squeeze, then per step the template state (food/avocado_sgt), the enabled
                tokens with predicted outcome probabilities and their epistemic intervals (FruitBelief.predict), a
                chance-constrained choice, the world's outcome, the belief update;
  4. outputs    per step a belief layer over the template's state stage (USD overs: ripeness, seed interface,
                dark-matter share, per-token predictions), and at the twist the L2 escalation: physics samples drawn
                from the belief written into copies of the state's MJCF (bond capacities) for a simulator run.

Policy (the mission's bounds, cram/avocado_agent.py choose_route): a step is admissible when P(stuck) <= 0.05 and
P(torn) <= 0.6. The twist torque limit is the lowest of 0.3 / 0.6 / 1.0 / 1.5 N m that is admissible. If none is,
and the fruit is still unripe (ripeness < 3.5), wait 24 h and re-predict (at most 3 times); else take the quartering
route. If the epistemic interval of a bound straddles it, the step is marked ESCALATE (decide only after the L2
simulator samples, or gather more evidence); this run records the samples, it does not step the simulator.

    ~/Documents/LabAutomationTwin/env_cad/bin/python -I scripts/avocado_emulate.py [--learn 30] [--fruits 5] [--world-seed 11]
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from food import avocado_emulation as EM  # noqa: E402
from food import avocado_scm as M  # noqa: E402
from food import avocado_sgt as T  # noqa: E402
from food import params as PR  # noqa: E402

BOUNDS = dict(stuck=0.05, torn=0.6)
OUT = ROOT / "assets/food/avocado_4/sgt/episodes"


def project(S):
    return frozenset(x for x in S if not x.startswith(T.GEOMETRY_IRRELEVANT))


def next_S(S, token, at, branch):
    AX, inst = T.l3().AXIOMS, T.l3().inst
    A_, R_ = AX[token]["branches"][branch]
    return frozenset((set(S) | {inst(x, at) for x in A_}) - {inst(x, at) for x in R_})


def admissible(pred):
    st, tn = pred.get("stuck", dict(p=0, lo=0, hi=0)), pred.get("torn", dict(p=0, lo=0, hi=0))
    ok = st["p"] <= BOUNDS["stuck"] and tn["p"] <= BOUNDS["torn"]
    straddle = (st["lo"] <= BOUNDS["stuck"] < st["hi"]) or (tn["lo"] <= BOUNDS["torn"] < tn["hi"])
    return ok, straddle


def belief_layer(path, state_usda, step, bel, preds):
    lat = bel.latents()
    L = ["#usda 1.0", "(", f'    "Belief layer of step {step}: the robot\'s beliefs over the world stage (emulation)."',
         f"    subLayers = [@{state_usda.resolve()}@]", ")", "", 'over "Avocado"', "{",
         f"    custom double belief:ripeness_mean = {lat['ripeness']['mean']:.4f}",
         f"    custom double belief:ripeness_sd = {lat['ripeness']['sd']:.4f}",
         f"    custom double belief:seedInterface_kPa = {lat['ln_tau']['tau_kPa']:.4f}",
         f"    custom double belief:seedInterface_lnSd = {lat['ln_tau']['sd']:.4f}",
         f"    custom double belief:ownShareOfInterfaceVariance = {lat['own_share_of_ln_tau_variance']:.4f}",
         f"    custom double belief:pCoatStaysInFlesh = {lat['p_coat_stays_in_flesh']:.4f}",
         f'    custom string belief:lawHypotheses = "{json.dumps(lat["hypotheses"]).replace(chr(34), chr(39))}"',
         '    over "Tokens"', "    {"]
    for tok, (args, pred) in preds.items():
        L.append(f'        over "{tok}"' if tok.isidentifier() else f'        over "{re.sub(r"[^A-Za-z0-9_]", "_", tok)}"')
        L.append("        {")
        L.append(f'            custom string belief:args = "{json.dumps(args).replace(chr(34), chr(39))}"')
        for b, d in pred.items():
            n = re.sub(r"[^A-Za-z0-9]", "_", b)
            L.append(f"            custom double3 belief:p_{n} = ({d['p']:.4f}, {d['lo']:.4f}, {d['hi']:.4f})")
        L.append("        }")
    L += ["    }", "}", ""]
    path.write_text("\n".join(L))


def escalate(state_xml, samples, stem):
    """Copies of the state's MJCF with the bond capacities of each belief sample (L2 fidelity)."""
    files = []
    if not state_xml.exists():
        return files
    src = state_xml.read_text()
    for i, smp in enumerate(samples):
        txt = src
        for bond_kind, cap in smp["caps_Nm"].items():
            name = {"SeedFleshBond:b": "Seed_HalfB", "SeedFleshBond:a": "Seed_HalfA"}.get(bond_kind)
            if name:
                txt = re.sub(rf'(name="bond:{name}:torque_cap_Nm" data=")[^"]*', rf"\g<1>{cap:.6g}", txt)
        f = OUT / f"{stem}_L2_{i}.xml"
        f.write_text(txt)
        files.append(f.name)
    return files


def run_fruit(pop, th_world, fid, seed, inst, index):
    """One new fruit of the world, prepared with the learned belief (fid labels its output files)."""
    world = EM.HiddenFruit.draw(th_world, seed, register_seed=10000 + seed)
    bel = EM.FruitBelief(pop, world.geom)
    S = T.INIT
    log, waits = [], 0

    def act(token, args, preds=None, note=""):
        nonlocal S
        at = {"seen": True, "switches": [], **args}
        before = bel.latents()
        branch, obs = world.step(token, args, S)
        if token not in ("Look",):
            S = next_S(S, token, at, branch)
        bel.observe(token, args, obs)
        key = T.state_key(project(S))
        conf = index["states"].get(key, {}).get("configuration")
        step = len(log)
        rec = dict(step=step, token=token, args=args, branch=branch, obs=obs, state=key, configuration=conf,
                   note=note, latents_before=before, latents=bel.latents())
        if preds is not None:
            rec["predicted"] = preds.get(token, preds.get(f"{token}@{args.get('T_max_Nm')}", (None, None)))[1]
            rec["candidates"] = {k: v[1] for k, v in preds.items()}
            stage_usda = OUT.parent / f"{conf}.usda" if conf else None
            if stage_usda and stage_usda.exists():
                belief_layer(OUT / f"fruit{fid}_step{step}_belief.usda", stage_usda, step, bel, preds)
                rec["belief_layer"] = f"fruit{fid}_step{step}_belief.usda"
        log.append(rec)
        return branch

    act("Look", {})
    act("SqueezeTest", dict(F_max_N=2.0, instrument="probe"))
    # decide wait / halve / quarter BEFORE the first irreversible step: the twist's prediction does not need the cut
    # (a full cut is assumed; the cut's own outcome is predicted separately); waiting a day with a scored fruit
    # would leave cut flesh exposed
    while True:
        cands = {f"TwistApart@{t}": (dict(T_max_Nm=t), bel.predict("TwistApart", dict(T_max_Nm=t)))
                 for t in (0.3, 0.6, 1.0, 1.5)}
        choice = next(((k, a) for k, (a, p) in cands.items() if admissible(p)[0]), None)
        if choice is None and bel.latents()["ripeness"]["mean"] < 3.5 and waits < 3:
            waits += 1
            act("Waiting", dict(hours=24.0), cands, "no admissible twist and still unripe: wait a day, uncut")
            continue
        break
    act("CutRoundSeed", dict(F_max_N=40.0), {"CutRoundSeed": ({}, bel.predict("CutRoundSeed", dict(F_max_N=40.0)))})
    if "Scored(Avocado)" not in S:
        log[-1]["note"] = "cut incomplete: stop (recovery not in this policy)"
        return log, world
    while True:
        cands = {f"TwistApart@{t}": (dict(T_max_Nm=t), bel.predict("TwistApart", dict(T_max_Nm=t)))
                 for t in (0.3, 0.6, 1.0, 1.5)}       # re-predicted after the cut (its force informs the flesh)
        choice = next(((k, a) for k, (a, p) in cands.items() if admissible(p)[0]), None)
        if choice is not None:
            k, a = choice
            straddle = admissible(cands[k][1])[1]
            note = "admissible" + (" but an epistemic interval straddles a bound: ESCALATE" if straddle else "")
            if straddle:
                key = T.state_key(project(S))
                conf = index["states"].get(key, {}).get("configuration")
                samples = bel.physics_samples(8, seed)
                files = escalate(OUT.parent / f"{conf}.xml", samples, f"fruit{fid}_twist")
                note += f" (L2 samples: {len(files)} MJCF variants)"
            b = act("TwistApart", a, cands, note)
            break
        qp = bel.predict("QuarterRoundSeed", dict(F_max_N=40.0))
        act("QuarterRoundSeed", dict(F_max_N=40.0), {**cands, "QuarterRoundSeed": ({}, qp)},
            "no admissible twist: quartering route")
        for kq in (1, 2, 3, 4):
            if "Quartered(Avocado)" not in S:
                break
            a = dict(k=kq, T_max_Nm=1.0)
            act("LiftQuarter", a, {"LiftQuarter": (a, bel.predict("LiftQuarter", a))})
        if "SeedIn(Q4)" in S:                           # the last quarter carries the seed: pit it (L3 PitQuarter)
            a = dict(k=4, F_max_N=25.0)
            act("PitQuarter", a, {"PitQuarter": (a, bel.predict("PitQuarter", a))},
                "the last quarter came off with the seed: lever it out before serving (pi_seed)")
        lifted = [q for q in ("Q1", "Q2", "Q3", "Q4") if f"Lifted({q})" in S and f"SeedIn({q})" not in S]
        for q in lifted:
            a = dict(piece=q, feedback=True)
            act("PeelSkin", a, {"PeelSkin": (a, bel.predict("PeelSkin", a))})
        if len(lifted) == 4:
            act("Serve", dict(pieces=lifted), {"Serve": ({}, bel.predict("Serve"))})
        return log, world
    if b == "stuck":
        return log, world
    a = dict(method="spoon", F_max_N=25.0)
    b = act("RemoveSeed", a, {"RemoveSeed": (a, bel.predict("RemoveSeed", a))})
    if "TestaIn(Cavity)" in S:
        act("PeelSeedCoat", dict(passes=1), {"PeelSeedCoat": ({}, bel.predict("PeelSeedCoat"))})
    if "SeedOut(HalfA)" in S and "TestaIn(Cavity)" not in S:
        act("Serve", dict(pieces=["HalfA", "HalfB"]), {"Serve": ({}, bel.predict("Serve"))})
    return log, world


def main():
    a = sys.argv
    n_learn = int(a[a.index("--learn") + 1]) if "--learn" in a else 30
    n_fruit = int(a[a.index("--fruits") + 1]) if "--fruits" in a else 5
    wseed = int(a[a.index("--world-seed") + 1]) if "--world-seed" in a else 11
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    index = json.loads((OUT.parent / "index.json").read_text())
    worlds = (a[a.index("--worlds") + 1] if "--worlds" in a else "draw,coded").split(",")
    runs, summary = [], {}
    inst = T.load_instance()
    for wname in worlds:
        if wname == "coded":                             # the twin's coded laws (A/A at the prior medians)
            th_world = {k: float(v) for k, v in M.CODE_LAWS.items()}
        else:                                            # a draw of the laws: coat loosens, weaker interface fails
            rng = np.random.default_rng(wseed)
            th_world = {k: float(v[0]) for k, v in M.sample_prior(rng, 1).items() if k in M.PRIORS}
            th_world.update(H_tau=1, H_clean=1)
        pop = M.Population(1500, seed=wseed)
        design_rng = np.random.default_rng(wseed + 1)
        for i in range(n_learn):                         # earlier fruit, recorded as event lists (one likelihood
            d = dict(T_max=float(np.exp(design_rng.uniform(np.log(0.05), np.log(0.6)))),   # for learning and loop)
                     F_spoon=float(np.exp(design_rng.uniform(0, np.log(25)))), F_cut=40.0)
            pop.update(EM.protocol_fruit(th_world, 20000 + i, 20000 + i, d))
        summary[wname] = dict(world=th_world, hypotheses=pop.hypothesis_posterior())
        print(f"[{wname}] learned over {n_learn} fruit: {pop.hypothesis_posterior()} ({time.time() - t0:.0f} s)",
              flush=True)
        for fid in range(n_fruit):
            log, world = run_fruit(pop, th_world, f"{wname}{fid}", 500 + fid, inst, index)
            runs.append(dict(fruit=f"{wname}{fid}", world=wname,
                             truth=dict(s0=world.s0, coat=world.coat, zU=world.zU, zG=world.zG), steps=log))
            print(f"fruit {wname}{fid} (s0 {world.s0:.2f}, coat {world.coat}): " +
              " -> ".join(f"{r['token']}[{r['branch']}]" + (
                  f"(p {r['predicted'][r['branch']]['p']:.2f} [{r['predicted'][r['branch']]['lo']:.2f},"
                  f"{r['predicted'][r['branch']]['hi']:.2f}])" if r.get("predicted") and r['branch'] in r['predicted'] else "")
                  for r in log), flush=True)
    rep = dict(worlds=summary, learned_on=n_learn, bounds=BOUNDS, fruits=runs, seconds=round(time.time() - t0))
    (ROOT / "test_reports/avocado_emulation.json").write_text(json.dumps(rep, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
