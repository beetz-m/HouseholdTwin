"""Regulated peeling (food/avocado_peel_control.py) against (a) the fixed feedback rule (avocado_vignette.peel_skin)
and (b) the ablation 'strip at 90 deg + patch paring, no corridor, no re-planning', per true stage, on the same
fruits; belief: stage ~ N(truth + bias, 0.4) (the benchmark's sd at exam), skin thickness from the register prior.
-> test_reports/peel_regulation_eval.json"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from food.params import sample
from food.avocado import Avocado
import food.avocado_vignette as V
import food.avocado_peel_control as PC

N_FRUIT, NP, SD = 40, 300, 0.4
STAGES, PIECES = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0), ("slice", "quarter")
acc = {(s, p): dict(fixed=[], ablation=[], regulated=[], skin_f=[], skin_a=[], skin_r=[], loss_r=[], proj=[], corr=[],
                    alarms=[]) for s in STAGES for p in PIECES}
t0 = time.time()
for f in range(N_FRUIT):                                   # fruit outer: the voxels are built once per fruit
    hp = {k: v for k, v in sample("avocado", 2000 + f).items() if not k.startswith("_")}
    avo = Avocado(2000 + f, overrides=hp)
    for stage in STAGES:
        avo.p["ripeness_stage"] = stage
        for piece in PIECES:
            a = acc[(stage, piece)]
            o = V.peel_skin(avo, np.random.default_rng(f), stage, piece, feedback=True, k=f % 4)
            a["fixed"].append(o.ok); a["skin_f"].append(bool(o.truth["skin_patches"]))
            def belief():
                br = np.random.default_rng(100 + f)
                return (np.clip(stage + br.normal(0, SD * 0.5) + br.normal(0, SD, NP), 1, 5),
                        np.clip(br.normal(1.5, 0.22, NP), 0.9, 2.1), np.full(NP, 1.0 / NP))
            r = PC.peel_regulated(avo, np.random.default_rng(f), *belief(), stage, piece, k=f % 4, fixed_u=("strip", 90.0))
            a["ablation"].append(r["ok"]); a["skin_a"].append(r["truth"]["skin_left_mm2"] > 0)
            r = PC.peel_regulated(avo, np.random.default_rng(f), *belief(), stage, piece, k=f % 4)
            a["regulated"].append(r["ok"]); a["skin_r"].append(r["truth"]["skin_left_mm2"] > 0)
            a["loss_r"].append(r["truth"]["flesh_lost_ml"] / r["truth"]["piece_flesh_ml"])
            a["proj"].append(r["truth"]["projected_p_clean"]); a["corr"].append(r["plans"][0]["in_corridor"])
            a["alarms"].append(len(r["failures"]))
rows = []
for (stage, piece), a in acc.items():
    m = {k: float(np.mean(v)) for k, v in a.items()}
    rows.append(dict(stage=stage, piece=piece, fixed_ok=m["fixed"], ablation_ok=m["ablation"], regulated_ok=m["regulated"],
                     projected_p_clean=m["proj"], skin_left=dict(fixed=m["skin_f"], ablation=m["skin_a"], regulated=m["skin_r"]),
                     regulated_loss_median=float(np.median(a["loss_r"])), corridor_nonempty=m["corr"], alarms_per_piece=m["alarms"]))
    print(f"{piece:7s} st {stage}: clean fixed {m['fixed']:.2f} | 90+paring {m['ablation']:.2f} | regulated {m['regulated']:.2f} "
          f"(projected {m['proj']:.2f}); skin left {m['skin_f']:.2f}/{m['skin_a']:.2f}/{m['skin_r']:.2f}; corridor {m['corr']:.2f}; "
          f"alarms/piece {m['alarms']:.2f}")
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
Path("test_reports/peel_regulation_eval.json").write_text(json.dumps(dict(git=git, n_fruit=N_FRUIT, belief_sd=SD,
    seconds=round(time.time() - t0), status="ILLUSTRATIVE laws (food/avocado_peel_control.py)", rows=rows), indent=1))
print(f"{time.time() - t0:.0f} s")
