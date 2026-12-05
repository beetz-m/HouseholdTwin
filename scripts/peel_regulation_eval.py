"""Regulated peeling (food/avocado_peel_control.py) against the fixed feedback rule (avocado_vignette.peel_skin),
per true stage, on the same fruit; belief: stage ~ N(truth + bias, 0.4) (the benchmark's sd at exam), skin thickness
from the register prior. Writes test_reports/peel_regulation_eval.json."""
import json, subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from food.params import sample
from food.avocado import Avocado
import food.avocado_vignette as V
import food.avocado_peel_control as PC

N_FRUIT, NP, SD = 40, 300, 0.4
rows = []
for stage in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
    for piece in ("slice", "quarter"):
        old = new = 0; loss_o = []; loss_n = []; skin_o = skin_n = 0; corr = 0; proj = []; fails = 0
        for f in range(N_FRUIT):
            hp = {k: v for k, v in sample("avocado", 2000 + f).items() if not k.startswith("_")}
            avo = Avocado(2000 + f, overrides=hp); avo.p["ripeness_stage"] = stage
            rng = np.random.default_rng(f)
            o = V.peel_skin(avo, rng, stage, piece, feedback=True, k=f % 4)
            old += o.ok; skin_o += bool(o.truth["skin_patches"]); loss_o.append(o.truth["flesh_lost_ml"] / o.truth["piece_flesh_ml"])
            br = np.random.default_rng(100 + f)
            bs = np.clip(stage + br.normal(0, SD * 0.5) + br.normal(0, SD, NP), 1, 5)
            bk = np.clip(br.normal(1.5, 0.22, NP), 0.9, 2.1)
            bw = np.full(NP, 1.0 / NP)
            r = PC.peel_regulated(avo, np.random.default_rng(f), bs, bk, bw, stage, piece, k=f % 4)
            new += r["ok"]; skin_n += r["truth"]["skin_left_mm2"] > 0
            loss_n.append(r["truth"]["flesh_lost_ml"] / r["truth"]["piece_flesh_ml"])
            corr += r["plans"][0]["in_corridor"]; proj.append(r["truth"]["projected_p_clean"]); fails += len(r["failures"])
            first_u = r["plans"][0]["u"]
        rows.append(dict(stage=stage, piece=piece, fixed_ok=old / N_FRUIT, regulated_ok=new / N_FRUIT,
                         fixed_skin_left=skin_o / N_FRUIT, regulated_skin_left=skin_n / N_FRUIT,
                         fixed_loss_median=float(np.median(loss_o)), regulated_loss_median=float(np.median(loss_n)),
                         corridor_nonempty=corr / N_FRUIT, projected_p_clean=float(np.mean(proj)),
                         detected_failures_per_piece=fails / N_FRUIT, last_first_u=list(first_u)))
        r_ = rows[-1]
        print(f"{piece:7s} st {stage}: clean fixed {r_['fixed_ok']:.2f} -> regulated {r_['regulated_ok']:.2f} "
              f"(projected {r_['projected_p_clean']:.2f}); skin left {r_['fixed_skin_left']:.2f} -> {r_['regulated_skin_left']:.2f}; "
              f"loss med {r_['fixed_loss_median']:.3f} -> {r_['regulated_loss_median']:.3f}; corridor {r_['corridor_nonempty']:.2f}; "
              f"first u {first_u}; failures/piece {r_['detected_failures_per_piece']:.1f}")
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
Path("test_reports/peel_regulation_eval.json").write_text(json.dumps(dict(git=git, n_fruit=N_FRUIT, belief_sd=SD,
    status="ILLUSTRATIVE laws (food/avocado_peel_control.py)", rows=rows), indent=1))
