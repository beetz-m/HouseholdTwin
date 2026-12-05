"""Ablation of scripts/peel_regulation_eval.py: the strip at a fixed 90 deg, no re-planning, only the recovery (patch
paring) - separates what the corridor/parameter choice adds from what the recovery adds. -> test_reports/peel_regulation_ablation.json"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from food.params import sample
from food.avocado import Avocado
import food.avocado_peel_control as PC
PC.plan = lambda pc, *a, **k: (PC.Plan(("strip", 90.0), 0, 0, 0, 0, False, []), [])   # fixed angle, no re-planning
rows = []
for stage in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
    ok = 0; skin = 0
    for f in range(40):
        hp = {k: v for k, v in sample("avocado", 2000 + f).items() if not k.startswith("_")}
        avo = Avocado(2000 + f, overrides=hp); avo.p["ripeness_stage"] = stage
        br = np.random.default_rng(100 + f)
        bs = np.clip(stage + br.normal(0, 0.2) + br.normal(0, 0.4, 300), 1, 5); bk = np.clip(br.normal(1.5, 0.22, 300), .9, 2.1)
        r = PC.peel_regulated(avo, np.random.default_rng(f), bs, bk, np.full(300, 1/300), stage, "slice", k=f % 4)
        ok += r["ok"]; skin += r["truth"]["skin_left_mm2"] > 0
    rows.append(dict(stage=stage, piece="slice", fixed90_paring_ok=ok / 40, skin_left=skin / 40))
    print(f"slice st {stage}: fixed 90 deg + patch paring: clean {ok/40:.2f}, skin left {skin/40:.2f}")
Path("test_reports/peel_regulation_ablation.json").write_text(json.dumps(dict(status="ILLUSTRATIVE laws", rows=rows), indent=1))
