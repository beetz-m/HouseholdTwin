"""Choose the strike speed by mental simulation (food/egg_crack.py strike + open_up): for an egg instance and a strike
surface, the outcome distribution per speed over seeded trials. Writes data/egg_strike_speed_<surface>.json.
    python3 scripts/egg_strike_speed.py [INSTANCE] [SURFACE]"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from food import egg_crack as EC  # noqa: E402
from food.dynamics import EggTruth  # noqa: E402
from food.egg import Egg  # noqa: E402

inst = sys.argv[1] if len(sys.argv) > 1 else "3"   # an instance, or "pop" for instances 1-30 (uncertainty over the egg)
surface = sys.argv[2] if len(sys.argv) > 2 else "oak_board"
polar_deg = float(sys.argv[3]) if len(sys.argv) > 3 else 90.0    # where on the shell it strikes: 90 equator, 0 pole
insts = list(range(1, 31)) if inst == "pop" else [int(inst)]
eggs = [Egg(i) for i in insts]
per = 300 // len(eggs) or 1
rows = []
for v in np.round(np.arange(0.2, 1.61, 0.1), 2):
    c, ok, shards, yolk_whole = Counter(), 0, [], 0
    n = 0
    for egg in eggs:
      for seed in range(per):
        n += 1
        rng = np.random.default_rng(seed)
        t = EggTruth(egg, egg.V_outer * 1087)
        r = EC.strike(t, float(v), {"kind": "flat", "surface": surface}, rng, polar=np.radians(polar_deg))
        c[r.state] += 1
        if r.state in ("check", "cracked_open"):
            good, yolk, sh = EC.open_up(t, rng, age_days=egg.p.get("age_days", 7.0))
            ok += good and yolk == "whole" and sh == 0
            shards.append(sh)
    rows.append(dict(v=float(v), outcomes=dict(c), clean_open=round(ok / n, 3),
                     mean_shards_in_cup=round(float(np.mean(shards)), 2) if shards else None))
best = max(rows, key=lambda r: (r["clean_open"], -r["v"]))
out = dict(instance=inst, instances=insts, surface=surface, polar_deg=polar_deg, trials=per * len(eggs), rows=rows, best=best,
           status="SIMULATION (food/egg_crack.py; strike-model constants ILLUSTRATIVE)")
(ROOT / f"data/egg_strike_speed_{surface}_{inst}{'' if polar_deg == 90 else f'_polar{int(polar_deg)}'}.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"v {r['v']:.1f} m/s  clean open {r['clean_open']:.2f}  {r['outcomes']}  shards {r['mean_shards_in_cup']}")
print("best", best["v"], best["clean_open"])
