"""Monte Carlo spread of the SMC posterior: same world (A0 of the evaluation), same 40 fruit, a different sampler seed
(argv[1]); prints the posterior quantiles of every constant and P(true laws)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/home/mbeetz/Documents/HouseholdTwin"); sys.path.insert(0, "/home/mbeetz/Documents/HouseholdTwin/scripts")
import numpy as np
import avocado_scm_eval as E
from food import avocado_scm as M
seed = int(sys.argv[1]); Mp = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
th = E.world("A", 1)
train = E.fruits(th, 40, 1)
pop = M.Population(Mp, seed=100 + seed)
for ep in train:
    pop.update(ep)
cov, mass = E.coverage(pop, th)
out = dict(seed=seed, M=Mp, mass_true=mass, accept=pop.accept, switches=pop.switches[-6:],
           coverage={k: dict(q05=v["q05"], q95=v["q95"], true=v["true"], covered=v["covered"]) for k, v in cov.items()},
           unique=int(len({tuple(round(float(pop.th[k][i]), 6) for k in M.PRIORS) for i in range(pop.M)})))
Path(f"/home/mbeetz/Documents/HouseholdTwin/test_reports/avocado_scm_diag_{seed}_{Mp}.json").write_text(json.dumps(out, indent=1, default=float))
print("done", seed, Mp, mass, out["unique"])
