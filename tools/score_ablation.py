"""Ablation scorer for the hybrid arms: routes, beliefs beyond 2 sd (stage mean/sd against the true stage at decision),
the largest single-fruit release-view log-likelihood ratio, final P(energy), then tools/score_krr.py.

    python tools/score_ablation.py hyb3_S hyb3a_S hyb3b_S
"""
import json, sys, subprocess
from pathlib import Path
from collections import Counter
R = Path.home()/'WORK/HouseholdTwin'
for tag in sys.argv[1:]:
    d = R/'data/benchmark'/tag/'hybrid'
    files = sorted(p for p in d.glob('[0-9]*.json'))
    routes = Counter(); z = []
    for p in files:
        j = json.load(open(p)); routes[str(j['route'])] += 1
        b, t = j['belief'], j['truth']
        ts = t.get('stage_at_decision') if t.get('stage_at_decision') is not None else t['stage']
        if b.get('stage_sd'): z.append(abs(b['stage_mean'] - ts) / b['stage_sd'])
    sm = json.load(open(d/'self_model.json'))['release_form']
    llr = [abs(h['llr']) for h in sm['history']]
    pe = sm['history'][-1]['p_energy'] if sm['history'] else None
    out = subprocess.run([str(Path.home()/'.virtualenvs/cramera-assist/bin/python'), 'tools/score_krr.py', str(d)], cwd=R, capture_output=True, text=True).stdout
    print(f'== {tag}: n={len(files)} routes={dict(routes)} beyond2sd={sum(x>2 for x in z)}/{len(z)} maxz={max(z):.2f} max|llr|={max(llr):.2f} P(energy)={pe}')
    print(out.strip())
