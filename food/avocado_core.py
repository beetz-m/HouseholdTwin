"""The SDT core belief (docs/SDT_CORE_PLAN.md, phase 1): ONE belief about one fruit, built from the two that existed.

Before (tag baseline-disconnected-2026-12-07) the twin had two unlinked beliefs: A = food/avocado_belief.AvocadoBelief
(register particle filter: size, shape, seed, ripeness) and B = food/avocado_emulation.FruitBelief (causal-model
latents x population laws), and B took the fruit's geometry from the hidden truth ("treated as known"). Under the same
evidence they contradicted each other on P(clean twist) for 26 of 199 fruit (data/coherence/baseline.json); the laws
are identical, the measurement idealizations differ (docs/ABSTRACTION_LEDGER.md).

The core keeps ONE evidence log and derives everything from it:
    geometry   A's particle filter, fed only the geometry channels (calliper, scale, photo shape, stem button, seed
               length and blade depths); it estimates what B used to read from the truth
    mechanics  B's causal model on the current geometry estimate, fed every ripeness and mechanical channel (look,
               squeeze, waiting, cut, twist, lift, pit, scrape, slice, peel): one law per interface, one ripeness
Each part is rebuilt by replaying the log, so the belief is a function of (prior, evidence): its version is a hash of
the log, and merging the beliefs of two equated designators is the union of their logs (exact when the channels are
conditionally independent given the fruit, as the measurement models assume).

Grounding hypotheses (avocado-krr-dl.md GroundingHypothesis): nodes(n) draws n explicit executable SDT nodes
w = (theta, xi, x0) with geometry, each a hypothesis about what the fruit's designator grounds in, with weight 1/n.

Geometry uncertainty reaches the mechanics through a mixture over K geometry draws (v2; v1 used the posterior-mean
geometry and was overconfident: 90 % ripeness coverage 0.71 after pitting, data/coherence/core_v1.json).
Limits (stated, not hidden): A's skin-colour channel is not routed (B's 'Look' with a photo ripeness reading is); the bruise state
is not part of the core yet (A's squeeze bruise flag).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from food import avocado_belief as AB
from food import avocado_emulation as EM
from food import avocado_scm as M
from food import params as PR

GEOMETRY_KINDS = {"length_mm", "diameter_mm", "mass_g", "photo_shape", "stem_button", "seed_length_mm", "seed_depths"}
MECHANICS_TOKENS = {"Look", "Waiting", "SqueezeTest", "CutRoundSeed", "QuarterRoundSeed", "TwistApart", "LiftQuarter",
                    "RemoveSeed", "PitQuarter", "PeelSeedCoat", "SlicePiece", "PeelSkin"}
# The core's validity range, declared 2026-12-07 BEFORE it was evaluated (tools/core_eval.py, data/coherence/core_v3.json):
# the geometry mixture must keep at least 1/8 of its K = 64 components effective (ledger A-mixture: ESS 9-23 on spot
# checks). The other effective sample sizes are recorded, not thresholded.
VALIDITY = dict(ess_mix_min=8.0)
GEOM_KEYS = ("seed_length", "seed_width_ratio", "diameter_D", "skin_thickness", "length_L")
# skin cut resistance (N/mm) is a random register parameter (ANALOGUE, lognormal median 0.45) that no geometry channel
# observes; avocado_scm.geometry_of used to fall back to 2.25 when it was missing (5x the median; now it raises).
# The core draws it per mixture component from its register prior.
SKIN_CUT = PR.AVOCADO["skin_cut_resistance"][1]


def geometry_event(eid, kind, value, t_h=0.0, source="sim"):
    if kind not in GEOMETRY_KINDS:
        raise ValueError(f"not a geometry channel: {kind}")
    return dict(id=eid, channel="geometry", kind=kind, value=value, t_h=t_h, source=source)


def mechanics_event(eid, token, args, obs, t_h=0.0, source="sim"):
    if token not in MECHANICS_TOKENS:
        raise ValueError(f"not a mechanics token: {token}")
    return dict(id=eid, channel="mechanics", token=token, args=args, obs=obs, t_h=t_h, source=source)


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


@dataclass
class CoreBelief:
    pop: M.Population
    nA: int = 3000
    seed: int = 0
    events: list = field(default_factory=list)
    K: int = 64

    def __post_init__(self):
        self._ids = {e["id"] for e in self.events}
        self._geo = self._mech = None

    # ------------------------------------------------------------------ the log
    def add(self, ev):
        """Append an event (idempotent by id); every derived part is rebuilt lazily."""
        if ev["id"] in self._ids:
            return False
        self.events.append(ev)
        self._ids.add(ev["id"])
        self._geo = self._mech = None
        return True

    @property
    def version(self):
        """A hash of the evidence up to what the belief cannot distinguish: geometry evidence commutes (sorted by id),
        mechanical evidence is a sequence (kept in order). Equal versions give equal answers."""
        geo = sorted((e for e in self.events if e["channel"] == "geometry"), key=lambda e: e["id"])
        mech = [e for e in self.events if e["channel"] == "mechanics"]
        blob = json.dumps(dict(geometry=[_jsonable(e) for e in geo], mechanics=[_jsonable(e) for e in mech]),
                          sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ the two parts, by replay
    def geometry_belief(self):
        if self._geo is None:
            a = AB.AvocadoBelief.prior(n=self.nA, seed=self.seed)
            rng = np.random.default_rng(self.seed)
            for e in self.events:
                if e["channel"] == "geometry":
                    a.observe(AB.Observation(e["kind"], e["value"], e.get("t_h", 0.0), e.get("source", "")), rng)
            self._geo = a
        return self._geo

    def geometry_estimate(self):
        """The posterior-mean geometry (for reports; the mechanics use the mixture below)."""
        a = self.geometry_belief()
        p = {k: float(np.sum(a.weights * a.particles[k])) for k in GEOM_KEYS}
        return EM.geometry({**p, "skin_cut_resistance": float(SKIN_CUT[1])})   # register median

    def mechanics(self):
        """The causal model as a mixture over K geometry draws from the geometry belief (v2): component k is the
        causal-model belief on geometry draw k, replayed on the mechanical evidence, weighted by its evidence
        p(mechanical events | geometry k). Geometry uncertainty thus reaches every mechanical answer, and mechanical
        evidence (a twist torque, a spoon force) also informs which geometry is likely."""
        if self._mech is None:
            a = self.geometry_belief()
            rng = np.random.default_rng(self.seed + 7)
            idx = rng.choice(self.nA, self.K, p=a.weights)
            med, gsd = SKIN_CUT[1], SKIN_CUT[2]                  # register lognormal (median, geometric sd)
            scr = np.exp(rng.normal(np.log(med), np.log(gsd), self.K))
            comps, logz = [], []
            for i, sc in zip(idx, scr):
                g = EM.geometry({**{k: float(a.particles[k][i]) for k in GEOM_KEYS}, "skin_cut_resistance": float(sc)})
                b = EM.FruitBelief(self.pop, g)
                for e in self.events:
                    if e["channel"] == "mechanics":
                        b.observe(e["token"], e["args"], e["obs"])
                ll = b.loglik()
                m = float(ll.max())
                logz.append(m + float(np.log(np.sum(self.pop.w * np.exp(ll - m)))))
                comps.append((int(i), b))
            lz = np.array(logz)
            w = np.exp(lz - lz.max())
            self._scr = scr
            self._mech = (w / w.sum(), comps)
        return self._mech

    # ------------------------------------------------------------------ validity range (ledger A-mixture)
    def validity(self):
        """Effective sample sizes of the core's three approximations and whether the declared range holds:
        the geometry mixture (K components weighted by the mechanical evidence), the geometry filter's particles, and
        the weakest component that carries weight (its causal-model particles). The range is declared in VALIDITY
        before any evaluation; outside it the answers are flagged, not suppressed (docs/ABSTRACTION_LEDGER.md)."""
        w, comps = self.mechanics()
        a = self.geometry_belief()
        ess_mix = float(1.0 / np.sum(w ** 2))
        # after resampling the weights are uniform and degeneracy shows as duplicated particles instead
        distinct = len(np.unique(np.column_stack([np.asarray(a.particles[k]) for k in GEOM_KEYS]), axis=0))
        ess_geom = float(min(1.0 / np.sum(np.asarray(a.weights) ** 2), distinct))
        ess_comp = min(float(1.0 / np.sum(b.weights()[0] ** 2)) for wk, (_, b) in zip(w, comps) if wk >= 0.01)
        inside = ess_mix >= VALIDITY["ess_mix_min"]
        return dict(ess_mix=round(ess_mix, 2), ess_geom=round(ess_geom, 1), ess_comp_min=round(ess_comp, 1),
                    inside=bool(inside))

    # ------------------------------------------------------------------ answers (one belief, one set of laws)
    def ripeness(self):
        w, comps = self.mechanics()
        lat = [b.latents()["ripeness"] for _, b in comps]
        m = float(sum(wk * x["mean"] for wk, x in zip(w, lat)))
        v = float(sum(wk * (x["sd"] ** 2 + x["mean"] ** 2) for wk, x in zip(w, lat)) - m ** 2)
        sd = max(v, 0.0) ** 0.5
        return dict(mean=m, sd=sd, lo=m - 1.645 * sd, hi=m + 1.645 * sd)

    def predict(self, token, args):
        """Branch probabilities mixed over the components (p exact; lo/hi weighted, an approximation)."""
        w, comps = self.mechanics()
        out = {}
        for wk, (_, b) in zip(w, comps):
            for br, d in b.predict(token, args).items():
                o = out.setdefault(br, dict(p=0.0, lo=0.0, hi=0.0))
                for k in ("p", "lo", "hi"):
                    o[k] += wk * d.get(k, d["p"])
        return out

    def p_clean(self, T_max=1.5):
        pr = self.predict("TwistApart", dict(T_max_Nm=T_max))
        c, t = pr.get("clean", dict(p=0.0))["p"], pr.get("torn", dict(p=0.0))["p"]
        return c / max(c + t, 1e-12)

    def p_coat_in_flesh(self):
        w, comps = self.mechanics()
        return float(sum(wk * b.latents()["p_coat_stays_in_flesh"] for wk, (_, b) in zip(w, comps)))

    def size(self):
        a = self.geometry_belief()
        D = AB.derived(a.particles)
        out = {}
        for k, v in (("length_mm", a.particles["length_L"]), ("diameter_mm", a.particles["diameter_D"]),
                     ("seed_length_mm", a.particles["seed_length"]), ("mass_g", D["mass_g"])):
            out[k] = dict(mean=float(np.sum(a.weights * v)), lo=_wq(v, a.weights, 0.05), hi=_wq(v, a.weights, 0.95))
        return out

    def nodes(self, n=16, seed=0):
        """n explicit grounding hypotheses: executable SDT nodes w = (theta, xi, x0) with their geometry, drawn from
        the mixture (a component by its weight, then one draw of its latents and laws)."""
        a = self.geometry_belief()
        w, comps = self.mechanics()
        rng = np.random.default_rng(seed)
        out = []
        for k, c in enumerate(rng.choice(len(comps), n, p=w)):
            i, b = comps[c]
            m = b.physics_samples(n=1, seed=seed * 1000 + k)[0]
            out.append(dict(node=f"w{k}", weight=1.0 / n, x0="INIT",
                            geometry={**{g: float(a.particles[g][i]) for g in GEOM_KEYS},
                                      "skin_cut_resistance": float(self._scr[c])},
                            xi=dict(s=m["s"], tau_kPa=m["tau_kPa"], twist_branch=m["branch"]),
                            theta=dict(hypotheses=m["hypotheses"], E_MPa=m["E_MPa"]), caps_Nm=m["caps_Nm"]))
        return out


def _wq(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q), len(c) - 1)])


def merge(a: CoreBelief, b: CoreBelief) -> CoreBelief:
    """The belief of two equated designators: the union of their evidence logs. Each log keeps its own order; the
    union is sorted stably by time only, so events of one source at the same time stay in the order they were made."""
    seen, evs = set(), []
    for e in a.events + b.events:
        if e["id"] not in seen:
            seen.add(e["id"])
            evs.append(e)
    evs.sort(key=lambda e: e.get("t_h", 0.0))
    return CoreBelief(a.pop, a.nA, a.seed, evs, a.K)
