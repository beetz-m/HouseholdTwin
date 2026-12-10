"""Probabilistic SDT node of an avocado: a particle filter over the fruit's hidden parameters.

State: one particle = one complete candidate avocado (the register's random parameters: size, neck, skin, seed,
ripeness stage, ripening rate, friction, stem button) plus a bruise flag; derived quantities (mass, aspect ratio,
penetrometer force, flesh modulus, squeeze stiffness, seed mass) are computed per particle, so their dependencies
are kept (weighing also informs size, a squeeze also informs ripeness and colour).
Prior: the parameter register (food/params.py AVOCADO), i.e. the population of Hass fruit.
Prediction (Bayesian filtering in time): ripeness advances at the particle's own ripening rate (process noise
ILLUSTRATIVE); a squeeze harder than the particle's bruise threshold sets its bruise flag.
Update: each observation multiplies the weights by its likelihood (measurement models below, noise levels stated
with each); systematic resampling with a small regularising jitter when the effective sample size drops.
The distributions are written into the SDT belief layer (per variable: mean, sd, 5/50/95 % quantiles, a histogram
and the support) and the particle set into a sidecar file.
"""

import json
import math
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from . import params as PR
from .avocado import flesh_E_MPa, penetrometer_force, skin_colour  # noqa: F401  (skin_colour: colour model doc)

RANDOM = ["length_L", "diameter_D", "neck", "skin_thickness", "pebble_scale", "seed_length", "seed_width_ratio",
          "seed_offset", "ripeness_stage", "ripening_rate", "friction_skin_rubber", "stem_button_length"]
MECH = ["interface_strength_factor", "flesh_strength_factor",   # the fruit's own strength factors (hybrid mechanism)
        "flesh_modulus_residual",                               # and its modulus (U_E = U_f^c R, stiffness-strength invariant)
        "squeeze_fruit_bias"]                                   # and its deviation from the squeeze FEM table
UNITS = {"length_L": "mm", "diameter_D": "mm", "neck": "1", "skin_thickness": "mm", "pebble_scale": "mm",
         "seed_length": "mm", "seed_width_ratio": "1", "seed_offset": "mm", "ripeness_stage": "1..5",
         "ripening_rate": "stage/d", "friction_skin_rubber": "1", "stem_button_length": "mm", "mass_g": "g",
         "aspect_L_over_D": "1", "penetrometer_N": "N", "flesh_E_MPa": "MPa", "squeeze_k_N_per_mm": "N/mm",
         "seed_mass_g": "g", "flesh_mass_g": "g", "bruised": "P", "testa_adheres_to_flesh": "P", "release_energy_form": "P",
         "interface_strength_factor": "1", "flesh_strength_factor": "1", "flesh_modulus_residual": "1",
         "flesh_modulus_factor": "1", "squeeze_fruit_bias": "1"}
SQUEEZE_STAGE = np.array([1.0, 2.0, 3.0, 4.0, 4.5, 5.0])
SQUEEZE_K = np.array([7.0, 5.4, 3.3, 2.4, 2.1, 1.8])       # register squeeze_stiffness_model (DERIVED, FEM table)


@dataclass
class Observation:
    kind: str                 # length_mm, mass_g, photo_shape, skin_colour, squeeze, stem_button, seed_length_mm, peel
    value: dict
    time_h: float
    source: str
    note: str = ""


# %% derived quantities per particle
def body_volume_m3(L, D, neck, n=160):
    """Volume of the twin's body of revolution (food/avocado.py meridian) for arrays of L, D (m) and neck."""
    s = np.linspace(0.0, 1.0, n)
    x = (s - 0.5)[None, :] * L[:, None]
    w = 0.13 * L[:, None]
    y = D[:, None] / 2 * np.sqrt(np.clip((L[:, None] ** 2 - 4 * x ** 2) / (L[:, None] ** 2 + 8 * w * x + 4 * w ** 2),
                                         0, None))
    g = np.clip((s - 0.45) / 0.45, 0, 1)[None, :]
    y = y * (1 - neck[:, None] * g ** 2 * (3 - 2 * g))
    return np.trapezoid(np.pi * y ** 2, x, axis=1)


def derived(P):
    """Derived quantities of every particle (dict of arrays)."""
    reg = PR.AVOCADO
    L, D = P["length_L"] * 1e-3, P["diameter_D"] * 1e-3
    V = body_volume_m3(L, D, P["neck"])
    sl = P["seed_length"] * 1e-3
    sw = P["seed_width_ratio"] * sl
    Vs = 4 / 3 * np.pi * (sl / 2) * (sw / 2) ** 2
    rho_f, rho_s = reg["flesh_density"][1], reg["seed_density"][1]
    m = ((V - Vs) * rho_f + Vs * rho_s) * 1.021              # calibrated on the built twins (denser skin; DERIVED)
    stage = P["ripeness_stage"]
    if ("flesh_modulus_residual" in P and "flesh_strength_factor" in P     # the fruit's own modulus (the squeeze FEM
            and os.environ.get("AVOCADO_STIFFNESS_INVARIANT", "1") != "0"):  # (ablation switch: 0 = stage modulus)
        from . import avocado_materials as MAT                          # table is linear elastic: k scales with E)
        U_E = MAT.modulus_factor(P["flesh_strength_factor"], P["flesh_modulus_residual"])
    else:
        U_E = 1.0
    return {"mass_g": m * 1e3, "aspect_L_over_D": P["length_L"] / P["diameter_D"],
            "penetrometer_N": penetrometer_force(stage), "flesh_E_MPa": flesh_E_MPa(stage) * U_E,
            "squeeze_k_N_per_mm": np.interp(stage, SQUEEZE_STAGE, SQUEEZE_K) * U_E * P.get("squeeze_fruit_bias", 1.0),
            "seed_mass_g": Vs * rho_s * 1e3,
            "flesh_mass_g": (V - Vs) * rho_f * 1e3, "bruised": P["bruised"].astype(float),
            "testa_adheres_to_flesh": P["testa_flesh"].astype(float) if "testa_flesh" in P else np.zeros(len(L)),
            **({"release_energy_form": P["energy_form"].astype(float)} if "energy_form" in P else {}),
            **{k: P[k] for k in MECH if k in P},
            **({"flesh_modulus_factor": U_E} if not np.isscalar(U_E) else {})}


def seed_depths_mm(P):
    """Flesh depths a blade feels round the seed (side, top, bottom; mm) for every particle, from the twin's meridian
    and seed placement (seed centre at -0.10 L on the axis; seed coat + endocarp ~0.5 mm)."""
    L, D = P["length_L"], P["diameter_D"]
    zc = -0.10 * L
    sl, sw = P["seed_length"], P["seed_width_ratio"] * P["seed_length"]
    w = 0.13 * L
    y = D / 2 * np.sqrt(np.clip((L ** 2 - 4 * zc ** 2) / (L ** 2 + 8 * w * zc + 4 * w ** 2), 0, None))
    g = 0.5
    return dict(side=y - sw / 2 - g, top=L / 2 - (zc + sl / 2) - g, bottom=(zc - sl / 2 + g) + L / 2)


def seed_half_interface(P):
    """Half the seed surface (m2) and the lever arm (m) per particle (as food/avocado_process.seed_interface)."""
    a, b = P["seed_length"] / 2e3, P["seed_width_ratio"] * P["seed_length"] / 2e3
    area = 4 * np.pi * ((2 * (a * b) ** 1.6075 + (b * b) ** 1.6075) / 3) ** (1 / 1.6075)
    return area / 2, 0.6 * b


def logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def form_logodds_update(logodds, p_prior, p_post, clip=5.0):
    """Population belief about the release form (hybrid mechanism) after one fruit: add the fruit's evidence (its
    posterior log-odds minus the prior log-odds it started from); |log-odds| capped at ``clip`` so the minority view
    keeps particles. Returns (new log-odds, the fruit's log-likelihood ratio)."""
    llr = logit(p_post) - logit(p_prior)
    return float(np.clip(logodds + llr, -clip, clip)), llr


def layer_thickness(P):
    """The flesh layer between seed and skin per particle, m (avocado_materials.layer_thickness)."""
    W = P["seed_length"] * P["seed_width_ratio"]
    return np.maximum((P["diameter_D"] - W) / 2.0 - P["skin_thickness"], 2.0) * 1e-3


def truth_particle(hp, stage=None):
    """One fruit's parameters as a one-particle set (for its derived quantities: squeeze stiffness, penetrometer force,
    modulus, mass). ``stage`` is the fruit's CURRENT ripeness: the parameter draw ``hp`` holds the stage at drawing
    time, and a fruit that has ripened since must not answer with it (2026-12-09: after the 48 h wait the true
    fruit's squeeze read the stiffness of the exam, pulling every waited belief back to the exam stage)."""
    P = {k: np.array([float(hp[k])]) for k in RANDOM}
    if stage is not None:
        P["ripeness_stage"] = np.array([float(stage)])
    for k in MECH:                                        # the fruit's own factors (its modulus enters the squeeze)
        if k in hp:
            P[k] = np.array([float(hp[k])])
    P["bruised"] = np.array([False])
    P["testa_flesh"] = np.array([hp.get("testa_adheres_to") == "flesh"])
    return P


# %% the filter
@dataclass
class AvocadoBelief:
    n: int
    particles: dict
    weights: np.ndarray
    time_h: float = 0.0
    history: list = field(default_factory=list)
    log_evidence: float = 0.0
    form_llr: float = 0.0          # evidence for the energy view over the strength view from form-informative contacts
    # resample-move (2026-12-10): each candidate's ripeness at every observation since the prior and its ripeness at
    # the prior's time, so a Metropolis move can replay the whole history exactly (None: legacy belief, no moves)
    stage_paths: np.ndarray = None
    stage0: np.ndarray = None
    obs_log: list = field(default_factory=list)
    obs_time_h: list = field(default_factory=list)   # the belief's own clock at each logged observation
    p_energy: float = 0.5
    moves: int = int(os.environ.get("AVOCADO_BELIEF_MOVES", "2"))   # Metropolis sweeps per resampling (0: old jitter)
    move_accept: list = field(default_factory=list)

    @classmethod
    def prior(cls, n=4000, seed=0, p_energy=None):
        """Particles drawn from the register's distributions (the population of Hass fruit). ``p_energy``: the prior
        probability that the energy view governs the seed release (default: the register's; the robot's population
        belief carried across fruit, cram/avocado_vignette_run.population_energy_prior)."""
        draws = [PR.sample("avocado", seed * 100000 + i) for i in range(n)]
        P = {k: np.array([d[k] for d in draws], float) for k in RANDOM}
        P["bruised"] = np.zeros(n, bool)
        P["testa_flesh"] = np.array([d["testa_adheres_to"] == "flesh" for d in draws])   # register choice_str
        for k in MECH:                            # the hybrid mechanism: the fruit's own factors and which form governs
            P[k] = np.array([d[k] for d in draws], float)
        p_en = PR.AVOCADO["release_form_prior_energy"][1] if p_energy is None else float(p_energy)
        P["energy_form"] = np.random.default_rng([seed, 77]).random(n) < p_en
        return cls(n, P, np.full(n, 1.0 / n), stage_paths=np.zeros((n, 0)), stage0=P["ripeness_stage"].copy(),
                   p_energy=p_en)

    # ---------------------------------------------------------------- bookkeeping
    def bounds(self, k):
        spec = PR.AVOCADO[k][1]
        if spec[0] == "normal":
            return spec[3], spec[4]
        if spec[0] == "uniform":
            return spec[1], spec[2]
        if spec[0] == "lognormal":
            return 0.0, np.inf
        return -np.inf, np.inf

    def ess(self):
        return float(1.0 / np.sum(self.weights ** 2))

    def resample(self, rng, jitter=0.05):
        """Systematic resampling. With the history kept (beliefs from ``prior``): resample-move - the copies are
        moved by Metropolis steps that leave the posterior given every observation so far invariant (``move``), so
        the set keeps the spread the evidence leaves. Legacy beliefs: regularising jitter (jitter x the weighted sd),
        which loses spread on quantities no observation informs (docs/OBSERVABILITY_MAP.md)."""
        u = (rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(self.weights), u), self.n - 1)
        if self.stage_paths is not None and self.moves > 0:
            for k in self.particles:
                self.particles[k] = self.particles[k][idx]
            self.stage_paths, self.stage0 = self.stage_paths[idx], self.stage0[idx]
            self.weights = np.full(self.n, 1.0 / self.n)
            self.move(rng, self.moves)
            return
        for k in RANDOM + [m for m in MECH if m in self.particles]:
            v = self.particles[k][idx]
            sd = math.sqrt(np.cov(self.particles[k], aweights=self.weights)) if self.n > 1 else 0.0
            lo, hi = self.bounds(k)
            self.particles[k] = np.clip(v + rng.normal(0, jitter * sd, self.n), lo, hi)
        self.particles["bruised"] = self.particles["bruised"][idx]
        self.particles["testa_flesh"] = self.particles["testa_flesh"][idx]
        if "energy_form" in self.particles:
            self.particles["energy_form"] = self.particles["energy_form"][idx]
        self.weights = np.full(self.n, 1.0 / self.n)

    def _form_evidence(self, lik):
        """log of how much better the energy view explains this observation than the strength view (marginal over the
        rest of the belief): accumulated only for form-informative contacts, so resampling noise never counts."""
        P = self.particles
        if "energy_form" not in P:
            return 0.0
        w, en = self.weights, P["energy_form"]
        if not en.any() or en.all():
            return 0.0
        le = (w * lik * en).sum() / (w * en).sum()
        ls = (w * lik * ~en).sum() / (w * ~en).sum()
        return float(math.log(max(le, 1e-300)) - math.log(max(ls, 1e-300)))

    def _apply(self, lik, obs, rng):
        lik = np.clip(lik, 1e-300, None)
        if obs.kind in ("twist", "quarter_lift", "seed_lift_force", "seed_twist_torque"):
            self.form_llr += self._form_evidence(lik)
        w = self.weights * lik
        z = w.sum()
        self.log_evidence += math.log(max(z, 1e-300))
        self.weights = w / z
        rec = asdict(obs)
        rec["ess_after"] = self.ess()
        self.history.append(rec)
        if self.ess() < self.n / 2:
            self.resample(rng)

    # ---------------------------------------------------------------- prediction
    def predict(self, hours, rng, process_sd_per_day=0.05):
        """Ripening over ``hours``: stage += rate x days + noise (bounded at 5). Process noise ILLUSTRATIVE."""
        d = hours / 24.0
        P = self.particles
        P["ripeness_stage"] = np.clip(P["ripeness_stage"] + P["ripening_rate"] * d +
                                      rng.normal(0, process_sd_per_day * math.sqrt(d), self.n), 1.0, 5.0)
        self.time_h += hours
        self.history.append(dict(kind="predict", value=dict(hours=hours), time_h=self.time_h,
                                 source="ripening model (register ripening_rate)", note="", ess_after=self.ess()))

    # ---------------------------------------------------------------- measurement models
    def observe(self, obs, rng):
        """Bayesian update with one observation (likelihood per particle). The particles' ripeness at this moment
        is kept (``stage_paths``), so a resample-move step can later replay the whole history exactly."""
        lik = self.likelihood(obs, self.particles)
        if self.stage_paths is not None:
            self.stage_paths = np.column_stack([self.stage_paths, self.particles["ripeness_stage"]])
            self.obs_log.append(obs)
            self.obs_time_h.append(self.time_h)
        self._apply(lik, obs, rng)

    def likelihood(self, obs, P):
        """The likelihood of ``obs`` for every candidate in ``P`` (a squeeze also sets the bruise flag in ``P``)."""
        Dv, v = derived(P), obs.value
        n = len(P["ripeness_stage"])
        k = obs.kind
        if k == "length_mm":                                  # calliper, sd 1 mm (ILLUSTRATIVE)
            lik = np.exp(-0.5 * ((P["length_L"] - v["value"]) / v.get("sd", 1.0)) ** 2)
        elif k == "diameter_mm":                              # width across the long axis (RoboKudo examine)
            lik = np.exp(-0.5 * ((P["diameter_D"] - v["value"]) / v.get("sd", 2.0)) ** 2)
        elif k == "mass_g":                                   # kitchen scale sd 2 g + surrogate model error 3 %
            sd = math.hypot(v.get("sd", 2.0), 0.03 * v["value"])
            lik = np.exp(-0.5 * ((Dv["mass_g"] - v["value"]) / sd) ** 2)
        elif k == "photo_shape":                              # silhouette aspect ratio and neck from a photo
            lik = np.exp(-0.5 * ((Dv["aspect_L_over_D"] - v["aspect"]) / v.get("aspect_sd", 0.05)) ** 2)
            if v.get("neck") is not None:
                lik *= np.exp(-0.5 * ((P["neck"] - v["neck"]) / v.get("neck_sd", 0.05)) ** 2)
        elif k == "skin_colour":                              # CIELAB of the skin vs the twin's colour chart
            t = (P["ripeness_stage"] - 1) / 4
            Lp, Cp = 40 - 13 * t, 15 - 12 * t
            ll = -0.5 * (((v["L"] - Lp) / v.get("sd_L", 9.0)) ** 2 + ((v["C"] - Cp) / v.get("sd_C", 4.0)) ** 2)
            green = np.clip((3.0 - P["ripeness_stage"]) / 2.0, 0, 1)
            is_green = 90.0 <= v["h"] <= 150.0
            p_hue = green * 0.9 + (1 - green) * 0.1 if is_green else green * 0.1 + (1 - green) * 0.9
            lik = np.exp(ll + min(1.0, v["C"] / 8.0) * np.log(p_hue))
        elif k == "skin_colour_ref":                          # skin albedo against the board, the model fitted by
            from food import avocado_colour as COL            # analysis by synthesis (docs/COLOUR_ABS.md; SIMULATION)
            ll = COL.loglik(P["ripeness_stage"], v)
            lik = np.exp(ll - ll.max())
        elif k == "squeeze":                                  # gripper squeeze: stiffness at 4 N, model sd 20 %
            pred = Dv["squeeze_k_N_per_mm"]
            if "instrument" in v:                             # the instrument's noise at each particle's own stiffness:
                from food.end_effector import squeeze_log_sd  # ln k ~ N(ln pred, sd(pred) (+) 0.2 model), lognormal as
                model_sd = (PR.AVOCADO["squeeze_reading_log_sd"][1] if "squeeze_fruit_bias" in P else 0.2)  # per reading;
                sd = np.hypot(squeeze_log_sd(v["instrument"], v.get("force_N", 4.0), pred), model_sd)  # the fruit's
                # own bias is a latent of each particle (squeeze_fruit_bias); legacy beliefs keep 0.20 per reading
                # normalised: the sd differs per particle, so 1/sd belongs to the likelihood (without it, stiff
                # particles with a wide sd were favoured: the hands' unripe exam bias, KRR_AB_RESULTS 2026-12-08)
                lik = np.exp(-0.5 * ((np.log(max(v["k"], 1e-9)) - np.log(pred)) / sd) ** 2) / sd
            else:                                             # legacy reading with a stated sd (tests, old records)
                sd = math.hypot(v.get("sd", 0.1 * v["k"]), 0.2 * v["k"])
                lik = np.exp(-0.5 * ((pred - v["k"]) / sd) ** 2)
            f = v.get("force_N", 4.0)                         # transition: a hard squeeze bruises soft fruit
            from food.end_effector import bruise_force     # pressure-based, per instrument (TW-05)
            thr = bruise_force(Dv["penetrometer_N"], Dv["flesh_E_MPa"], P["diameter_D"], v.get("instrument", "thumb"))
            P["bruised"] = P["bruised"] | (f > thr)
        elif k == "stem_button":
            seen = v["present"]
            lik = np.where(P["stem_button_length"] > 1.0, 0.9 if seen else 0.1, 0.3 if seen else 0.7)
        elif k == "seed_length_mm":                           # after halving: seed length measured, sd 1.5 mm
            lik = np.exp(-0.5 * ((P["seed_length"] - v["value"]) / v.get("sd", 1.5)) ** 2)
        elif k == "seed_depths":                              # blade stop depths round the seed (cut), sd 1.5 mm
            pr = seed_depths_mm(P)
            sd = v.get("sd", 1.5)
            lik = np.ones(n)
            for kk in ("side", "top", "bottom"):
                if v.get(kk) is not None:
                    lik *= np.exp(-0.5 * ((pr[kk] - v[kk]) / sd) ** 2)
        elif k == "twist" and "energy_form" in P:           # the hybrid mechanism: each particle its factors and form
            from . import avocado_materials as MAT
            A, r = seed_half_interface(P)
            along, tau = MAT.crack_vec(P["ripeness_stage"], P["interface_strength_factor"], P["flesh_strength_factor"],
                                       P["energy_form"], "twist", layer_thickness(P))
            T_p = tau * A * r
            if v.get("stuck"):                                # halves did not part: the torque exceeded the limit
                from scipy.special import ndtr
                lik = ndtr((np.log(T_p) - math.log(v["T_max"])) / PR.AVOCADO["contact_model_log_sd"][1])
            else:
                pe = 0.05                                     # misperception of clean / torn (cavity look)
                lik = np.where(along, 1 - pe, pe) if v["clean"] else np.where(along, pe, 1 - pe)
                if v.get("T_Nm") is not None and v.get("full_cut", True):   # torque reading, model + sensor 15 % (log)
                    lik = lik * np.exp(-0.5 * ((np.log(v["T_Nm"]) - np.log(T_p)) / PR.AVOCADO["contact_model_log_sd"][1]) ** 2)
        elif k == "quarter_lift" and "energy_form" in P:    # a quarter rolled off the seed: peel-front loading
            from . import avocado_materials as MAT
            from .avocado_vignette import P as VP
            A, r = seed_half_interface(P)
            along, tau = MAT.crack_vec(P["ripeness_stage"], P["interface_strength_factor"], P["flesh_strength_factor"],
                                       P["energy_form"], "peel_front", layer_thickness(P))
            T_p = tau * A * VP("quarter_interface_fraction") * r * VP("quarter_peel_front_factor")
            if v.get("stuck"):
                from scipy.special import ndtr
                lik = ndtr((np.log(T_p) - math.log(v["T_max"])) / PR.AVOCADO["contact_model_log_sd"][1])
            else:
                pe = 0.05
                lik = np.where(along, 1 - pe, pe) if v["clean"] else np.where(along, pe, 1 - pe)
                if v.get("T_Nm"):
                    lik = lik * np.exp(-0.5 * ((np.log(v["T_Nm"]) - np.log(T_p)) / PR.AVOCADO["contact_model_log_sd"][1]) ** 2)
        elif k == "quarter_lift":
            lik = np.ones(n)
        elif k == "twist":                                    # legacy beliefs without the factors: P(clean) DERIVED
            from . import avocado_materials as MAT
            st_ = P["ripeness_stage"]
            if v.get("stuck"):
                lik = np.ones(n)
            else:
                pc = np.clip(MAT.p_clean(st_, "twist"), 1e-6, 1 - 1e-6)
                lik = pc if v["clean"] else 1 - pc
                if v.get("T_Nm") is not None and v.get("full_cut", True) and v["clean"]:
                    A, r = seed_half_interface(P)
                    Tp = MAT.interface_strength(st_) * A * r
                    lik = lik * np.exp(-0.5 * ((Tp - v["T_Nm"]) / (0.3 * v["T_Nm"])) ** 2)
        elif k == "cut_force":                                # the cut's slope: flesh cutting toughness x this fruit's
            from . import avocado_materials as MAT            # flesh factor (contact as measurement); 10 % model error
            U_f = P["flesh_strength_factor"] if "flesh_strength_factor" in P else 1.0
            pred = MAT.flesh_toughness(P["ripeness_stage"]) * U_f
            b = max(v["slope_N_per_m"], 1e-6)
            sd = math.hypot(v["se"] / b, 0.10)
            lik = np.exp(-0.5 * ((np.log(b) - np.log(pred)) / sd) ** 2)
        elif k == "seed_lift_force":                          # spoon lever force, model error 30 %
            from . import avocado_materials as MAT
            A, _ = seed_half_interface(P)
            st_ = P["ripeness_stage"]                         # the strength along the lever's crack path
            if "energy_form" in P:
                _, tau = MAT.crack_vec(st_, P["interface_strength_factor"], P["flesh_strength_factor"],
                                       P["energy_form"], "peel_front", layer_thickness(P))
            else:
                tau = np.minimum(MAT.interface_strength(st_), MAT.kappa("peel_front") * MAT.flesh_shear_strength(st_))
            Fp = 0.3 * tau * A * v.get("area_fraction", 1.0)
            lik = np.exp(-0.5 * ((Fp - v["F_N"]) / (0.3 * v["F_N"])) ** 2)
        elif k == "seed_twist_torque":                        # knife-twist torque releasing the seed, 30 % error
            from . import avocado_materials as MAT
            A, r = seed_half_interface(P)
            st_ = P["ripeness_stage"]
            tau = np.minimum(MAT.interface_strength(st_), MAT.kappa("twist") * MAT.flesh_shear_strength(st_))
            Tp = tau * A * r
            lik = np.exp(-0.5 * ((Tp - v["T_Nm"]) / (0.3 * v["T_Nm"])) ** 2)
        elif k == "testa_seen":                               # seed coat left in the cavity after pitting
            lik = np.where(P["testa_flesh"], 0.95 if v["seen"] else 0.05, 0.03 if v["seen"] else 0.97)
        elif k == "bruise_seen":                              # flesh inspected after cutting
            p_det = v.get("detection_p", 0.9)
            lik = np.where(P["bruised"], p_det if v["seen"] else 1 - p_det, 0.05 if v["seen"] else 0.95)
        else:
            raise ValueError(f"unknown observation kind {k}")
        return lik

    # ---------------------------------------------------------------- resample-move
    BLOCKS = [["length_L", "diameter_D", "neck", "skin_thickness", "seed_length", "seed_width_ratio", "seed_offset"],
              ["ripeness"],                                   # shift of the whole ripeness path and the ripening rate
              ["interface_strength_factor", "flesh_strength_factor", "flesh_modulus_residual", "squeeze_fruit_bias"],
              ["pebble_scale", "friction_skin_rubber", "stem_button_length"],
              ["discrete"]]

    def _logprior(self, k, x):
        """Register prior density of variable k (lognormal factors: of log x, the space they are moved in)."""
        spec = PR.AVOCADO[k][1]
        if spec[0] == "normal":
            ok = (x >= spec[3]) & (x <= spec[4])
            return np.where(ok, -0.5 * ((x - spec[1]) / spec[2]) ** 2, -np.inf)
        if spec[0] == "uniform":
            return np.where((x >= spec[1]) & (x <= spec[2]), 0.0, -np.inf)
        if spec[0] == "lognormal":
            return -0.5 * ((np.log(x) - math.log(spec[1])) / math.log(spec[2])) ** 2
        raise ValueError(f"no prior density for {k}: {spec}")

    def _days(self):
        return np.array(self.obs_time_h, float) / 24.0, self.time_h / 24.0

    def history_loglik(self, P, paths):
        """log-likelihood of every observation so far for each candidate (ripeness from its path; the bruise flag
        rebuilt by replaying the squeezes). Returns (loglik, bruised after the replay)."""
        n = len(P["ripeness_stage"])
        Q = {k: v for k, v in P.items()}
        Q["bruised"] = np.zeros(n, bool)
        ll = np.zeros(n)
        for j, obs in enumerate(self.obs_log):
            Q["ripeness_stage"] = paths[:, j]
            ll += np.log(np.clip(self.likelihood(obs, Q), 1e-300, None))
        return ll, Q["bruised"]

    def move(self, rng, sweeps=2, scale=1.0):
        """Blocked random-walk Metropolis under (register prior x likelihood of the whole history). Ripeness is moved
        as a path: a shift of the starting stage and of the ripening rate changes every recorded stage consistently
        (the process noise increments are kept), so the move is exact for the ripening model of ``predict``."""
        P = self.particles
        ll, _ = self.history_loglik(P, self.stage_paths)
        d_obs, d_now = self._days()
        acc = []
        for _ in range(sweeps):
            for block in self.BLOCKS:
                Q = {k: v.copy() for k, v in P.items()}
                paths, s0 = self.stage_paths, self.stage0
                lp_old = np.zeros(self.n)
                lp_new = np.zeros(self.n)
                if block == ["ripeness"]:
                    sd0 = max(float(np.std(s0)), 1e-3)
                    sdr = max(float(np.std(P["ripening_rate"])), 1e-3)
                    dz = rng.normal(0, scale * sd0, self.n)
                    dr = rng.normal(0, scale * sdr, self.n)
                    s0n = s0 + dz
                    Q["ripening_rate"] = P["ripening_rate"] + dr
                    paths = self.stage_paths + dz[:, None] + dr[:, None] * d_obs[None, :]
                    Q["ripeness_stage"] = P["ripeness_stage"] + dz + dr * d_now
                    inside = (paths.min(axis=1, initial=5.0) >= 1.0) & (paths.max(axis=1, initial=1.0) <= 5.0) & \
                             (Q["ripeness_stage"] >= 1.0) & (Q["ripeness_stage"] <= 5.0)
                    lp_old = self._logprior("ripeness_stage", s0) + self._logprior("ripening_rate", P["ripening_rate"])
                    lp_new = np.where(inside, self._logprior("ripeness_stage", s0n) +
                                      self._logprior("ripening_rate", Q["ripening_rate"]), -np.inf)
                elif block == ["discrete"]:
                    fe = rng.random(self.n) < 0.5
                    ft = rng.random(self.n) < 0.5
                    pe = min(max(self.p_energy, 1e-6), 1 - 1e-6)
                    pt = 0.15                                   # register testa_adheres_to: flesh 0.15
                    Q["energy_form"] = P["energy_form"] ^ fe
                    Q["testa_flesh"] = P["testa_flesh"] ^ ft
                    lpe = lambda e: np.where(e, math.log(pe), math.log(1 - pe))  # noqa: E731
                    lpt = lambda t: np.where(t, math.log(pt), math.log(1 - pt))  # noqa: E731
                    lp_old = lpe(P["energy_form"]) + lpt(P["testa_flesh"])
                    lp_new = lpe(Q["energy_form"]) + lpt(Q["testa_flesh"])
                else:
                    keys = [k for k in block if k in P]
                    for k in keys:
                        logsp = PR.AVOCADO[k][1][0] == "lognormal"
                        x = np.log(P[k]) if logsp else P[k]
                        sd = max(float(np.std(x)), 1e-6)
                        xn = x + rng.normal(0, scale * sd / math.sqrt(len(keys)), self.n)
                        Q[k] = np.exp(xn) if logsp else xn
                        lp_old = lp_old + self._logprior(k, P[k])
                        lp_new = lp_new + self._logprior(k, Q[k])
                ok = np.isfinite(lp_new)
                lln = np.full(self.n, -np.inf)
                if ok.any():
                    sub = {k: v[ok] for k, v in Q.items()}
                    lln[ok], _ = self.history_loglik(sub, paths[ok])
                a = np.log(rng.random(self.n)) < (lln + lp_new) - (ll + lp_old)
                for k in P:
                    P[k] = np.where(a, Q[k], P[k])
                if block == ["ripeness"]:
                    self.stage_paths = np.where(a[:, None], paths, self.stage_paths)
                    self.stage0 = np.where(a, s0n, self.stage0)
                ll = np.where(a, lln, ll)
                acc.append(float(a.mean()))
        _, P["bruised"] = self.history_loglik(P, self.stage_paths)
        self.move_accept.append(acc)

    # ---------------------------------------------------------------- summaries
    def summary(self, bins=24):
        """Per variable: weighted mean, sd, quantiles, histogram and support."""
        out = {}
        D = derived(self.particles)
        allv = {**{k: self.particles[k] for k in RANDOM}, **D}
        order = np.argsort
        for k, x in allv.items():
            x = np.asarray(x, float)
            o = order(x)
            cw = np.cumsum(self.weights[o])
            q = lambda p: float(x[o][min(np.searchsorted(cw, p), self.n - 1)])  # noqa: E731
            mean = float(np.sum(self.weights * x))
            sd = float(math.sqrt(max(np.sum(self.weights * (x - mean) ** 2), 0.0)))
            lo, hi = float(x.min()), float(x.max())
            edges = np.linspace(lo, hi if hi > lo else lo + 1e-9, bins + 1)
            hist, _ = np.histogram(x, edges, weights=self.weights)
            out[k] = dict(unit=UNITS[k], mean=mean, sd=sd, p05=q(0.05), p50=q(0.5), p95=q(0.95), support=[lo, hi],
                          hist_edges=edges.tolist(), hist_p=hist.tolist())
        return out

    def save(self, path):
        extra = {} if self.stage_paths is None else dict(stage_paths=self.stage_paths, stage0=self.stage0,
                                                           prior_energy=self.p_energy,
                                                           obs_time_h=np.array(self.obs_time_h, float))
        np.savez_compressed(path, weights=self.weights, time_h=self.time_h, history=json.dumps(self.history),
                            log_evidence=self.log_evidence, **extra, **{f"p_{k}": v for k, v in self.particles.items()})

    @classmethod
    def load(cls, path):
        d = np.load(path)
        P = {k[2:]: d[k] for k in d.files if k.startswith("p_")}
        P["bruised"] = P["bruised"].astype(bool)
        if "testa_flesh" in P:
            P["testa_flesh"] = P["testa_flesh"].astype(bool)
        if "energy_form" in P:
            P["energy_form"] = P["energy_form"].astype(bool)
        b = cls(len(d["weights"]), P, d["weights"], float(d["time_h"]), json.loads(str(d["history"])),
                float(d["log_evidence"]))
        if "stage_paths" in d.files:                      # resample-move state: rebuild the observation log
            b.stage_paths, b.stage0, b.p_energy = d["stage_paths"], d["stage0"], float(d["prior_energy"])
            b.obs_time_h = d["obs_time_h"].tolist()
            b.obs_log = [Observation(**{k: h[k] for k in ("kind", "value", "time_h", "source", "note")})
                         for h in b.history if h["kind"] != "predict"]
        return b

    def sdt_attributes(self, sidecar):
        """Belief-layer attributes (root prim) carrying the full distributions."""
        S = self.summary()
        A = {"sdt:belief:representation": f"particle filter, {self.n} particles (food/avocado_belief.py)",
             "sdt:belief:particles": sidecar, "sdt:belief:time_h": self.time_h,
             "sdt:belief:ess": self.ess(), "sdt:belief:observations": json.dumps(
                 [f"{h['time_h']:.0f} h {h['kind']} {h.get('source', '')}" for h in self.history]),
             "sdt:epistemicStatus": "posterior over register priors and observations"}
        for k, s in S.items():
            for f in ("mean", "sd", "p05", "p50", "p95"):
                A[f"sdt:belief:{k}:{f}"] = s[f]
            A[f"sdt:belief:{k}:unit"] = s["unit"]
            A[f"sdt:belief:{k}:support"] = list(map(float, s["support"]))
            A[f"sdt:belief:{k}:hist_edges"] = list(map(float, s["hist_edges"]))
            A[f"sdt:belief:{k}:hist_p"] = list(map(float, s["hist_p"]))
        return A


def write_belief_layer(path, whole_rel, belief, sidecar):
    """SDT belief layer over an avocado asset: scalars as doubles, distributions as double arrays."""
    from pxr import Sdf, Usd, Vt
    if os.path.exists(path):
        os.remove(path)
    st = Usd.Stage.CreateNew(path)
    st.GetRootLayer().subLayerPaths = [whole_rel]
    st.GetRootLayer().comment = ("SDT layer: the robot's probabilistic belief about this avocado (particle filter "
                                 "over register priors, updated by observations).")
    prim = st.OverridePrim("/Food")
    for k, v in belief.sdt_attributes(sidecar).items():
        if isinstance(v, str):
            prim.CreateAttribute(k, Sdf.ValueTypeNames.String, custom=True).Set(v)
        elif isinstance(v, list):
            prim.CreateAttribute(k, Sdf.ValueTypeNames.DoubleArray, custom=True).Set(Vt.DoubleArray(v))
        else:
            prim.CreateAttribute(k, Sdf.ValueTypeNames.Double, custom=True).Set(float(v))
    st.GetRootLayer().Save()
