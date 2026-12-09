"""The SDT view of the CRAMERA avocado lab (lab page, tab "SDT"): the avocado's semantic digital twin node as the core,
with what phase A made decisive (docs/SIM_FRAMEWORK_PLAN.md) - the seed release.

One fruit, its SDT node and the layers that hang off it:
    node      the SDT node of the detected avocado (cram/avocado_sdt.AvocadoSDT): identity, time, the robot's limits
    belief    the particle filter (food/avocado_belief): the ripeness distribution and the variables (mean, sd, 90 %)
    truth     the hidden true fruit of the simulation (shown to the researcher, never to the robot): its stage and its
              own strength factors U_si, U_f
    laws      the material functions over ripeness (food/avocado_materials): interface strength tau_si (its own
              softening process, ILLUSTRATIVE), flesh strength kappa tau_f, the per-fruit spread, P(clean) DERIVED
    release   the crack-path competition for this fruit: which path, the strength along it, the torque it needs
              against the robot's twist limit -> clean / torn / stuck
    robot     what the robot can expect from its belief: P(clean), P(torn), P(stuck) at its limit (seed release only,
              full cut, no bridge, no cut stall: an analytic slice of the route atoms), beside the run's own route
              atoms and imagined outcomes
What-if: every constant of the laws (register keys), the fruit's stage and factors and the twist limit can be moved;
the view recomputes with the same law functions (avocado_materials, constants passed explicitly), never with a copy,
and never changes the running kitchen.

    GET  /api/sdt             snapshot(k)
    POST /api/sdt/whatif      whatif(k, {consts: {register_key: value}, stage, U_si, U_f, twist_limit})
Status: SIMULATION; the interface constants are ILLUSTRATIVE.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from food import avocado_belief as AB  # noqa: E402
from food import avocado_materials as MAT  # noqa: E402
from food import avocado_process as PRC  # noqa: E402
from food import avocado_vignette as V  # noqa: E402

S_GRID = np.round(np.arange(1.0, 5.0001, 0.05), 3)
EDITABLE = ["interface_strength_unripe", "interface_strength_ripe", "interface_softening_stage",
            "interface_softening_width", "flesh_shear_ratio", "crack_kappa_twist", "crack_kappa_peel_front"]
N_U = 32                                                     # factor draws per particle (robot block)


def _sig(consts, which):
    key = {"si": "sigma_si", "f": "sigma_f"}[which]
    return float((consts or {}).get(key, MAT.SIGMA_SI if which == "si" else MAT.SIGMA_F))


def constants(consts=None):
    """The editable constants with their register value, status and the value in use."""
    out = [dict(key=k, unit=MAT.REG[k][0], register=MAT.REG[k][1], status=MAT.REG[k][2],
                value=MAT.value(k, consts), note=MAT.REG[k][3][:220]) for k in EDITABLE]
    out += [dict(key="sigma_si", unit="log sd", register=MAT.SIGMA_SI, status=MAT.status("interface_strength_factor"),
                 value=_sig(consts, "si"), note="per-fruit spread of the interface strength"),
            dict(key="sigma_f", unit="log sd", register=MAT.SIGMA_F, status=MAT.status("flesh_strength_factor"),
                 value=_sig(consts, "f"), note="per-fruit spread of the flesh strength")]
    return out


def curves(consts=None):
    """The laws over ripeness: medians and the 5-95 % band of the per-fruit factors (Pa -> kPa), P(clean)."""
    z = 1.6449
    si, sf = _sig(consts, "si"), _sig(consts, "f")
    t_si = MAT.interface_strength(S_GRID, 1.0, consts)
    t_fl = MAT.kappa("twist", consts) * MAT.flesh_shear_strength(S_GRID, 1.0, consts)
    t_fq = MAT.kappa("peel_front", consts) * MAT.flesh_shear_strength(S_GRID, 1.0, consts)
    from scipy.special import ndtr
    tot = np.hypot(si, sf)
    return dict(stage=S_GRID.tolist(),
                tau_si_kPa=(t_si / 1e3).tolist(), tau_si_lo=(t_si * np.exp(-z * si) / 1e3).tolist(),
                tau_si_hi=(t_si * np.exp(z * si) / 1e3).tolist(),
                tau_f_kPa=(t_fl / 1e3).tolist(), tau_f_lo=(t_fl * np.exp(-z * sf) / 1e3).tolist(),
                tau_f_hi=(t_fl * np.exp(z * sf) / 1e3).tolist(), tau_fq_kPa=(t_fq / 1e3).tolist(),
                p_clean_twist=ndtr(np.log(t_fl / t_si) / tot).tolist(),
                p_clean_quarter=ndtr(np.log(t_fq / t_si) / tot).tolist())


def _limits(k, override=None):
    L = dict(getattr(getattr(k, "node", None), "ee_limits", None) or {})
    if override is not None:
        L["twist"] = float(override)
    L.setdefault("twist", 1.5)
    return L


def fruit_block(k, consts=None, stage=None, U_si=None, U_f=None, twist_limit=None):
    """The true fruit's seed release: its factors, the crack path and the torque at its stage, and the torque over
    ripeness (its geometry and factors fixed) against the robot's twist limit."""
    t = k.truth
    s = float(t.stage if stage is None else stage)
    u_si, u_f = MAT.factors(t.avo)
    u_si = float(u_si if U_si is None else U_si)
    u_f = float(u_f if U_f is None else U_f)
    A, r = PRC.seed_interface(t.avo)
    Tlim = _limits(k, twist_limit)["twist"]
    out = dict(stage=s, stage_true=float(t.stage), U_si=u_si, U_f=u_f, U_si_true=float(MAT.factors(t.avo)[0]),
               U_f_true=float(MAT.factors(t.avo)[1]), A_m2=A, r_m=r, twist_limit_Nm=Tlim)
    h = MAT.layer_thickness(t.avo)
    out["layer_mm"] = h * 1e3
    out["world_form"] = MAT.form_of(t.avo)
    out["by_form"] = {}
    for form in ("strength", "energy"):
        c = MAT.crack(s, u_si, u_f, "twist", consts, h_m=h, form=form)
        T = c["tau"] * A * r
        out["by_form"][form] = dict(path=c["path"], tau_kPa=c["tau"] / 1e3, T_needed_Nm=T,
                                    outcome="stuck" if T > Tlim else ("clean" if c["path"] == "interface" else "torn"))
    for loading, area in (("twist", A), ("peel_front", A * V.P("quarter_interface_fraction") *
                                         V.P("quarter_peel_front_factor"))):
        c = MAT.crack(s, u_si, u_f, loading, consts, h_m=h, form=out["world_form"])
        T = c["tau"] * area * r
        stuck = T > Tlim
        out[loading] = dict(path=c["path"], tau_kPa=c["tau"] / 1e3, tau_si_kPa=c["tau_si"] / 1e3,
                            tau_f_eff_kPa=c["tau_f_eff"] / 1e3, T_needed_Nm=T,
                            outcome="stuck" if stuck else ("clean" if c["path"] == "interface" else "torn"))
    t_si = MAT.interface_strength(S_GRID, u_si, consts)
    t_fl = MAT.kappa("twist", consts) * MAT.flesh_shear_strength(S_GRID, u_f, consts)
    along, tau = MAT.compete(t_si, t_fl)
    out["torque_curve"] = dict(stage=S_GRID.tolist(), T_Nm=(tau * A * r).tolist(), interface=along.tolist())
    return out


def robot_block(k, consts=None, twist_limit=None, seed=0):
    """What the robot can expect from its belief (seed release of a full cut at its twist limit): P(clean / torn /
    stuck) over the belief's stages and seed geometry and the per-fruit factors it does not know."""
    node = getattr(k, "node", None)
    if node is None:
        return None
    P, w = node.belief.particles, node.belief.weights / node.belief.weights.sum()
    s = P["ripeness_stage"]
    A, r = AB.seed_half_interface(P)
    Tlim = _limits(k, twist_limit)["twist"]
    p_energy = None
    if "energy_form" in P and not consts:          # the hybrid belief: each particle its own factors and form
        along, tau = MAT.crack_vec(s, P["interface_strength_factor"], P["flesh_strength_factor"], P["energy_form"],
                                   "twist", AB.layer_thickness(P))
        along, tau, ww = along[:, None], tau[:, None], 1
        p_energy = float((w * P["energy_form"]).sum())
    else:                                          # what-if or a legacy belief: factors drawn, the world's form
        rng = np.random.default_rng(seed)
        zs, zf = rng.normal(size=(2, N_U))
        U_si = np.exp(_sig(consts, "si") * zs)[None, :]
        U_f = np.exp(_sig(consts, "f") * zf)[None, :]
        en = np.full((len(s), N_U), MAT.RELEASE_FORM == "energy")
        along, tau = MAT.crack_vec(np.repeat(s[:, None], N_U, 1), np.broadcast_to(U_si, en.shape),
                                   np.broadcast_to(U_f, en.shape), en, "twist",
                                   np.repeat(AB.layer_thickness(P)[:, None], N_U, 1), consts)
        ww = N_U
    stuck = tau * (A * r)[:, None] > Tlim
    p = lambda m: float((w[:, None] * m).sum() / ww)         # noqa: E731
    edges = np.linspace(1.0, 5.0, 41)
    hist, _ = np.histogram(np.clip(s, 1, 5), edges, weights=w)
    return dict(p_clean=p(~stuck & along), p_torn=p(~stuck & ~along), p_stuck=p(stuck), twist_limit_Nm=Tlim,
                p_energy_form=p_energy, world_form=MAT.RELEASE_FORM,
                stage_mean=float((w * s).sum()), stage_sd=float(np.sqrt((w * (s - (w * s).sum()) ** 2).sum())),
                hist_edges=edges.tolist(), hist=hist.tolist(), ess=float(node.belief.ess()), n=int(node.belief.n),
                time_h=float(node.belief.time_h))


def _variables(k):
    node = getattr(k, "node", None)
    if node is None:
        return []
    hp = dict(k.truth.hp)
    if all(kk in hp for kk in AB.RANDOM):            # the truth's derived quantities at its CURRENT stage
        P = AB.truth_particle(hp, k.truth.stage)
        hp.update({kk: float(np.asarray(v).ravel()[0]) for kk, v in AB.derived(P).items()})
    rows = []
    for v in node.variables:
        d = vars(v)
        name = d.get("variable")
        tv = hp.get(name)
        if name == "ripeness_stage":
            tv = k.truth.stage
        rows.append(dict(variable=name, mean=d.get("mean"), sd=d.get("sd"), p05=d.get("p05"), p95=d.get("p95"),
                         unit=d.get("unit", ""), truth=tv if isinstance(tv, (int, float, bool)) else None))
    return rows


def felt_block(k):
    """Predicted vs felt: each contact step's expectation (from the belief before it) and the measurement, with the
    belief before and after (the node's monitoring records); and the robot's population belief about the release form."""
    node = getattr(k, "node", None)
    rows = [dict(step=m.step, expected=m.expected, measured=m.measured, verdict=m.verdict, before=m.belief_before,
                 after=m.belief_after) for m in (node.monitoring if node else [])]
    try:
        import avocado_vignette_run as VR
        p_pop = VR.population_energy_prior()
        rf = VR.load_self_model().get("release_form") or {}
    except Exception:                                  # noqa: BLE001 - the view works without the scenario module
        p_pop, rf = None, {}
    return dict(steps=rows, p_energy_population=p_pop, form_fruits=rf.get("fruits", 0),
                form_history=rf.get("history", [])[-12:], p_energy_this_fruit=node.p_energy() if node else None)


def run_block(k):
    node = getattr(k, "node", None)
    rv = getattr(k, "route_verdicts", None) or {}
    atoms = [dict(route=route, atom=a, estimate=x.get("estimate"), lo=x.get("lo"), hi=x.get("hi"), bound=x.get("bound"),
                  verdict=x.get("verdict"), n=x.get("n")) for route, d in rv.items() for a, x in d.items()]
    imagined = [{kk: (vv if isinstance(vv, (int, float, bool)) or vv is None else str(vv)) for kk, vv in vars(o).items()}
                for o in (node.imagined[-8:] if node else [])]
    return dict(route_atoms=atoms, imagined=imagined, decision_limits=getattr(k, "decision_limits", None))


def layers(k):
    node = getattr(k, "node", None)
    reg = MAT.register_rows()
    return [
        dict(layer="SDT node", what=f"{getattr(node, 'name', 'not detected')} (cram/avocado_sdt.AvocadoSDT)",
             status="detected" if node else "detect the avocado first"),
        dict(layer="belief", what=f"particle filter, {node.belief.n if node else 0} particles (food/avocado_belief)",
             status=f"ESS {node.belief.ess():.0f}" if node else "-"),
        dict(layer="truth", what="the hidden true fruit (simulation), its stage and own strength factors",
             status="hidden from the robot; shown here to the researcher"),
        dict(layer="laws", what="material functions over ripeness (food/avocado_materials)",
             status=", ".join(sorted({st for _, _, st in reg}))),
        dict(layer="release", what="crack-path competition: interface vs flesh, the strength along the path",
             status="M~ (strength form)"),
        dict(layer="decision", what="route atoms (krr/verdict) and imagined outcomes from the run",
             status=f"{len(getattr(k, 'route_verdicts', None) or {})} routes judged"),
    ]


def snapshot(k):
    return dict(layers=layers(k), constants=constants(), curves=curves(), fruit=fruit_block(k),
                robot=robot_block(k), variables=_variables(k), run=run_block(k), felt=felt_block(k), label="SIMULATION")


def whatif(k, body):
    consts = {kk: float(v) for kk, v in (body.get("consts") or {}).items() if kk in EDITABLE + ["sigma_si", "sigma_f"]}
    tl = body.get("twist_limit")
    return dict(constants=constants(consts), curves=curves(consts),
                fruit=fruit_block(k, consts, body.get("stage"), body.get("U_si"), body.get("U_f"), tl),
                robot=robot_block(k, consts, tl), label="SIMULATION (what-if)")
