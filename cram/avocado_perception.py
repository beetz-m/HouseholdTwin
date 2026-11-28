"""
Perception for the avocado lab's Perception pane: answer questions about an uploaded image of an avocado, in two ways.

1. image only: the image is analysed without task knowledge. A whole fruit goes through the photo-to-node estimator
   (food/avocado_vision.py: silhouette, neck, white-balanced skin colour, ripeness posterior from colour, pebbles,
   stem button, pose); halves lying cut face up go through the cut-face analyser (food/avocado_cut_face.py, generic
   colour ranges: seed in, seed coat left, rough cavity rim, browning). Register priors fill in what cannot be seen.
2. guided by the task: the action designator, the intentional structure and the causal structure decide what to
   perceive and simplify how (cram/avocado_structure.py, the live structure of the lab):
   - what: only the cues the designator's goals and risks need, each with its reason (goal or risk -> cue);
   - where: the cavity the SDT template predicts for this fruit (seed length / fruit length, seed width, seed offset
     towards the wide end, from the belief), instead of searching the whole image;
   - expect: prototype colours from the twin's colour models at the believed ripeness (flesh bands, seed coat, wall);
   - context: the causal state (seed in or out) and a loose seed in the image settle whether brown in a cavity is the
     seed or seed-coat sheets left behind;
   - prior: the ripeness read from colour is combined with the belief (precision-weighted), so a weak photo cue
     moves the belief little.
All perception thresholds are ILLUSTRATIVE (tuned on the twin's renders and one photo); answers say what they rest on.
"""
from __future__ import annotations

import base64
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from food import avocado_cut_face as CF  # noqa: E402
from food import avocado_vision as AV  # noqa: E402

QUESTIONS = {
    "whole": [("what", "What is it?"), ("size", "How big is it?"), ("ripeness", "How ripe does it look?"),
              ("stem", "Is the stem button there?"), ("pose", "How is it lying?")],
    "halves": [("halves", "Is it halved?"), ("seed", "Where is the seed?"), ("coat", "Is seed coat left in a cavity?"),
               ("rim", "Is the flesh torn or gouged at the cavity?"), ("browning", "Is the cut flesh browning?")],
}
KEYWORDS = [("ripe", "ripeness"), ("big", "size"), ("size", "size"), ("long", "size"), ("stem", "stem"),
            ("lying", "pose"), ("pose", "pose"), ("what", "what"), ("halv", "halves"), ("half", "halves"),
            ("seed coat", "coat"), ("testa", "coat"), ("coat", "coat"), ("seed", "seed"), ("pit", "seed"),
            ("torn", "rim"), ("gouge", "rim"), ("tear", "rim"), ("brown", "browning")]
NOT_VISIBLE = {"adhesion": "the seed's adhesion is felt, not seen: the twist torque and the spoon's lift force "
                           "measure it", "weight": "a scale measures it", "mass": "a scale measures it",
               "firm": "firmness is felt: the squeeze test measures it", "bruise": "a bruise shows only after ~24 h; "
               "the flesh under the skin is not visible on a whole fruit"}

# what each designator needs to perceive: (cue, about goal/risk, why)
PLANS = {
    "detect": [("what", None, "is it an avocado, and where is it (the detection)"),
               ("pose", None, "how it lies: the grasp and the cut plane depend on it"),
               ("ripeness", "goal_edible_at_service", "skin colour is weak evidence of ripeness (combined with the belief)"),
               ("stem", None, "the stem end is where the knife pierces")],
    "squeeze": [("ripeness", "risk_bruise", "colour only weakly informs ripeness; the squeeze measures stiffness, "
                 "which is what keeps the bruise risk under its bound")],
    "cut": [("pose", "risk_blade_near_hand", "the fruit must lie so that the holding hand stays clear of the blade plane"),
            ("stem", None, "the blade enters at the stem end"),
            ("size", "goal_halves_apart", "the blade path goes round the believed seed: fruit size scales it")],
    "twist": [("halves", "goal_halves_apart", "are the halves apart"),
              ("seed", "goal_seed_out", "which half holds the seed (the spoon goes there)"),
              ("rim", "risk_torn", "torn flesh at the cavity: the twist tore unripe flesh")],
    "spoon": [("seed", "goal_seed_out", "is the seed out"),
              ("coat", "risk_testa_left", "seed-coat sheets left in the cavity"),
              ("rim", "risk_gouge", "a gouge at the cavity rim"),
              ("browning", "risk_browned", "the cut face browns in air")],
    "wait": [("ripeness", "goal_edible_at_service", "the colour darkens while the fruit ripens (weak evidence)")],
}


def _b64(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def _scene(bgr, expect=None):
    reps, over = CF.analyse(bgr, expect)
    halves = [r for r in reps if r.kind == "half_cut_face_up"]
    seeds = [r for r in reps if r.kind == "seed"]
    return reps, halves, seeds, over


def _belief(structure, var):
    for b in (structure or {}).get("causal", {}).get("belief", []):
        if b["variable"] == var:
            return b
    return None


def _state(structure, attr):
    for s in (structure or {}).get("causal", {}).get("state", []):
        if s["attribute"] == attr:
            return s["value"]
    return None


def expectation(structure) -> CF.Expectation:
    """the SDT template and the belief's prediction of a cut face"""
    from food.avocado import flesh_band_colours, skin_colour
    ex = CF.Expectation()
    L, D, S = _belief(structure, "length_L"), _belief(structure, "diameter_D"), _belief(structure, "seed_length")
    st = _belief(structure, "ripeness_stage")
    src = []
    if L and S and L["mean"]:
        ex.cavity_len_frac = float(S["mean"]) / float(L["mean"])
        src.append(f"seed {S['mean']:.0f} mm / fruit {L['mean']:.0f} mm (belief)")
        if D and D["mean"]:
            ex.cavity_wid_frac = 0.86 * float(S["mean"]) / float(D["mean"])
    else:
        src.append("seed/fruit length 40/95 mm (register prior)")
    stage = float(st["mean"]) if st else 3.0
    ex.flesh_rgb = tuple(tuple(float(x) for x in np.clip(c, 0, 1)) for c in flesh_band_colours(stage))
    ex.skin_rgb = tuple(float(x) for x in np.clip(skin_colour(stage), 0, 1))
    src.append(f"colours at ripeness {stage:.1f} ({'belief' if st else 'prior'})")
    ex.source = "; ".join(src)
    return ex


def perceive(path: str, mode: str = "image", designator: str | None = None, structure: dict | None = None) -> dict:
    """analyse the image; mode 'image' (no task knowledge) or 'guided' (designator + structures)"""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("not an image")
    s = 1000.0 / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    guided = mode == "guided"
    ex = expectation(structure) if guided else None
    reps, halves, seeds, over = _scene(bgr, ex)
    view = "halves" if halves else "whole"
    out = dict(mode=mode, view=view, designator=designator, answers=[], plan=[], simplifications=[], objects=[])
    for r in reps:
        out["objects"].append(dict(kind=r.kind.replace("_", " "), area_px=r.area_px))
    whole = None
    if view == "whole":
        try:
            whole, dbg = AV.estimate(path)
            m = dbg["mask"].astype(np.uint8)
            mk = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(over, cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (60, 220, 60), 2)
        except Exception as e:  # noqa: BLE001 - no fruit found
            out["error"] = f"no avocado found: {e}"
    out["overlay"] = _b64(over)

    # context the task knowledge brings (guided only)
    seed_state = _state(structure, "seed") if guided else None
    if guided and halves:
        loose = bool(seeds)
        if seed_state == "out" or loose:
            for r in halves:
                if r.seed_in:
                    r.seed_in, r.coat_left, r.coat_fraction = False, True, r.brown_in_cavity
                    r.notes.append("brown in the cavity read as seed-coat sheets: the seed is out ("
                                   + ("the causal state says so" if seed_state == "out" else "a loose seed lies in the image") + ")")
            out["simplifications"].append("seed or seed coat? settled by context, not by colour: "
                                          + ("the causal state (seed out)" if seed_state == "out" else "a loose seed in the image"))
        out["simplifications"].append(f"the cavity was looked for only where the SDT template predicts it ({ex.source})")
        out["simplifications"].append("4 prototype colours from the twin at the believed ripeness instead of generic colour ranges")

    def ans(key):
        return answer(key, view, halves, seeds, whole, structure if guided else None)

    if guided:
        items = PLANS.get(designator or "", [])
        if not items:
            out["plan"].append(dict(cue="-", about=None, why="no perception plan for this designator", status="-"))
        for cue, about, why in items:
            a = ans(cue)
            bound = None
            for b in (structure or {}).get("intention", {}).get("goals", []) + (structure or {}).get("intention", {}).get("risks", []):
                if about and b["id"] == about:
                    bound = (f"P ≥ {b['min']}" if "min" in b else f"P ≤ {b['max']}") + (f", predicted {b['predicted']}" if b.get("predicted") is not None else "")
            out["plan"].append(dict(cue=cue, about=about, bound=bound, why=why, answer=a["answer"], status=a["status"]))
        skipped = [k for k, _ in QUESTIONS[view] if k not in {c for c, _, _ in items}]
        if skipped:
            out["simplifications"].append("not looked at for this designator: " + ", ".join(skipped))
    for key, q in QUESTIONS[view]:
        a = ans(key)
        out["answers"].append(dict(key=key, question=q, **a))
    return out


def answer(key, view, halves, seeds, whole, structure):
    """(answer, status, rests_on) for one question; structure given = guided"""
    def r(text, status, rests):
        return dict(answer=text, status=status, rests_on=rests)
    if view == "whole":
        if whole is None:
            return r("no avocado found in the image", "-", "segmentation")
        E = whole.estimates
        if key == "what":
            return r(f"a whole avocado, {E['pose'].value}", "OBSERVED", "silhouette and skin colour")
        if key == "pose":
            return r(E["pose"].value, "OBSERVED", E["pose"].method)
        if key == "stem":
            return r(E["stem_button"].value, "OBSERVED", E["stem_button"].method)
        if key == "size":
            b = _belief(structure, "length_L") if structure else None
            if b:
                Lmm = float(b["mean"])
                return r(f"about {Lmm:.0f} x {Lmm / E['aspect_L_over_D'].value:.0f} mm", "ESTIMATED",
                         f"length from the belief ({Lmm:.0f} ± {b['sd']:.0f} mm), aspect {E['aspect_L_over_D'].value:.2f} from the image")
            return r(f"aspect L/D {E['aspect_L_over_D'].value:.2f}; absolute size not measurable without a scale "
                     f"(register prior {E['length_L'].value:.0f} ± {E['length_L'].sd:.0f} mm)", "PRIOR", "no scale reference in the image")
        if key == "ripeness":
            m, sd = float(E["ripeness_stage"].value), float(E["ripeness_stage"].sd)
            b = _belief(structure, "ripeness_stage") if structure else None
            if b and b["sd"]:
                w1, w2 = 1 / sd ** 2, 1 / float(b["sd"]) ** 2
                mc, sc = (m * w1 + float(b["mean"]) * w2) / (w1 + w2), math.sqrt(1 / (w1 + w2))
                return r(f"stage {mc:.1f} ± {sc:.1f} (the belief {b['mean']:.1f} ± {b['sd']:.1f} combined with the "
                         f"colour's {m:.1f} ± {sd:.1f}; the photo moves the belief by {mc - b['mean']:+.1f})", "ESTIMATED",
                         "skin colour (weak; likelihood ILLUSTRATIVE) x belief prior")
            return r(f"stage {m:.1f} ± {sd:.1f} from skin colour alone (wide: colour is a poor ripeness cue)", "ESTIMATED",
                     E["ripeness_stage"].method)
        return r("not answerable from a whole fruit's photo", "-", "")
    n = len(halves)
    if key == "halves":
        return r(f"yes: {n} {'halves' if n != 1 else 'half'} lying cut face up" + (f", and {len(seeds)} loose seed" if seeds else ""),
                 "OBSERVED", "flesh-coloured regions with a skin rim")
    if key == "seed":
        where = [f"half {i + 1}" for i, h in enumerate(halves) if h.seed_in]
        txt = ("in " + ", ".join(where)) if where else "not in any half"
        if seeds:
            txt += "; a loose seed lies beside them"
        return r(txt, "OBSERVED", "brown filling the cavity" + (" (predicted by the template)" if structure else ""))
    if key == "coat":
        c = [(i + 1, h.coat_fraction) for i, h in enumerate(halves) if h.coat_left]
        if not c:
            return r("no seed-coat sheets seen", "OBSERVED", "brown patches in the cavity")
        return r("yes: " + ", ".join(f"half {i} ({100 * f:.0f} % of the cavity)" for i, f in c), "OBSERVED",
                 "brown patches in the cavity" + ("; seed or coat settled by context" if structure else " (colour only: a seed and dense sheets look alike)"))
    if key == "rim":
        rough = [(i + 1, h.rim_roughness) for i, h in enumerate(halves) if h.rough_rim]
        conf = "" if structure else " (low confidence: the generic cavity outline is noisy)"
        if not rough:
            return r("the cavity rims look smooth" + conf, "ESTIMATED", "cavity outline against its ellipse")
        return r("rough rim: " + ", ".join(f"half {i} ({v:.2f})" for i, v in rough) + conf, "ESTIMATED",
                 "cavity outline against its ellipse (ILLUSTRATIVE threshold)")
    if key == "browning":
        b = [(i + 1, h.browning_dE) for i, h in enumerate(halves) if h.browning_dE is not None]
        br = [i for i, h in enumerate(halves) if h.browned]
        return r(("browning on half " + ", ".join(str(i + 1) for i in br)) if br else "no visible browning",
                 "ESTIMATED", "flesh colour difference from " + ("the expected band colour" if structure else "its own median")
                 + (": " + ", ".join(f"dE {v}" for _, v in b) if b else ""))
    return r("not answerable from this image", "-", "")


def ask(text: str, result: dict) -> dict:
    """a free-text question matched to the questions of the view; else what would answer it"""
    t = text.lower()
    for k, v in NOT_VISIBLE.items():
        if k in t:
            return dict(question=text, answer=f"not visible in an image: {v}", status="-", rests_on="the knowledge base's measurements")
    for kw, key in KEYWORDS:
        if kw in t:
            for a in result["answers"]:
                if a["key"] == key:
                    return dict(question=text, answer=a["answer"], status=a["status"], rests_on=a["rests_on"])
    return dict(question=text, answer="I cannot answer that from this image; try one of the listed questions.",
                status="-", rests_on="")
