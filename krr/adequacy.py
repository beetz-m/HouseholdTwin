"""Criteria O1 and O2 (docs/KRR_SEMANTICS.md §11): every decision point of the avocado control program, what it asks the
knowledge base, which defined class answers it, and the sort and evaluation mode of every atom the answer rests on.

Sorts (§2): T terminological, S structural, F fluent, P projected, O observational. Evaluation modes:
  on-demand      three-valued computable atom, evaluated when the query needs it (§10)       -> meets the semantics
  pre-asserted-3 three-valued, computed before the query and asserted                       -> semantics met, not lazy
  pre-asserted-2 boolean computed in Python and asserted                                   -> GAP: rounding hides '?'
                 (for probabilities exact under the particles the hidden '?' is tiny: KRR_SEMANTICS §6, last note)
  state          read from the execution state / SDT (fluents, structure); two-valued is right for these
  outside-kb     the decision is made in Python without any knowledge-base query          -> GAP for O2

    python -m krr.adequacy          -> docs/KRR_ADEQUACY.md (generated; edit this file, not the output)
"""
from __future__ import annotations

from pathlib import Path

# property -> (sort, evaluation mode, where it is computed)
ATOMS = {
    "withinStuckBound": ("P", "on-demand", "route projection, avocado_designators.register_routes"),
    "withinTornBound": ("P", "on-demand", "route projection, avocado_designators.register_routes"),
    "withinBruiseBound": ("P", "on-demand", "bruise risk under the particles, avocado_designators.register_squeeze"),
    "beyondExperience": ("P", "pre-asserted-3", "weighted atom: P(beyond the softest stage handled) vs 0.5; undetermined "
                                                "= novel (cautious), avocado_vignette_run S4"),
    "coversBelievedStage": ("P", "pre-asserted-3", "weighted atom: P(stage outside the commitment's range) vs 0.5; "
                                                   "undetermined = applied (cautious), avocado_vignette_run S4"),
    "changesPlan": ("S", "state", "the plans for the variable's values differ (plan library, deterministic: "
                                  "two-valued is right; reclassified 2026-12-07, it was listed as a probability)"),
    "bruised": ("P", "pre-asserted-3", "grip bruise atom: P(grip > bruise threshold) vs 2 %; undetermined = named "
                                       "as 'may' (cautious), avocado_kitchen.twist_limit"),
    "seedCoatVisible": ("O", "pre-asserted-2", "RoboKudo look into the cavity, avocado_vignette_run"),
    "withinGripBruiseBound": ("P", "on-demand", "grip bruise risk under the particles, "
                                                "avocado_designators.register_grips (S6 torque limit)"),
    "scrapePassesLeft": ("F", "state", "scraping passes done, execution state"),
    "containsSeed": ("S", "state", "piece holds the seed, SDT pieces"),
    "pieceKind": ("S", "state", "piece kind, SDT pieces"),
}

# (scene, decision, query / designator, defined class or type, properties the answer rests on)
DECISION_POINTS = [
    ("S1", "which request variables to ask about", "ask_worthy_query", "AskWorthyVariable", ["changesPlan"]),
    ("S2", "squeeze force for the ripeness test", "squeeze_designator", "AdmissibleSqueeze", ["withinBruiseBound"]),
    ("S3", "route: halve, quarter or decline", "open_designator", "AdmissibleRoute",
     ["withinStuckBound", "withinTornBound"]),
    ("S4", "is the fruit beyond experience", "novelty_query", "NovelFruit", ["beyondExperience"]),
    ("S4", "which commitments apply", "commitment_query", "ApplicableCommitment", ["coversBelievedStage"]),
    ("S5", "object and tool of the first cut", "step_designator CutRoundSeed", "AvocadoPiece, Knife", ["pieceKind"]),
    ("S6", "object of the twist; torque limit", "step_designator TwistApart", "AvocadoPiece", ["pieceKind"]),
    ("S6", "twist torque limit (strongest bruise-safe grip)", "safe_grip_from_kb", "AdmissibleGrip",
     ["withinGripBruiseBound"]),
    ("S8", "piece to scrape", "scrape_designator", "PieceToScrape", ["seedCoatVisible", "scrapePassesLeft"]),
    ("S8", "piece to set aside", "withhold_query", "PieceToWithhold", ["seedCoatVisible", "scrapePassesLeft"]),
    ("S8", "object and tool of seed removal", "step_designator RemoveSeed", "SeedHoldingPiece, Spoon",
     ["containsSeed"]),
    ("S9", "peel method and parameters (angle, depth), re-planning", "(none)", "-", []),
    ("S10", "which pieces to name as bruised", "bruised_query", "BruisedPiece", ["bruised"]),
]

OUTSIDE_KB = {   # decisions made in Python without a query: what would represent them
    ("S9", "peel method and parameters (angle, depth), re-planning"):
        "peel corridor in food/avocado_peel_control.py, three-valued since 2026-12-07 (a candidate is in the corridor "
        "only if P(skin left) and P(flesh lost) are certified within their bounds on the rollouts); still decided in "
        "Python per segment - a KB query per segment would cost ~80 refreshes per fruit. Peel eval: same outcomes "
        "in every stage x piece cell, corridor non-empty less often (stage 3.5-4: 0.6 -> 0.2)",
}


def mode_of(props):
    if not props:
        return "outside-kb"
    modes = {ATOMS[p][1] for p in props}
    for m in ("pre-asserted-2", "pre-asserted-3", "on-demand"):
        if m in modes:
            return m
    return "state"


def table() -> str:
    rows = ["| Scene | Decision | Query / designator | Answered by | Atoms (sort, mode) | Status |",
            "| --- | --- | --- | --- | --- | --- |"]
    for sc, dec, q, cls, props in DECISION_POINTS:
        m = mode_of(props)
        atoms = "; ".join(f"{p} ({ATOMS[p][0]}, {ATOMS[p][1]})" for p in props) or OUTSIDE_KB[(sc, dec)]
        status = {"on-demand": "meets O1+O2", "state": "meets O1+O2", "pre-asserted-3": "meets O1, not lazy",
                  "pre-asserted-2": "gap: two-valued", "outside-kb": "gap: outside the KB"}[m]
        rows.append(f"| {sc} | {dec} | `{q}` | {cls} | {atoms} | {status} |")
    return "\n".join(rows)


def summary() -> dict:
    out = {}
    for sc, dec, q, cls, props in DECISION_POINTS:
        out[mode_of(props)] = out.get(mode_of(props), 0) + 1
    return out


def main():
    s = summary()
    text = ("# Adequacy of the avocado KR&R system (criteria O1, O2)\n\n"
            "Generated by `python -m krr.adequacy` from `krr/adequacy.py`; edit that file. Semantics: "
            "`docs/KRR_SEMANTICS.md` §11.\n\n"
            f"{len(DECISION_POINTS)} decision points: " + ", ".join(f"{v} {k}" for k, v in sorted(s.items())) +
            ".\n\n" + table() + "\n")
    out = Path(__file__).resolve().parents[1] / "docs" / "KRR_ADEQUACY.md"
    out.write_text(text)
    print(out, s)


if __name__ == "__main__":
    main()
