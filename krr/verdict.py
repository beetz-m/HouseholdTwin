"""Three-valued verdicts for computable atoms (docs/KRR_SEMANTICS.md §6).

A projected atom within(a, E, b) compares a projected probability with a bound. Its value is TRUE when the
pessimistic end of the confidence interval stays within the bound, FALSE when the optimistic end exceeds it, and
UNKNOWN when the bound lies inside the interval. Connectives follow strong Kleene logic.

    v = bound_verdict(k=5, n=120, bound=0.05)          # -> UNKNOWN: [0.014, 0.095] straddles 0.05
    a = refine(lambda n, j: sample(n, seed=j), bound=0.05, n1=120)   # sequential, overall error <= alpha
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Callable

from scipy.stats import beta


class Verdict(str, Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "undetermined"

    def __and__(self, o: "Verdict") -> "Verdict":
        if Verdict.FALSE in (self, o):
            return Verdict.FALSE
        return Verdict.TRUE if self is o is Verdict.TRUE else Verdict.UNKNOWN

    def __or__(self, o: "Verdict") -> "Verdict":
        if Verdict.TRUE in (self, o):
            return Verdict.TRUE
        return Verdict.FALSE if self is o is Verdict.FALSE else Verdict.UNKNOWN

    def __invert__(self) -> "Verdict":
        return {Verdict.TRUE: Verdict.FALSE, Verdict.FALSE: Verdict.TRUE}.get(self, Verdict.UNKNOWN)

    @property
    def definite(self) -> bool:
        return self is not Verdict.UNKNOWN


def clopper_pearson(k: int, n: int, alpha: float) -> tuple[float, float]:
    """Two-sided exact binomial interval at level 1 - alpha."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def interval_verdict(lo: float, hi: float, bound: float) -> Verdict:
    """TRUE if the whole interval is within the bound (<= bound), FALSE if all of it exceeds the bound."""
    if hi <= bound:
        return Verdict.TRUE
    if lo > bound:
        return Verdict.FALSE
    return Verdict.UNKNOWN


def bound_verdict(k: int, n: int, bound: float, alpha: float = 0.05) -> Verdict:
    return interval_verdict(*clopper_pearson(k, n, alpha), bound)


@dataclass
class ProjectedAtom:
    """One evaluated atom with its provenance. ``kind`` 'sampling' (Monte Carlo, the '?' shrinks with more draws),
    'epistemic' (interval over law constants, shrinks only with more fruit) or 'weighted' (exact under the particle
    measure; n = effective sample size)."""
    predicate: str
    subject: str
    bound: float
    estimate: float
    lo: float
    hi: float
    n: int
    alpha: float
    verdict: Verdict
    kind: str = "sampling"
    looks: int = 1
    belief_version: str = ""
    note: str = ""
    history: list = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d


def sampled_atom(predicate, subject, k, n, bound, alpha=0.05, belief_version="", note="") -> ProjectedAtom:
    lo, hi = clopper_pearson(k, n, alpha)
    return ProjectedAtom(predicate, subject, bound, k / n if n else float("nan"), lo, hi, n, alpha,
                         interval_verdict(lo, hi, bound), "sampling", 1, belief_version, note)


def point_atom(predicate, subject, k, n, bound, alpha=0.05, belief_version="") -> ProjectedAtom:
    """The old two-valued semantics, kept as the A/B baseline: TRUE iff the point estimate k/n <= bound (the interval
    is recorded but ignored)."""
    lo, hi = clopper_pearson(k, n, alpha)
    p = k / n if n else float("nan")
    return ProjectedAtom(predicate, subject, bound, p, lo, hi, n, alpha, Verdict.TRUE if p <= bound else Verdict.FALSE,
                         "point", 1, belief_version, "two-valued baseline: point estimate vs bound")


def weighted_atom(predicate, subject, p, n_eff, bound, alpha=0.05, belief_version="", note="") -> ProjectedAtom:
    """An exact probability under a weighted particle set; the interval treats it as a proportion of n_eff
    independent draws (an approximation for the particle error, labelled as such)."""
    k = round(p * n_eff)
    lo, hi = clopper_pearson(k, max(int(n_eff), 1), alpha)
    lo, hi = min(lo, p), max(hi, p)
    return ProjectedAtom(predicate, subject, bound, p, lo, hi, int(n_eff), alpha, interval_verdict(lo, hi, bound),
                         "weighted", 1, belief_version, note or "interval from the effective sample size")


def refine_many(count: Callable[[int, int], dict], bounds: dict, subject: str, n1: int = 120, max_looks: int = 4,
                alpha: float = 0.05, belief_version: str = "") -> dict:
    """Sequential refinement (§6) of several atoms that share one simulation (e.g. P(stuck) and P(torn) of a route).
    Look j draws a FRESH sample of n1 * 2**(j-1) and tests every atom at alpha / 2**j, so for each atom the chance
    that any look returns a wrong definite verdict is at most alpha. ``count(n, j)`` returns {predicate: (k, n)} for a
    fresh sample of n draws (j = look index, use it to seed). An atom keeps its first definite verdict; looks continue
    while any atom is undetermined, up to max_looks."""
    done, hist = {}, {p: [] for p in bounds}
    for j in range(1, max_looks + 1):
        counts = count(n1 * 2 ** (j - 1), j)
        a_j = alpha / 2 ** j
        for p, b in bounds.items():
            if p in done:
                continue
            k, n = counts[p]
            lo, hi = clopper_pearson(k, n, a_j)
            v = interval_verdict(lo, hi, b)
            hist[p].append(dict(look=j, k=k, n=n, alpha=a_j, lo=lo, hi=hi, verdict=v.value))
            if v.definite or j == max_looks:
                done[p] = ProjectedAtom(p, subject, b, k / n, lo, hi, n, alpha, v, "sampling", j, belief_version,
                                        f"sequential, {j} look(s), last level {a_j:g}", hist[p])
        if len(done) == len(bounds):
            break
    return done


def refine(count: Callable[[int, int], tuple[int, int]], predicate: str, subject: str, bound: float,
           n1: int = 120, max_looks: int = 4, alpha: float = 0.05, belief_version: str = "") -> ProjectedAtom:
    """One atom: refine_many with a single predicate; ``count(n, j)`` returns (k, n)."""
    return refine_many(lambda n, j: {predicate: count(n, j)}, {predicate: bound}, subject, n1, max_looks, alpha,
                       belief_version)[predicate]


def version_of(*arrays_or_values) -> str:
    """A short hash naming a belief version (weights, horizon ...)."""
    h = hashlib.sha1()
    for a in arrays_or_values:
        h.update(a.tobytes() if hasattr(a, "tobytes") else repr(a).encode())
    return h.hexdigest()[:12]
