"""Three-valued verdicts for computable atoms (docs/KRR_SEMANTICS.md §6).

A projected atom within(a, E, b) compares a projected probability with a bound. Its value is TRUE when the
pessimistic end of the confidence interval stays within the bound, FALSE when the optimistic end exceeds it, and
UNKNOWN when the bound lies inside the interval. Connectives follow strong Kleene logic.

    v = bound_verdict(k=5, n=120, bound=0.05)          # -> UNKNOWN: [0.014, 0.095] straddles 0.05
    a = refine(lambda n, j: sample(n, seed=j), bound=0.05, n1=120)   # sequential, overall error <= alpha
"""
from __future__ import annotations

import hashlib
import math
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
    reason: str = ""                     # undetermined only: "budget" (more draws decide it) | "belief" (at the bound)
    n_needed: int = 0                    # budget: estimated total draws for a definite verdict at the next level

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
    n = max(int(round(n_eff)), 1)            # the same n for k and the interval (k <= n; fixed 2026-12-07: k came
    k = min(n, max(0, round(p * n)))         # from n_eff and n from int(n_eff), so k could exceed n)
    lo, hi = clopper_pearson(k, n, alpha)
    lo, hi = min(lo, p), max(hi, p)
    return ProjectedAtom(predicate, subject, bound, p, lo, hi, n, alpha, interval_verdict(lo, hi, bound),
                         "weighted", 1, belief_version, note or "interval from the effective sample size")


def undetermined_reason(k: int, n: int, bound: float, alpha_next: float, eps: float = 0.01) -> tuple[str, int]:
    """Why an atom is still undetermined, and what would settle it (docs/KRR_SEMANTICS.md §6; avocado-krr-dl.md
    BudgetUndetermined / BeliefUndetermined). 'belief': the estimate lies within the resolution eps of the bound, so
    the probability under the belief is (practically) AT the bound - more draws cannot decide it, a measurement or a
    question must move the belief. 'budget': otherwise; n_needed is the normal-approximation sample size at which the
    interval at the next level clears the bound."""
    from scipy.stats import norm
    p = k / n if n else 0.5
    gap = abs(p - bound)
    if gap <= eps:
        return "belief", 0
    z = float(norm.ppf(1 - alpha_next / 2))
    return "budget", int(math.ceil((z / gap) ** 2 * max(p * (1 - p), 1e-6)))


def refine_many(count: Callable[[int, int], dict], bounds: dict, subject: str, n1: int = 120, max_looks: int = 4,
                alpha: float = 0.05, belief_version: str = "", pooled: bool = True, eps: float = 0.01,
                extra_looks: int = 0, n_cap: int = 10000) -> dict:
    """Sequential refinement (§6) of several atoms that share one simulation (e.g. P(stuck) and P(torn) of a route).
    Look j adds a FRESH sample of n1 * 2**(j-1) draws and tests every atom at alpha / 2**j. With ``pooled`` (default
    since 2026-12-07) the test at look j uses ALL draws so far; the union bound over looks needs no independence
    between them, so for each atom the chance that any look returns a wrong definite verdict is still at most alpha,
    and far fewer draws are needed than with a fresh sample per look. ``count(n, j)`` returns {predicate: (k, n)}
    (j = look index, use it to seed). An atom keeps its first definite verdict.
    After max_looks an undetermined atom gets a reason (undetermined_reason): 'belief' ends it; 'budget' continues
    for up to ``extra_looks`` more looks while the estimated draws needed stay within ``n_cap``."""
    done, hist, tot = {}, {p: [] for p in bounds}, {p: [0, 0] for p in bounds}
    for j in range(1, max_looks + extra_looks + 1):
        counts = count(n1 * 2 ** (j - 1), j)
        a_j = alpha / 2 ** j
        for p, b in bounds.items():
            if p in done:
                continue
            k, n = counts[p]
            if pooled:
                tot[p][0] += k
                tot[p][1] += n
                k, n = tot[p]
            lo, hi = clopper_pearson(k, n, a_j)
            v = interval_verdict(lo, hi, b)
            hist[p].append(dict(look=j, k=k, n=n, alpha=a_j, lo=lo, hi=hi, verdict=v.value))
            reason, need = ("", 0) if v.definite else undetermined_reason(k, n, b, alpha / 2 ** (j + 1), eps)
            stop = v.definite or j >= max_looks + extra_looks or (
                j >= max_looks and (reason == "belief" or need > n_cap))
            if stop:
                done[p] = ProjectedAtom(p, subject, b, k / n, lo, hi, n, alpha, v, "sampling", j, belief_version,
                                        f"sequential{' pooled' if pooled else ''}, {j} look(s), last level {a_j:g}",
                                        hist[p], reason, need)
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
