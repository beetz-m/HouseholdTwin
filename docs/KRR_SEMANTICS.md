# Semantics of the avocado KR&R system

Status: working definitions (2026-12-06). This file is the reference for the hybrid KR&R layer of the avocado
preparation: what its symbols mean, what its reasoning guarantees, and where the implementation still falls short.
Implementation of §6 and §10: `krr/` (verdicts, projected atoms, demand-driven evaluation), used by
`cram/avocado_designators.py`. The OKF background is `okf/cram/action-ontology/01-intentional-causal-structure.md`
(Int(C), Caus(C), realize_C) and the user's query-semantics decisions of 2026-11-09 (weak closed world, lazy
projection, made-up values never enter the KB).

## 1. Three things are represented, and only two are readable

| | What it is | Who reads it |
|---|---|---|
| **World** w\* | the actual fruit: law constants, latents, current piece configuration (`truth.usda`) | the simulator that plays the world; never the robot |
| **Belief** B_t | a probability measure over candidate worlds | the robot's projection, decision and perception |
| **Knowledge base** K_t | OWL T-box + A-box: structure, decisions, episodes | KnowRob entity queries (krrood) |

The SDT node is the identity that ties them together: one fruit part is one entity with a USD prim, an IRI
(`sdt:represents`) and an RPL tag. A symbol in K_t, a variable in B_t and a body in a simulated world denote the same
part because they carry the same node identity, not because names happen to match. The SDT node is the entity anchor
(identity, part graph, history); a world hypothesis (§3) is one executable model of it, and the belief ranges over
world hypotheses of one node (naming agreed 2026-12-06, docs/SDT_NOTATION.md).

## 2. Signature

The vocabulary Σ has five sorts of predicates. They differ in **who decides their truth**.

| Sort | Examples | Interpreted by | Closed? |
|---|---|---|---|
| Σ_T terminological | `Avocado`, `Mesocarp`, `RouteOption`, `AdmissibleRoute` | the T-box (DL semantics) | open world |
| Σ_S structural | `hasDirectPart`, `liesDirectlyInside`, `derivedFrom` | the SDT part graph and the change KB | declared closed where complete by construction |
| Σ_F fluents | `scored`, `halves`, `seed_out` (L3) | the state of the scene-graph template | complete per state |
| Σ_P projected | `withinStuckBound(o)`, `withinTornBound(o)`, `withinBruiseBound(f)` | projection under the belief (§5–6) | three-valued, never closed |
| Σ_O observational | `seedCoatVisible(p)` | perception against the rendered expectation (§7) | three-valued, never closed |

Σ_T and Σ_S are ordinary description-logic vocabulary. Σ_P and Σ_O are **computable predicates**: their extension is
not stored knowledge but the result of a computation over the belief or an image, evaluated when a query needs it.

## 3. Worlds

A candidate world is a triple

```
w = (θ, ξ, x₀)
  θ   law constants of the population (food/avocado_scm.py Theta, plus the law form h)
  ξ   the fruit's latents: ripeness s₀, mechanism factors U_G, U_τ, coat side, size, skin, seed, ...
  x₀  the start state of the scene-graph template: piece configuration, bonds, fluents
```

Each world defines a **hybrid automaton** H_w (food/avocado_sgt.py): modes = piece configurations, flow = contact
dynamics, guards = bond capacities (contact tokens) or law outcomes (event tokens), resets = L3 axiom branches. An
action token a applied in state x gives a distribution P_w(· | x, do(a)) over trajectories τ. For event tokens
(cutting, peeling, scraping) this distribution is the process law, not a contact simulation: no simulator in use
fractures fruit flesh.

## 4. Belief

B_t is a probability measure on the set W of candidate worlds, conditioned on everything observed up to t.

The implementation approximates it by **two separate structures**, which is a gap (§11):

- **Belief A** (`food/avocado_belief.py`): a weighted particle set over ξ with θ fixed at the coded laws. The lab and
  the benchmark project with it.
- **Belief B** (`food/avocado_emulation.py`): ξ on a grid and quadrature, θ and the law form h over population
  particles learned across fruit. The emulation mode uses it.

Requirement: both are approximations of one measure, so their common marginal (ripeness) must agree within the
approximation error. Today nothing checks this.

## 5. Projection

For a plan or action a and a trajectory event E (a set of trajectories: "the halves stay stuck", "the flesh tears"),
the **projected probability** is

```latex
\Pr_{B_t}[E \mid \mathrm{do}(a)] \;=\; \int_W P_w(\tau \in E \mid x_0, \mathrm{do}(a))\, \mathrm{d}B_t(w)
```

Read: average, over the worlds the robot thinks possible, the chance that doing a produces a trajectory in E.

The implementation estimates it by Monte Carlo: draw n worlds from the particle measure (with replacement, by
weight), run the plan's laws once in each with fresh outcome noise, count the k runs in E. The draws are independent
and identically distributed under the particle measure B̂_t, so k ~ Binomial(n, p) with p = Pr_{B̂_t}[E | do(a)]
exactly. The estimate is about B̂_t, the particle approximation; the distance from B̂_t to B_t is a second error the
interval does not cover.

## 6. Projected atoms are three-valued

A projected atom compares a projected probability with a bound b:

```
within(a, E, b)    "doing a keeps E at probability at most b"
```

Its truth value at time t, at confidence level 1 − α, is

```latex
[\![ \mathit{within}(a,E,b) ]\!]_t =
\begin{cases}
\top & \text{if } U_\alpha(k,n) \le b \\
\bot & \text{if } L_\alpha(k,n) > b \\
? & \text{otherwise}
\end{cases}
```

with [L_α, U_α] the two-sided Clopper–Pearson interval of k successes in n draws. Read: the atom is true when even the
pessimistic end of the interval stays within the bound, false when even the optimistic end exceeds it, and
undetermined when the bound lies inside the interval.

Why three values. The old implementation asserted `p̂ ≤ b` as a boolean. With n = 120 draws and b = 0.05, p̂ = 0.04
(5 of 120) gives an interval of about [0.014, 0.095]: the data do not say whether the route is within bound. A
boolean hides that; the third value makes it a fact the knowledge base and the decision can see.

**Sequential refinement.** An undetermined atom may be re-evaluated with a fresh, larger sample. Look j (j = 1, 2, ...)
uses n_j = n₁ · 2^(j−1) draws and level α_j = α / 2^j. Since Σ α_j ≤ α, the probability that any look returns a wrong
definite verdict is at most α (union bound). After the last look an atom may stay undetermined; that is an answer.

**Epistemic variant.** Belief B gives, per outcome branch, a total probability and a 5–95 % interval over θ (spread
over the population's law constants). The same rule applies to that interval: ⊤ if its upper end ≤ b, ⊥ if its lower
end > b, ? otherwise. The two kinds of "?" mean different things: the Monte Carlo "?" goes away with more draws; the
epistemic "?" goes away only with more fruit (or measurements) that narrow θ. A decision should treat them
differently: sample more for the first, ask, measure or choose a robust plan for the second.

**Where the third value matters, and where it does not.** For a probability computed *exactly* over the weighted
particles (bruise risk of a squeeze force, belief mass beyond the softest fruit handled), the interval covers only the
particle approximation; with thousands of effective particles it is about ±0.02 wide, so "?" fires only when the
probability almost equals the bound. The robot's uncertainty about the fruit is already inside that probability; the
threshold itself ("more likely than not") is a modelling choice of the decision, not a measurement error. The third
value earns its place where a probability is *estimated by simulation* from a modest sample (route projection: 80 to
120 imagined fruit against bounds of 0.05) and where perception can return "not enough evidence" (§7). Converting
the exact-probability decision points (S4 novelty, S2 squeeze) is therefore a uniformity step, not a competence step;
the competence question for them is whether the threshold is the right one.

**Mapping into the knowledge base (open world).**

| Verdict | Asserted in K_t |
|---|---|
| ⊤ | `withinStuckBound(o) = true` |
| ⊥ | `withinStuckBound(o) = false` |
| ? | nothing; a `ProjectedAtom` individual records the estimate, interval, n, level and `verdict = "undetermined"` |

The defined classes then mean exactly what they say:

```
AdmissibleRoute   ≡ RouteOption ⊓ ∃withinStuckBound.{true} ⊓ ∃withinTornBound.{true}      certified within bounds
InadmissibleRoute ≡ RouteOption ⊓ (∃withinStuckBound.{false} ⊔ ∃withinTornBound.{false})   certified out of bounds
```

An undetermined route is in neither class. Under the open-world reading this is not a contradiction and not a
default: the KB does not know. Choosing what to do with an undetermined option is the **decision policy's**
responsibility and must be explicit (§10), not a side effect of how a boolean was rounded.

## 7. Observational atoms and rendering

An observational atom such as `seedCoatVisible(p)` is decided by comparing an observation with the rendered
expectation:

```
render(x, c)      the image the template state x predicts from camera c (Isaac / RTX)
obs(φ, p) = ⊤     if the perception verdict on the observed image, judged against render(x̂, c), supports φ
         = ⊥      if it refutes φ
         = ?      if the evidence is insufficient (too few judged pixels, registration failed)
```

The peel monitor (`food/peel_monitor.py`) already works this way per pixel: peeled-ok, skin-remaining, flesh-missing,
and an explicit unjudged class. The same three-valued mapping into K_t applies. As evidence for the belief, the
comparison defines a likelihood p(I | x); the size estimate (`food/scale_reference.py`) is the one place where this
likelihood is used for inference today.

## 8. Structural atoms and identity

Σ_S is read off the SDT. The part graph is complete by construction, so `hasDirectPart` and `liesDirectlyInside` are
declared closed: "no further part" is a valid conclusion. Under change, a new piece's identity is its lineage:
`derivedFrom(p', p)` with the share of p's material (`avocado_explorer/change_kb.py`, PieceDerivation). Requirement:
every node keeps its IRI through restructuring and every made piece records `derivedFrom`. Today the explorer's change
KB satisfies this; the emulator and the lab's live A-box do not (IRIs are flat).

## 9. Goals are projected atoms too

Following decision D10, a goal is a set G of admissible state trajectories over an interval (achieve, maintain,
prevent). A chance-constrained goal with level 1 − δ holds for plan π under the belief iff

```latex
\Pr_{B_t}[\tau \in G \mid \mathrm{do}(\pi)] \;\ge\; 1-\delta
```

which is `within(π, W∖G, δ)`, a projected atom with the semantics of §6. Mission bounds (P(stuck) ≤ 0.05,
P(torn) ≤ 0.6, P(bruise) < 0.02) are such atoms. Goals therefore inherit the third value: a plan can be certified,
refuted, or undetermined for a goal.

## 10. Query answering

An entity query Q is answered relative to a **context** (K_t version, belief version, α). Two rules make the answer
well defined:

1. **Demand-driven evaluation.** Before Q is answered, every computable atom in the relevance set of Q is evaluated at
   the current belief version. The relevance set is computed from the definitions: if Q asks for instances of a
   defined class whose definition mentions a computable property, the atoms of that property for the class's
   candidate individuals are relevant. Results are cached per belief version; a new observation invalidates them.
   This is the user's lazy-projection decision: continuous values are computed when queried and never become stored
   knowledge; only the verdict and its provenance are asserted.
2. **Explicit policy for "?".** A designator parameter resolved over a defined class receives only certified answers.
   If none exists, the policy decides among: refine (more draws), ask the person, measure (value of information), or
   decline; and it records which one it took and why.

**What the answer guarantees.** If AdmissibleRoute returns route o, both of o's atoms are certified, so with
probability at least 1 − 2α the route's projected probabilities under B̂_t are within the bounds. This is a guarantee
**relative to the belief**. Whether the route is safe **in the world** additionally depends on how well the belief is
calibrated, which is an empirical question: the SMC evaluation's 90 % intervals cover the truth in 85 % of held-out
fruit (2026-12-04), so the belief is somewhat overconfident and the world-level guarantee is weaker than 1 − 2α.

| Level | Claim | Backed by |
|---|---|---|
| K_t → B̂_t | a returned answer's atoms hold under the particle belief | Clopper–Pearson, α per atom (proved) |
| B̂_t → B_t | the particle belief represents the belief | particle count, effective sample size (not bounded today) |
| B_t → w\* | the belief is calibrated against the world | held-out coverage 0.85 at nominal 0.90 (measured, synthetic fruit) |

## 11. Operational criteria: the KR&R system in the robot agent

The user's requirement (2026-12-06): the KR&R system must be operational in a robot agent. Three criteria, each with
the check that decides it.

| Criterion | Meaning | Check |
|---|---|---|
| **O1 Representational adequacy** | Everything the agent must know to understand and accomplish avocado preparation is representable, and each symbol has a semantics from §2–§9 | Every decision point of the control program (scenes S1–S10) is listed with the query it asks, the defined class it uses and the sort (Σ_T … Σ_O) of every atom; a decision point without a representation is a gap |
| **O2 Embodiment** | The control program obtains its decisions from the KR&R system at run time, not from hard-coded thresholds beside it | The run's KnowRob trace: each decision point issued its query, the atoms it needed were evaluated on demand at the current belief version, and the designator's parameter is the query's answer |
| **O3 Competence** | Using the KR&R system makes preparation measurably better | Held-out benchmark, same fruit and seeds, with and without the change: scene pass rates, plus decisions certified against the truth's own projected probabilities |

O3 needs a fair reference. The benchmark's S3 reference applies the decision rule to the true fruit's probabilities,
estimated from 60 simulated runs and rounded to a boolean: the reference has the same rounding problem as the old
decision. The rescoring therefore classifies the reference three-valued too (Clopper–Pearson on the 60 runs) and scores
S3 only where the reference is definite, reporting the rest separately.

## 12. Gaps between these semantics and the implementation

1. **Two beliefs** (§4): A and B are unlinked; no consistency check of their common marginal.
2. **B̂_t → B_t** is unbounded: weight degeneracy is handled by resampling, but no error bound reaches the verdicts.
3. **Event tokens are laws** (§3): projection for cutting, peeling and scraping is law-based emulation.
4. **Rendering is used for checking**, with one inference use (size); no analysis-by-synthesis of hidden latents.
5. **Identity through change** (§8) holds only in the explorer's change KB.
6. **Calibration** is measured on synthetic fruit from the same model family; there is no real-fruit anchor.

## 13. Tests that check these definitions

- `tests/test_krr_semantics.py`: verdict rule, Kleene connectives, sequential refinement's error bound by simulation,
  the open-world mapping, demand-driven evaluation (atoms evaluated only when a query needs them, re-evaluated after a
  belief change, never stored as numbers in the decision classes).
