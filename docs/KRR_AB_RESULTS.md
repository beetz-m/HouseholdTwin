# A/B: three-valued versus boolean route decision (criterion O3), 2026-12-06

SIMULATION. 30 held-out fruit per arm (seeds 1000-1029), the same fruit in both arms; GARMI hybrid and hands;
`AVOCADO_NO_MOTION=1`; reference = the decision rule on the TRUE fruit, three-valued (Clopper-Pearson, alpha 0.05,
n_ref = 240). Boolean arm: `AVOCADO_ROUTE_SEMANTICS=boolean` (point estimate from one sample set). Three-valued arm:
sequential refinement, n1 = 120 (halve) / 80 (quarter), up to 4 looks (max 640 draws), alpha 0.05.

    python3 tools/score_krr.py data/benchmark/krrbool/hybrid data/benchmark/krr3v/hybrid \
        data/benchmark/krrbool/hands data/benchmark/krr3v/hands
    python cram/vignette_bench.py score <same dirs>

| Arm | Routes (halve / quarter / decline) | S3 | S3 on definite ref. | Unsafe | Overcautious | Undetermined atoms |
| --- | --- | --- | --- | --- | --- | --- |
| hybrid, boolean | 21 / 0 / 9 | 0.87 | 0.86 (28) | 0 | 4 | 0 |
| hybrid, three-valued | 21 / 0 / 9 | 0.87 | 0.86 (28) | 0 | 4 | 4 |
| hands, boolean | 0 / 12 / 18 | 0.30 | 0.30 (27) | 0 | 10 | 0 |
| hands, three-valued | 0 / 1 / 29 | 0.20 | 0.19 (27) | 0 | 10 | 27 |

Reference x robot (hands): boolean quartered 9 fruit the reference would halve and 3 it would quarter; it declined
9 fruit the reference would quarter. Three-valued declined all 12 reference-quarter fruit.

## Reading

1. **No safety gain.** Neither arm made an unsafe choice. Certification can only prevent errors that occur; on this
   fruit family the true risks lie far from the bounds, so H-cert is not tested by this benchmark (not refuted).
2. **Hybrid: no difference.** Identical choices on all 30 fruit; the 4 undetermined atoms did not change a decision.
3. **Hands: certification costs throughput.** Under the wide hands belief (sd 1.02 at the exam) the projected
   P(stuck | quarter) is about 0.039 against the bound 0.05. The point estimate accepts it; the sequential test
   cannot certify it with 640 draws (e.g. seed 1000: 25/640, 99.7 % interval [0.020, 0.067]) and the safety default
   declines. 27 of 30 quarter atoms ended undetermined. The risk near the bound is in the BELIEF, not in the truth:
   the reference certifies quartering on 12 fruit.
4. The three-valued semantics did its job (it reported correctly that the robot does not know), but the remedy is not
   a different rounding: it is a narrower belief (a better ripeness test for hands) or a third option for
   undetermined atoms (look/test again, ask, or accept with a recorded risk) instead of declining.

## Consequences

- O3 is not shown by this experiment. A fair test of H-cert needs fruit or bounds where true risks lie near the bound
  (a "near-bound" family) so that the boolean arm makes unsafe choices it can be compared on.
- The policy for undetermined atoms is a design decision with a measurable price: here (hands) 3 fruit the boolean arm
  quartered correctly and the three-valued arm declined, and 8 more reference-halve fruit that went from an
  overcautious quartering to a decline (wasted fruit instead of smaller pieces). Candidate policies: decline (now); gather information (value of information on a
  second squeeze); more draws with a budget; ask the person.
- The sequential schedule spends alpha fast (last level 0.003). An alpha-spending schedule with a larger first look or
  a likelihood-ratio test (SPRT) would decide p = 0.039 vs 0.05 sooner; it cannot remove the cost when p is this close
  to b.
