# The seed-coat look as an observational atom (SDT core plan, phase 3)

**Status: SIMULATION** (Mitsuba renders of the pitted half, the twin's meshes and colours). Replaces the truth read
`k.remnant > 0.05` in S8 when `AVOCADO_COAT_LOOK=render`.

- Renders: `scripts/coat_abs_render.py` - the pitted half A cut face up on the board, the head camera at 45 deg;
  seed-coat remnant = random patches of the coat sheet covering a fraction r of its area; lighting randomised.
- Detector (`food/avocado_colour.coat_fraction`): the half segmented by height above the board (RGB-D), colours
  normalised against the board; coat pixel = red over green (r/g >= 1.8, linear) and darker than the flesh;
  q = coat pixels / half pixels.
- Atom CoatVisible, three-valued, thresholds calibrated on 240 training renders (30 lights x 8 remnants):
  FALSE at q <= 0.00103 (the largest clean-cavity q in training), TRUE at q >= 0.003, UNDETERMINED in between
  (treated as visible in S8: one more scrape is cheap, serving coat violates the prohibition).
- Criteria fixed before the tests: false alarms <= 0.05 on clean cavities, detection >= 0.8 at remnant > 0.05.

| set | clean: false alarms | coated (> 0.05): detected / undetermined / missed |
|---|---|---|
| test (48, 24 lights) | 0 / 14 | 20 / 1 / 4 of 25 (0.80) |
| certification (120, 30 fresh lights, model frozen) | 0 / 60, one-sided 95 % upper bound 0.049: **certified** | 53 / 2 / 5 of 60 (0.883), lower bound 0.792: **not certified** |

The misses are visibility misses: q = 0 with remnants 0.07-0.11 on the cavity's steep walls, out of the head camera's
view. The atom states what is visible; the remedy is active perception, not a lower threshold.

## Two looks (the half turned round)

The same 120 certification cavities (same patches, same lights) rendered with the half turned by 180 degrees:

| rule | false alarms | detection (remnant > 0.05) |
|---|---|---|
| front look | 0/60, upper 0.049 | 53/60 = 0.883, lower 0.792 |
| turned look | 0/60, upper 0.049 | 59/60 = 0.983, lower 0.923 |
| **either look says visible** | **0/60, upper 0.049 - certified** | **60/60, lower 0.951 - certified** |

S8 now looks a second time, the half turned, whenever the first look is not TRUE (the turn is not executed as a
motion: PARTLY). Verdict: TRUE if either look is TRUE, FALSE only if both are FALSE, else UNDETERMINED (treated as
visible). The claims rest on 60 + 60 renders of the twin's meshes and colours (SIMULATION).

Second renderer (2026-12-08, pre-registered): on Blender Cycles renders of the same 120 cavities the frozen thresholds
give front 0/60 false alarms, 54/60 detections; two looks 0/60 (upper 0.049) and 60/60 (lower 0.951): certified on
the second renderer too (docs/SDT_CORE_PLAN.md, phase 3 exit test).
