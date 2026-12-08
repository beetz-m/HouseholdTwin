# Ripeness from colour by analysis by synthesis (SDT core plan, phase 3, step 1)

**Status: SIMULATION.** Every image is a Mitsuba 3 path-traced render of the twin's own colour model
(`food.avocado.skin_colour`: the L\*/C\* path over the stages is SOURCED from chromameter data, ashton2006; the hue path
and the 0.6 albedo factor are ILLUSTRATIVE). What this shows: that the robot's vision can invert that colour model under
lighting it has not seen, and with which honest uncertainty. What it cannot show: that real Hass skin follows the model
(that needs real photos with measured ripeness, or at least a second renderer: Isaac, once the GPU driver is back).

Files: `scripts/colour_abs_render.py` (renders, `~/.virtualenvs/household-render`), `tools/colour_abs_fit.py` (fit and
evaluation), `data/colour_abs/model.json`, `data/colour_abs/eval.json` (every image, every model, per light).

## Setup

The whole fruit lies on its side on the cutting board, seen by a camera 0.55 m away looking down at 45 degrees (the
robot's head camera at the counter, ILLUSTRATIVE geometry). Skin: rough plastic, diffuse colour `skin_colour(stage)`.
Nuisance: the light's colour temperature, intensity, position and ambient share; the camera auto-exposes. Features are
computed by the robot's own vision (`food/avocado_vision.py`): its segmentation, then the skin's median colour.

Exit criteria, fixed before the first test (2026-12-07): coverage of the 90 % interval >= 0.85; mean posterior sd
< 0.6 stage (the flat prior over 1-5 has sd 1.15).

## What was tried, in order (every attempt reported)

| # | model | changed after | trained on | clean test |
|---|---|---|---|---|
| 1 | `wb`: L\*a\*b\* after the robot's white balance on the fruit's highlights, cubic means, pooled residual covariance | - | 6 named lights | test (4 lights) |
| 2 | `ref`: the skin's albedo estimated against the cutting board (known reflectance) | test failed | 6 named lights | test2 (4 new lights) |
| - | camera auto-exposure (the fixed exposure clipped the bright board's red channel; found on the TRAINING set) | - | all sets re-rendered | - |
| 3 | `ref_rand`: `ref` trained on 36 random lights, noise covariance from leave-one-light-out residuals | test2 failed | 36 random lights | test3 (24 fresh random lights) |

Results after the camera fix (coverage of the 90 % interval / mean posterior sd / mean absolute error, stages):

| model | test | test2 | test3 (clean for #3) |
|---|---|---|---|
| hand-set chart (the robot's current colour channel) | 0.708 / 0.79 / 1.16 | 0.521 / 0.75 / 1.33 | 0.771 / 0.75 / 0.98 |
| `wb` | 0.604 / 0.49 / 0.62 | 0.604 / 0.60 / 1.08 | 0.708 / 0.43 / 0.61 |
| `ref` | 0.646 / 0.39 / 0.65 | 0.583 / 0.45 / 0.83 | 0.667 / 0.42 / 0.63 |
| `ref_rand` | 0.875 / 0.64 / 0.62 | 0.938 / 0.67 / 0.52 | **0.979 / 0.63 / 0.50** |

## Reading

- **The exit test is met by model 4** (`ref_depth`, below): coverage 0.938, sd 0.582 on test4. Model 3 (`ref_rand`)
  was calibrated (0.98 on test3) but missed the sharpness bar (sd 0.634); it was not shrunk to pass.
- **Lighting dominates absolute colour.** Across lights the skin's L\* ranged 14-55, while stage 1 -> 5 moves it 2-7.
  The robot's highlight white balance corrects the colour cast but not exposure; a reference of known reflectance in
  the same image (the board) recovers the albedo's chromaticity; only training over many lights with noise estimated
  on unseen lights gives honest intervals. Six fixed training lights gave sharp but overconfident models (coverage
  0.58-0.71).
- **The robot's current colour channel is overconfident.** The hand-set chart model covers 0.52-0.77 with sd 0.75: it
  should not be trusted as it stands (it is used for the lab fruit's photo).
- **Segmentation failures carry the remaining large errors.** 3 of 48 test3 images segment badly (IoU < 0.5); their
  mean error is 1.46 vs 0.44 for the rest (coverage 1.0 on the rest). A guard the robot can compute (the mask's area
  against the size it already estimated) is the next step.
- **Value for the hands robot.** A colour reading with sd ~0.63 against the hand's squeeze (sd 1.04 -> 0.96) is the
  first ripeness evidence the hands design gets; whether it decides any of its 24 belief-limited routes is the next
  measurement (colour in the loop of the benchmark).

## The depth outline (model 4, `ref_depth`)

The colour segmentation included the fruit's cast shadow under some lights (IoU down to 0.44); a colour rule against
the shadow failed (under warm light the dark skin has the board's chromaticity). The robot's head camera is RGB-D:
the fruit is the connected region more than 8 mm above the board (2 mm depth noise, ILLUSTRATIVE), IoU 0.984-0.986
on every render. Fitted like `ref_rand` (36 random lights, leave-one-light-out noise); clean test: test4 (24 fresh
random lights, rendered after the model was defined).

| model | test4: coverage / sd / error |
|---|---|
| hand-set chart | 0.562 / 0.73 / 1.30 |
| `ref_rand` | 0.917 / 0.66 / 0.54 |
| **`ref_depth`** | **0.938 / 0.58 / 0.47** - both exit criteria met |

The loop uses `ref_depth` from now on (the render writes the height map beside the photo). The `krr3vc` arms (colour
outline) were stopped at 17/30 (hands) and 9/30 (hybrid). Their hands records are **invalid**: they ran with the S6
grip-query bug (twist limit 0, every route stuck), and the scorer's reference uses the robot's own limits, so the
apparent S3 1.0 (vs 0.176 without colour) means nothing. What they do show: colour halves the hands' belief sd at the
exam (1.02 -> 0.51 over 17 fruit).

## Segmentation guard (fixed on training renders, then evaluated)

The mask's area within ±30 % of the median area of the robot's segmentations of the training images (19919 px).
It removes every gross failure (IoU 0.01-0.46) but also 21-27 % of merely mediocre readings (IoU 0.6-0.7: the cast
shadow inside the outline under some lights). test3: kept 38/48, coverage 1.0, sd 0.635, error 0.47 (unguarded: 0.979 /
0.634 / 0.50). Not used in the loop: the unguarded model is already calibrated, and a quarter of the readings is a high
price for 0.03 stage. The better fix is a segmentation that excludes the cast shadow.

## Colour in the loop

`food/avocado_colour.py` (features, model, `render_photo`), observation kind `skin_colour_ref` in
`food/avocado_belief.py`, `look_colour()` in the kitchen; the scenario looks in S2 and again after a two-day wait
(`AVOCADO_COLOUR_LOOP=1`). Each look renders the hidden fruit at its true stage under a random light from the
training distribution (seeds 100000 + 10 x fruit seed + look: no training or test set uses them). Probe, two hands fruit:
true 4.1 -> belief 2.81 ± 1.04 to 3.72 ± 0.55; true 1.65 -> 1.63 ± 0.44. Benchmark arms `krr3vc` (hands, hybrid,
seeds 1000-1029) running.

## Without a reference: the chart is dropped

The hand-set chart (the lab photo's colour channel, no board in view) cannot be rescued by widening it: with its
noise scaled by k = 1, 1.5, 2, 3, 4 the 90 % intervals cover 0.50 / 0.67 / 0.73 / 0.75 / 0.77 of the training renders
(test4: 0.56 ... 0.88) while the posterior sd approaches the flat prior (1.09 vs 1.15): without a reference the skin
colour tracks the light, not the ripeness. The lab photo agrees: 3.98 ± 0.53 for a fruit at 2.96. Since 2026-12-08 the
photo contributes shape, neck and stem button only (`cram/avocado_sdt.photo_observations`,
`scripts/avocado_observe.py`; `AVOCADO_COLOUR_CHART=1` restores the chart). Colour enters the belief only through
`skin_colour_ref`, i.e. with the board in view.

## Second renderer (2026-12-08, pre-registered, failed)

On Blender Cycles renders of the same 48 test scenes (docs/SDT_CORE_PLAN.md, phase 3 exit test) the frozen `ref_depth`
model reaches coverage 0.833 (40/48, criterion 0.85) at mean sd 0.519 and error 0.474 (Mitsuba: 0.938 / 0.582 /
0.474). Means agree across renderers (-0.01 ± 0.14 stage); Cycles' intervals are narrower, and the model's own bias
near stage 3 (read as ~3.9) is then no longer covered. Not retuned on these renders.

## Next

1. Colour in the loop: render each benchmark fruit at its true stage under a random light from the training
   distribution, observe it through the robot's vision and `ref_rand`, rerun the hands arm.
2. A segmentation guard; then the second renderer (Isaac, after the GPU driver fix) as the cross-renderer test.
3. Replace the hand-set chart in the lab's photo channel by the fitted model (after 1 and 2).
