#!/usr/bin/env bash
# Reach with the lift held (cram/avocado_motions.py MoveManipulatorLiftHeld): counter 0.90 m, lift MID and HIGH, both
# arms, work grid, collision avoidance on -> data/garmi_reach_bws_<arm>_top090_<lift>_held.json. Sequential.
cd "$(dirname "$0")/.."
for lift in MID HIGH; do
  for arm in right left; do
    tag="top090_${lift,,}_held"
    [ -f "data/garmi_reach_bws_${arm}_${tag}.json" ] && continue
    echo "== $arm $tag"
    GARMI_COUNTER_TOP=0.90 REACH_LIFT=$lift REACH_TAG=$tag REACH_CA=1 REACH_ARMS=$arm REACH_GRID=work REACH_HOLD_LIFT=1 \
      cram/run_garmi.sh python cram/garmi_reach.py 2>&1 | grep -E "^done|Error" | tail -2
  done
done
