#!/usr/bin/env bash
# Reach over the whole counter with the lift held, from above, both arms, lift MID (counter 0.90 m):
# data/garmi_reach_bws_<arm>_top090_mid_held.json (supersedes the work-grid map of the same name).
cd "$(dirname "$0")/.."
for arm in right left; do
  GARMI_COUNTER_TOP=0.90 REACH_LIFT=MID REACH_TAG=top090_mid_held REACH_CA=1 REACH_ARMS=$arm REACH_HOLD_LIFT=1 \
    REACH_ORIENTS="from above" cram/run_garmi.sh python cram/garmi_reach.py 2>&1 | grep -E "^done|Error" | tail -2
done
