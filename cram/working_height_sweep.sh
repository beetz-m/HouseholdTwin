#!/usr/bin/env bash
# Working height sweep: counter top x GARMI lift -> camera and shoulder heights, right-arm reach over the work region
# with collision avoidance (data/garmi_camera_pose_<tag>.json, data/garmi_reach_bws_right_<tag>.json).
# Sequential (one heavy job at a time). Usage: cram/working_height_sweep.sh
cd "$(dirname "$0")/.."
for top in 0.80 0.85 0.90 0.95; do
  for lift in LOW MID HIGH; do
    tag="top${top/./}_${lift,,}"
    [ -f "data/garmi_reach_bws_right_${tag}.json" ] && continue
    echo "== $tag"
    GARMI_COUNTER_TOP=$top REACH_LIFT=$lift REACH_TAG=$tag cram/run_garmi.sh python cram/garmi_camera_pose.py 2>&1 | grep -E "Error|error" | head -3
    GARMI_COUNTER_TOP=$top REACH_LIFT=$lift REACH_TAG=$tag REACH_CA=1 REACH_ARMS=right REACH_GRID=work \
      cram/run_garmi.sh python cram/garmi_reach.py 2>&1 | grep -E "^done|Error" | tail -2
  done
done
