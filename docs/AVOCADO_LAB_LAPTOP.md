# CRAMERA lab "Preparing an avocado" on the laptop

The lab (`cram/avocado_lab.sh`) runs the avocado kitchen live in CRAMERA with its own lab page. It needs three things:
- this repository plus the lab data from branch `lab-data`;
- the assistance labs' stack: cramera 709833c with CRAM `assist-labs` 0c462e6b73, in `~/.virtualenvs/cramera-assist`;
- ROS Jazzy with a ROS workspace that holds `garmi_description` (the robot, GARMI) and the PR2 and iai apartment
  descriptions (the old PR2 kitchen, `AVOCADO_ROBOT=pr2`).

## Prompt for a Claude session on the laptop

> Update and start the avocado lab in CRAMERA from beetz-m/HouseholdTwin, following docs/AVOCADO_LAB_LAPTOP.md (read
> it first). Pull ~/Documents/HouseholdTwin (clone it if missing) and unpack avocado_lab_data.tar.gz and
> avocado_explorer_data.tar.gz from branch lab-data; check both sha256 prefixes against the doc. If
> ~/.virtualenvs/cramera-assist is missing or fails the import check, build the assist stack as described (don't
> switch or reset checkouts other sessions work in). The robot is GARMI (hybrid): check that the ROS workspace has
> garmi_description, and if not, clone and build it as in step 3 (no sudo). Stop only an old avocado lab, its viewer
> and its explorer (cram/avocado_lab.sh, cramera on the lab's viewer port, avocado_explorer/server.py), each by its
> own PID. If 8714/8772/8773/8774 belong to someone else, use free ports via AVOCADO_VIEWER_PORT /
> AVOCADO_LIVE_PORT / AVOCADO_PANEL_PORT / AVOCADO_EXPLORER_PORT. Run the scripted check in decision mode
> (AVOCADO_NO_MOTION=1; four STEP lines as in step 4; it writes the recording avocado_halve_pit), then start the lab in
> decision mode and the avocado explorer. Check: the lab log says "appearance: {'enabled': True" and "AVOCADO_NO_MOTION";
> the explorer prints "50/50 agree with the gold"; curl the plugin's /api/plugins/avocado-knowrob/status (ready) and
> /structure. Open the lab page and the hub https://claude.ai/artifact/AJA2U4fHk3H4qzGR58jPMc in my browser and tell me
> which ports to enter there if they differ. Report any STEP line that differs from the doc.

## Steps

1. **Repository and lab data**
   ```bash
   git clone git@github.com:beetz-m/HouseholdTwin.git ~/Documents/HouseholdTwin   # or: git -C ~/Documents/HouseholdTwin pull
   cd ~/Documents/HouseholdTwin
   git fetch origin lab-data
   git show origin/lab-data:avocado_lab_data.tar.gz > avocado_lab_data.tar.gz && tar xzf avocado_lab_data.tar.gz
   sha256sum avocado_lab_data.tar.gz      # starts with eada16b013b8afc0
   ```
   This unpacks `cram/meshes/` and `assets/food/avocado_4/{instance.json, sdt.usda, truth.usda, belief/}`, about 15 MB.

2. **Assist stack** (skip this step if `~/.virtualenvs/cramera-assist` exists and the import check below passes)
   ```bash
   mkdir -p ~/WORK/assist-stack
   git clone --branch assist-labs git@github.com:beetz-m/cognitive_robot_abstract_machine.git \
       ~/WORK/assist-stack/cognitive_robot_abstract_machine
   git -C ~/WORK/assist-stack/cognitive_robot_abstract_machine checkout --detach 0c462e6b73
   git -C ~/cramera fetch origin                          # ~/cramera: clone of AICOR-Solutions/cramera
   git -C ~/cramera worktree add --detach ~/WORK/assist-stack/cramera 709833c
   cd ~/WORK/assist-stack/cramera
   python3.12 scripts/install_stack.py --venv ~/.virtualenvs/cramera-assist \
       --cram ~/WORK/assist-stack/cognitive_robot_abstract_machine --with-usd --dev
   ```
   Import check (ROS sourced; use your ROS workspace, see step 3):
   ```bash
   source /opt/ros/jazzy/setup.bash; source ${ROS_WORKSPACE:-~/ros_ws}/install/setup.bash
   ~/.virtualenvs/cramera-assist/bin/python -c "import cramera_bridge, coraplex, cv2, trimesh, manifold3d, scipy, skimage, pxr; print('ok')"
   ```
   If one of the food modules is missing:
   `~/.virtualenvs/cramera-assist/bin/pip install opencv-python trimesh manifold3d scipy scikit-image`.

3. **Ports.** The defaults are 8714 (viewer), 8772 (live) and 8773 (lab page). Check them with `ss -ltnp`. If one is
   taken, set `AVOCADO_VIEWER_PORT`, `AVOCADO_LIVE_PORT` or `AVOCADO_PANEL_PORT`. If the environment lives
   elsewhere, set `AVOCADO_VENV`.

   **ROS workspace.** The launcher sources `~/ros_ws/install/setup.bash` unless `ROS_WORKSPACE` is set. On the
   laptop the workspace is `~/WORK/ros2_ws` (it has `iai_pr2_description` and `iai_apartment`), so run the check and
   the lab with `ROS_WORKSPACE=~/WORK/ros2_ws`, or `export ROS_WORKSPACE=~/WORK/ros2_ws` first. To find the right
   workspace on another machine: `ls <ws>/install/share | grep -E "iai_pr2_description|iai_apartment"`.

   **GARMI.** Since 2026-12-04 the lab's robot is GARMI with the hybrid end effector (`AVOCADO_ROBOT=hybrid`, the
   default; `toolchanger` and `hands` are the other variants, `hands` needs `garmi_hands_data.tar.gz` from
   `lab-data`). The launcher builds the variant's URDF from `garmi_description` on the first start. If
   `ls <ws>/install/share | grep garmi_description` finds nothing:
   ```bash
   git clone https://github.com/geriatronics/garmi_description.git <ws>/src/garmi_description   # GPU PC: 58a80a1
   source /opt/ros/jazzy/setup.bash && cd <ws> && colcon build --packages-select garmi_description
   ```

4. **Scripted check** (about 3 min, writes the recording `avocado_halve_pit`)
   ```bash
   cd ~/Documents/HouseholdTwin
   AVOCADO_NO_MOTION=1 cram/avocado_lab.sh --do detect,squeeze,cut,twist,spoon --name avocado_halve_pit
   ```
   Expected (GPU PC, hybrid GARMI, decision mode, 2026-12-04, with the open-source priors):
   ```
   STEP SqueezeTest     as expected  stiffness 3.39 N/mm at 3 N
   STEP CutRoundSeed    as expected  scored, F_puncture_N 13.10
   STEP TwistApart      unexpected   halved_torn, T_peak_Nm 0.18; flesh tears and stays on the seed
   STEP RemoveSeed      unexpected   pitted_testa_left, F_peak_N 3.36; spoon took flesh from the cavity rim
   ```
   RemoveSeed is "unexpected" since the priors were taken from published Hass data: the robot now expects the seed
   coat to come out with the seed more often than it does on this fruit.

   **Decision mode, and what does not work yet.** `AVOCADO_NO_MOTION=1` runs every perception, decision, process
   outcome and knowledge-base query, and moves the pieces, but does not plan arm motions. With motion (the variable
   unset), the check fails on GPU PC and laptop alike since the full-body collision avoidance and the CT1 counter of
   2026-11-29: GARMI's squeeze makes no progress and the cut's approach puts the arms 2 cm into the counter (the PR2
   kitchen fails at detect). The motion fix is open work (workbench step W5); the GPU PC's recordings
   `vignette_hybrid_lab` and `vignette_hands_soft` (2026-11-29, before that change) show the motions.

5. **Start the lab**
   ```bash
   cd ~/Documents/HouseholdTwin && AVOCADO_NO_MOTION=1 nohup cram/avocado_lab.sh > /tmp/avocado_lab.log 2>&1 &
   xdg-open http://127.0.0.1:8773/        # once the log says "avocado lab: open ..." (about 30 s)
   ```
   - The lab page has the live 3D view on the left and the commands, missions, questions, typed requests and the
     robot's views on the right.
   - "Save this run" writes a recording; replay it at `http://127.0.0.1:8714/?scene=<name>`.
   - To stop the lab, kill the `avocado_lab.py` process and the viewer started on 8714 by PID.

## SDT tab (since 2026-12-09)

The lab page has a tab **SDT** (`http://127.0.0.1:<AVOCADO_PANEL_PORT>/#sdt`, default 8773): the avocado's SDT node
and its layers, belief vs truth, the material laws over ripeness, the crack-path release of this fruit and its torque
against the robot's twist limit, what the robot can expect, the run's route atoms, and what-if sliders
(`cram/avocado_sdt_view.py`; laws from `food/avocado_materials.py`). It fills after "Detect the avocado"; the route
atoms after the breakfast scenario. A what-if can be opened as a link: `#sdt?flesh_shear_ratio=0.04&stage=3`.

Nothing extra to install. Check after starting the lab:
```bash
P=${AVOCADO_PANEL_PORT:-8773}
curl -s -X POST localhost:$P/api/do -d '{"name":"detect"}'; sleep 20
curl -s localhost:$P/api/sdt | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['layers'][0]['status'], d['fruit']['twist']['outcome'])"
# -> detected clean   (the lab's instance avocado_4)
```

Without the robot lab (no ROS, no CRAMERA viewer; only `~/.virtualenvs/cramera-assist`): a preview of the tab with a
stand-in kitchen (a real SDT node with squeezes, a register fruit as the truth):
```bash
cd ~/Documents/HouseholdTwin/cram
PYTHONPATH=.. ~/.virtualenvs/cramera-assist/bin/python sdt_view_preview.py --seed 1006 --port 8790
# open http://127.0.0.1:8790/#sdt   (the 3D view on the left stays empty)
```
Tests: `PYTHONPATH=.:cram ~/.virtualenvs/cramera-assist/bin/python -m pytest -q -p no:launch_testing -p no:launch_ros
tests/test_sdt_view.py tests/test_avocado_materials.py` (10 pass).

## Avocado explorer (anatomy and KnowRob queries)

`avocado_explorer/` explains what the avocado is made of and how its preparation works. Every fact is the answer to
a KnowRob query over the avocado knowledge base, answered by krrood, and the answers light up the parts in 3D. It uses
the same environment as the lab (step 2). The 3D parts ship in the `lab-data` branch, because exporting them needs
`shapely`:

```bash
cd ~/Documents/HouseholdTwin
git show origin/lab-data:avocado_explorer_data.tar.gz > avocado_explorer_data.tar.gz && tar xzf avocado_explorer_data.tar.gz
sha256sum avocado_explorer_data.tar.gz     # starts with becd8f1e2dbd85c5
avocado_explorer/run.sh                    # http://127.0.0.1:8774/ (AVOCADO_EXPLORER_PORT if taken)
```

`run.sh` prints `50/50 agree with the gold` before it starts the server. The package also carries the scene-graph
template's structural changes (`assets/food/avocado_4/sgt/changes.json`), which the knowledge base turns into chapter
11, "How actions change the structure" (`http://127.0.0.1:8774/?ch=change`): the KnowRob goals `state(C)`,
`animate(T)` and `highlight(X, Role)` draw a configuration, play a change, and colour pieces and bonds by their role.
Without that file the explorer still runs, without chapter 11's answers. See `avocado_explorer/README.md`.

## The hub (top-level interface)

**https://claude.ai/artifact/AJA2U4fHk3H4qzGR58jPMc** (private). Each card opens CRAMERA configured for one research
task (`?task=<id>`, defined in `cram/avocado_knowrob/src/cramera_avocado_knowrob/web/tasks.json`). The tasks:
- prepare with designators;
- why this plan (intention), how it is carried out (realization), what the robot believes (causal);
- perception guided by the task, and perception from the image alone;
- replay the halve-and-pit run, and the anatomy;
- the standalone avocado explorer.

The hub's source and the commands that operate the lab live in the studio `~/ResearchSpace/studios/avocado-lab-hub`:
`make start` (viewer, live lab, explorer), `make show` (the hub), `make status`, `make stop`, `make open TASK=<id>`,
`make update`, `make check`. Enter the laptop's ports on the hub if they are not 8714/8772/8773/8774. Live tasks need the running lab. The replay
and anatomy tasks need the recording `avocado_halve_pit`, which the scripted check writes.

## Realistic look in CRAMERA

`cram/appearance.py` gives the kitchen, the tools and the avocado physically based materials and lights the kitchen.
`cram/avocado_lab.sh` applies it automatically; nothing extra needs to be downloaded:
- **Textures:** they are procedural and are generated on the first lab start, in a few seconds, into
  `cram/appearance_build/` (gitignored).
- **Materials:** the kitchen has white matte lacquer fronts, an oiled oak worktop and island, a brushed stainless sink
  and handles, a chrome tap, a black glass-ceramic hob and oven, plaster walls, and an oak floor. The window panes are
  glass with a daylight sky behind them. The tools are a steel knife with a black handle, a steel spoon and a beech
  board. The avocado has a pebbled Hass skin (its colour from the twin's ripeness model), flesh bands from green to
  yellow, endocarp and seed coat textures. The lemon has a pored peel.
- **Lighting:** daylight through the north windows is the key light, with warm ceiling panels over the kitchen;
  exposure, ambient occlusion and the shadow box are set too.
- **What is changed:** only the visual shapes. Collisions, planning and the four STEP lines are unchanged (checked:
  same results).
- **Switching off:** `AVOCADO_APPEARANCE=plain cram/avocado_lab.sh` gives the old flat colours.
- **ROS workspace:** the launcher now finds `~/WORK/ros2_ws` by itself when `~/ros_ws` does not exist, and the
  apartment is looked up through the sourced workspace, so `ROS_WORKSPACE` is only needed for other places.

## KnowRob queries in CRAMERA

On avocado scenes CRAMERA shows the lab layout: the SDT scene on the left; on the right, the **Action designators**
pane on top (designators in entity syntax, roles lit in 3D, task models, Perform into the live lab) and the **Avocado
KnowRob** pane below. EQL has moved to its own tab.

`cram/avocado_lab.sh` also installs the plugin `cram/avocado_knowrob` (once, into `AVOCADO_VENV`). Open
`http://127.0.0.1:8714/?live=http://127.0.0.1:8772` for the live run, or `?scene=avocado_halve_pit` for the recording.
The **Avocado KnowRob** tab answers KnowRob queries over the avocado knowledge base, and show/focus/label act on the
kitchen's bodies. The Layers menu is a button in the playback footer. Restart a viewer that ran before the install.

## Notes

- Use the lab page for the controls. CRAMERA's own EQL panel in this version does not offer questions about a live
  run.
- The simulation is kinematic: knife, fingers and spoon pass through the fruit. Forces and outcomes come from the
  avocado mechanics (`food/avocado_process.py`) on the hidden true avocado.
