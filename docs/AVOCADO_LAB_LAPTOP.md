# CRAMERA lab "Preparing an avocado" on the laptop

The lab (`cram/avocado_lab.sh`) runs the avocado kitchen live in CRAMERA with its own lab page. It needs three things:
- this repository plus the lab data from branch `lab-data`;
- the assistance labs' stack: cramera 709833c with CRAM `assist-labs` 0c462e6b73, in `~/.virtualenvs/cramera-assist`;
- ROS Jazzy with a ROS workspace that holds the PR2 and iai apartment descriptions.

## Prompt for a Claude session on the laptop

> Update and start the avocado lab from beetz-m/HouseholdTwin following docs/AVOCADO_LAB_LAPTOP.md. Pull
> ~/Documents/HouseholdTwin (clone it if missing); unpack avocado_lab_data.tar.gz and avocado_explorer_data.tar.gz from
> branch lab-data. If ~/.virtualenvs/cramera-assist is missing or fails the import check, build the assist stack as
> described (don't switch or reset checkouts other sessions work in). Stop only an old avocado lab, its viewer and
> its knowledge-base sidecars (cram/avocado_lab.sh, cramera on the lab's viewer port, avocado_explorer/server.py), by
> PID. If 8714/8772/8773 belong to someone else, use free ports via AVOCADO_VIEWER_PORT/AVOCADO_LIVE_PORT/
> AVOCADO_PANEL_PORT. Run the scripted check (four STEP lines as in the doc; it also writes the recording
> avocado_halve_pit), then start the lab and the avocado explorer. Check: the lab log says "appearance: {'enabled':
> True"; curl the plugin's /api/plugins/avocado-knowrob/status (ready) and /structure; open the hub
> https://claude.ai/artifact/AJA2U4fHk3H4qzGR58jPMc in my browser and tell me which ports to enter there if they differ.

## Steps

1. **Repository and lab data**
   ```bash
   git clone git@github.com:beetz-m/HouseholdTwin.git ~/Documents/HouseholdTwin   # or: git -C ~/Documents/HouseholdTwin pull
   cd ~/Documents/HouseholdTwin
   git fetch origin lab-data
   git show origin/lab-data:avocado_lab_data.tar.gz > avocado_lab_data.tar.gz && tar xzf avocado_lab_data.tar.gz
   sha256sum avocado_lab_data.tar.gz      # starts with 0b35eea1df9099ea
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

4. **Scripted check** (about 2 min, writes the recording `avocado_halve_pit`)
   ```bash
   cd ~/Documents/HouseholdTwin
   ROS_WORKSPACE=~/WORK/ros2_ws cram/avocado_lab.sh --do detect,squeeze,cut,twist,spoon --name avocado_halve_pit   # laptop; drop the variable if ~/ros_ws exists
   ```
   Expected (the GPU PC and a fresh clone, 2026-11-27):
   ```
   STEP SqueezeTest     as expected  stiffness 3.40 N/mm at 3 N
   STEP CutRoundSeed    as expected  scored, F_puncture_N 13.10
   STEP TwistApart      unexpected   halved_torn, T_peak_Nm 0.18; flesh tears and stays on the seed
   STEP RemoveSeed      as expected  pitted_testa_left, F_peak_N 3.37; spoon took flesh from the cavity rim
   ```

5. **Start the lab**
   ```bash
   cd ~/Documents/HouseholdTwin && ROS_WORKSPACE=~/WORK/ros2_ws nohup cram/avocado_lab.sh > /tmp/avocado_lab.log 2>&1 &
   xdg-open http://127.0.0.1:8773/        # once the log says "avocado lab: open ..." (about 30 s)
   ```
   - The lab page has the live 3D view on the left and the commands, missions, questions, typed requests and the
     robot's views on the right.
   - "Save this run" writes a recording; replay it at `http://127.0.0.1:8714/?scene=<name>`.
   - To stop the lab, kill the `avocado_lab.py` process and the viewer started on 8714 by PID.

## Avocado explorer (anatomy and KnowRob queries)

`avocado_explorer/` explains what the avocado is made of and how its preparation works. Every fact is the answer to
a KnowRob query over the avocado knowledge base, answered by krrood, and the answers light up the parts in 3D. It uses
the same environment as the lab (step 2). The 3D parts ship in the `lab-data` branch, because exporting them needs
`shapely`:

```bash
cd ~/Documents/HouseholdTwin
git show origin/lab-data:avocado_explorer_data.tar.gz > avocado_explorer_data.tar.gz && tar xzf avocado_explorer_data.tar.gz
sha256sum avocado_explorer_data.tar.gz     # starts with 3524ac81351426c0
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
