# Hands-on: Physical AI Studio — Simulation Reproduction

> **Unofficial.** Personal notes. This is not official Intel documentation; see the [Physical AI Studio repository](https://github.com/open-edge-platform/physical-ai-studio) for that.

I reproduce the Physical AI Studio hands-on session from Intel AI Summit Seoul 2026 in simulation only, without robot hardware, by implementing the cube pick-and-place task myself.

Details of the original session (time, room, presenter, table setup) are in [SESSION.md](SESSION.md).

## Implementation

**Setup:** Galaxy Book6 Pro (Intel Core Ultra X7 358H, Arc B390, NPU, 32 GB), WSL2 Ubuntu 24.04, Physical AI Studio with the MuJoCo plugin. No robot hardware: every episode comes from a scripted demonstrator.

### Milestones

| # | Milestone | What to do | Done when | Status |
|---|---|---|---|---|
| M0 | Environment | Install uv, Node.js 24, git, and ffmpeg in WSL2 Ubuntu 24.04; clone `physical-ai-studio` and `physicalai` | Tool versions confirmed | ✅ |
| M1 | Simulator check | Install the MuJoCo plugin and start the SO-101 in the `single_pick_place` scene | Cameras near 30 fps and real-time factor near 1.00x in the browser viewer | ✅ |
| M2 | Studio connection | Run Studio; add the MuJoCo follower, virtual leader, and two IP cameras; record a few `conveyor_sort` episodes, train ACT briefly, and run the model. Check whether the iGPU (XPU) is used for training | The whole GUI workflow runs end to end | ✅ |
| M3 | Cube demonstrator (drive mode) | Write a pick-and-place demonstrator in `sim-reproduction/` that reuses the plugin's SO-101 IK and hooks in through a launcher, without editing the plugin; test it in drive mode | 90%+ success over 20 trials, with the cube respawned at a random position after each success | ✅ |
| M4 | Hands-on scene | Build the session's task scene: blue, red, and yellow cubes and a square PLACE AREA on the table; have the demonstrator move one cube per episode; test it in drive mode | 90%+ success over 20 trials in the hands-on scene | ✅ |
| M5 | Recording | Record the training set in Studio with **Start episode** → **Accept**, as at the session, with the demonstrator as a virtual leader: one cube on the mat per episode, its colour and position random, the PLACE AREA fixed. Start with 50 episodes, as the presenter advised. Include deliberate failures with recovery: **(A) missed grasp**, closing beside the cube and then grasping again; **(B) drop during the carry**, a shallow grasp that slips and a new pick where the cube lands | 50 episodes saved and replayable in a dataset; the three colours about equally often; failure rate, failure kinds, and seed set at launch | ✅ |
| M6 | Training and run | Train ACT on the M5 dataset on the iGPU (XPU), export to OpenVINO, run the model in Studio, and measure it with the episode judge over 20 trials in the one-cube scene. If the model is not yet reliable, record 50 more episodes (about 100 in all, the presenter's "good dataset") and train again | Success rate measured for each dataset size trained | ✅ |
| M7 | Write-up | Put code, configs, and results (success-rate table, videos) in `sim-reproduction/` and this README | Reproduction steps and results documented | ⬜ |

The scope is the hands-on session itself: one cube picked and placed in the PLACE AREA per episode, recording with **Start episode** → **Accept**, ACT training, and running the model ([SESSION.md](SESSION.md)). The presenter's advice at the session sets how the dataset is built: start with 50 episodes and train a first model, pick the cube from many positions, record recoveries on purpose, and grow to about 100 episodes.

As at the session, where the presenter put one cube on the table at a time and changed its colour between episodes, each episode has a single cube on the mat: its colour (red, blue, or yellow, about equally often) and its position are random, and the PLACE AREA stays in the same place. ACT reads only the camera images and joints, not the task text. A deliberate failure and its recovery stay inside the same episode; failures go into about 10–20% of episodes, at most one per episode, so most demonstrations stay clean.

### Environment (M0–M2)

The versions installed and checked in M0–M2, on 2026-11-14 and 15. The setup script will pin the same versions.

| Component | Version | Set up in |
|---|---|---|
| OS | WSL2, Ubuntu 24.04.5 LTS | M0 |
| Python | 3.13.18 (via uv 0.13.8) | M0 |
| Node.js / npm | v24.22.3 / 11.19.1 | M0 |
| git / git-lfs | 2.43.0 / 3.4.1 | M0 |
| ffmpeg | 6.1.1 | M0 |
| [physical-ai-studio](https://github.com/open-edge-platform/physical-ai-studio) | commit `8f1324161ece2b24f2d38765b6e943ed1961258c` | M0 |
| [physicalai](https://github.com/openvinotoolkit/physicalai) | commit `0ec06e9f38ac69170f391cf8343d83f7c6081668` | M0 |
| MuJoCo plugin (from the `physicalai` commit) | plugin 0.5.1.dev27, physicalai 0.4.1.dev7, MuJoCo 3.16.0, OpenVINO 2026.4.1 | M1 |
| Studio backend (`uv sync --extra xpu --extra sim-e2e`) | physicalai-studio 0.3.0, PyTorch 2.11.0+xpu, MuJoCo plugin 0.5.0 | M2 |
| Intel GPU compute runtime (`ppa:kobuk-team/intel-graphics`) | libze-intel-gpu1 / intel-opencl-icd 26.40, IGC 2.42.14 | M2 |
| WSL memory (`%USERPROFILE%\.wslconfig`) | `memory=18GB`, `swap=16GB`, `[experimental] autoMemoryReclaim=dropcache` | M2, M6 |

### M1 result

The SO-101 ran in the `single_pick_place` scene at a real-time factor of 1.00x with 50 Hz control. Mesa in WSL renders on the CPU (llvmpipe) by default; with `export GALLIUM_DRIVER=d3d12` in `~/.bashrc`, MuJoCo renders on the Arc B390 (D3D12, OpenGL 4.6), and the two cameras reach 26.8 fps on AC power (about 22 fps on battery), above Studio's 24 fps floor. If the browser viewer at `http://127.0.0.1:9090` stays blank on Windows, an ad blocker that filters localhost traffic (AdGuard's "Filter localhost" option) can be the cause.

### M2 result

<p align="center">
  <img src="images/sim-m2-run-model.webp" alt="ACT policy running in simulation with OpenVINO on the iGPU" width="80%">
  <br>
  <em>Run model in Studio: ACT · OpenVINO · GPU (Inference mode) on the MuJoCo SO-101 in the <code>conveyor_sort</code> scene.</em>
</p>

ACT trained on the iGPU (XPU) for 1 epoch on 3 `conveyor_sort` episodes in 6 min 9 s, then ran in simulation with OpenVINO on the GPU. As in the hands-on session, the undertrained model moves toward the items but cannot grasp them.

### M3 result

The scripted demonstrator ([`sim-reproduction/`](sim-reproduction/)) placed the cube on the target disc in **20 of 20 trials (100%)** in drive mode, with no failed grasps, drops, or timeouts. After each success the plugin respawned the cube at a random position, and the plugin's own episode auto-reset (cube resting on the disc for 5 s) judged every success.

| File | Role |
|---|---|
| `pick_place_demo.py` | The demonstrator: a phase machine (approach, descend, close, lift, carry, lower, release, rise) that reads the cube and target poses from the simulation and reuses the plugin's SO-101 `ArmIK` |
| `pick_place_sim.py` | Hooks the demonstrator into the plugin without editing it. The plugin builds the robot in a separate owner process from its exported `class_path`, so the hook is an importable `MuJoCoRobot` subclass |
| `run_sim.py` | Starts the simulation with the hook; same command line as `physicalai-mujoco` |
| `eval_drive.py` | Turns on drive mode and reports the success rate from `/health` |

```bash
cd ~/work/physicalai
uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene single_pick_place
# in a second terminal
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/eval_drive.py --trials 20
```

### M4 result

<p align="center">
  <img src="images/sim-m3-mat.png" alt="Simulated work mat with a millimetre grid, X and Y axes, and a dashed PLACE AREA" width="60%">
  <br>
  <em>The simulated work mat, with ticks to X 300 and Y 200 mm as on the session mat. The arm stands below the X axis at X = 100 mm, facing +Y.</em>
</p>

The hands-on scene, `handson_pick_place`, copies the session's table: blue, red, and yellow 2 cm cubes and a square PLACE AREA on a work mat with a millimetre grid. Each episode the demonstrator picks one of the three cubes at random. In drive mode it moved that cube into the PLACE AREA in **20 of 20 trials (100%)**; an episode judge in the scene counted each success and then reset the cubes to random positions.

```bash
cd ~/work/physicalai
uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# in a second terminal
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/eval_drive.py --trials 20
```

Before restarting the simulation, turn off **Teleoperate** in Studio and run `pkill -f _owner_worker`: the simulation's owner process can outlive `Ctrl+C`, and a new start then fails with `no state received from owner`.

### M5 result

#### First set: 50 episodes

Studio recorded **50 episodes** into the dataset `handson_one_cube` with **Start episode** → **Accept**, under the task text `pick a cube and place it in the place area`. With `HANDSON_ONE_CUBE=1` the scene puts a single cube on the mat each episode, as at the session, and hides the other two: 16 red, 17 blue, 17 yellow, each at a random position, with the PLACE AREA fixed. This first set has no deliberate failures. A demonstration took 4.5–5.5 s, and the 50 took about 10 minutes to record. The demonstrator acted as the leader arm (autopilot `leader` mode, read by Studio's MuJoCo Virtual Leader), and `record_helper.py` reset the scene, ran each demonstration and told when to click.

```bash
cd ~/work/physicalai
HANDSON_ONE_CUBE=1 HANDSON_SEED=3 uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# start Studio, create the dataset, open the recording view and turn on Teleoperate, then:
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/record_helper.py --episodes 50
```

### M6 result

#### First run: 50 episodes

<p align="center">
  <img src="images/sim-m5-run-model-stage1.webp" alt="The first ACT model in Studio missing a blue cube, then grasping it again and placing it in the PLACE AREA" width="80%">
  <br>
  <em>Run model in Studio: <code>act-onecube50-10ep</code> (OpenVINO · GPU) misses the blue cube and carries an empty gripper to the PLACE AREA, then comes back, grasps the cube and places it.</em>
</p>

ACT was trained on the iGPU (XPU) for 10 epochs (10,940 steps, batch size 8). Of the 50 episodes, 45 were for training and 5 for validation. Training took 1 h 57 min.

<p align="center">
  <img src="images/sim-m5-loss-stage1.svg" alt="Training and validation loss of the first ACT run on a log scale over 10,940 steps" width="80%">
  <br>
  <em>Loss of the first run (log scale); the numbers are in <a href="results/m5-stage1-act-loss.csv"><code>results/m5-stage1-act-loss.csv</code></a>.</em>
</p>

The validation loss fell from 1.64 after the first epoch to 0.139 after the tenth, still edging down at the end. Run in Studio with OpenVINO on the GPU and measured with `eval_policy.py`, the model placed the cube in **13 of 20 trials (65%)**: each trial reset the scene and gave the model 30 s to rest the cube in the PLACE AREA for 2 s. Seven successes took one grasp (5.6–6.3 s, about as long as a demonstration); six came after a missed grasp and a new one (9.6–25.8 s). In the failures watched on video, the arm closed beside the cube and carried an empty gripper to the PLACE AREA. The training set had no recoveries, so the second set adds them.

```bash
cd ~/work/physicalai
HANDSON_ONE_CUBE=1 uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# in Studio: Run model → OpenVINO · GPU, then in a second terminal:
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/eval_policy.py --trials 20
```

### Chunk request setting

ACT predicts a chunk of 100 actions at a time, and Studio's **Run model** asks for the next chunk while the current one plays. **Request the next chunk at** sets when: it is the share of the chunk still left in the queue (`request_threshold` in `physicalai.runtime`). At 50%, the default, the model looks at the cameras again after 50 actions, about 1.7 s at 30 Hz; at 30% after 70 actions, and at 70% after 30. Switching chunks less often means fewer jumps where a new chunk takes over, and switching more often means newer images. The ACT paper sets no such share: it either plays a whole chunk or predicts at every step and averages the overlapping chunks (temporal ensembling), which Studio does not offer.

Both models, from the 50- and the 100-episode datasets, were measured at 10%, 30%, 50%, and 70%, 10 trials each, with `eval_sweep.py`. It runs the model through Studio's runtime session (Synchronous, OpenVINO on the GPU) and starts every trial the way the recorded episodes started: it stops the model, brings the arm to the demonstrator's home, puts a new cube on the mat, reconnects Studio's devices, and starts the model again. A trial succeeds when the cube rests still in the PLACE AREA for 2 s within 30 s. Studio eased each newly started model in over 0.5 s (`--grace-s`; Run model uses 3 s), and Windows was in its **Best performance** power mode.

<p align="center">
  <img src="images/sim-m5-chunk-sweep.svg" alt="Success rate of both models at 10, 30, 50 and 70 percent: the 50-episode model 7, 6, 6 and 10 of 10; the 100-episode model 3, 3, 0 and 4 of 10" width="80%">
  <br>
  <em>Success rate at each setting, 10 trials per point; the numbers are in <a href="results/m5-chunk-sweep.csv"><code>results/m5-chunk-sweep.csv</code></a>.</em>
</p>

The 50-episode model did better at every setting, 60–100% against 0–40% for the 100-episode model (see Analysis). Neither curve is a clean trade-off. The 50-episode model did best at 70% (10 of 10), where it looks at the cameras about every second and corrects the grasp most often; between 10%, 30% and 50% (7, 6 and 6 of 10) the differences are within what 10 trials can tell apart.

```bash
cd ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction
# close Studio's Running model page first; the simulation runs with HANDSON_ONE_CUBE=1
~/work/physical-ai-studio/application/backend/.venv/bin/python eval_sweep.py \
    --models act-onecube100-10ep,act-onecube50-10ep --thresholds 10,30,50,70 --trials 10 --grace-s 0.5
```

### Final measurement

<p align="center">
  <img src="images/sim-m5-final-grid.webp" alt="Twenty trials of the 50-episode model at 70 percent in a grid of 5 columns and 4 rows, each labelled success with its time in green or failure in red" width="100%">
  <br>
  <em>All 20 trials of <code>act-onecube50-10ep</code> at 70% (overview camera, real time): green, a success and its time; red, a failure. A tile that ends early holds its last frame.</em>
</p>

The best pair in the sweep, the 50-episode model at 70%, was measured again over 20 trials with the same script: it placed the cube in **14 of 20 (70%)**, and with the sweep's 10 of 10, in **24 of 30 (80%)**. The successes took 5.3–26.7 s, the slower ones after a missed grasp and a new one. In most failures the arm pushed the cube to the right edge of the mat or off it, where no training episode had placed one (see Limitations). The arm shakes where a new chunk takes over about every second, but it corrects the grasp each time and closes on the cube accurately.

```bash
~/work/physical-ai-studio/application/backend/.venv/bin/python eval_sweep.py \
    --models act-onecube50-10ep --thresholds 70 --trials 20 --grace-s 0.5 --record ~/eval-runs
python3 make_grid.py ~/eval-runs/act-onecube50-10ep_70 --cols 5 --tile 240x180 --quality 45 --speed 1 \
    --out ../images/sim-m5-final-grid.webp
```

### Analysis

- **More episodes, lower success.** Following the presenter's advice to grow the dataset and record recoveries, 50 more episodes went into `handson_one_cube` (`HANDSON_FAILURE_RATE=0.3`, `HANDSON_SEED=4`): 17 red, 17 blue, 16 yellow, and 16 of them with a deliberate failure and its recovery (9 missed grasps, 7 drops). ACT trained on all 100 for 10 epochs (22,060 steps, 3 h 39 min, final validation loss 0.098 against 0.139; loss in [`results/m5-stage2-act-loss.csv`](results/m5-stage2-act-loss.csv)). This `act-onecube100-10ep` placed the cube in 10 of 40 sweep trials, against 29 of 40 for the 50-episode model. A likely cause is the deliberate miss: the demonstrator closes the gripper 2 cm beside the cube on purpose, and nothing in the images shows which episodes will do so, so behaviour cloning learns to close beside the cube some of the time, as the arm did in the failed trials. A recovery that starts from a mistake the environment makes (the cube nudged, say), with the demonstrator itself always acting correctly, would teach the recovery without the mistake. The presenter's advice to record recoveries assumes a person's varied, natural slips, not a script repeating the same one. The two datasets also differ in size and in training steps, so this comparison does not separate the causes.

### Limitations

- **A cube left next to or on the edge of the PLACE AREA.** Every episode starts with the cube at least 10 cm from the PLACE AREA's centre (`PLACE_MIN_SEP` in `handson_scene.py`), and the deliberate drops happen during the carry. When the model sets the cube down just short of the PLACE AREA, about 2 cm outside its edge, or on its edge with the cube's centre outside, it faces a state the training set never showed. Short of it, the arm hovers and does not pick the cube up again; on the edge, it goes home as if the cube were placed. Either way the episode judge counts no success and the trial fails. Episodes that start near the PLACE AREA, or recoveries from a short placement, would cover it; this reproduction does not add them.
- **A narrow range of start positions.** The cube starts only in an arc in front of the arm, 18–27 cm from its base and within 20° either side (`SPAWN_MIN_R`, `SPAWN_MAX_R` and `SPAWN_ANGLE_HALF_DEG` in `handson_scene.py`), about a 10 × 18 cm patch of the 23 × 33 cm mat, and always upright. The arc was chosen so the scripted demonstrator never fails, not so the model sees many positions. In a test the arm can knock the cube or drop it elsewhere, near the PLACE AREA, at the edge of the mat or beside the arm, where the model has never seen one, and it hesitates there. The training cubes should cover the arm's whole reachable range on the mat, as the presenter advised when he asked for picks from many positions; this reproduction keeps the arc.
- **One way of grasping.** The scripted demonstrator picks every cube the same way: straight down from above, the jaws aligned with the cube's faces, the gripper's centre always 1 cm off the cube's (`jaw_offset` in `pick_place_demo.py`, which keeps the cube from sliding to the fixed jaw as it closes), at the same speed. The model learned only that grasp: when the cube is turned or the arm arrives a few millimetres off, it closes beside the cube or hesitates. A person moving the leader arm, as at the session, grasps a little differently every time, and those small differences show the model how to correct a grasp; a demonstrator would need such variation added (offset, approach, speed) to do the same.
