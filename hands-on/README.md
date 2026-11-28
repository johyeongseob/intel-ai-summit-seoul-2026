# Hands-on: Physical AI Studio — Simulation Reproduction

> **Personal notes.** This is not official Intel documentation

<p align="center">
  <img src="images/sim-m5-final-grid.webp" alt="Twenty trials of the 50-episode model at 70 percent in a grid of 5 columns and 4 rows, each labelled success with its time in green or failure in red" width="100%">
  <br>
  <em>The final ACT model, <code>act-onecube50-10ep</code>, in 20 trials (real time): 14 of 20 placed the cube in the PLACE AREA. Details under <a href="#final-measurement">Final measurement</a>.</em>
</p>

I reproduce the **[Physical AI Studio hands-on session](SESSION.md)** from **Intel AI Summit Seoul 2026** in simulation only, without robot hardware, by implementing the cube pick-and-place task myself.

## Implementation

| Setup | |
|---|---|
| Laptop | Galaxy Book6 Pro: Intel Core Ultra X7 358H, Arc B390 iGPU, NPU, 32 GB |
| OS | WSL2, Ubuntu 24.04.5 LTS |
| Software | [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio) with the [MuJoCo plugin](https://github.com/openvinotoolkit/physicalai/tree/main/packages/physicalai-mujoco-plugin) |
| Robot | **None**: every episode comes from a scripted demonstrator |

### Milestones

| # | Milestone | What to do | Done when |
|---|---|---|---|
| M0 | Environment | Install uv, Node.js 24, git and ffmpeg; clone `physical-ai-studio` and `physicalai` at the commits under Environment | Tools installed |
| M1 | Simulator check | Install the MuJoCo plugin, set `GALLIUM_DRIVER=d3d12`, and start the SO-101 in the `single_pick_place` scene | Cameras near 30 fps, real-time factor 1.00x |
| M2 | Studio connection | Run Studio; add the MuJoCo follower, the Virtual Leader and two IP cameras; record a few `conveyor_sort` episodes, train ACT on the iGPU (XPU), and run the model | Record, train and run work end to end |
| M3 | Demonstrator and scene | Write a scripted pick-and-place (`pick_place_demo.py`) on the plugin's SO-101 IK and hook it in with `run_sim.py` without editing the plugin; build the session's scene (`handson_scene.py`): red, blue and yellow 2 cm cubes and a PLACE AREA on a mat; test the demonstrator in drive mode (`eval_drive.py`) | 90%+ of 20 trials, the cube at a new random position each time |
| M4 | Recording | Record 50 episodes in Studio with **Start episode** → **Accept**, the demonstrator as the leader arm (`record_helper.py`): one cube per episode (`HANDSON_ONE_CUBE=1`), random colour and position. Deliberate failures (a missed grasp or a drop, then a recovery) are optional (`HANDSON_FAILURE_RATE`) | 50 episodes saved; the three colours about equally often |
| M5 | Training and run | Train ACT on the iGPU (XPU), export to OpenVINO, run it in Studio, and measure the success rate (`eval_sweep.py`); record 50 more episodes (100 in all) and train again | Success rate measured for 50 and 100 episodes |

The scope is the hands-on session itself: one cube picked and placed in the ""PLACE AREA"" per episode, recording with **Start episode** → **Accept**, ACT training, and running the model ([SESSION.md](SESSION.md)). As at the session, each episode has a single cube on the mat, its colour (red, blue, or yellow) and position random, and the PLACE AREA fixed. Following the presenter's advice, the dataset starts with 50 clean episodes for a first model and grows to 100, the second 50 adding deliberate failures in 16 of them (16% of all 100), each recovered within the same episode.

### Environment

The versions installed on 2026-11-15. The setup script will pin the same versions.

| Component | Version |
|---|---|
| Node.js / npm | v24.22.3 / 11.19.1 |
| [physical-ai-studio](https://github.com/open-edge-platform/physical-ai-studio) | commit `8f1324161ece2b24f2d38765b6e943ed1961258c` |
| [physicalai](https://github.com/openvinotoolkit/physicalai) | commit `0ec06e9f38ac69170f391cf8343d83f7c6081668` |
| MuJoCo plugin (from the `physicalai` commit) | plugin 0.5.1.dev27, MuJoCo 3.16.0 |
| MuJoCo rendering (`~/.bashrc`) | `export GALLIUM_DRIVER=d3d12`: the Arc B390 through D3D12 (OpenGL 4.6); without it Mesa in WSL renders on the CPU (llvmpipe) |
| Studio backend (`uv sync --extra xpu --extra sim-e2e`) | physicalai-studio 0.3.0, PyTorch 2.11.0+xpu, MuJoCo plugin 0.5.0 |
| Intel GPU compute runtime (`ppa:kobuk-team/intel-graphics`) | libze-intel-gpu1 / intel-opencl-icd 26.40, IGC 2.42.14 |
| WSL memory (`%USERPROFILE%\.wslconfig`) | `memory=18GB`, `swap=16GB`, `[experimental] autoMemoryReclaim=dropcache` |

### M2 result

<p align="center">
  <img src="images/sim-m2-run-model.webp" alt="ACT policy running in simulation with OpenVINO on the iGPU" width="80%">
  <br>
  <em>Run model in Studio: ACT · OpenVINO · GPU (Inference mode) on the MuJoCo SO-101 in the <code>conveyor_sort</code> scene.</em>
</p>

ACT trained on the iGPU (XPU) for 1 epoch on 3 `conveyor_sort` episodes in 6 min 9 s, then ran in simulation with OpenVINO on the GPU. As in the hands-on session, the undertrained model moves toward the items but cannot grasp them.

### M3 result

<p align="center">
  <img src="images/sim-m3-mat.png" alt="Simulated work mat with a millimetre grid, X and Y axes, and a dashed PLACE AREA" width="60%">
  <br>
  <em>The simulated work mat, with ticks to X 300 and Y 200 mm as on the session mat. The arm stands below the X axis at X = 100 mm, facing +Y.</em>
</p>

The hands-on scene, `handson_pick_place`, copies the session's table: blue, red, and yellow 2 cm cubes and a square PLACE AREA on a work mat with a millimetre grid. Each episode the scripted demonstrator ([`sim-reproduction/`](sim-reproduction/)) picks one of the three cubes at random; in drive mode it moved that cube into the PLACE AREA in **20 of 20 trials (100%)**, with no failed grasps, drops, or timeouts. After each success an episode judge counted it and reset the cubes to random positions.

| File | Role |
|---|---|
| `pick_place_demo.py` | The demonstrator: a phase machine (approach, descend, close, lift, carry, lower, release, rise) that reads the cube and target poses from the simulation and reuses the plugin's SO-101 `ArmIK` |
| `pick_place_sim.py` | Hooks the demonstrator into the plugin without editing it. The plugin builds the robot in a separate owner process from its exported `class_path`, so the hook is an importable `MuJoCoRobot` subclass |
| `run_sim.py` | Starts the simulation with the hook; same command line as `physicalai-mujoco` |
| `handson_scene.py` | Registers the hands-on scene (`scenes/handson_pick_place.xml`) with the plugin |
| `handson_episode.py` | The episode judge: success when a cube rests in the PLACE AREA |
| `make_mat_texture.py` | Draws the mat texture, `scenes/handson_mat.png` |
| `eval_drive.py` | Turns on drive mode and reports the success rate from `/health` |

```bash
cd ~/work/physicalai
uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# in a second terminal
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/eval_drive.py --trials 20
```

Before restarting the simulation, turn off **Teleoperate** in Studio and run `pkill -f _owner_worker`: the simulation's owner process can outlive `Ctrl+C`, and a new start then fails with `no state received from owner`.

### M4 result

<p align="center">
  <img src="images/sim-m4-start-episode.webp" alt="Studio recording view with Teleoperate on and the Start episode button outlined; a red cube waits on the mat" width="49%">
  <img src="images/sim-m4-accept.webp" alt="Studio recording view after a demonstration, the cube in the PLACE AREA and the Accept button outlined" width="49%">
  <br>
  <em>Recording in Studio: <b>Start episode</b> with the cube on the mat (left), then <b>Accept</b> once the demonstrator has placed it in the PLACE AREA (right).</em>
</p>

**50 episodes** were recorded in Studio with **Start episode** → **Accept** into the dataset `handson_one_cube`, with the task text `pick a cube and place it in the place area`. With `HANDSON_ONE_CUBE=1`, each episode puts a single cube at a random position on the mat, and the PLACE AREA stays fixed. This first set has no deliberate failures. A demonstration took 4.5–5.5 s, and the 50 took about 10 minutes to record. The demonstrator acted as the leader arm (autopilot `leader` mode, read by Studio's MuJoCo Virtual Leader), and `record_helper.py` reset the scene, ran each demonstration and told when to click.

```bash
cd ~/work/physicalai
HANDSON_ONE_CUBE=1 HANDSON_SEED=3 uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# start Studio, create the dataset, open the recording view and turn on Teleoperate, then:
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/record_helper.py --episodes 50
```

### M5 result

<p align="center">
  <img src="images/sim-m5-run-model-stage1.webp" alt="The first ACT model in Studio missing a blue cube, then grasping it again and placing it in the PLACE AREA" width="80%">
  <br>
  <em>Run model in Studio: <code>act-onecube50-10ep</code> (OpenVINO · GPU) misses the blue cube, then grasps it again and places it.</em>
</p>

ACT was trained on the iGPU (XPU) for 10 epochs (10,940 steps, batch size 8). Of the 50 episodes, 45 were for training and 5 for validation. Training took 1 h 57 min.

<p align="center">
  <img src="images/sim-m5-loss-stage1.svg" alt="Training and validation loss of the first ACT run on a log scale over 10,940 steps" width="80%">
  <br>
  <em>Loss of the first run (log scale); the numbers are in <a href="results/m5-stage1-act-loss.csv"><code>results/m5-stage1-act-loss.csv</code></a>.</em>
</p>

The validation loss fell from 1.64 after the first epoch to 0.139 after the tenth, still edging down at the end. Run in Studio with OpenVINO on the GPU and measured with `eval_policy.py`, the model placed the cube in **13 of 20 trials (65%)**: each trial reset the scene and counted a success if, within 30 s, the cube stayed still in the PLACE AREA for 2 s. Seven successes took one grasp (5.6–6.3 s, about as long as a demonstration); six came after a missed grasp and a new one (9.6–25.8 s). In the failures watched on video, the arm closed beside the cube and carried an empty gripper to the PLACE AREA. The training set had no recoveries; a second set of 50 episodes that adds them, for 100 in all, is covered under [Analysis](#analysis).

```bash
cd ~/work/physicalai
HANDSON_ONE_CUBE=1 uv run --no-sync python ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/run_sim.py start --scene handson_pick_place
# in Studio: Run model → OpenVINO · GPU, then in a second terminal:
python3 ~/intel-ai-summit-seoul-2026/hands-on/sim-reproduction/eval_policy.py --trials 20
```

### Chunk request setting

<p align="center">
  <img src="images/sim-m5-chunk-setting.webp" alt="Studio Running model page for act-onecube50-10ep with Synchronous execution, a 30 Hz action rate, and the Request the next chunk at slider at 50 percent outlined" width="80%">
  <br>
  <em>Run model in Studio: <b>Request the next chunk at</b> (default 50%).</em>
</p>

ACT predicts 100 actions at a time, and **Request the next chunk at** sets how much of the current chunk is left when Studio asks for the next one (`request_threshold` in `physicalai.runtime`): at the default 50% the model looks at the cameras again every 50 actions (about 1.7 s at 30 Hz), at 70% every 30. Fewer switches mean fewer jumps between chunks; more mean newer images. The 50- and the 100-episode models (see [Analysis](#analysis)) were measured at 10%, 30%, 50% and 70%, 10 trials each, with `eval_sweep.py`, which runs the model through Studio's runtime session (Synchronous, OpenVINO on the GPU), starts every trial from the demonstrator's home with a new cube, and uses the same success test.

<p align="center">
  <img src="images/sim-m5-chunk-sweep.svg" alt="Success rate of both models at 10, 30, 50 and 70 percent: the 50-episode model 7, 6, 6 and 10 of 10; the 100-episode model 3, 3, 0 and 4 of 10" width="80%">
  <br>
  <em>Success rate at each setting, 10 trials per point; the numbers are in <a href="results/m5-chunk-sweep.csv"><code>results/m5-chunk-sweep.csv</code></a>.</em>
</p>

The 50-episode model did better at every setting: it succeeded in 6–10 of 10 trials, the 100-episode model in 0–4. Neither curve is a clean trade-off. The 50-episode model did best at 70% (10 of 10), where it looks at the cameras about every second and corrects the grasp most often.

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

The best pair in the sweep, the 50-episode model at 70%, was measured again over 20 trials with the same script: it placed the cube in **14 of 20 (70%)**, and with the sweep's 10 of 10, in **24 of 30 (80%)**. The successes took 5.3–26.7 s, the slower ones after a missed grasp and a new one. In most failures the arm pushed the cube to the right edge of the mat or off it, where no training episode had placed one (see [Limitations](#limitations)). The arm shakes where a new chunk takes over about every second, but it corrects the grasp each time and closes on the cube accurately.

```bash
~/work/physical-ai-studio/application/backend/.venv/bin/python eval_sweep.py \
    --models act-onecube50-10ep --thresholds 70 --trials 20 --grace-s 0.5 --record ~/eval-runs
python3 make_grid.py ~/eval-runs/act-onecube50-10ep_70 --cols 5 --tile 240x180 --quality 45 --speed 1 \
    --out ../images/sim-m5-final-grid.webp
```

### Analysis

- **More episodes, lower success.** Following the presenter's advice to grow the dataset and record recoveries, 50 more episodes went into `handson_one_cube` (`HANDSON_FAILURE_RATE=0.3`, `HANDSON_SEED=4`): 17 red, 17 blue, 16 yellow, and 16 of them with a deliberate failure and its recovery (9 missed grasps, 7 drops). ACT trained on all 100 for 10 epochs (22,060 steps, 3 h 39 min, final validation loss 0.098 against 0.139; loss in [`results/m5-stage2-act-loss.csv`](results/m5-stage2-act-loss.csv)). This `act-onecube100-10ep` placed the cube in 10 of 40 sweep trials, against 29 of 40 for the 50-episode model. A likely cause is the deliberate miss: the demonstrator closes the gripper 2 cm beside the cube on purpose, and nothing in the images shows which episodes will do so, so behaviour cloning learns to close beside the cube some of the time, as the arm did in the failed trials. The two datasets also differ in size and in training steps, so this comparison does not separate the causes.

### Limitations

- **A cube left next to or on the edge of the PLACE AREA.** Every episode starts with the cube at least 10 cm from the PLACE AREA's centre (`PLACE_MIN_SEP` in `handson_scene.py`), and the deliberate drops happen during the carry. When the model sets the cube down just short of the PLACE AREA, about 2 cm outside its edge, or on its edge with the cube's centre outside, it faces a state the training set never showed. Short of it, the arm hovers and does not pick the cube up again; on the edge, it goes home as if the cube were placed. Episodes that start near the PLACE AREA, or recoveries from a short placement, would cover it.
- **A narrow range of start positions.** The cube starts only in an arc in front of the arm, 18–27 cm from its base and within 20° either side (`SPAWN_MIN_R`, `SPAWN_MAX_R` and `SPAWN_ANGLE_HALF_DEG` in `handson_scene.py`), about a 10 × 18 cm patch of the 23 × 33 cm mat, and always upright. The arc was chosen so the scripted demonstrator never fails, not so the model sees many positions. The training cubes should cover the arm's whole reachable range on the mat, as the presenter advised when he asked for picks from many positions.
- **One way of grasping.** The scripted demonstrator picks every cube the same way: straight down from above, the jaws aligned with the cube's faces, the gripper's centre always 1 cm off the cube's (`jaw_offset` in `pick_place_demo.py`), at the same speed. The model learned only that grasp: when the cube is turned or the arm arrives a few millimetres off, it closes beside the cube or hesitates. A person moving the leader arm, as at the session, grasps a little differently every time, and those small differences show the model how to correct a grasp; a demonstrator would need such variation added (offset, approach, speed) to do the same.

## References

- **Dataset:** all 100 episodes in LeRobot v3.0 format, on Hugging Face at [johyeongseob725/so101-mujoco-scripted-pick-place](https://huggingface.co/datasets/johyeongseob725/so101-mujoco-scripted-pick-place). Episodes 0–49 are the first set ([M4 result](#m4-result)); 50–99 are the second set ([Analysis](#analysis)).
- **Session:** the Physical AI Studio hands-on session at Intel AI Summit Seoul 2026 and its presenter ([SESSION.md](SESSION.md)), whose advice set how the dataset was built.
- **ACT:** T. Z. Zhao, V. Kumar, S. Levine, C. Finn, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023 ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).
- **[Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio)** and **[physicalai](https://github.com/openvinotoolkit/physicalai)**, with its MuJoCo plugin: recording, training, the runtime and the simulated SO-101.
- **[SO-101](https://github.com/TheRobotStudio/SO-ARM100):** the open-source arm from TheRobotStudio and Hugging Face.
- **[LeRobot](https://github.com/huggingface/lerobot):** the dataset format (v3.0).
- **[MuJoCo](https://github.com/google-deepmind/mujoco):** the physics simulator.
- **[OpenVINO](https://github.com/openvinotoolkit/openvino):** inference on the iGPU.
