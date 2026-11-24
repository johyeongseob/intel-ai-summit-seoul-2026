"""Measure trained models in Studio at several chunk request settings, every trial from a clean start.

``eval_policy.py`` measures a model you started by hand in Studio. That model never learns the
scene was reset: the queue keeps the rest of a chunk for the previous cube, and the arm, moved
off by it, keeps going where it already was. This script runs the model itself, through
Studio's runtime session websocket, and stops it before every reset and starts it again
after, as clicking **Stop** and **Play** would. Between the two it brings the arm to the
demonstrator's home (``POST /reset`` does not move the arm), so each trial begins as every
recorded episode did: the arm at that pose, an empty queue, a new cube.

Close Studio's **Running model** page first (one session at a time owns the robot and the
cameras), keep the simulation running (``run_sim.py`` with ``HANDSON_ONE_CUBE=1``), and run this
with the Studio backend's Python, which has the ``websockets`` package::

    ~/work/physical-ai-studio/application/backend/.venv/bin/python eval_sweep.py \\
        --models act-onecube100-10ep,act-onecube50-10ep --thresholds 10,30,50,70 --trials 10

``--thresholds`` are Studio's **Request the next chunk at** values, in percent: the share of
the chunk still left when the next one is requested.

``--record DIR`` saves the overview camera during every trial (``DIR/<model>_<pct>/trial_NN/``,
JPEG frames, and ``results.json``); ``make_grid.py`` lays the trials out in one video.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from eval_policy import get, post
from websockets.sync.client import connect

STUDIO = "http://127.0.0.1:7860/api"
PLACE_AREA_XY = (0.21, -0.13)
"""Centre of the PLACE AREA in world metres, as in ``handson_scene.py``."""
TASK = "pick a cube and place it in the place area"


class Session:
    """One Studio runtime session, driven over its websocket."""

    def __init__(self, project_id: str) -> None:
        self.ws = connect(f"ws://127.0.0.1:7860/api/projects/{project_id}/runtime/ws?hz=1", max_size=None)
        self.acks: dict[str, dict[str, Any]] = {}
        self.failures: queue.Queue[str] = queue.Queue()
        self._cond = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for raw in self.ws:
            if isinstance(raw, bytes):
                continue  # observations: joints and camera frames, not needed here
            message = json.loads(raw)
            kind = message.get("type")
            if kind == "ack":
                with self._cond:
                    self.acks[message["request_id"]] = message
                    self._cond.notify_all()
            elif kind == "status" and message.get("component") == "control" and message.get("state") == "failed":
                self.failures.put(message.get("error") or "control failed")
            elif kind == "error":
                self.failures.put(message.get("message", "session error"))

    def send(self, command: str, timeout_s: float = 300.0, **fields: Any) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        self.ws.send(json.dumps({"command": command, "request_id": request_id, **fields}))
        with self._cond:
            if not self._cond.wait_for(lambda: request_id in self.acks, timeout=timeout_s):
                raise TimeoutError(f"{command}: no answer from Studio")
            ack = self.acks.pop(request_id)
        if not ack["ok"]:
            raise RuntimeError(f"{command}: {ack.get('error')}")
        return ack.get("result") or {}

    def drain_failures(self) -> list[str]:
        failed = []
        while not self.failures.empty():
            failed.append(self.failures.get_nowait())
        return failed

    def close(self) -> None:
        self.ws.close()


class Recorder:
    """Save the overview camera's frames to a folder, at ``fps``, while a trial runs."""

    def __init__(self, sim: str, folder: Path, fps: float = 10.0) -> None:
        self.url, self.folder, self.period = f"{sim}/cameras/overview/frame.jpg", folder, 1.0 / fps
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Recorder:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        index, due = 0, time.monotonic()
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=2) as response:  # noqa: S310
                    (self.folder / f"{index:04d}.jpg").write_bytes(response.read())
                index += 1
            except OSError:
                pass
            due += self.period
            self._stop.wait(max(0.0, due - time.monotonic()))


GRACE_S = 3.0
"""Seconds Studio eases the arm onto a newly started model's actions; Studio's Run model uses 3."""


def control(threshold: float) -> dict[str, Any]:
    """The model control Studio's Run model sends, as on the Running model page (Synchronous)."""
    return {
        "type": "model",
        "task": TASK,
        "hz": 30,
        "execution": {"mode": "sync", "request_threshold": threshold},
        "grace_s": GRACE_S,
    }


CUBE_HALF = 0.01
PLACE_AREA_HALF = 0.0265
DWELL_S = 2.0
"""A success: the cube's centre inside the PLACE AREA, resting on the mat, still for this long."""


def cube_on_mat(sim: str) -> dict[str, Any] | None:
    """The one cube near the mat (one-cube mode parks the others metres away), if it is there."""
    near = [o for o in get(f"{sim}/health")["objects"] if abs(o["position"][0]) < 1 and abs(o["position"][1]) < 1]
    return near[0] if near else None


def in_place_area(cube: dict[str, Any] | None) -> bool:
    if cube is None:
        return False
    x, y, z = cube["position"]
    return abs(x - PLACE_AREA_XY[0]) <= PLACE_AREA_HALF and abs(y - PLACE_AREA_XY[1]) <= PLACE_AREA_HALF and z <= CUBE_HALF + 0.01


def home_arm(sim: str, settle_s: float = 2.5) -> None:
    """Bring the arm to the pose every recorded episode started from: the demonstrator's home.

    ``POST /reset`` leaves the SO-101 where it is, and ``POST /home`` puts it in the plugin's own
    home, which the recordings never started from. So, before the reset, the cube is set down in
    the PLACE AREA (after a success it is there already): the demonstrator (autopilot ``drive``)
    sees it placed, returns to its home and idles there.
    """
    cube = cube_on_mat(sim)
    if cube is None:  # knocked off the mat and far away: bring a cube back first
        post(f"{sim}/reset")
        time.sleep(0.3)
        cube = cube_on_mat(sim)
    if cube is not None and not in_place_area(cube):
        post(f"{sim}/objects/{cube['joint']}/pose", {"position": [*PLACE_AREA_XY, CUBE_HALF - 0.0001]})
    post(f"{sim}/autopilot", {"mode": "drive"})
    time.sleep(settle_s)
    post(f"{sim}/autopilot", {"mode": "off"})


def run_trial(session: Session, sim: str, threshold: float, timeout_s: float,
              record: Path | None = None) -> tuple[bool | None, float]:
    """Stop the model, home the arm, reset the scene, start the model; judge the trial here.

    The scene's own episode judge is turned off for the sweep (it would reset the scene after a
    success, a second reset before this one); this loop applies the same rule.

    Returns:
        (True on a success, False on a failure, None if Studio stopped the model; seconds taken).
    """
    session.send("set_control", control=None)
    home_arm(sim)
    post(f"{sim}/reset")  # a new cube; the arm stays at home
    # Studio's robot worker eases every new control in from its last command, which is still the
    # pose from before: the arm would snap back there. Reconnecting the devices seeds that command
    # with the measured (home) pose.
    session.send("reload_environment")
    time.sleep(1.5)  # the cameras send frames again
    session.drain_failures()
    recorder = Recorder(sim, record) if record else None
    if recorder:
        recorder.__enter__()
    try:
        session.send("set_control", control=control(threshold))
        started, held_since, held_at = time.monotonic(), None, None
        while time.monotonic() - started < timeout_s:
            time.sleep(0.25)
            if session.drain_failures():
                return None, time.monotonic() - started
            cube = cube_on_mat(sim)
            if in_place_area(cube):
                xy = cube["position"][:2]
                if held_at is None or max(abs(a - b) for a, b in zip(xy, held_at)) > 0.003:
                    held_since, held_at = time.monotonic(), xy  # placed now, or moved since
                elif time.monotonic() - held_since >= DWELL_S:
                    return True, time.monotonic() - started
            else:
                held_since = held_at = None
        return False, timeout_s
    finally:
        if recorder:
            recorder.__exit__()


def main() -> None:
    global GRACE_S  # noqa: PLW0603 - one setting for the whole run, read by control()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", required=True, help="Comma-separated model names, as on Studio's Models page")
    parser.add_argument("--thresholds", default="50", help="Comma-separated 'Request the next chunk at' values, in %%")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--device", default="GPU", help="OpenVINO device")
    parser.add_argument("--sim", default="http://127.0.0.1:8080")
    parser.add_argument("--record", type=Path, help="Save the overview camera of every trial under this folder")
    parser.add_argument("--grace-s", type=float, default=GRACE_S,
                        help="Seconds Studio eases the arm onto the model's first actions (Studio's Run model: 3)")
    args = parser.parse_args()
    GRACE_S = args.grace_s

    health = get(f"{args.sim}/health")
    if health.get("episode", {}).get("kind") != "handson":
        raise SystemExit("Start the simulation with run_sim.py --scene handson_pick_place")
    # The scene's judge would reset the scene after each success; this script judges and resets instead.
    post(f"{args.sim}/episode/auto-reset", {"enabled": False, "dwell_s": DWELL_S})

    project = get(f"{STUDIO}/projects")[0]
    environment = get(f"{STUDIO}/projects/{project['id']}/environments")[0]
    models = {m["name"]: m for m in get(f"{STUDIO}/projects/{project['id']}/models")}
    thresholds = [float(t) / 100 for t in args.thresholds.split(",")]
    results: dict[tuple[str, int], tuple[int, int]] = {}

    session = Session(project["id"])
    try:
        draft = {"id": environment["id"], "name": environment["name"],
                 "robots": environment["robots"], "cameras": environment["cameras"]}
        session.send("load_environment", environment=draft, unload_incompatible=False)
        for name in args.models.split(","):
            if name not in models:
                raise SystemExit(f"No model named {name!r}; models: {', '.join(models)}")
            session.send("load_model", model_id=models[name]["id"], backend="openvino", device=args.device)
            print(f"\n=== {name} (OpenVINO, {args.device}, grace {GRACE_S:g} s) ===")
            for threshold in thresholds:
                pct = round(threshold * 100)
                wins, done, redo, log = 0, 0, 0, []
                run_dir = args.record / f"{name}_{pct}" if args.record else None
                while done < args.trials:
                    folder = run_dir / f"trial_{done + 1:02d}" if run_dir else None
                    if folder and folder.exists():
                        for old in folder.glob("*.jpg"):
                            old.unlink()
                    outcome, took = run_trial(session, args.sim, threshold, args.timeout_s, folder)
                    if outcome is None:  # Studio stopped the model (a camera missed frames): run the trial again
                        redo += 1
                        print(f"  {pct:2d}% [{done + 1:2d}/{args.trials}] model stopped by Studio; trial run again")
                        if redo > args.trials:
                            raise SystemExit("Studio keeps stopping the model; check the cameras")
                        continue
                    done += 1
                    wins += outcome
                    log.append({"trial": done, "success": outcome, "seconds": round(took, 1)})
                    print(f"  {pct:2d}% [{done:2d}/{args.trials}] {'success' if outcome else 'failure'} ({took:.1f} s)")
                results[(name, pct)] = (wins, done)
                if run_dir:
                    (run_dir / "results.json").write_text(json.dumps(
                        {"model": name, "request_threshold_pct": pct, "grace_s": GRACE_S,
                         "successes": wins, "trials": done,
                         "timeout_s": args.timeout_s, "trials_log": log}, indent=1))
                print(f"  {pct:2d}%: {wins} of {done} ({100 * wins / done:.0f}%)")
        session.send("set_control", control=None)
    finally:
        session.close()
        post(f"{args.sim}/episode/auto-reset", {"enabled": True, "dwell_s": DWELL_S})

    print("\nRequest the next chunk at: " + "  ".join(f"{round(t * 100):>5d}%" for t in thresholds))
    for name in args.models.split(","):
        cells = [results.get((name, round(t * 100))) for t in thresholds]
        print(f"{name}: " + "  ".join(f"{w:>2d}/{n:<2d}" if n else "   -  " for w, n in (c or (0, 0) for c in cells)))


if __name__ == "__main__":
    main()
