"""Measure a trained policy's success rate in the hands-on scene.

Run the model in Studio first (**Run model**, inference on the MuJoCo follower), with the
autopilot off. Each trial this script resets the scene (arm at home, cubes at new random
positions) and waits for the scene's episode judge (``handson_episode.py``) to count a success:
any cube resting in the PLACE AREA for the dwell time. A trial with no success within the time
limit is a failure. The script never moves the arm; the policy alone does.

Studio stops the model when a camera sends no frame for a moment ("Camera 'overview' has no
frame yet"), and the arm then stands still. So the script watches the overview camera: if the
picture does not change for ``--stall-s``, it stops without counting that trial and says so.

Studio does not know the scene was reset: its queue still holds the rest of a chunk predicted
for the previous cube, and the arm plays it out before the model looks again (up to 3 s with
**Request the next chunk at** 10%). So each trial waits ``--settle-s`` after the reset before
its time limit starts, and the model's first fresh chunk already sees the new cube. A success
during the wait still counts.

    python eval_policy.py --trials 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request


class Stalled(Exception):
    """The arm stopped moving: the model is probably no longer running in Studio."""


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:  # noqa: S310
        return json.load(response)


def post(url: str, body: dict | None = None) -> None:
    data = json.dumps(body or {}).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")  # noqa: S310
    with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
        response.read()


def episode(url: str) -> dict:
    return get(f"{url}/health").get("episode", {})


def frame_hash(url: str) -> str:
    with urllib.request.urlopen(f"{url}/cameras/overview/frame.jpg", timeout=5) as response:  # noqa: S310
        return hashlib.md5(response.read()).hexdigest()  # noqa: S324


class MotionWatch:
    """Raise ``Stalled`` when the overview picture has not changed for ``stall_s``."""

    def __init__(self, url: str, stall_s: float) -> None:
        self.url, self.stall_s = url, stall_s
        self.last, self.changed_at, self.checked_at = None, time.monotonic(), 0.0

    def check(self) -> None:
        now = time.monotonic()
        if now - self.checked_at < 1.0:
            return
        self.checked_at = now
        current = frame_hash(self.url)
        if current != self.last:
            self.last, self.changed_at = current, now
        elif now - self.changed_at > self.stall_s:
            raise Stalled


def run_trial(url: str, index: int, total: int, timeout_s: float, stall_s: float, settle_s: float) -> str | None:
    """Reset the scene and wait for a success; return the placed cube's colour, or None.

    The time limit starts ``settle_s`` after the reset, once the chunk queued before it has played out.
    """
    count0 = int(episode(url).get("episode_count") or 0)
    post(f"{url}/reset")
    reset_at = time.monotonic()
    started, placed = reset_at + settle_s, None
    watch = MotionWatch(url, stall_s)
    while time.monotonic() - started < timeout_s:
        time.sleep(0.25)
        watch.check()
        status = episode(url)
        if status.get("phase") == "success_hold" and str(status.get("cube", "")).startswith("cube_"):
            placed = str(status["cube"]).removeprefix("cube_")
        if int(status.get("episode_count") or 0) > count0:
            took = max(0.0, time.monotonic() - started)
            print(f"[{index:2d}/{total}] success in {took:4.1f} s after the settle")
            return placed or "?"
    print(f"[{index:2d}/{total}] failure: no cube placed within {timeout_s:.0f} s")
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--timeout-s", type=float, default=30.0, help="Time limit per trial (recorded episodes took 6-8 s)")
    parser.add_argument("--dwell-s", type=float, default=2.0, help="How long a cube must rest in the PLACE AREA")
    parser.add_argument("--stall-s", type=float, default=5.0, help="Stop if the arm stands still this long")
    parser.add_argument("--settle-s", type=float, default=3.5,
                        help="Wait after each reset before the time limit starts, while the queued chunk plays out")
    args = parser.parse_args()

    health = get(f"{args.url}/health")
    if health.get("episode", {}).get("kind") != "handson":
        raise SystemExit("Start the simulation with run_sim.py --scene handson_pick_place")
    if health.get("autopilot", {}).get("mode") not in (None, "off"):
        raise SystemExit("Turn the autopilot off: the policy must move the arm on its own")
    post(f"{args.url}/episode/auto-reset", {"enabled": True, "dwell_s": args.dwell_s})

    results = []
    try:
        for i in range(1, args.trials + 1):
            results.append(run_trial(args.url, i, args.trials, args.timeout_s, args.stall_s, args.settle_s))
    except Stalled:
        print(f"\n[{len(results) + 1:2d}/{args.trials}] stopped: the arm has not moved for {args.stall_s:.0f} s, so the "
              "model is probably no longer running in Studio. Press Play there and run this script again; "
              "this trial is not counted.")
    if not results:
        return
    successes = sum(1 for cube in results if cube)
    print(f"\nSuccesses {successes} of {len(results)} ({100 * successes / len(results):.0f}%)")


if __name__ == "__main__":
    main()
