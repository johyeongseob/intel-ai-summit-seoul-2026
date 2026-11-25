"""Lay out every recorded trial of one ``eval_sweep.py --record`` run in a single grid video.

Each tile is one trial's overview camera, labelled with its number and result (green text for a
success, with its time; red for a failure); a tile that ends early holds its last frame. ::

    python make_grid.py runs/act-onecube100-10ep_30 --cols 4 --out images/sim-m5-final-grid.webp
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="A folder written by eval_sweep.py --record (has results.json)")
    parser.add_argument("--out", type=Path, required=True, help="Output video: .webp or .mp4")
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--tile", default="320x240", help="Tile size, WxH")
    parser.add_argument("--fps", type=float, default=10.0, help="Frame rate the frames were saved at")
    parser.add_argument("--speed", type=float, default=2.0, help="Play this many times faster than real time")
    parser.add_argument("--quality", type=int, default=70, help="WebP quality")
    args = parser.parse_args()

    results = json.loads((args.run / "results.json").read_text())
    trials = results["trials_log"]
    frames = {t["trial"]: sorted((args.run / f"trial_{t['trial']:02d}").glob("*.jpg")) for t in trials}
    longest = max(len(f) for f in frames.values())
    w, h = (int(v) for v in args.tile.split("x"))
    rate = args.fps * args.speed

    inputs, chains, labels = [], [], []
    for i, trial in enumerate(trials):
        n = trial["trial"]
        inputs += ["-framerate", f"{rate}", "-i", str(args.run / f"trial_{n:02d}" / "%04d.jpg")]
        colour = "0x2ecc40" if trial["success"] else "0xff4136"
        text = f"{n}  {'success' if trial['success'] else 'failure'}" + (f"  {trial['seconds']}s" if trial["success"] else "")
        pad = longest - len(frames[n])
        chains.append(
            f"[{i}:v]scale={w}:{h},tpad=stop_mode=clone:stop={pad},"
            f"drawtext=fontfile={FONT}:text='{text}':x=10:y=10:fontsize={h // 12}:fontcolor={colour}:"
            f"box=1:boxcolor=black@0.6:boxborderw=4[t{i}]"
        )
        labels.append(f"[t{i}]")
    layout = "|".join(f"{(k % args.cols) * w}_{(k // args.cols) * h}" for k in range(len(trials)))
    graph = ";".join(chains) + f";{''.join(labels)}xstack=inputs={len(trials)}:layout={layout}:fill=black[out]"

    codec = (["-c:v", "libwebp_anim", "-quality", str(args.quality), "-compression_level", "6", "-loop", "0"]
             if args.out.suffix == ".webp" else ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-map", "[out]",
                    "-r", f"{min(rate, 20)}", *codec, str(args.out)], check=True)
    wins = sum(t["success"] for t in trials)
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): {results['model']}, "
          f"{results['request_threshold_pct']}%, {wins} of {len(trials)}")


if __name__ == "__main__":
    main()
