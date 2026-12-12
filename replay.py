"""Replay a saved evaluation episode as a GIF."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
import numpy as np


def render(trace, max_frames=None):
    with np.load(trace) as data:
        path = data["path"]
        result = str(data["result"]) if "result" in data else ""
        peak_pose = data["peak_pose"] if "peak_pose" in data else None
        race_laps = int(data["race_laps"]) if "race_laps" in data else None
        lap_end_times = data["lap_end_times"] if race_laps is not None else None
    exact_peak = peak_pose is not None
    peak_index = int(np.argmax(path[:, 4]))
    if exact_peak:
        peak_index = int(np.searchsorted(path[:, 0], peak_pose[0]))
        if peak_index == len(path) or path[peak_index, 0] != peak_pose[0]:
            path = np.insert(path, peak_index, peak_pose, axis=0)
    track = trace.stem.rsplit("_", 1)[0]
    center = np.loadtxt(
        Path(__file__).parent / ".assets" / f"{track}_centerline.csv", delimiter=","
    )
    fig, ax = plt.subplots()
    ax.plot(center[:, 0], center[:, 1], color=".8")
    ax.set_aspect("equal")
    (trail,) = ax.plot([], [], color="teal")
    (dot,) = ax.plot([], [], "ro")
    peak_label = "Recorded peak" if exact_peak else "Replay sample peak"
    ax.text(0.02, 0.98, f"{peak_label} {path[peak_index, 4]:.2f} m/s",
            transform=ax.transAxes, va="top",
            bbox=dict(facecolor="white", edgecolor=".8", alpha=0.9))

    def frame(i):
        lap = ""
        start = 0
        if lap_end_times is not None:
            completed = int(np.searchsorted(lap_end_times, path[i, 0] + 1e-8, side="right"))
            current = min(completed + 1, race_laps)
            lap = f"   Lap {current}/{race_laps}"
            if current > 1:
                start = int(np.searchsorted(path[:, 0], lap_end_times[current - 2]))
        trail.set_data(path[start : i + 1, 1], path[start : i + 1, 2])
        dot.set_data(path[i : i + 1, 1], path[i : i + 1, 2])
        ending = f"   {result}" if i == len(path) - 1 else ""
        marker = "   PEAK" if i == peak_index else ""
        ax.set_title(f"{trace.stem}{lap}   {path[i, 0]:.2f} s   {path[i, 4]:.2f} m/s{marker}{ending}")
        return trail, dot

    indices = np.unique(np.r_[np.arange(0, len(path), 4), len(path) - 1])
    if max_frames is not None and len(indices) > max_frames:
        indices = indices[np.linspace(0, len(indices) - 1, max_frames, dtype=int)]
    indices = np.unique(np.r_[indices, peak_index])
    movie = animation.FuncAnimation(fig, frame, frames=indices)
    movie.save(trace.with_suffix(".gif"), writer=animation.PillowWriter(fps=12))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--run", type=Path, help="Render the selected run using its saved evaluation episodes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if (args.trace is None) == (args.run is None):
        parser.error("provide a trace or --run")
    if args.max_frames is not None and args.max_frames < 2:
        parser.error("--max-frames must be at least 2")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.run is None:
        render(args.trace, max_frames=args.max_frames)
    else:
        from collections import Counter
        import json
        import torch
        from run_ppo import evaluate_run

        torch.set_num_threads(1)
        evaluation = args.run / "evaluation"
        rows = [row for split in ("training", "validation", "test")
                for row in json.loads((evaluation / f"{split}_episodes.json").read_text(encoding="utf-8"))]
        counts = set(Counter(row["track"] for row in rows).values())
        if len(counts) != 1:
            parser.error("saved evaluation must have the same number of cases for each track")
        evaluate_run(args.run, gifs=True, cases=counts.pop(), workers=args.workers, recorded_rows=rows,
                     gif_max_frames=args.max_frames if args.max_frames is not None else 240)
