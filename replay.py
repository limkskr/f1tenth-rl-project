"""Replay a saved evaluation episode as a GIF."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import animation, pyplot as plt
import numpy as np


def render(trace):
    with np.load(trace) as data:
        path = data["path"]
    track = trace.stem.rsplit("_", 1)[0]
    center = np.loadtxt(
        Path(__file__).parent / ".assets" / f"{track}_centerline.csv", delimiter=","
    )
    fig, ax = plt.subplots()
    ax.plot(center[:, 0], center[:, 1], color=".8")
    ax.set_aspect("equal")
    (trail,) = ax.plot([], [], color="teal")
    (dot,) = ax.plot([], [], "ro")

    def frame(i):
        trail.set_data(path[: i + 1, 1], path[: i + 1, 2])
        dot.set_data(path[i : i + 1, 1], path[i : i + 1, 2])
        ax.set_title(f"{track}   {path[i, 0]:.1f} s   {path[i, 4]:.1f} m/s")
        return trail, dot

    indices = np.unique(np.r_[np.arange(0, len(path), 4), len(path) - 1])
    movie = animation.FuncAnimation(fig, frame, frames=indices)
    movie.save(trace.with_suffix(".gif"), writer=animation.PillowWriter(fps=12))
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    render(parser.parse_args().trace)
