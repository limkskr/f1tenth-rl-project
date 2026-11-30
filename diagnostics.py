import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_trace(folder, track, case, result, env, path, scans, curves):
    """Align pre-action scans with position/curvature and mark the final pose."""
    path = np.asarray(path + [env.pose_row()])
    prefix = folder / f"{track}_{case}"
    scans = np.asarray(scans) * 12
    np.savez_compressed(
        prefix.with_suffix(".npz"), path=path, lidar_m=scans, curvature=curves
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(*env.points.T, color=".8", linewidth=1)
    dots = axes[0].scatter(path[:-1, 1], path[:-1, 2], c=curves, s=8)
    axes[0].scatter(*path[-1, 1:3], marker="x", color="red", label=result)
    axes[0].legend()
    axes[0].set_aspect("equal")
    fig.colorbar(dots, ax=axes[0], label="Centerline curvature (1/m)")
    heat = axes[1].imshow(
        scans.T,
        aspect="auto",
        origin="lower",
        vmin=0,
        vmax=12,
        extent=[0, path[-1, 0], -135, 135],
    )
    axes[1].set(xlabel="Simulation time (s)", ylabel="LiDAR angle (deg)")
    fig.colorbar(heat, ax=axes[1], label="Range (m)")
    fig.suptitle(
        f"{track} | start {case} | {result} | final curvature {env.curvature[env.segment]:.2f}/m"
    )
    fig.savefig(prefix.with_suffix(".png"), dpi=140)
    plt.close(fig)
