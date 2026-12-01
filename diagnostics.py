from pathlib import Path
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_track_map(assets_dir: Path, track: str):
    """Load track occupancy map image and world extent from YAML."""
    yaml_path = assets_dir / f"{track}_map.yaml"
    if not yaml_path.is_file():
        return None, None
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    img_path = assets_dir / meta["image"]
    if not img_path.is_file():
        return None, None
    img = np.asarray(Image.open(img_path).convert("L"))
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    h, w = img.shape
    extent = [ox, ox + w * res, oy, oy + h * res]
    return img, extent


def save_trace(folder, track, case, result, env, path, scans, curves):
    """Align pre-action scans with position/curvature and mark the final pose."""
    path = np.asarray(path + [env.pose_row()])
    prefix = folder / f"{track}_{case}"
    lidar_max = float(getattr(env, "lidar_max", 12.0))
    fov_deg = float(getattr(env, "front_deg", 270.0))
    half_fov = fov_deg / 2.0

    scans = np.asarray(scans) * lidar_max
    np.savez_compressed(
        prefix.with_suffix(".npz"), path=path, lidar_m=scans, curvature=curves
    )

    plt.rcParams.update(
        {"font.size": 9.5, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8}
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.5, 4.8),
        gridspec_kw={"width_ratios": [1.15, 1]},
        layout="constrained",
    )
    fig.patch.set_facecolor("#ffffff")

    # Left: Track Map + Trajectory colored by Curvature
    ax0 = axes[0]
    ax0.set_facecolor("#e2e8f0")
    assets_dir = Path(__file__).resolve().parent / ".assets"
    map_img, extent = load_track_map(assets_dir, track)
    if map_img is not None:
        ax0.imshow(
            map_img, cmap="gray", origin="upper", extent=extent, alpha=0.85, zorder=1
        )

    ax0.plot(
        *env.points.T,
        color="#94a3b8",
        linestyle="--",
        linewidth=0.9,
        alpha=0.7,
        label="Centerline",
        zorder=2,
    )
    dots = ax0.scatter(
        path[:-1, 1], path[:-1, 2], c=curves, cmap="plasma", s=12, alpha=0.95, zorder=3
    )

    # Start & End markers
    ax0.scatter(
        path[0, 1],
        path[0, 2],
        marker="o",
        s=55,
        color="#10b981",
        edgecolors="white",
        linewidth=1.2,
        label="Start",
        zorder=4,
    )
    end_style = {
        "finish": ("*", "#16a34a", 130),
        "collision": ("X", "#dc2626", 90),
        "timeout": ("s", "#d97706", 75),
    }.get(result, ("X", "#dc2626", 90))
    ax0.scatter(
        path[-1, 1],
        path[-1, 2],
        marker=end_style[0],
        color=end_style[1],
        s=end_style[2],
        edgecolors="white",
        linewidth=1.0,
        label=f"End ({result})",
        zorder=5,
    )

    # Zoom view to track centerline bounds with padding
    pad = 4.0
    ax0.set_xlim(env.points[:, 0].min() - pad, env.points[:, 0].max() + pad)
    ax0.set_ylim(env.points[:, 1].min() - pad, env.points[:, 1].max() + pad)
    ax0.set_aspect("equal")
    ax0.set_title("Trajectory & Track Curvature", fontweight="bold", pad=8)
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.legend(loc="upper right", framealpha=0.9, fontsize=8)
    cbar0 = fig.colorbar(dots, ax=ax0, fraction=0.046, pad=0.03)
    cbar0.set_label("Centerline curvature (1/m)")

    # Right: LiDAR Range Heatmap
    ax1 = axes[1]
    heat = ax1.imshow(
        scans.T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=lidar_max,
        extent=[0, path[-1, 0], -half_fov, half_fov],
    )
    ax1.axhline(0, color="white", linestyle=":", linewidth=0.8, alpha=0.6)
    ax1.set_title(f"LiDAR Scan History ({int(fov_deg)}° FOV)", fontweight="bold", pad=8)
    ax1.set(xlabel="Simulation time (s)", ylabel="LiDAR angle (deg)")
    cbar1 = fig.colorbar(heat, ax=ax1, fraction=0.046, pad=0.03)
    cbar1.set_label("Range (m)")

    fig.suptitle(
        f"{track}  |  Case {case}  |  Result: {result.upper()}  |  Time: {path[-1, 0]:.2f}s  |  Final Curvature: {env.curvature[env.segment]:.2f}/m",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
    )
    fig.savefig(prefix.with_suffix(".png"), dpi=150)
    plt.close(fig)