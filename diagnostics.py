import csv
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_trace(folder, track, case, result, env, path, scans, curves, commands, angles):
    """Align pre-action scans with position/curvature and mark the final pose."""
    path = np.asarray(path + [env.pose_row()])
    prefix = folder / f"{track}_{case}"
    scans = np.asarray(scans) * 12
    steering, targets = np.asarray(commands).T
    np.savez_compressed(
        prefix.with_suffix(".npz"), path=path, lidar_m=scans, curvature=curves,
        steering_rad=steering, target_speed_mps=targets, result=result,
    )
    # Sensor angles follow the simulator's beam order from right to left.
    right = scans[:, angles < -30].min(axis=1)
    front = scans[:, np.abs(angles) <= 30].min(axis=1)
    left = scans[:, angles > 30].min(axis=1)
    rows = np.flatnonzero(path[1:, 0] > path[-1, 0] - 2)
    with prefix.with_name(prefix.name + "_last2s.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "speed_before_mps", "speed_after_mps",
                         "target_speed_mps", "steering_rad", "right_min_m",
                         "front_min_m", "left_min_m", "curvature_per_m", "result"])
        for i in rows:
            writer.writerow([path[i, 0], path[i+1, 0], path[i, 4], path[i+1, 4],
                             targets[i], steering[i], right[i], front[i], left[i],
                             curves[i], result if i == len(commands)-1 else ""])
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


def diagnose_failures(run, case_limit=1):
    from stable_baselines3 import PPO
    import torch
    from run_ppo import ANGLES, evaluate, run_settings, write_json

    torch.set_num_threads(1)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    settings = run_settings(config)
    evaluation = run / "evaluation"
    episodes = json.loads((evaluation / "test_episodes.json").read_text(encoding="utf-8"))
    folder = evaluation / f"failure_diagnostics_{settings['speed_cap']:g}mps"
    folder.mkdir(exist_ok=True)
    model = PPO.load(run / "best.zip", device="cpu")
    findings = []
    for track in config["test"]:
        track_rows = [row for row in episodes if row["track"] == track]
        cases = [row["case"] for row in track_rows if row["result"] != "finish"][:case_limit]
        if not cases:
            continue
        rows = evaluate(model, [track], config["weights"], len(track_rows), folder,
                        trace_all=True, case_indices=cases, **settings)
        for row in rows:
            prefix = folder / f"{track}_{row['case']}"
            with np.load(prefix.with_suffix(".npz")) as trace:
                path, scans = trace["path"], trace["lidar_m"]
                recent = path[1:, 0] > path[-1, 0] - 2
                curvature = float(trace["final_curvature"])
                zoom = prefix.with_name(prefix.name + "_last2s.png")
                local_path = path[np.flatnonzero(recent)[0]:]
                centerline = np.loadtxt(Path(__file__).parent / ".assets" / f"{track}_centerline.csv",
                                        delimiter=",")[:, :2]
                fig, (route, lidar) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
                route.plot(*centerline.T, color=".8")
                route.plot(*local_path[:, 1:3].T, color="teal")
                route.scatter(*path[-1, 1:3], color="red", marker="x")
                route.set(xlim=(local_path[:, 1].min() - 2, local_path[:, 1].max() + 2),
                          ylim=(local_path[:, 2].min() - 2, local_path[:, 2].max() + 2),
                          title=f"{track} | {row['result']}")
                route.set_aspect("equal", adjustable="box")
                heat = lidar.imshow(scans[recent].T, origin="lower", aspect="auto", vmin=0, vmax=12,
                                    extent=[local_path[0, 0] - path[-1, 0], 0, ANGLES[0], ANGLES[-1]])
                lidar.set(xlabel="Time before terminal (s)", ylabel="LiDAR angle (deg)")
                fig.colorbar(heat, ax=lidar, label="Range (m)")
                fig.savefig(zoom, dpi=140)
                plt.close(fig)
                findings.append(dict(**row, speed_cap=settings["speed_cap"], final_curvature_per_m=curvature,
                                     track_curvature_p95_per_m=float(trace["track_curvature_p95"]),
                                     max_last2s_curvature_per_m=float(trace["curvature"][recent].max()),
                                     preterminal_speed_mps=float(path[-2, 4]),
                                     preterminal_target_speed_mps=float(trace["target_speed_mps"][-1]),
                                     preterminal_steering_rad=float(trace["steering_rad"][-1]),
                                     final_front_m=float(scans[-1, np.abs(ANGLES) <= 30].min()),
                                     final_left_m=float(scans[-1, ANGLES > 30].min()),
                                     final_right_m=float(scans[-1, ANGLES < -30].min()),
                                     plot=prefix.with_suffix(".png").name, last2s_plot=zoom.name))
    write_json(folder / "summary.json", findings)
    print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay failed test cases and summarize pre-terminal LiDAR")
    parser.add_argument("run", type=Path)
    parser.add_argument("--case-limit", type=int, default=1)
    args = parser.parse_args()
    if args.case_limit < 1:
        parser.error("--case-limit must be positive")
    diagnose_failures(args.run, case_limit=args.case_limit)
