import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from f1_env import F1TenthEnv, MAP_COMMIT, SIM_COMMIT

TRAIN = ("Spielberg", "Monza", "Budapest", "Austin")
VALID = ("Catalunya",)
TEST = ("Melbourne", "Sakhir")


def evaluate(model, tracks, weights, cases, v_max=8.0, folder=None):
    rows = []
    for track in tracks:
        env = F1TenthEnv(110, [track], weights, v_max=v_max)
        for case in range(cases):
            start = case * len(env.points) // cases
            obs, _ = env.reset(
                seed=110 + case,
                options={"index": start, "yaw_offset": (-1) ** case * 0.025},
            )
            path, scans, curves = [], [], []
            while True:
                if folder:
                    path.append(env.pose_row())
                    scans.append(obs[: env.n_beams].copy())
                    curves.append(env.curvature[env.segment])
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    break
            result = (
                "collision"
                if (info["collision"] or info.get("backward"))
                else "finish"
                if info["finished"]
                else "timeout"
            )
            rows.append(
                dict(
                    track=track,
                    case=case,
                    result=result,
                    seconds=env.simulated_seconds,
                    progress=env.progress / env.length,
                )
            )
            if folder:
                from diagnostics import save_trace

                save_trace(folder, track, case, result, env, path, scans, curves)
    return rows


def metrics(rows):
    laps = [r["seconds"] for r in rows if r["result"] == "finish"]
    return dict(
        completion_rate=len(laps) / len(rows),
        mean_lap_s=np.mean(laps) if laps else None,
        collisions=sum(r["result"] == "collision" for r in rows),
        timeouts=sum(r["result"] == "timeout" for r in rows),
        mean_progress=float(np.mean([np.clip(r["progress"], 0, 1) for r in rows])),
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "evaluate"])
    parser.add_argument("--mode", choices=["single", "multi"], default="multi")
    parser.add_argument("--steps", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--v-max", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--note", default="")
    for key, value in dict(progress=1.0, finish=50.0, collision=20.0, time=0.1, steer=0.05).items():
        parser.add_argument("--" + key, type=float, default=value)
    args = parser.parse_args()
    if args.cases < 1 or args.steps < 1024 or args.steps % 1024:
        parser.error(
            "cases must be positive; steps must be a positive multiple of 1024"
        )
    torch.set_num_threads(1)
    output = args.output
    if args.stage == "train":
        output.mkdir(parents=True, exist_ok=False)
        tracks = TRAIN[:1] if args.mode == "single" else TRAIN
        weights = {
            k: getattr(args, k) for k in ("progress", "finish", "collision", "time", "steer")
        }
        env = F1TenthEnv(args.seed, tracks, weights, v_max=args.v_max)
        config = dict(
            training=tracks,
            validation=VALID,
            test=TEST,
            groups=env.groups,
            weights=weights,
            v_max=args.v_max,
            note=args.note,
            seed=args.seed,
            steps=args.steps,
            cases=args.cases,
            simulator=SIM_COMMIT,
            maps=MAP_COMMIT,
        )
        write_json(output / "config.json", config)
        model = PPO(
            "MlpPolicy",
            env,
            seed=args.seed,
            n_steps=1024,
            batch_size=128,
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
            device="cpu",
        )
        best = None
        history = []
        while model.num_timesteps < args.steps:
            model.learn(
                min(5120, args.steps - model.num_timesteps), reset_num_timesteps=False
            )
            rows = evaluate(model, VALID, weights, args.cases, v_max=args.v_max)
            env.activate_map()
            m = metrics(rows)
            rank = (
                m["completion_rate"],
                -(m["mean_lap_s"] or math.inf),
                m["mean_progress"],
            )
            if best is None or rank > best:
                model.save(output / "best.zip")
                best = rank
            history.append(dict(step=model.num_timesteps, **m))
            write_json(output / "validation.json", history)
            print(history[-1], flush=True)
    else:
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        model = PPO.load(output / "best.zip", device="cpu")
        folder = output / "evaluation"
        folder.mkdir(exist_ok=True)
        v_max = config.get("v_max", 8.0)
        for split in ("training", "test"):
            rows = evaluate(
                model,
                config[split],
                config["weights"],
                config["cases"],
                v_max=v_max,
                folder=folder if split == "test" else None,
            )
            write_json(folder / f"{split}_episodes.json", rows)
            write_json(
                folder / f"{split}_metrics.json",
                {
                    track: metrics([r for r in rows if r["track"] == track])
                    for track in config[split]
                },
            )


if __name__ == "__main__":
    main()