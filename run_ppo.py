import argparse
import json
import math
from pathlib import Path
import sys
from urllib.request import urlopen
from uuid import uuid4

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
ASSETS = HERE / ".assets"
SIM_COMMIT = "4fdb9c7e6fb7c701290f4dc18377d07c1681724f"
MAP_COMMIT = "b95c4eff766f6367d66b310ea20cd2c9563712c0"


def prepare_assets(track):
    """Cache the pinned simulator core and selected track."""
    sim = f"https://raw.githubusercontent.com/f1tenth/f1tenth_gym/{SIM_COMMIT}/"
    maps = f"https://raw.githubusercontent.com/f1tenth/f1tenth_racetracks/{MAP_COMMIT}/"
    files = {
        "SIMULATOR_LICENSE": sim + "LICENSE",
        "MAP_LICENSE": maps + "LICENSE",
        **{
            f"gym/f110_gym/envs/{name}.py": sim + f"gym/f110_gym/envs/{name}.py"
            for name in (
                "base_classes",
                "collision_models",
                "dynamic_models",
                "laser_models",
            )
        },
        **{
            name: maps + track + "/" + name
            for name in (
                track + "_map.png",
                track + "_map.yaml",
                track + "_centerline.csv",
            )
        },
    }
    for name, url in files.items():
        dest = ASSETS / name
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.{uuid4().hex}.part")
        try:
            with urlopen(url, timeout=25) as response:
                part.write_bytes(response.read())
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
    gym_path = str(ASSETS / "gym")
    if gym_path not in sys.path:
        sys.path.insert(0, gym_path)


PARAMS = {
    "mu": 1.0489,
    "C_Sf": 4.718,
    "C_Sr": 5.4562,
    "lf": 0.15875,
    "lr": 0.17145,
    "h": 0.074,
    "m": 3.74,
    "I": 0.04712,
    "s_min": -0.4189,
    "s_max": 0.4189,
    "sv_min": -3.2,
    "sv_max": 3.2,
    "v_switch": 7.319,
    "a_max": 9.51,
    "v_min": -5.0,
    "v_max": 20.0,
    "width": 0.31,
    "length": 0.58,
}
CONTROL_REPEAT = 8
DT = 0.01
TRAIN = ("Spielberg", "Monza", "Budapest", "Austin")
VALID = ("Catalunya",)
TEST = ("Melbourne", "Sakhir")
BEAMS = np.linspace(0, 1079, 54, dtype=np.int32)


class TrackEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 1, shape=(len(BEAMS) + 1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def __init__(self, seed, tracks, weights):
        super().__init__()
        self.groups = []
        scores = []
        self.weights = weights
        self.track = None
        for track in tracks:
            prepare_assets(track)
            self.load_geometry(track)
            scores.append(np.quantile(self.curvature, 0.95))
        ranked = [tracks[i] for i in np.argsort(scores)]
        self.groups = [g.tolist() for g in np.array_split(ranked, min(2, len(ranked)))]
        from f110_gym.envs.base_classes import Simulator

        self.sim = Simulator(PARAMS.copy(), num_agents=1, seed=seed, time_step=DT)
        self.order = []

    def load_geometry(self, track):
        points = np.loadtxt(ASSETS / f"{track}_centerline.csv", delimiter=",")[:, :2]
        if np.linalg.norm(points[0] - points[-1]) < 1e-6:
            points = points[:-1]
        self.points = points
        self.vec = np.roll(points, -1, axis=0) - points
        self.lens = np.linalg.norm(self.vec, axis=1)
        self.arc_index = np.r_[0.0, np.cumsum(self.lens)]
        self.length = float(self.arc_index[-1])
        self.max_steps = math.ceil(2 * self.length / (DT * CONTROL_REPEAT))
        # Heading change over roughly two metres of centerline.
        gap = max(1, round(1 / self.lens.mean()))
        behind = points - np.roll(points, gap, axis=0)
        ahead = np.roll(points, -gap, axis=0) - points
        cross = behind[:, 0] * ahead[:, 1] - behind[:, 1] * ahead[:, 0]
        angle = np.arctan2(cross, (behind * ahead).sum(axis=1))
        self.curvature = np.abs(angle) / (gap * self.lens.mean())

    def activate_map(self):
        from copy import copy
        from f110_gym.envs.base_classes import RaceCar

        if self.track not in self.scanners:
            RaceCar.scan_simulator = copy(RaceCar.scan_simulator)
            self.sim.set_map(str(ASSETS / f"{self.track}_map.yaml"), ".png")
            self.scanners[self.track] = RaceCar.scan_simulator
        RaceCar.scan_simulator = self.scanners[self.track]

    scanners = {}

    def observation(self):
        scan = np.clip(np.asarray(self.raw["scans"][0])[BEAMS], 0, 12) / 12
        speed = np.clip(self.raw["linear_vels_x"][0] / PARAMS["v_max"], 0, 1)
        return np.r_[scan, speed].astype(np.float32)

    def project(self, pos):
        indices = (self.segment + np.arange(-8, 9)) % len(self.points)
        a, v, ln = self.points[indices], self.vec[indices], self.lens[indices]
        fractions = np.clip(np.einsum("ij,ij->i", pos - a, v) / ln**2, 0, 1)
        error = a + fractions[:, None] * v - pos
        closest = np.argmin(np.einsum("ij,ij->i", error, error))
        self.segment = indices[closest]
        return float(self.arc_index[self.segment] + fractions[closest] * ln[closest])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if seed is not None:
            self.order.clear()
        if not self.order:
            self.order = self.np_random.permutation(len(self.groups)).tolist()
        track = str(self.np_random.choice(self.groups[self.order.pop()]))
        if track != self.track:
            self.load_geometry(track)
            self.track = track
        # The upstream scanner is shared across simulator instances.
        self.activate_map()
        if "index" in options:
            index = options["index"]
        else:
            index = int(self.np_random.integers((len(self.points) + 3) // 4) * 4)
        yaw = math.atan2(self.vec[index, 1], self.vec[index, 0])
        yaw += options.get("yaw_offset", 0.0)
        self.sim.reset(np.array([[*self.points[index], yaw]]))
        if seed is not None:
            self.sim.agents[0].scan_rng = np.random.default_rng(seed)
        self.raw = self.sim.step(np.array([[0.0, 0.0]]))
        assert not self.raw["collisions"][0], f"Collision at spawn {index}"
        self.segment = index
        self.arc = self.project(self.points[index])
        self.progress = 0.0
        self.steps = 0
        self.simulated_seconds = 0.0
        return self.observation(), {}

    def step(self, action):
        start_time = self.simulated_seconds
        target = (np.clip(action[1], -1, 1) + 1) * PARAMS["v_max"] / 2
        control = np.array(
            [[float(np.clip(action[0], -1, 1)) * PARAMS["s_max"], target]]
        )
        collision = False
        for _ in range(CONTROL_REPEAT):
            self.raw = self.sim.step(control)
            self.simulated_seconds += 0.01
            collision = bool(self.raw["collisions"][0])
            if collision:
                break
        xy = np.array([self.raw["poses_x"][0], self.raw["poses_y"][0]])
        new_arc = self.project(xy)
        delta = (new_arc - self.arc + self.length / 2) % self.length - self.length / 2
        self.arc = new_arc
        self.progress += delta
        self.steps += 1
        finished = self.progress >= self.length and not collision
        expired = self.steps >= self.max_steps and not (collision or finished)
        w = self.weights
        reward = (
            w["progress"] * delta
            + w["finish"] * finished
            - w["collision"] * collision
            - w["time"] * (self.simulated_seconds - start_time)
        )
        info = {
            "progress_m": self.progress,
            "collision": collision,
            "finished": finished,
            "expired": expired,
            "control_steps": self.steps,
        }
        return self.observation(), reward, bool(collision or finished), expired, info

    def pose_row(self):
        return (
            self.simulated_seconds,
            self.raw["poses_x"][0],
            self.raw["poses_y"][0],
            self.raw["poses_theta"][0],
            self.raw["linear_vels_x"][0],
        )


def evaluate(model, tracks, weights, cases, folder=None):
    rows = []
    for track in tracks:
        env = TrackEnv(110, [track], weights)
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
                    scans.append(obs[:-1].copy())
                    curves.append(env.curvature[env.segment])
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, timeout, info = env.step(action)
                if done or timeout:
                    break
            result = (
                "collision"
                if info["collision"]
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--note", default="")
    for key, value in dict(progress=1.0, finish=50.0, collision=20.0, time=0.1).items():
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
            k: getattr(args, k) for k in ("progress", "finish", "collision", "time")
        }
        env = TrackEnv(args.seed, tracks, weights)
        config = dict(
            training=tracks,
            validation=VALID,
            test=TEST,
            groups=env.groups,
            weights=weights,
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
            rows = evaluate(model, VALID, weights, args.cases)
            # Validation replaced the scanner map shared by the upstream simulator.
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
        for split in ("training", "test"):
            rows = evaluate(
                model,
                config[split],
                config["weights"],
                config["cases"],
                folder if split == "test" else None,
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
