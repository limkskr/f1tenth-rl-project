"""F1TENTH Gymnasium environment compatible with run_ppo.py and diagnostics.py."""

from __future__ import annotations

from copy import copy
import math
from pathlib import Path
import sys
from urllib.request import urlopen
from uuid import uuid4

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / ".assets"
SIM_COMMIT = "4fdb9c7e6fb7c701290f4dc18377d07c1681724f"
MAP_COMMIT = "b95c4eff766f6367d66b310ea20cd2c9563712c0"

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


def prepare_assets(track: str):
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


class F1TenthEnv(gym.Env):
    """63-dim observation (60 min-pooled front 180° LiDAR + speed + prev_action)."""

    n_beams_raw = 1080
    fov_deg = 270.0
    front_deg = 180.0
    n_beams = 60
    lidar_max = 12.0
    backward_limit = 5.0
    v_min_cmd = 0.5

    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(n_beams + 3,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    scanners = {}

    def __init__(self, seed: int, tracks: tuple[str, ...] | list[str], weights: dict, v_max: float = 8.0):
        super().__init__()
        self.weights = weights
        self.v_max = float(v_max)
        self.track = None
        scores = []
        for track in tracks:
            prepare_assets(track)
            self.load_geometry(track)
            scores.append(np.quantile(self.curvature, 0.95))
        ranked = [tracks[i] for i in np.argsort(scores)]
        self.groups = [g.tolist() for g in np.array_split(ranked, min(2, len(ranked)))]

        # 전방 180° 구간 슬라이스 및 min-pooling 버킷 크기 계산
        deg_per_beam = self.fov_deg / self.n_beams_raw
        half = int(round((self.front_deg / 2.0) / deg_per_beam))
        mid = self.n_beams_raw // 2
        lo, hi = mid - half, mid + half
        usable = (hi - lo) // self.n_beams * self.n_beams
        self._lidar_slice = slice(lo, lo + usable)
        self._bin = usable // self.n_beams

        from f110_gym.envs.base_classes import Simulator

        self.sim = Simulator(PARAMS.copy(), num_agents=1, seed=seed, time_step=DT)
        self.order = []
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._max_progress = 0.0

    def load_geometry(self, track: str):
        points = np.loadtxt(ASSETS / f"{track}_centerline.csv", delimiter=",")[:, :2]
        if np.linalg.norm(points[0] - points[-1]) < 1e-6:
            points = points[:-1]
        self.points = points
        self.vec = np.roll(points, -1, axis=0) - points
        self.lens = np.linalg.norm(self.vec, axis=1)
        self.arc_index = np.r_[0.0, np.cumsum(self.lens)]
        self.length = float(self.arc_index[-1])
        self.max_steps = math.ceil(2.5 * self.length / (DT * CONTROL_REPEAT))

        gap = max(1, round(1 / self.lens.mean()))
        behind = points - np.roll(points, gap, axis=0)
        ahead = np.roll(points, -gap, axis=0) - points
        cross = behind[:, 0] * ahead[:, 1] - behind[:, 1] * ahead[:, 0]
        angle = np.arctan2(cross, (behind * ahead).sum(axis=1))
        self.curvature = np.abs(angle) / (gap * self.lens.mean())

    def activate_map(self):
        from f110_gym.envs.base_classes import RaceCar

        if self.track not in self.scanners:
            RaceCar.scan_simulator = copy(RaceCar.scan_simulator)
            self.sim.set_map(str(ASSETS / f"{self.track}_map.yaml"), ".png")
            self.scanners[self.track] = RaceCar.scan_simulator
        RaceCar.scan_simulator = self.scanners[self.track]

    def observation(self) -> np.ndarray:
        scan = np.clip(np.asarray(self.raw["scans"][0], dtype=np.float32), 0.0, self.lidar_max)
        seg = scan[self._lidar_slice].reshape(self.n_beams, self._bin)
        lidar = seg.min(axis=1) / self.lidar_max
        speed = np.clip(self.raw["linear_vels_x"][0] / self.v_max, 0.0, 1.0)
        return np.concatenate([lidar, [speed], self._prev_action]).astype(np.float32)

    def project(self, pos: np.ndarray) -> float:
        indices = (self.segment + np.arange(-8, 9)) % len(self.points)
        a, v, ln = self.points[indices], self.vec[indices], self.lens[indices]
        fractions = np.clip(np.einsum("ij,ij->i", pos - a, v) / ln**2, 0, 1)
        error = a + fractions[:, None] * v - pos
        closest = np.argmin(np.einsum("ij,ij->i", error, error))
        self.segment = int(indices[closest])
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
        self._max_progress = 0.0
        self.steps = 0
        self.simulated_seconds = 0.0
        self._prev_action = np.zeros(2, dtype=np.float32)
        return self.observation(), {"track": self.track}

    def step(self, action):
        start_time = self.simulated_seconds
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer = float(act[0]) * PARAMS["s_max"]
        target = self.v_min_cmd + (float(act[1]) + 1.0) * 0.5 * (self.v_max - self.v_min_cmd)
        control = np.array([[steer, target]], dtype=np.float64)

        collision = False
        for _ in range(CONTROL_REPEAT):
            self.raw = self.sim.step(control)
            self.simulated_seconds += DT
            collision = bool(self.raw["collisions"][0])
            if collision:
                break

        xy = np.array([self.raw["poses_x"][0], self.raw["poses_y"][0]])
        new_arc = self.project(xy)
        delta = (new_arc - self.arc + self.length / 2) % self.length - self.length / 2
        self.arc = new_arc
        self.progress += delta
        self._max_progress = max(self._max_progress, self.progress)
        self.steps += 1

        backward = (
            self.backward_limit > 0
            and (self._max_progress - self.progress) > self.backward_limit
        )
        finished = self.progress >= self.length and not collision and not backward
        terminated = bool(collision or finished or backward)
        expired = self.steps >= self.max_steps and not terminated

        d_steer = abs(float(act[0] - self._prev_action[0]))
        w = self.weights
        reward = (
            w["progress"] * delta
            + w["finish"] * finished
            - w["collision"] * (collision or backward)
            - w["time"] * (self.simulated_seconds - start_time)
            - w.get("steer", 0.05) * d_steer
        )

        self._prev_action = act.copy()
        info = {
            "track": self.track,
            "progress_m": self.progress,
            "collision": collision,
            "backward": backward,
            "finished": finished,
            "expired": expired,
            "control_steps": self.steps,
        }
        return self.observation(), float(reward), terminated, expired, info

    def pose_row(self):
        return (
            self.simulated_seconds,
            self.raw["poses_x"][0],
            self.raw["poses_y"][0],
            self.raw["poses_theta"][0],
            self.raw["linear_vels_x"][0],
        )