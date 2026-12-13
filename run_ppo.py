import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
from urllib.request import urlopen
from uuid import uuid4
from zipfile import BadZipFile
from copy import copy

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

HERE = Path(__file__).resolve().parent
ASSETS = HERE / ".assets"
SIM_COMMIT = "4fdb9c7e6fb7c701290f4dc18377d07c1681724f"
MAP_COMMIT = "b95c4eff766f6367d66b310ea20cd2c9563712c0"
TRAIN = ("Spielberg", "Monza", "Budapest", "Austin")
VALID = ("Catalunya",)
TEST = ("Melbourne", "Sakhir")
# TEST is the historical comparison pair, already used during controller calibration.
FINAL_TRACKS = ("Silverstone", "Spa")
DT, CONTROL_REPEAT = 0.01, 8
EVAL_CASES = 10
BEAMS = np.linspace(0, 1079, 54, dtype=np.int32)
ANGLES = -135 + 270 * BEAMS / 1079
STRAIGHT_BEAMS = np.abs(ANGLES) <= 10
GUIDANCE_BEAMS = np.abs(ANGLES) <= 35
GUIDANCE_SINES = np.sin(np.radians(ANGLES[GUIDANCE_BEAMS]))
PATCH_FORWARD, PATCH_LEFT = (axis.ravel() for axis in np.meshgrid(
    np.linspace(-1., 15., 64, endpoint=False) + 0.125, np.linspace(-4., 4., 64, endpoint=False) + 0.0625, indexing="ij"))
FRAME_SIZE = len(BEAMS) + 1
WINDOW = math.ceil(3 / (DT * CONTROL_REPEAT))
GRACE = math.ceil(2 / (DT * CONTROL_REPEAT))


@lru_cache(maxsize=1)
def scan_map_cache_version():
    from f110_gym.envs import laser_models
    source = Path(laser_models.__file__).read_bytes()
    versions = "/".join(version(package) for package in ("numpy", "scipy", "Pillow"))
    return sha256(source + versions.encode()).hexdigest()


def scan_map_cache_path(map_path):
    cache_dir = os.environ.get("F1TENTH_SCAN_MAP_CACHE")
    if not cache_dir:
        return None
    signature = sha256(scan_map_cache_version().encode())
    for source in (map_path, map_path.with_suffix(".png")):
        signature.update(source.read_bytes())
    return Path(cache_dir) / f"{map_path.stem}-{signature.hexdigest()}.npz"


def restore_scan_map(scanner, path):
    try:
        with np.load(path, allow_pickle=False) as data:
            occupancy, distances = data["map_img"], data["dt"]
            origin, resolution = data["origin"].tolist(), float(data["resolution"].item())
        if (occupancy.ndim != 2 or distances.shape != occupancy.shape
                or occupancy.dtype != np.float64 or distances.dtype != np.float64
                or len(origin) != 3 or not math.isfinite(resolution) or resolution <= 0):
            return False
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return False
    scanner.map_img, scanner.dt = occupancy, distances
    scanner.map_height, scanner.map_width = occupancy.shape
    scanner.map_resolution, scanner.origin = resolution, origin
    scanner.orig_x, scanner.orig_y = origin[:2]
    scanner.orig_s, scanner.orig_c = np.sin(origin[2]), np.cos(origin[2])
    return True


def store_scan_map(scanner, path):
    temporary = path.with_name(f"{path.stem}-{uuid4().hex}.npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(temporary, map_img=scanner.map_img, dt=scanner.dt,
                 origin=scanner.origin, resolution=scanner.map_resolution)
        temporary.replace(path)
    except OSError:
        # The simulator can continue with the freshly computed map.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
PARAMS = dict(mu=1.0489, C_Sf=4.718, C_Sr=5.4562, lf=0.15875, lr=0.17145,
              h=0.074, m=3.74, I=0.04712, s_min=-0.4189, s_max=0.4189,
              sv_min=-3.2, sv_max=3.2, v_switch=7.319, a_max=9.51,
              v_min=-5.0, v_max=20.0, width=0.31, length=0.58)


def prepare_assets(track):
    sim = f"https://raw.githubusercontent.com/f1tenth/f1tenth_gym/{SIM_COMMIT}/"
    maps = f"https://raw.githubusercontent.com/f1tenth/f1tenth_racetracks/{MAP_COMMIT}/"
    files = {"SIMULATOR_LICENSE": sim + "LICENSE", "MAP_LICENSE": maps + "LICENSE"}
    for module in ("base_classes", "collision_models", "dynamic_models", "laser_models"):
        name = f"gym/f110_gym/envs/{module}.py"
        files[name] = sim + name
    for suffix in ("_map.png", "_map.yaml", "_centerline.csv"):
        name = track + suffix
        directory = "Mexico%20City" if track == "MexicoCity" else track
        files[name] = maps + directory + "/" + name
    for name, url in files.items():
        dest = ASSETS / name
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + "." + uuid4().hex + ".part")
        try:
            with urlopen(url, timeout=25) as response:
                part.write_bytes(response.read())
            part.replace(dest)
        finally:
            part.unlink(missing_ok=True)
    gym_path = str(ASSETS / "gym")
    if gym_path not in sys.path:
        sys.path.insert(0, gym_path)


class TrackEnv(gym.Env):
    scanners = {}
    race_laps = 1
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def __init__(self, seed, tracks, weights, frames=1, speed_cap=20.0, stall_penalty=0.0,
                 straight_boost=0.0, narrow_corridor=False, corridor_assist=False, assist_gain=1.0,
                 adaptive_throttle=False, map_pace=0.0, map_observation=False, straight_cruise=13.0,
                 residual_mode="legacy", final_test=False):
        super().__init__()
        if set(tracks).intersection(FINAL_TRACKS) and not final_test:
            raise ValueError("Reserved track: use the frozen final-test protocol.")
        self.weights = weights
        self.speed_cap = speed_cap
        self.stall_penalty = stall_penalty
        self.straight_boost = straight_boost
        self.forward_beams = np.abs(ANGLES) <= 5 if narrow_corridor else STRAIGHT_BEAMS
        self.corridor_assist = corridor_assist
        self.assist_gain = assist_gain
        self.adaptive_throttle = adaptive_throttle
        self.map_pace = map_pace
        self.residual_mode = residual_mode
        self.vary_training_starts = False
        self.corner_start_fraction = 0.0
        if residual_mode == "direct" and (map_pace or map_observation or straight_boost or
                                          adaptive_throttle or corridor_assist or straight_cruise != 13.0):
            raise ValueError("Direct PPO uses the occupancy image only. Disable planner and driving assists.")
        if residual_mode in ("wide", "off") and not map_pace:
            raise ValueError("Residual modes require a mapped controller.")
        if straight_cruise > 13 and not map_pace:
            raise ValueError("Increasing straight cruise requires a map-based controller (--map-pace).")
        self.straight_cruise = straight_cruise
        self.map_observation = map_observation
        self.profile_track = None
        self.frames = deque(maxlen=frames)
        self.history = deque(maxlen=WINDOW + 1)
        extra = 16 * 16 + 1 if residual_mode == "direct" else 4 * map_observation
        self.observation_space = gym.spaces.Box(0, 1, shape=(FRAME_SIZE * frames + extra,), dtype=np.float32)
        self.track = None
        self.reverse_probability = 0.
        self.reverse_direction = False
        self.direction_starts = {"forward": 0, "reverse": 0}
        self.order = []
        self.exposure = {t: dict(starts=0, steps=0, collisions=0, stalls=0, finishes=0) for t in tracks}
        self.track_curvature_p95 = {}
        for track in tracks:
            prepare_assets(track)
            self.load_geometry(track)
            self.track_curvature_p95[track] = float(np.quantile(self.curvature, 0.95))
        ranked = sorted(tracks, key=self.track_curvature_p95.get)
        self.groups = [g.tolist() for g in np.array_split(ranked, min(2, len(ranked)))]
        from f110_gym.envs.base_classes import Simulator
        self.sim = Simulator(PARAMS.copy(), num_agents=1, seed=seed, time_step=DT)

    def load_geometry(self, track):
        points = np.loadtxt(ASSETS / f"{track}_centerline.csv", delimiter=",")[:, :2]
        if np.linalg.norm(points[0] - points[-1]) < 1e-6:
            points = points[:-1]
        if self.reverse_direction:
            points = points[::-1].copy()
        self.points = points
        self.vec = np.roll(points, -1, axis=0) - points
        self.lens = np.linalg.norm(self.vec, axis=1)
        self.arc_index = np.r_[0.0, np.cumsum(self.lens)]
        self.length = float(self.arc_index[-1])
        gap = max(1, round(1 / self.lens.mean()))
        behind = points - np.roll(points, gap, axis=0)
        ahead = np.roll(points, -gap, axis=0) - points
        cross = behind[:, 0] * ahead[:, 1] - behind[:, 1] * ahead[:, 0]
        self.curvature = np.abs(np.arctan2(cross, (behind * ahead).sum(axis=1))) / (gap * self.lens.mean())

    @property
    def finish_distance(self):
        return self.race_laps * self.length

    def activate_map(self):
        from f110_gym.envs.base_classes import RaceCar
        if self.track not in self.scanners:
            scanner = copy(RaceCar.scan_simulator)
            RaceCar.scan_simulator = scanner
            map_path = ASSETS / f"{self.track}_map.yaml"
            cache = scan_map_cache_path(map_path)
            if cache is None or not restore_scan_map(scanner, cache):
                self.sim.set_map(str(map_path), ".png")
                if cache is not None:
                    store_scan_map(scanner, cache)
            self.scanners[self.track] = scanner
        RaceCar.scan_simulator = self.scanners[self.track]
        if self.map_pace and self.residual_mode != "direct" and self.profile_track != self.track:
            scanner = RaceCar.scan_simulator
            x, y = (self.points - scanner.origin[:2]).T
            cols = np.floor((x * scanner.orig_c + y * scanner.orig_s) / scanner.map_resolution).astype(int)
            rows = np.floor((-x * scanner.orig_s + y * scanner.orig_c) / scanner.map_resolution).astype(int)
            if np.any((rows < 0) | (cols < 0) | (rows >= scanner.map_height) | (cols >= scanner.map_width)):
                raise ValueError(f"Centerline outside occupancy map: {self.track}")
            wall_distance = scanner.dt[rows, cols]
            lateral = self.map_pace * np.clip(wall_distance / 1.2, 0.55, 1.0)
            speed_sq = lateral / np.maximum(self.curvature, 0.015)
            for _ in range(2):  # Brake before corners, including corners across the lap seam.
                for i in reversed(range(len(speed_sq))):
                    speed_sq[i] = min(speed_sq[i], speed_sq[(i + 1) % len(speed_sq)] + 9.0 * self.lens[i])
            self.uncapped_profile = np.sqrt(speed_sq)
            self.profile = np.minimum(self.speed_cap, self.uncapped_profile)
            self.profile_track = self.track

    def ahead_segment(self, distance):
        arc = (self.arc + distance) % self.length
        i = int(np.searchsorted(self.arc_index, arc, side="right") - 1)
        return i, (arc - self.arc_index[i]) / self.lens[i]

    def map_control(self, steer, throttle, *, record=True, grip=1.):
        speed = max(0.0, float(self.raw["linear_vels_x"][0]))
        i, frac = self.ahead_segment(0.45 + 0.19 * speed)
        xy = np.array([self.raw["poses_x"][0], self.raw["poses_y"][0]])
        dx, dy = self.points[i] + frac * self.vec[i] - xy
        yaw = self.raw["poses_theta"][0]
        lateral = dy * math.cos(yaw) - dx * math.sin(yaw)
        curvature = 2 * lateral / max(dx * dx + dy * dy, 1e-6)
        pursuit = math.atan((PARAMS["lf"] + PARAMS["lr"]) * curvature)
        yaw_error = speed * curvature - self.raw["ang_vels_z"][0]
        if self.residual_mode == "wide":
            steer_delta = 0.04 * steer
            speed_factor = 1.0 + (0.30 if throttle < 0 else 0.12) * throttle
        elif self.residual_mode == "off":
            steer_delta, speed_factor = 0.0, 1.0
        else:
            steer_delta, speed_factor = 0.002 * steer, 0.99 + 0.01 * throttle
        if record:
            self.steer_delta_sum += abs(float(steer_delta))
            self.speed_factor_sum += float(speed_factor)
        steering = np.clip(pursuit + 0.035 * yaw_error + steer_delta, PARAMS["s_min"], PARAMS["s_max"])
        i, _ = self.ahead_segment(0.10 * speed)
        cruise = 13.0
        if self.straight_cruise > cruise:
            # Reserve extra speed for straight, visible road while tracking the centerline.
            road = max(0.0, 1.0 - self.curvature[self.segment] / 0.03)
            clearance = float(self.frames[-1][:-1][STRAIGHT_BEAMS].min()) * 12
            visible = np.clip((clearance - 5.0) / 5.0, 0.0, 1.0)
            aligned = max(0.0, 1.0 - abs(steering) / 0.07)
            cruise += (self.straight_cruise - cruise) * road * visible * aligned
        # Scaling v² scales both the curve speed limits and the braking budget.
        profile_speed = self.uncapped_profile[i] * math.sqrt(grip)
        target = min(cruise, self.speed_cap, profile_speed) * speed_factor
        return float(steering), float(min(target, speed + 1.5, self.speed_cap))

    def observation(self):
        scan = np.clip(np.asarray(self.raw["scans"][0])[BEAMS], 0, 12) / 12
        speed = np.clip(self.raw["linear_vels_x"][0] / PARAMS["v_max"], 0, 1)
        frame = np.r_[scan, speed].astype(np.float32)
        self.frames.append(frame)
        while len(self.frames) < self.frames.maxlen:
            self.frames.append(frame)
        obs = np.concatenate(self.frames)
        if self.residual_mode == "direct":
            # Sample occupancy pixels in the vehicle frame and average-pool the crop.
            # Neither centerline geometry nor planned speeds enter this observation.
            scanner = self.scanners[self.track]
            yaw = self.raw["poses_theta"][0] - scanner.origin[2]
            c, s = math.cos(yaw), math.sin(yaw)
            x = self.raw["poses_x"][0] - scanner.origin[0]
            y = self.raw["poses_y"][0] - scanner.origin[1]
            col = (x * scanner.orig_c + y * scanner.orig_s + c * PATCH_FORWARD - s * PATCH_LEFT) / scanner.map_resolution
            row = (-x * scanner.orig_s + y * scanner.orig_c + s * PATCH_FORWARD + c * PATCH_LEFT) / scanner.map_resolution
            col, row = np.floor(col).astype(int), np.floor(row).astype(int)
            inside = (row >= 0) & (row < scanner.map_height) & (col >= 0) & (col < scanner.map_width)
            patch = np.zeros(len(row), dtype=np.float32)
            patch[inside] = scanner.map_img[row[inside], col[inside]] / 255.
            yaw_rate = np.clip(self.raw["ang_vels_z"][0] / 6, -1, 1)
            pixels = patch.reshape(16, 4, 16, 4).mean(axis=(1, 3)).ravel()
            obs = np.concatenate((obs, pixels, np.array([0.5 + 0.5 * yaw_rate], dtype=np.float32)))
        elif self.map_observation:
            preview = [self.profile[self.ahead_segment(d)[0]] / self.speed_cap for d in (0, 3, 8, 16)]
            obs = np.concatenate((obs, np.asarray(preview, dtype=np.float32)))
        return obs

    def project(self, pos):
        idx = (self.segment + np.arange(-8, 9)) % len(self.points)
        a, v, length = self.points[idx], self.vec[idx], self.lens[idx]
        frac = np.clip(np.einsum("ij,ij->i", pos - a, v) / length**2, 0, 1)
        err = a + frac[:, None] * v - pos
        i = np.argmin(np.einsum("ij,ij->i", err, err))
        self.segment = idx[i]
        return float(self.arc_index[self.segment] + frac[i] * length[i])

    def next_track(self):
        if not self.order:
            self.order = self.np_random.permutation(len(self.groups)).tolist()
        return str(self.np_random.choice(self.groups[self.order.pop()]))

    def training_index(self):
        i = int(self.np_random.integers((len(self.points) + 3) // 4) * 4)
        if self.corner_start_fraction and self.np_random.random() < self.corner_start_fraction:
            corners = np.flatnonzero(self.curvature >= self.track_curvature_p95[self.track])
            bend = self.np_random.choice(corners)
            lead_in = (self.arc_index[bend] - self.np_random.uniform(3., 15.)) % self.length
            i = int(np.searchsorted(self.arc_index, lead_in, side="right") - 1)
        return i

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if seed is not None:
            self.order.clear()
        track = self.next_track()
        reverse = (bool(options["reverse_direction"]) if "reverse_direction" in options else
                   bool(self.reverse_probability and self.np_random.random() < self.reverse_probability))
        if track != self.track or reverse != self.reverse_direction:
            self.reverse_direction = reverse
            self.load_geometry(track)
            self.track = track
            self.profile_track = None
        self.max_steps = math.ceil(2 * self.finish_distance / (DT * CONTROL_REPEAT))
        self.activate_map()
        if "index" in options:
            i = options["index"]
        else:
            i = self.training_index()
            if self.vary_training_starts:
                options = dict(options, initial_speed_mps=self.np_random.uniform(0, 4),
                               yaw_offset=self.np_random.uniform(-math.radians(8), math.radians(8)))
        yaw = math.atan2(self.vec[i, 1], self.vec[i, 0]) + options.get("yaw_offset", 0)
        self.sim.reset(np.array([[*self.points[i], yaw]]))
        if seed is not None:
            self.sim.agents[0].scan_rng = np.random.default_rng(seed)
        start_speed = float(options.get("initial_speed_mps", 0.0))
        self.sim.agents[0].state[3] = start_speed
        self.previous_control = (0., start_speed)
        self.raw = self.sim.step(np.array([self.previous_control]))
        if self.raw["collisions"][0]:
            raise RuntimeError(f"Collision at spawn {track}/{i}")
        self.segment = i
        self.arc = self.project(np.array([self.raw["poses_x"][0], self.raw["poses_y"][0]]))
        self.steps = 0
        self.peak_speed = 0.0
        self.peak_target_speed = 0.0
        self.boosted_steps = 0
        self.straight_speed_sum = 0.0
        self.straight_steps = 0
        self.steer_delta_sum = self.speed_factor_sum = 0.0
        self.corner_speed_sum = 0.0
        self.progress = self.simulated_seconds = 0.0
        self.peak_pose = self.pose_row()
        self.history.clear()
        self.history.append(0.0)
        self.frames.clear()
        self.exposure[track]["starts"] += 1
        self.direction_starts["reverse" if reverse else "forward"] += 1
        return self.observation(), {}

    def command(self, action):
        steer, throttle = np.clip(action, -1, 1)
        steering = float(steer * PARAMS["s_max"])
        target = float((1 + throttle) * self.speed_cap / 2)
        if self.corridor_assist and not self.map_pace and self.residual_mode != "direct":
            ranges = self.frames[-1][:-1]
            clearance = float(ranges[self.forward_beams].min()) * 12
            blend = self.assist_gain * min(0.9, max(0.0, (clearance - 4.0) / 4.0))
            if blend > 0:
                weights = ranges[GUIDANCE_BEAMS] ** 4
                heading_sine = float(np.dot(weights, GUIDANCE_SINES) / weights.sum())
                wheelbase = PARAMS["lf"] + PARAMS["lr"]
                guidance = math.atan(2 * wheelbase * heading_sine / 2.0)
                steering += blend * (guidance - steering)
        if self.adaptive_throttle and not self.map_pace and self.residual_mode != "direct":
            clearance = float(self.frames[-1][:-1][self.forward_beams].min()) * 12
            turn = abs(steering) / PARAMS["s_max"]
            fraction = (1.0 + float(throttle)) / 2.0
            low_speed_gain = min(8.0, self.speed_cap)
            reserve = max(0.0, (fraction - 0.5) / 0.5) ** 2
            open_space = min(1.0, max(0.0, (clearance - 4.0) / 4.0))
            target = low_speed_gain * fraction + (self.speed_cap - low_speed_gain) * reserve * open_space * (1.0 - turn)
        if self.straight_boost and not self.map_pace and self.residual_mode != "direct" and abs(steering) < 0.14:
            clearance = float(self.frames[-1][:-1][self.forward_beams].min()) * 12
            clearance_factor = min(1.0, max(0.0, (clearance - 4.0) / 3.0))
            steering_factor = 1.0 - abs(steering) / 0.14
            boosted_target = min(self.speed_cap, target + self.straight_boost * clearance_factor * steering_factor)
            self.boosted_steps += int(boosted_target > target)
            target = boosted_target
        if self.map_pace and self.residual_mode != "direct":
            steering, target = self.map_control(steer, throttle)
        return steering, target

    def step(self, action):
        straight = self.curvature[self.segment] < 0.03
        if straight:
            self.straight_speed_sum += float(self.raw["linear_vels_x"][0])
            self.straight_steps += 1
        else:
            self.corner_speed_sum += float(self.raw["linear_vels_x"][0])
        steering, target = self.command(action)
        self.previous_control = (steering, target)
        self.peak_target_speed = max(self.peak_target_speed, target)
        control = np.array([[steering, target]])
        start = self.simulated_seconds
        for _ in range(CONTROL_REPEAT):
            self.raw = self.sim.step(control)
            self.simulated_seconds += DT
            speed = float(self.raw["linear_vels_x"][0])
            if speed > self.peak_speed:
                self.peak_speed = speed
                self.peak_pose = self.pose_row()
            collision = bool(self.raw["collisions"][0])
            if collision:
                break
        xy = np.array([self.raw["poses_x"][0], self.raw["poses_y"][0]])
        arc = self.project(xy)
        delta = (arc - self.arc + self.length / 2) % self.length - self.length / 2
        self.arc = arc
        self.progress += delta
        self.steps += 1
        self.history.append(self.progress)
        finished = self.progress >= self.finish_distance and not collision
        stalled = (self.stall_penalty > 0 and self.steps >= GRACE + WINDOW
                   and self.progress - self.history[0] < 0.5 and not (finished or collision))
        terminal = bool(finished or collision or stalled)
        expired = self.steps >= self.max_steps and not terminal
        w = self.weights
        reward = (w["progress"] * delta + w["finish"] * finished - w["collision"] * collision
                  - self.stall_penalty * stalled - w.get("timeout", 0.0) * expired
                  - w["time"] * (self.simulated_seconds - start))
        if w.get("wall_cost", 0):
            clearance = np.min(np.asarray(self.raw["scans"][0])[BEAMS])
            reward -= w["wall_cost"] * max(0., 1. - clearance / .65) * (self.simulated_seconds - start)
        if straight and not (collision or stalled or expired):
            reward += w.get("straight_pace", 0.0) * delta * max(0.0, speed) / self.speed_cap
        counts = self.exposure[self.track]
        counts["steps"] += 1
        counts["collisions"] += int(collision)
        counts["finishes"] += int(finished)
        counts["stalls"] += int(stalled)
        info = dict(progress_m=self.progress, collision=collision, finished=finished, stalled=stalled,
                    expired=expired, control_steps=self.steps, steering_rad=steering, target_speed_mps=target)
        return self.observation(), reward, terminal, expired, info

    def pose_row(self):
        return (self.simulated_seconds, self.raw["poses_x"][0], self.raw["poses_y"][0],
                self.raw["poses_theta"][0], self.raw["linear_vels_x"][0])

def save_trace(folder, track, case, result, env, path, scans, curves, commands):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    prefix = folder / f"{track}_{case}"
    path = np.asarray(path + [env.pose_row()])
    scans = np.asarray(scans)
    steering, targets = np.asarray(commands).T
    np.savez_compressed(prefix.with_suffix(".npz"), path=path, curvature=curves, lidar_m=scans,
                        peak_pose=env.peak_pose,
                        lidar_angles_deg=ANGLES, final_curvature=env.curvature[env.segment],
                        track_curvature_p95=env.track_curvature_p95[track],
                        steering_rad=steering, target_speed_mps=targets, result=result)
    front = scans[:, np.abs(ANGLES) <= 30].min(axis=1)
    right = scans[:, ANGLES < -30].min(axis=1)
    left = scans[:, ANGLES > 30].min(axis=1)
    with prefix.with_name(prefix.name + "_last2s.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["start_s", "end_s", "speed_before_mps", "speed_after_mps", "target_speed_mps",
                      "steering_rad", "front_min_m", "left_min_m", "right_min_m", "curvature_per_m", "result"])
        for i in np.flatnonzero(path[1:, 0] > path[-1, 0] - 2):
            out.writerow([path[i, 0], path[i+1, 0], path[i, 4], path[i+1, 4], targets[i], steering[i],
                          front[i], left[i], right[i], curves[i], result if i == len(scans)-1 else ""])
    fig, (ax, lidar) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    ax.plot(*env.points.T, color=".8")
    dots = ax.scatter(path[:-1, 1], path[:-1, 2], c=curves, s=8)
    ax.scatter(*path[-1, 1:3], color="red", marker="x", label=result)
    ax.set_aspect("equal")
    ax.legend()
    fig.colorbar(dots, ax=ax, label="Curvature (1/m)")
    heat = lidar.imshow(scans.T, origin="lower", aspect="auto", vmin=0, vmax=12,
                        extent=[0, path[-1, 0], -135, 135])
    lidar.set(xlabel="Time (s)", ylabel="Angle (deg)")
    fig.colorbar(heat, ax=lidar, label="Distance (m)")
    fig.suptitle(f"{track} | case {case} | {result}")
    fig.savefig(prefix.with_suffix(".png"), dpi=140)
    plt.close(fig)


def evaluate(model, tracks, weights, cases, folder=None, trace_all=False, case_indices=None,
             varied_starts=False, **settings):
    rows = []
    for track in tracks:
        env = TrackEnv(110, [track], weights, **settings)
        for case in range(cases) if case_indices is None else case_indices:
            trace_folder = folder if trace_all or case == 0 else None
            opts = dict(index=case * len(env.points) // cases, yaw_offset=(-1)**case * 0.025)
            if varied_starts:
                opts.update(yaw_offset=math.radians((-8, -4, 0, 4, 8)[case % 5]),
                            initial_speed_mps=(case // 5 + 2 * case) % 5)
            obs, _ = env.reset(seed=110 + case, options=opts)
            path, scans, curves, commands = [], [], [], []
            while True:
                if trace_folder:
                    path.append(env.pose_row())
                    scans.append(env.frames[-1][:-1] * 12)
                    curves.append(env.curvature[env.segment])
                if env.residual_mode == "off":
                    action = (0.0, 0.0)
                else:
                    action, _ = model.predict(obs, deterministic=True)
                obs, _, terminal, expired, info = env.step(action)
                if trace_folder:
                    commands.append((info["steering_rad"], info["target_speed_mps"]))
                if terminal or expired:
                    break
            if info["collision"]:
                result = "collision"
            elif info["finished"]:
                result = "finish"
            elif info["stalled"]:
                result = "stalled"
            else:
                result = "timeout"
            rows.append(dict(track=track, case=case, result=result, seconds=env.simulated_seconds,
                             start_index=opts["index"], yaw_offset_rad=opts["yaw_offset"],
                             initial_speed_mps=opts.get("initial_speed_mps", 0.0),
                             progress=env.progress / env.length, peak_speed_mps=env.peak_speed,
                             peak_target_speed_mps=env.peak_target_speed,
                             boosted_control_fraction=env.boosted_steps / env.steps,
                             mean_requested_abs_steer_delta_rad=env.steer_delta_sum / env.steps if env.map_pace and env.residual_mode != "direct" else None,
                             mean_requested_speed_factor=env.speed_factor_sum / env.steps if env.map_pace and env.residual_mode != "direct" else None,
                             corner_mean_mps=(env.corner_speed_sum / (env.steps - env.straight_steps)
                                              if env.steps > env.straight_steps else None),
                             straight_mean_mps=(env.straight_speed_sum / env.straight_steps
                                                if env.straight_steps else None)))
            if trace_folder:
                save_trace(trace_folder, track, case, result, env, path, scans, curves, commands)
    return rows


def metrics(rows):
    laps = [r["seconds"] for r in rows if r["result"] == "finish"]
    straight_speeds = [r["straight_mean_mps"] for r in rows
                       if r["result"] == "finish" and r.get("straight_mean_mps") is not None]
    corner_speeds = [r["corner_mean_mps"] for r in rows
                     if r["result"] == "finish" and r.get("corner_mean_mps") is not None]
    return dict(completion_rate=len(laps) / len(rows), mean_lap_s=float(np.mean(laps)) if laps else None,
                mean_finish_corner_mps=float(np.mean(corner_speeds)) if corner_speeds else None,
                within_60s=sum(s <= 60.0 + 1e-8 for s in laps),
                mean_finish_straight_mps=float(np.mean(straight_speeds)) if straight_speeds else None,
                peak_finish_speed_mps=max((r["peak_speed_mps"] for r in rows
                                           if r["result"] == "finish" and "peak_speed_mps" in r), default=None),
                peak_target_speed_mps=max((r["peak_target_speed_mps"] for r in rows
                                           if "peak_target_speed_mps" in r), default=None),
                collisions=sum(r["result"] == "collision" for r in rows),
                stalls=sum(r["result"] == "stalled" for r in rows),
                timeouts=sum(r["result"] == "timeout" for r in rows),
                mean_progress=float(np.mean([np.clip(r["progress"], 0, 1) for r in rows])))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_settings(config):
    weights = config["weights"]
    return dict(frames=config.get("frames", 1),
                speed_cap=config.get("speed_cap", weights.get("speed_cap", 20)),
                stall_penalty=config.get("stall_penalty", weights.get("stall_penalty", 0)),
                straight_boost=config.get("straight_boost", 0.0),
                narrow_corridor=config.get("narrow_corridor", False),
                corridor_assist=config.get("corridor_assist", False), assist_gain=config.get("assist_gain", 1.0),
                adaptive_throttle=config.get("adaptive_throttle", False),
                map_pace=config.get("map_pace", 0.0), map_observation=config.get("map_observation", False),
                straight_cruise=config.get("straight_cruise", 13.0), residual_mode=config.get("residual_mode", "legacy"))


def validation_rank(summary):
    return (summary["completion_rate"], -(summary["mean_lap_s"] or math.inf), summary["mean_progress"])


def train(args, output):
    source = args.resume_from
    if source:
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        tracks = config["training"]
        settings = run_settings(config)
        weights = config["weights"].copy()
        weights["time"] = args.time if args.time is not None else max(1.0, 2 * weights["time"])
        cases = args.cases
    else:
        tracks = TRAIN[:1] if args.mode == "single" else TRAIN
        settings = dict(frames=args.frames, speed_cap=8.0, stall_penalty=20.0)
        weights = dict(progress=1.0, finish=50.0, collision=20.0, time=0.1)
        cases = args.cases
    for key in ("progress", "finish", "collision", "time", "timeout", "straight_pace", "wall_cost"):
        value = getattr(args, key)
        if value is not None:
            weights[key] = value
    baseline_settings = settings.copy()
    if args.residual_mode:
        if source and (args.residual_mode == "direct") != (settings["residual_mode"] == "direct"):
            raise ValueError("Direct control changes observation and action semantics. Train a new direct model first.")
        settings["residual_mode"] = args.residual_mode
        baseline_settings["residual_mode"] = args.residual_mode
    if settings.get("residual_mode") == "off":
        raise ValueError("Training needs an active residual policy; select --residual-mode wide or legacy.")
    if args.map_pace is not None:
        settings.update(map_pace=args.map_pace, map_observation=settings.get("map_observation", not source))
    if args.straight_cruise is not None:
        settings["straight_cruise"] = args.straight_cruise
    if args.speed_cap is not None:
        settings["speed_cap"] = args.speed_cap
    if args.stall_penalty is not None:
        settings["stall_penalty"] = args.stall_penalty
    if args.straight_boost is not None:
        settings["straight_boost"] = args.straight_boost
    output.mkdir(parents=True, exist_ok=False)
    env = TrackEnv(args.seed, tracks, weights, **settings)
    env.vary_training_starts = args.vary_starts
    env.corner_start_fraction = args.corner_starts
    config = dict(training=tracks, validation=VALID, test=TEST, groups=env.groups, weights=weights,
                  track_curvature_p95=env.track_curvature_p95, lidar_beams=len(BEAMS),
                  lidar_fov_deg=float(ANGLES[-1] - ANGLES[0]),
                  seed=args.seed, steps=args.steps, cases=cases, note=args.note, training_varied_starts=args.vary_starts,
                  training_corner_start_fraction=args.corner_starts,
                  simulator=SIM_COMMIT, maps=MAP_COMMIT, rollout_steps=args.rollout_steps,
                  eval_every=args.eval_every, training_speed_cap=settings["speed_cap"],
                  training_stall_penalty=settings["stall_penalty"], learning_rate=args.learning_rate,
                  **baseline_settings)
    if source:
        config["resume_from"] = str(source.resolve())
    if env.residual_mode == "direct":
        config.update(map_input="egocentric_occupancy_pixels_16x16", historical_comparison=TEST,
                      reserved_final_test=FINAL_TRACKS)
    write_json(output / "config.json", config)
    history, best = [], None
    if source:
        overrides = {} if args.learning_rate is None else dict(learning_rate=args.learning_rate)
        model = PPO.load(source / "best.zip", env=env, device="cpu", seed=args.seed,
                         n_steps=args.rollout_steps, **overrides)
        if args.scan_features:
            from photo_policy import PhotoPolicy, ScanPhotoPolicy, transfer_photo_weights
            if type(model.policy) is not PhotoPolicy:
                raise ValueError("Scan-feature transfer expects an original photo PPO parent.")
            parent = model
            model = PPO(ScanPhotoPolicy, env, seed=args.seed, n_steps=args.rollout_steps,
                        batch_size=128, device="cpu", policy_kwargs=dict(parent.policy_kwargs, scan_scale=args.scan_scale,
                                                                         freeze_image_actor=args.freeze_image_actor),
                        learning_rate=parent.learning_rate)
            transfer_photo_weights(parent, model)
            config["scan_features_init"] = "zero; PPO updates only"
        baseline = metrics(evaluate(model, VALID, weights, cases, varied_starts=args.vary_starts, **baseline_settings))
        best = validation_rank(baseline)
        if args.residual_mode == "wide":
            # Select among fine-tuned checkpoints; keep the pre-training score for comparison.
            best = None
        model.save(output / "best.zip")
        history.append(dict(step=model.num_timesteps, speed_cap=baseline_settings["speed_cap"], **baseline))
        write_json(output / "validation.json", history)
        print(history[-1], flush=True)
    else:
        direct = env.residual_mode == "direct"
        from photo_policy import PhotoPolicy
        model = PPO(PhotoPolicy if direct else "MlpPolicy", env, seed=args.seed, n_steps=args.rollout_steps, batch_size=128, device="cpu",
                    learning_rate=args.learning_rate if args.learning_rate is not None else 3e-4,
                    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-3.4 if direct else 0.0))
        if direct:
            with torch.no_grad():
                model.policy.action_net.bias[1] = -0.55
                model.policy.log_std.copy_(torch.tensor([-1.8, -1.3]))
            initial = metrics(evaluate(model, VALID, weights, cases, varied_starts=args.vary_starts, **settings))
            history.append(dict(step=0, phase="untrained", **initial))
            write_json(output / "validation.json", history)
            print(history[-1], flush=True)
    end_step = model.num_timesteps + args.steps
    while model.num_timesteps < end_step:
        model.learn(min(args.eval_every, end_step - model.num_timesteps), reset_num_timesteps=False)
        try:
            rows = evaluate(model, VALID, weights, cases, varied_starts=args.vary_starts, **settings)
        finally:
            env.activate_map()
        m = metrics(rows)
        rank = validation_rank(m)
        if best is None or rank > best:
            model.save(output / "best.zip")
            config.update(settings)
            write_json(output / "config.json", config)
            best = rank
        history.append(dict(step=model.num_timesteps, speed_cap=settings["speed_cap"], **m))
        write_json(output / "validation.json", history)
        write_json(output / "training_exposure.json", env.exposure)
        print(history[-1], flush=True)


def track_metrics(rows):
    return {track: metrics([row for row in rows if row["track"] == track])
            for track in dict.fromkeys(row["track"] for row in rows)}


def evaluate_track(checkpoint, track, weights, cases, settings, folder=None, trace_all=False):
    torch.set_num_threads(1)
    model = PPO.load(checkpoint, device="cpu")
    return evaluate(model, [track], weights, cases, folder, trace_all=trace_all, **settings)


def evaluate_tracks(pool, checkpoint, model, tracks, weights, cases, settings, folder=None, trace_all=False):
    if pool is None:
        return evaluate(model, tracks, weights, cases, folder, trace_all=trace_all, **settings)
    futures = [pool.submit(evaluate_track, checkpoint, track, weights, cases, settings, folder, trace_all)
               for track in tracks]
    return [row for future in futures for row in future.result()]


def calibrate_speed(args, output):
    workers = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with workers as pool:
        return search_speed(args, output, pool)


def search_speed(args, output, pool):
    source = args.resume_from
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    settings = run_settings(config)
    weights = config["weights"]
    tracks = config["validation"] + config["training"]
    if args.all_tracks:
        tracks += config["test"]
    cases = args.cases
    baseline_cap = args.start_speed_cap if args.start_speed_cap is not None else settings["speed_cap"]
    settings["speed_cap"] = baseline_cap
    if args.residual_mode:
        if (args.residual_mode == "direct") != (settings["residual_mode"] == "direct"):
            raise ValueError("Direct control requires a trained direct-policy checkpoint.")
        settings["residual_mode"] = args.residual_mode
    if args.map_pace is not None:
        settings["map_pace"] = args.map_pace
    if args.straight_cruise is not None:
        settings["straight_cruise"] = args.straight_cruise
    if args.adaptive_throttle:
        settings["adaptive_throttle"] = True
    if args.narrow_corridor:
        settings["narrow_corridor"] = True
    if args.corridor_assist:
        settings["corridor_assist"] = True
    if args.assist_gain is not None:
        settings["assist_gain"] = args.assist_gain
    if args.straight_boost is not None:
        settings["straight_boost"] = args.straight_boost
    if args.speed_step is not None:
        if args.speed_limit < baseline_cap + args.speed_step - 1e-9:
            raise ValueError("speed limit must allow at least one step above the source speed cap")
        count = math.floor((args.speed_limit - baseline_cap) / args.speed_step + 1e-9)
        candidates = (round(baseline_cap + i * args.speed_step, 9) for i in range(1, count + 1))
    else:
        candidates = sorted(set(args.speed_candidates) - {baseline_cap})
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = source / "best.zip"
    model = PPO.load(checkpoint, device="cpu")
    baseline = None
    prior_calibration = source / "speed_calibration.json"
    baseline_rows = None
    if (not args.all_tracks and args.residual_mode is None and args.straight_cruise is None and args.map_pace is None and args.assist_gain is None and not (args.narrow_corridor or args.corridor_assist or args.adaptive_throttle)
            and args.straight_boost is None and cases == config["cases"]
            and prior_calibration.is_file()):
        for trial in json.loads(prior_calibration.read_text(encoding="utf-8")):
            if trial["speed_cap"] == baseline_cap and set(trial["tracks"]) == set(tracks):
                baseline = trial["tracks"]
                break
    if baseline is None:
        baseline_rows = evaluate_tracks(pool, checkpoint, model, tracks, weights, cases, settings)
        baseline = track_metrics(baseline_rows)
    completion_floor = {t: baseline[t]["completion_rate"] if args.min_completion is None
                        else args.min_completion for t in tracks}
    baseline_passed = all(baseline[t]["completion_rate"] >= completion_floor[t] for t in tracks)
    history = [dict(speed_cap=baseline_cap, tracks=baseline, keeps_completion=baseline_passed)]
    best_cap, best_time = baseline_cap, 0.0 if baseline_passed else math.inf
    best_rows = baseline_rows
    write_json(output / "speed_calibration.json", history)
    print(history[-1], flush=True)
    if args.speed_step is not None and not baseline_passed:
        raise SystemExit("Source speed cap is below the completion threshold; use a lower starting cap.")

    def record_trial(cap):
        rows = evaluate_tracks(pool, checkpoint, model, tracks, weights, cases, dict(settings, speed_cap=cap))
        candidate = track_metrics(rows)
        keeps_completion = all(candidate[t]["completion_rate"] >= completion_floor[t] for t in tracks)
        comparable = [t for t in tracks if baseline[t]["mean_lap_s"] is not None]
        change = None
        if keeps_completion:
            changes = [candidate[t]["mean_lap_s"] / baseline[t]["mean_lap_s"] - 1 for t in comparable]
            change = float(np.mean(changes)) if changes else 0.0
        history.append(dict(speed_cap=cap, tracks=candidate, keeps_completion=keeps_completion,
                            mean_relative_lap_change=change))
        write_json(output / "speed_calibration.json", history)
        print(history[-1], flush=True)
        return keeps_completion, change, rows

    last_passed_cap = baseline_cap
    for cap in candidates:
        keeps_completion, change, rows = record_trial(cap)
        if change is not None and change < best_time:
            best_cap, best_time, best_rows = cap, change, rows
        if args.speed_step is not None and not keeps_completion:
            if args.fallback_step is not None:
                fallback_cap = round(last_passed_cap + args.fallback_step, 9)
                _, change, rows = record_trial(fallback_cap)
                if change is not None and change < best_time:
                    best_cap, best_time, best_rows = fallback_cap, change, rows
            break
        last_passed_cap = cap
    if best_time == math.inf:
        raise SystemExit("No tested speed cap meets the completion threshold.")
    config.update(settings, speed_cap=best_cap, cases=cases, calibrated_from=str(source.resolve()),
                  baseline_speed_cap=baseline_cap, calibration_completion_floor=completion_floor,
                  calibration_tracks=tracks, speed_step=args.speed_step, fallback_step=args.fallback_step,
                  speed_limit=args.speed_limit)
    model.save(output / "best.zip")
    write_json(output / "config.json", config)
    print(f"Selected speed cap: {best_cap:g} m/s", flush=True)
    return best_rows if args.all_tracks else None


def save_evaluation(folder, split, rows):
    summary = track_metrics(rows)
    write_json(folder / f"{split}_episodes.json", rows)
    write_json(folder / f"{split}_metrics.json", summary)
    print(split, json.dumps(summary, indent=2), flush=True)


def evaluate_run(output, gifs=False, cases=None, workers=1, recorded_rows=None, gif_max_frames=240):
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    weights = config["weights"]
    settings = run_settings(config)
    checkpoint = output / "best.zip"
    folder = output / "evaluation"
    folder.mkdir(exist_ok=True)
    splits = ("training", "validation", "test")
    trace_each_test_case = settings["residual_mode"] != "direct"
    if recorded_rows is not None and not gifs:
        for split in splits:
            save_evaluation(folder, split, [row for row in recorded_rows if row["track"] in config[split]])
        return
    model = PPO.load(checkpoint, device="cpu") if workers == 1 else None
    tracks = config["training"] + config["validation"] + config["test"]
    cases = cases if cases is not None else config["cases"]
    trace_cases = 1 if recorded_rows is not None else cases
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with executor as pool:
        evaluated_rows = []
        if pool is not None:
            jobs = {track: pool.submit(evaluate_track, checkpoint, track, weights, trace_cases, settings,
                                       folder if gifs or track in config["test"] else None,
                                       trace_each_test_case and track in config["test"]) for track in tracks}
        for split in splits:
            if pool is None:
                rows = evaluate(model, config[split], weights, trace_cases,
                                folder if gifs or split == "test" else None,
                                trace_all=trace_each_test_case and split == "test", **settings)
            else:
                rows = [row for track in config[split] for row in jobs[track].result()]
            if recorded_rows is not None:
                rows = [row for row in recorded_rows if row["track"] in config[split]]
            evaluated_rows.extend(rows)
            save_evaluation(folder, split, rows)
        if gifs:
            from replay import render
            traces = [folder / f"{track}_0.npz" for track in tracks]
            fastest = max((r for r in evaluated_rows if r["result"] == "finish"),
                          key=lambda r: r["peak_speed_mps"], default=None)
            if fastest is not None and fastest["case"] != 0:
                track, case = fastest["track"], fastest["case"]
                trace = folder / f"{track}_{case}.npz"
                if recorded_rows is not None or track not in config["test"] or not trace_each_test_case:
                    if model is None:
                        model = PPO.load(checkpoint, device="cpu")
                    evaluate(model, [track], weights, cases, folder, trace_all=True,
                             case_indices=[case], **settings)
                traces.append(trace)
            if fastest is not None:
                peak_trace = folder / f"{fastest['track']}_{fastest['case']}.npz"
                with np.load(peak_trace) as data:
                    if not math.isclose(float(data["peak_pose"][4]), fastest["peak_speed_mps"], abs_tol=1e-6):
                        raise RuntimeError(f"Saved peak speed did not reproduce for {peak_trace.name}")
            if pool is None:
                for trace in traces:
                    render(trace, max_frames=gif_max_frames)
            else:
                for job in [pool.submit(render, trace, max_frames=gif_max_frames) for trace in traces]:
                    job.result()


def main():
    parser = argparse.ArgumentParser(description="F1TENTH PPO training and evaluation")
    parser.add_argument("stage", nargs="?", choices=["train", "calibrate", "evaluate", "run"], default="run")
    parser.add_argument("--mode", choices=["single", "multi"], default="multi")
    parser.add_argument("--frames", type=int, choices=[1, 4], default=4)
    parser.add_argument("--speed-cap", type=float, help="Training target-speed cap (default 8 m/s or source cap)")
    parser.add_argument("--straight-boost", type=float, help="Maximum extra target speed in open straight sections (m/s)")
    parser.add_argument("--narrow-corridor", action="store_true", help="Use the central +/-5 degree beams for forward clearance")
    parser.add_argument("--corridor-assist", action="store_true", help="Blend steering toward open forward space when clearance permits")
    parser.add_argument("--assist-gain", type=float, help="Scale the forward steering correction (0 to 1)")
    parser.add_argument("--adaptive-throttle", action="store_true", help="Adjust throttle response and braking to steering and LiDAR clearance")
    parser.add_argument("--stall-penalty", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--map-pace", type=float, help="Enable mapped braking and tracking with this lateral acceleration budget (m/s^2)")
    parser.add_argument("--residual-mode", choices=["legacy", "off", "wide", "direct"], help="Mapped control mode; direct lets PPO command both actuators")
    parser.add_argument("--straight-cruise", type=float, help="Maximum mapped cruise target on clear straights (13 to 20 m/s)")
    parser.add_argument("--steps", type=int, default=20480)
    parser.add_argument("--rollout-steps", type=int, choices=[1024, 2048, 4096, 6144], default=2048)
    parser.add_argument("--eval-every", type=int, help="Training steps between validations (default one rollout)")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--cases", type=int, default=EVAL_CASES)
    parser.add_argument("--note", default="")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Fine-tune the best model from an existing run")
    speed_search = parser.add_mutually_exclusive_group()
    speed_search.add_argument("--speed-candidates", nargs="+", type=float)
    speed_search.add_argument("--speed-step", type=float, help="Cap increment in m/s (default 1)")
    parser.add_argument("--speed-limit", type=float, help="Upper bound for --speed-step (default 20 m/s)")
    parser.add_argument("--min-completion", type=float, help="Minimum completion fraction per calibration track")
    parser.add_argument("--start-speed-cap", type=float, help="Starting cap for calibration in m/s")
    parser.add_argument("--fallback-step", type=float, help="Try this smaller increment after a failed speed step")
    parser.add_argument("--all-tracks", action="store_true", help="Include the test tracks in speed selection")
    parser.add_argument("--workers", type=int, default=1, help="Parallel track evaluations")
    parser.add_argument("--gifs", action="store_true", help="Render case 0 from every evaluated track")
    parser.add_argument("--time", type=float, help="Penalty per simulated second")
    parser.add_argument("--straight-pace", type=float, help="Reward speed-weighted forward progress on straights")
    parser.add_argument("--wall-cost", type=float, help="Near-wall cost per second, fading to zero at 0.65 m")
    parser.add_argument("--vary-starts", action="store_true", help="Train with varied yaw and speed; validate using paired varied starts")
    parser.add_argument("--corner-starts", type=float, default=0., help="Fraction of training resets placed upstream of a tight bend")
    parser.add_argument("--scan-features", action="store_true", help="Expand an existing direct photo policy with zero-initialized scan features")
    parser.add_argument("--scan-scale", type=float, default=1., help="Input scaling for newly added scan features")
    parser.add_argument("--freeze-image-actor", action="store_true", help="Preserve the pretrained image actor during scan-feature transfer")
    for key in ("progress", "finish", "collision", "timeout"):
        parser.add_argument("--" + key, type=float)
    args = parser.parse_args()
    if not 0 <= args.corner_starts <= 1 or (args.corner_starts and args.stage not in ("train", "run")):
        parser.error("--corner-starts requires training and a fraction in [0,1]")
    if args.freeze_image_actor and not args.scan_features:
        parser.error("--freeze-image-actor requires --scan-features")
    if not math.isfinite(args.scan_scale) or args.scan_scale <= 0 or (args.scan_scale != 1. and not args.scan_features):
        parser.error("--scan-scale must be positive and requires --scan-features")
    if args.scan_features and (args.stage not in ("train", "run") or not args.resume_from):
        parser.error("--scan-features requires training from an existing photo checkpoint")
    if args.residual_mode and (args.stage == "evaluate" or (args.residual_mode == "off" and args.stage != "calibrate")):
        parser.error("Use calibration for off mode; evaluate uses the saved residual mode.")
    if args.straight_cruise is not None and (args.stage == "evaluate" or not 13 <= args.straight_cruise <= 20):
        parser.error("--straight-cruise requires training or calibration and a value in [13,20]")
    if args.map_pace is not None and (args.stage == "evaluate" or not math.isfinite(args.map_pace) or args.map_pace <= 0):
        parser.error("--map-pace requires training or calibration and a positive finite value")
    if args.eval_every is None:
        args.eval_every = args.rollout_steps
    if args.stage in ("train", "run") and any(
            value < args.rollout_steps or value % args.rollout_steps for value in (args.steps, args.eval_every)):
        parser.error("--steps and --eval-every must be positive multiples of --rollout-steps")
    if args.cases < 1 or args.workers < 1:
        parser.error("cases and workers must be positive")
    for key in ("progress", "finish", "collision", "time", "timeout", "stall_penalty", "straight_pace", "wall_cost"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{key.replace('_', '-')} must be finite and nonnegative")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be finite and positive")
    if args.straight_boost is not None and (args.stage == "evaluate"
            or not 0 <= args.straight_boost <= PARAMS["v_max"]):
        parser.error("--straight-boost requires train, run or calibrate and a value in [0,20]")
    if (args.narrow_corridor or args.corridor_assist or args.adaptive_throttle) and args.stage != "calibrate":
        parser.error("corridor options require calibrate")
    if args.assist_gain is not None and (not args.corridor_assist or not 0 <= args.assist_gain <= 1):
        parser.error("--assist-gain requires --corridor-assist and a value in [0,1]")
    if args.resume_from and (args.stage == "evaluate" or not all(
            (args.resume_from / name).is_file() for name in ("config.json", "best.zip"))):
        parser.error("--resume-from requires train, calibrate or run and an existing run with config.json and best.zip")
    if args.stage == "calibrate" and (not args.resume_from or
            any(not 0 < cap <= PARAMS["v_max"] for cap in (args.speed_candidates or []))):
        parser.error("calibrate requires --resume-from and speed candidates in (0,20]")
    if args.stage == "calibrate" and args.speed_candidates is None:
        if args.speed_step is None:
            args.speed_step = 1.0
        if args.speed_limit is None:
            args.speed_limit = PARAMS["v_max"]
        if args.min_completion is None:
            args.min_completion = 0.90
    if args.speed_step is not None or args.speed_limit is not None:
        if (args.stage != "calibrate" or args.speed_candidates is not None
                or not 0 < args.speed_step <= args.speed_limit <= PARAMS["v_max"]):
            parser.error("--speed-step and --speed-limit require progressive calibration and values in (0,20]")
    if args.min_completion is not None and (args.stage != "calibrate" or not 0 < args.min_completion <= 1):
        parser.error("--min-completion requires calibrate and a fraction in (0,1]")
    if args.fallback_step is not None and (args.stage != "calibrate" or args.speed_step is None
            or not 0 < args.fallback_step < args.speed_step):
        parser.error("--fallback-step requires progressive calibration and must be smaller than --speed-step")
    if args.all_tracks and args.stage != "calibrate":
        parser.error("--all-tracks requires calibrate")
    if args.start_speed_cap is not None and (args.stage != "calibrate"
            or not 0 < args.start_speed_cap <= PARAMS["v_max"]):
        parser.error("--start-speed-cap requires calibrate and a value in (0,20]")
    if args.speed_cap is not None and not 0 < args.speed_cap <= PARAMS["v_max"]:
        parser.error("speed cap must be in (0,20]")
    if args.stage == "evaluate" and args.output is None:
        parser.error("evaluate requires --output pointing to an existing run")
    output = args.output or HERE / "runs" / datetime.now().strftime("ppo_%Y%m%d_%H%M%S_%f")
    torch.set_num_threads(1)
    print(f"Output: {output.resolve()}", flush=True)
    if args.stage in ("train", "run"):
        train(args, output)
    recorded_rows = calibrate_speed(args, output) if args.stage == "calibrate" else None
    if args.stage in ("calibrate", "evaluate", "run"):
        evaluate_run(output, gifs=args.gifs,
                     cases=args.cases, workers=args.workers, recorded_rows=recorded_rows)


if __name__ == "__main__":
    main()
