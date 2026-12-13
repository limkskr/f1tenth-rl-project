"""Whole-map F1TENTH experiment specified by the research guideline."""

import argparse
from copy import deepcopy
from enum import IntEnum
import hashlib
import itertools
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageOps
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn

import run_ppo as race


TRACK_SPLIT = {
    "straight_high_hairpin_low": (("Monza", "Shanghai", "Spielberg"), "Melbourne", "Spa", "Sakhir"),
    "straight_high_hairpin_high": (("Hockenheim", "MexicoCity", "YasMarina"), "Nuerburgring", "Sochi", "Montreal"),
    "straight_low_hairpin_low": (("IMS", "SaoPaulo", "Sepang"), "BrandsHatch", "Silverstone", None),
    "straight_low_hairpin_high": (("Austin", "MoscowRaceway", "Zandvoort"), "Oschersleben", "Budapest", "Catalunya"),
}
TRAIN = tuple(track for training, *_ in TRACK_SPLIT.values() for track in training)
VALID = tuple(validation for _, validation, _, _ in TRACK_SPLIT.values())
FINAL = tuple(test for _, _, test, _ in TRACK_SPLIT.values())
RESERVE = tuple(reserve for _, _, _, reserve in TRACK_SPLIT.values() if reserve is not None)
PREVIOUS_FINAL = tuple("Montreal" if track == "Sochi" else track for track in FINAL)
PREVIOUS_RESERVE = tuple("Sochi" if track == "Montreal" else track for track in RESERVE)
TRACK_TYPES = {track: track_type for track_type, (training, validation, test, reserve) in TRACK_SPLIT.items()
               for track in (*training, validation, test, reserve) if track is not None}
CASES = 10
SPEED_CAP = 20.0
WEAR_RATE = .004
LEGACY_WEAR_RATE = .015
CLIFF_WEAR_RATE = .006
IMAGE_SIZE = 64
MAP_FEATURE_SIZE = 32
MAP_POSE_CHANNELS = ("x_png", "y_png", "heading_cos", "heading_sin", "reverse")
ROAD_PREVIEW_METERS = (3., 8., 16.)
ROAD_GEOMETRY_SIZE = 3 * len(ROAD_PREVIEW_METERS) + 2
SIDE_BEAMS = tuple(int(np.argmin(np.abs(np.linspace(-135., 135., 1080) - angle))) for angle in (90., -90.))
WEIGHTS = dict(progress=1., finish=50., collision=30., time=.5)
SCENARIOS = ("basic", "yaw", "speed")
FINAL_SCENARIOS = ("basic",)
MODES = (0, 50, 100)
DYNAMICS_CHANNELS = ("yaw_rate", "prev_steer", "prev_speed")


class Phase(IntEnum):
    DEVELOPMENT = 0
    FINAL = 1
    RESERVE = 2
    PREVIOUS_FINAL = 3
    PREVIOUS_RESERVE = 4


PHASE_TRACKS = {Phase.DEVELOPMENT: TRAIN + VALID, Phase.FINAL: FINAL, Phase.RESERVE: RESERVE,
                Phase.PREVIOUS_FINAL: PREVIOUS_FINAL, Phase.PREVIOUS_RESERVE: PREVIOUS_RESERVE}


def test_phase(tracks, *, reserve=False):
    current, previous = ((Phase.RESERVE, Phase.PREVIOUS_RESERVE) if reserve else (Phase.FINAL, Phase.PREVIOUS_FINAL))
    requested = set(tracks)
    if requested.issubset(PHASE_TRACKS[current]):
        return current
    if requested.issubset(PHASE_TRACKS[previous]):
        return previous
    raise ValueError("The requested tracks do not match an experiment split.")


class GuidelineEnv(race.TrackEnv):
    def __init__(self, tracks, mode, seed, pace, phase=Phase.DEVELOPMENT, wear=False, stall_penalty=20.,
                 time_cost=WEIGHTS["time"], wear_rate=WEAR_RATE, speed_progress=0., straight_progress=0., frames=4,
                 observe_durability=None, laps=1, *, observe_dynamics=False, observe_start_xy=False,
                 speed_cap=SPEED_CAP, observe_map_features=False, observe_road_geometry=False,
                 observe_map_pose=False):
        allowed = PHASE_TRACKS[phase]
        if not set(tracks).issubset(allowed) or mode not in MODES:
            raise ValueError("Track or control mode is outside the protocol.")
        self.tracks = tracks
        self.mode = mode
        self.wear = wear
        self.observe_durability = wear if observe_durability is None else observe_durability
        self.observe_dynamics = observe_dynamics
        self.observe_start_xy = observe_start_xy
        self.observe_map_features = observe_map_features
        self.observe_map_pose = observe_map_pose or observe_map_features
        self.observe_road_geometry = observe_road_geometry
        self.map_size = MAP_FEATURE_SIZE if observe_map_features else IMAGE_SIZE
        self.wear_rate = wear_rate
        self.race_laps = laps
        self.speed_progress = speed_progress
        self.straight_progress = straight_progress
        self.images = {}
        super().__init__(seed, tracks, dict(WEIGHTS, time=time_cost), frames=frames, speed_cap=speed_cap,
                         stall_penalty=stall_penalty,
                         map_pace=pace if mode < 100 else 0, straight_cruise=20 if mode < 100 else 13,
                         residual_mode="off" if mode < 100 else "legacy",
                         final_test=phase != Phase.DEVELOPMENT)
        for counts in self.exposure.values():
            counts.update(timeouts=0, failure_progress=[])
        sensor_size = frames * race.FRAME_SIZE + int(self.observe_durability) + 2 * int(self.observe_start_xy)
        if self.observe_dynamics:
            sensor_size += len(DYNAMICS_CHANNELS)
        if self.observe_map_pose:
            sensor_size += len(MAP_POSE_CHANNELS)
        if self.observe_road_geometry:
            sensor_size += ROAD_GEOMETRY_SIZE
        map_shape = (1, self.map_size, self.map_size)
        self.observation_space = gym.spaces.Dict({
            "map": (gym.spaces.Box(0., 1., map_shape, np.float32) if observe_map_features
                    else gym.spaces.Box(0, 255, map_shape, np.uint8)),
            "sensors": gym.spaces.Box(0, 1, (sensor_size,), np.float32),
        })

    def next_track(self):
        if not self.order:
            self.order = self.np_random.permutation(self.tracks).tolist()
        return self.order.pop()

    def training_index(self):
        position = self.np_random.uniform(0., self.length)
        return int(np.searchsorted(self.arc_index, position, side="right") - 1)

    def reset(self, *, seed=None, options=None):
        options = options or {}
        self.durability = float(options.get("durability", 100.))
        self.lap_records = []
        self.lap_started_at = 0.
        self.lap_start_durability = self.durability
        self.min_clearance = math.inf
        self.corner_entries = []
        self.sector_times = {"straight": 0., "bend": 0., "hairpin": 0.}
        self.sector_progress = self.sector_times.copy()
        self.was_corner = False
        self.update_grip()
        return super().reset(seed=seed, options=options)

    def position_on_png(self):
        # Invert Gym's bottom-up raster, then match ImageOps.pad and np.rot90.
        scanner = self.scanners[self.track]
        x = self.raw["poses_x"][0] - scanner.origin[0]
        y = self.raw["poses_y"][0] - scanner.origin[1]
        w, h = scanner.map_width, scanner.map_height
        u = (x * scanner.orig_c + y * scanner.orig_s) / (w * scanner.map_resolution)
        v = 1. - (y * scanner.orig_c - x * scanner.orig_s) / (h * scanner.map_resolution)
        size = self.map_size
        scale = size / max(w, h)
        pw, ph = round(w * scale), round(h * scale)
        u = (round((size - pw) / 2) + pw * u) / size
        v = (round((size - ph) / 2) + ph * v) / size
        for _ in range(getattr(self, "map_turns", 0)):
            u, v = v, 1. - u
        return np.clip(np.array([u, v], dtype=np.float32), 0., 1.)

    def road_geometry(self):
        yaw = float(self.raw["poses_theta"][0])
        values = []
        for distance in ROAD_PREVIEW_METERS:
            segment, _ = self.ahead_segment(distance)
            dx, dy = self.vec[segment]
            relative_heading = math.atan2(dy, dx) - yaw
            values.extend(((1. + math.cos(relative_heading)) / 2.,
                           (1. + math.sin(relative_heading)) / 2.,
                           min(float(self.curvature[segment]), 1.)))
        scan = self.raw["scans"][0]
        offsets = self.sim.agents[0].side_distances
        values.extend(np.clip([(scan[i] - offsets[i]) / 12. for i in SIDE_BEAMS], 0., 1.))
        return np.asarray(values, dtype=np.float32)

    def observation(self):
        sensors = super().observation()
        if self.track not in self.images:
            with Image.open(race.ASSETS / f"{self.track}_map.png") as source:
                grayscale = source.convert("L")
                if self.observe_map_features:
                    grayscale = grayscale.point(lambda pixel: 255 if pixel > 128 else 0)
                image = ImageOps.pad(grayscale, (self.map_size, self.map_size),
                                     method=Image.Resampling.BOX, color=0)
                if self.observe_map_features:
                    self.images[self.track] = np.asarray(image, dtype=np.float32)[None] / 255.
                else:
                    self.images[self.track] = np.asarray(image, dtype=np.uint8)[None]
        if self.observe_dynamics:
            steer, speed = self.previous_control
            yaw_rate = float(self.raw["ang_vels_z"][0])
            dynamics = np.array([(1. + np.clip(yaw_rate / 6., -1., 1.)) / 2.,
                                 (1. + np.clip(steer / race.PARAMS["s_max"], -1., 1.)) / 2.,
                                 np.clip(speed / self.speed_cap, 0., 1.)], dtype=np.float32)
            sensors = np.concatenate((sensors, dynamics))
        if self.observe_start_xy:
            # Recovery starts can move the vehicle a second time before the first action.
            if self.steps == 0:
                self.start_xy = self.position_on_png()
            sensors = np.concatenate((sensors, self.start_xy))
        if self.observe_map_pose:
            scanner = self.scanners[self.track]
            yaw = self.raw["poses_theta"][0] - scanner.origin[2] + getattr(self, "map_turns", 0) * math.pi / 2
            heading = np.asarray(((1. + math.cos(yaw)) / 2., (1. + math.sin(yaw)) / 2.,
                                  self.reverse_direction), dtype=np.float32)
            sensors = np.concatenate((sensors, self.position_on_png(), heading))
        if self.observe_road_geometry:
            sensors = np.concatenate((sensors, self.road_geometry()))
        if self.observe_durability:
            sensors = np.append(sensors, np.float32(self.durability_feature()))
        return {"map": self.images[self.track], "sensors": sensors}

    def durability_feature(self):
        return self.durability / 100.

    def command(self, action):
        steer, throttle = np.clip(action, -1, 1)
        policy_cmd = np.array([steer * race.PARAMS["s_max"], (1 + throttle) * self.speed_cap / 2])
        map_cmd = np.array(self.map_control(0., 1.)) if self.mode < 100 else None
        fraction = self.mode / 100
        cmd = policy_cmd if map_cmd is None else (1 - fraction) * map_cmd + fraction * policy_cmd
        cmd = np.clip(cmd, [race.PARAMS["s_min"], 0.], [race.PARAMS["s_max"], self.speed_cap])
        self.commands = {
            "map": None if map_cmd is None else map_cmd.tolist(),
            "ppo": None if self.mode == 0 else policy_cmd.tolist(),
            "final": cmd.tolist(),
        }
        return tuple(map(float, cmd))

    def grip_fraction(self):
        return .65 + .35 * min(self.durability / 70., 1.)

    def update_grip(self):
        grip = self.grip_fraction() if self.wear else 1.
        self.mu = race.PARAMS["mu"] * grip
        self.sim.update_params(dict(race.PARAMS, mu=self.mu))

    def step(self, action):
        _, x, y, _, speed = self.pose_row()
        curvature = self.curvature[self.segment]
        corner = curvature >= .20
        section = "hairpin" if corner else "straight" if curvature < .03 else "bend"
        old_time, old_progress = self.simulated_seconds, self.progress
        if corner and not self.was_corner:
            self.corner_entries.append(dict(progress_m=self.progress, speed_mps=float(speed), mu=self.mu))
        self.was_corner = corner
        applied_mu = self.mu
        obs, reward, done, timeout, info = super().step(action)
        elapsed = self.simulated_seconds - old_time
        progress = self.progress - old_progress
        self.sector_times[section] += elapsed
        self.sector_progress[section] += progress
        pace_bonus = self.speed_progress + (self.straight_progress if section == "straight" else 0.)
        if pace_bonus and not info["collision"]:
            reward += pace_bonus * max(0., progress) * np.clip(speed / self.speed_cap, 0., 1.)
        state = self.sim.agents[0].state
        self.min_clearance = min(self.min_clearance, float(np.min(
            np.maximum(0., self.raw["scans"][0] - self.sim.agents[0].side_distances))))
        if self.wear:
            distance = math.hypot(state[0] - x, state[1] - y)
            corner_load = min(2., speed**2 * abs(math.tan(state[2])) / (.3302 * 9.81))
            self.durability = max(0., self.durability - self.wear_rate * distance *
                                  (1. + .5 * min(abs(speed) / SPEED_CAP, 1.)**2 + corner_load))
            self.update_grip()
            if self.observe_durability:
                index = self.frames.maxlen * race.FRAME_SIZE
                if self.observe_dynamics:
                    index += len(DYNAMICS_CHANNELS)
                if self.observe_start_xy:
                    index += 2
                if self.observe_map_pose:
                    index += len(MAP_POSE_CHANNELS)
                if self.observe_road_geometry:
                    index += ROAD_GEOMETRY_SIZE
                obs["sensors"][index] = self.durability_feature()
        if not info["collision"] and self.progress >= (len(self.lap_records) + 1) * self.length:
            self.lap_records.append(dict(lap=len(self.lap_records) + 1,
                                         seconds=self.simulated_seconds - self.lap_started_at,
                                         start_durability=self.lap_start_durability,
                                         end_durability=self.durability, last_applied_mu=applied_mu,
                                         end_mu=self.mu))
            self.lap_started_at = self.simulated_seconds
            self.lap_start_durability = self.durability
        if done or timeout:
            counts = self.exposure[self.track]
            counts["timeouts"] += int(timeout)
            if not info["finished"]:
                counts["failure_progress"].append(float(np.clip(self.progress / self.finish_distance, 0, 1)))
        info.update(applied_mu=applied_mu, commands=self.commands)
        return obs, float(reward), done, timeout, info


class WholeMapFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=96)
        self.image = nn.Sequential(nn.Conv2d(1, 8, 5, stride=4, padding=2), nn.ReLU(),
                                   nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
                                   nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(256, 32), nn.ReLU())
        if observation_space["map"].dtype == np.float32:
            self.image = nn.Sequential(nn.Flatten(), nn.Linear(MAP_FEATURE_SIZE ** 2, 32), nn.ReLU())
        self.sensors = nn.Sequential(nn.Linear(observation_space["sensors"].shape[0], 64), nn.Tanh())

    def forward(self, observations):
        return torch.cat((self.image(observations["map"]), self.sensors(observations["sensors"])), dim=1)


class WholeMapAndVisibility(WholeMapFeatures):
    """Expose LiDAR visibility at several ranges alongside the trainable encoders."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim += 8
        self.register_buffer("radii", torch.tensor([1.5, 2.5, 4., 6.]))
        self.register_buffer("beam_sines", torch.tensor(np.sin(np.deg2rad(race.ANGLES[9:45])), dtype=torch.float32))

    def forward(self, observations):
        sensors = observations["sensors"]
        start = (sensors.shape[1] // race.FRAME_SIZE - 1) * race.FRAME_SIZE + 9
        scan = sensors[:, start:start + len(self.beam_sines)] * 12
        visible = ((scan[:, :, None] - self.radii) * 5 + .5).clamp(0, 1)
        direction = (visible * self.beam_sines[None, :, None]).sum(1) / visible.sum(1).clamp_min(1.)
        return torch.cat((super().forward(observations), direction * 3, visible.mean(1)), dim=1)


class ValueInput:
    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim += 1

    def forward(self, observations):
        return torch.cat((super().forward(observations), observations["pit_value"]), dim=1)


class ValueMap(ValueInput, WholeMapFeatures):
    pass


class ValueVisibility(ValueInput, WholeMapAndVisibility):
    pass


class PitLatents(MlpExtractor):
    def forward_actor(self, features):
        return torch.cat((super().forward_actor(features[:, :-1]), features[:, -1:]), dim=1)

    def forward_critic(self, features):
        return super().forward_critic(features[:, :-1])


class PitValuePolicy(MultiInputActorCriticPolicy):
    """The request mean only sees estimated net gain. Other actions retain all driving inputs."""
    def _build_mlp_extractor(self):
        self.mlp_extractor = PitLatents(self.features_dim - 1, self.net_arch,
                                         self.activation_fn, device=self.device)

    def _get_action_dist_from_latent(self, latent_pi):
        drive = self.action_net(latent_pi[:, :-1])
        request = latent_pi[:, -1:] * self.action_net.weight[2, 0] + self.action_net.bias[2]
        mean = torch.cat((drive[:, :2], request, drive[:, 3:]), dim=1)
        return self.action_dist.proba_distribution(mean, self.log_std)


def evaluate(policy, tracks, mode, pace, scenario="basic", wear=False, durability=100.,
             phase=Phase.DEVELOPMENT, traces=None, stall_penalty=20., time_cost=WEIGHTS["time"], wear_rate=WEAR_RATE,
             speed_progress=0., straight_progress=0., frames=4, *, env_factory=GuidelineEnv, laps=1,
             cases=CASES, observe_durability=None, replay_dir=None, observe_dynamics=False, start_slots=None):
    if laps > 1 and durability != 100.:
        raise ValueError("Continuous races start with fresh tires.")
    rows = []
    inputs = {}
    if observe_durability is not None:
        inputs["observe_durability"] = observe_durability
    if observe_dynamics:
        inputs["observe_dynamics"] = True
    if getattr(policy, "observe_start_xy", False):
        inputs["observe_start_xy"] = True
    if getattr(policy, "observe_map_features", False):
        inputs["observe_map_features"] = True
    if getattr(policy, "observe_map_pose", False):
        inputs["observe_map_pose"] = True
    if getattr(policy, "observe_road_geometry", False):
        inputs["observe_road_geometry"] = True
    for track in tracks:
        replays = []
        env = env_factory((track,), mode, 110, pace, phase, wear, stall_penalty, time_cost, wear_rate,
                          speed_progress, straight_progress, frames, laps=laps, **inputs)
        for case in (range(cases) if start_slots is None else start_slots):
            # Slot 0 uses grid 2/20. Slots 1..4 retain the original five-case grid.
            sample, grid = (2, 20) if start_slots is not None and case == 0 else (case, cases)
            seed = 110 + sample
            index = int(np.searchsorted(env.arc_index, env.length * sample / grid, side="right") - 1)
            yaw = (math.radians((-8, -4, 0, 4, 8)[case % 5])
                   if scenario in ("yaw", "combined") else (-1)**sample * .025)
            speed = (case // 5 + 2 * case) % 5 if scenario == "combined" else case % 5 if scenario == "speed" else 0.
            obs, _ = env.reset(seed=seed, options=dict(index=index, yaw_offset=yaw,
                                                           initial_speed_mps=speed, durability=durability))
            commands, total_reward = [], 0.
            path = [env.pose_row()] if replay_dir is not None else None
            while True:
                action = policy.predict(obs, deterministic=True)[0] if mode else (0., 1.)
                obs, reward, done, timeout, info = env.step(action)
                total_reward += reward
                if path is not None:
                    path.append(env.pose_row())
                if traces is not None:
                    commands.append(dict(t=env.simulated_seconds, mu=info["applied_mu"], **info["commands"]))
                if done or timeout:
                    break
            result = ("finish" if info["finished"] else "collision" if info["collision"]
                      else "stalled" if info["stalled"] else "timeout")
            end = env.pose_row()
            rows.append(dict(track=track, case=case, result=result, seconds=env.simulated_seconds,
                             progress=env.progress / env.finish_distance, start_index=index, yaw_rad=yaw,
                             initial_speed_mps=speed, seed=seed, min_clearance_m=env.min_clearance,
                             corner_entries=env.corner_entries, reward=total_reward,
                             peak_speed_mps=env.peak_speed, sector_times_s=env.sector_times,
                             sector_progress_m=env.sector_progress,
                             collision_xy=list(map(float, end[1:3])) if info["collision"] else None,
                             initial_durability=durability, final_durability=env.durability, final_mu=env.mu,
                             requested_laps=laps, completed_laps=len(env.lap_records), lap_records=env.lap_records,
                             pit_stops=getattr(env, "pit_stops", []),
                             wear_rate_per_m=wear_rate if wear else 0.))
            if env.observe_start_xy:
                rows[-1]["start_xy_png"] = env.start_xy.tolist()
            if getattr(env, "coordinate", False):
                rows[-1]["pit_attempts"] = env.pit_attempts
                rows[-1]["pit_site_check"] = env.site_check
                rows[-1]["pit_mix"] = env.pit_mix
            if traces is not None:
                race.write_json(traces / f"{track}_{case}.json", commands)
            if path is not None:
                replays.append((rows[-1], np.asarray(path), env.peak_pose))
        if replays:
            replays.sort(key=lambda entry: (entry[0]["result"] != "finish", entry[0]["seconds"]))
            finishes = sum(row["result"] == "finish" for row, _, _ in replays)
            row, path, peak = replays[finishes // 2] if finishes else max(replays, key=lambda e: e[0]["progress"])
            replay_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(replay_dir / f"{track}_{row['case']}.npz", path=path, peak_pose=peak,
                                result=row["result"], race_laps=laps,
                                lap_end_times=np.cumsum([lap["seconds"] for lap in row["lap_records"]]))
        env.close()
    return rows


def paired(candidate, reference):
    times = {(r["track"], r["case"]): r["seconds"] for r in reference if r["result"] == "finish"}
    return [r["seconds"] - times[r["track"], r["case"]] for r in candidate
            if r["result"] == "finish" and (r["track"], r["case"]) in times]


def improves(rows, best):
    count = lambda items: sum(r["result"] == "finish" for r in items)
    if best is None or count(rows) != count(best):
        return best is None or count(rows) > count(best)
    common = paired(rows, best)
    if common and abs(sum(common)) > 1e-8:
        return sum(common) < 0
    return not common and sum(min(r["progress"], 1.) for r in rows) > sum(min(r["progress"], 1.) for r in best)


def summary(rows):
    laps = [r["seconds"] for r in rows if r["result"] == "finish"]
    race_laps = rows[0].get("requested_laps", 1)
    completed = [lap for row in rows for lap in row.get("lap_records", [])]
    return dict(cases=len(rows), finishes=len(laps), within_60s=sum(t <= 60. + 1e-8 for t in laps) if race_laps == 1 else None,
                collisions=sum(r["result"] == "collision" for r in rows),
                stalls=sum(r["result"] == "stalled" for r in rows),
                timeouts=sum(r["result"] == "timeout" for r in rows),
                mean_lap_s=float(np.mean(laps)) if laps and race_laps == 1 else None,
                mean_race_s=float(np.mean(laps)) if laps else None,
                race_laps=race_laps, observed_completed_laps=len(completed),
                mean_completed_lap_s=float(np.mean([lap["seconds"] for lap in completed])) if completed else None,
                mean_progress=float(np.mean([np.clip(r["progress"], 0, 1) for r in rows])))


def save_results(output, rows):
    output.mkdir(parents=True, exist_ok=True)
    race.write_json(output / "episodes.json", rows)
    tracks = {track: summary([r for r in rows if r["track"] == track])
              for track in dict.fromkeys(r["track"] for r in rows)}
    by_type = {}
    for track_type in TRACK_SPLIT:
        group = [r for r in rows if TRACK_TYPES.get(r["track"]) == track_type]
        if group:
            by_type[track_type] = dict(tracks=list(dict.fromkeys(r["track"] for r in group)), **summary(group))
    report = dict(overall=summary(rows), tracks=tracks, track_types=by_type)
    race.write_json(output / "metrics.json", report)
    print(report["overall"], flush=True)


def rebuild_sensor_history(parent, env, seed, learning_rate, *, gamma=None, gae_lambda=None,
                           preserve_optimizer=False):
    """Transfer a policy while initializing new observations and controls."""
    old_size = parent.observation_space["sensors"].shape[0]
    new_size = env.observation_space["sensors"].shape[0]
    old_frames, old_wear_input = divmod(old_size, race.FRAME_SIZE)
    new_frames, new_wear_input = divmod(new_size, race.FRAME_SIZE)
    if new_frames < old_frames or new_wear_input < old_wear_input:
        raise ValueError("A transfer cannot discard trained sensor inputs.")
    old_actions = parent.action_space.shape[0]
    new_actions = env.action_space.shape[0]
    if old_actions != new_actions and (old_actions, new_actions) not in ((2, 3), (2, 4)):
        raise ValueError("Only pit request and brake timing actions can be added.")
    extractor = (WholeMapAndVisibility if "features_extractor.radii" in parent.policy.state_dict()
                 else WholeMapFeatures)
    policy_class = parent.policy_class
    if "pit_value" in env.observation_space.spaces:
        extractor = ValueVisibility if extractor is WholeMapAndVisibility else ValueMap
        policy_class = PitValuePolicy
    kwargs = dict(parent.policy_kwargs, features_extractor_class=extractor)
    settings = {name: getattr(parent, name) for name in (
        "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
        "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef", "max_grad_norm",
        "use_sde", "sde_sample_freq", "target_kl")}
    if gamma is not None:
        settings["gamma"] = gamma
    if gae_lambda is not None:
        settings["gae_lambda"] = gae_lambda
    model = race.PPO(policy_class, env, seed=seed, device="cpu", learning_rate=learning_rate,
                     policy_kwargs=kwargs, **settings)
    weights = parent.policy.state_dict()
    for key, value in model.policy.state_dict().items():
        if key.endswith("sensors.0.weight") and old_size != new_size:
            weights[key] = nn.functional.pad(weights[key], (
                (new_frames - old_frames) * race.FRAME_SIZE, new_wear_input - old_wear_input))
        if new_actions != old_actions and key in ("action_net.weight", "action_net.bias", "log_std"):
            weights[key] = torch.cat((weights[key], value[old_actions:]))
    if new_actions != old_actions:
        weights["action_net.weight"][old_actions:].zero_()
        weights["action_net.bias"][old_actions:] = -.6
    model.policy.load_state_dict(weights)
    if preserve_optimizer:
        if old_frames != new_frames or old_actions != new_actions:
            raise ValueError("Optimizer transfer requires unchanged frame and action counts.")
        optimizer = deepcopy(parent.policy.optimizer.state_dict())
        for group, old, new in zip(optimizer["param_groups"], parent.policy.optimizer.param_groups,
                                   model.policy.optimizer.param_groups, strict=True):
            for key, old_param, new_param in zip(group["params"], old["params"], new["params"], strict=True):
                if old_param.shape == new_param.shape:
                    continue
                extension = new_size - old_size
                if old_param.ndim != 2 or new_param.shape != (old_param.shape[0], old_param.shape[1] + extension):
                    raise ValueError("Only the sensor input weights can grow during optimizer transfer.")
                for name, buffer in optimizer["state"].get(key, {}).items():
                    if isinstance(buffer, torch.Tensor) and buffer.shape == old_param.shape:
                        optimizer["state"][key][name] = nn.functional.pad(buffer, (0, extension))
        model.policy.optimizer.load_state_dict(optimizer)
    model.num_timesteps = parent.num_timesteps
    return model


def train(args):
    previous = (json.loads((args.resume_from / "config.json").read_text(encoding="utf-8"))
                if args.resume_from else {})
    frames = args.sensor_frames if args.sensor_frames is not None else previous.get("sensor_frames", 4)
    laps = args.laps if args.laps is not None else previous.get("laps", 1)
    env = GuidelineEnv(TRAIN, args.mode, args.seed, args.pace, wear=args.wear,
                       stall_penalty=args.stall_penalty, time_cost=args.time_cost, wear_rate=args.wear_rate,
                       speed_progress=args.speed_progress, straight_progress=args.straight_progress, frames=frames, laps=laps)
    parent_steps = 0
    parent_budget = 0
    if args.resume_from:
        expected = dict(mode=args.mode, seed=args.seed, pace=args.pace,
                        visibility_features=args.visibility_features)
        if any(previous.get(k, False) != v for k, v in expected.items()) or (previous["wear"] and not args.wear):
            raise ValueError("Continuation must retain the policy, seed and controller, and cannot remove durability input.")
        parent_budget = previous["steps"]
        overrides = dict(seed=args.seed, learning_rate=args.learning_rate)
        if args.sensor_frames is not None or args.wear != previous["wear"]:
            parent = race.PPO.load(args.resume_from / "best.zip", device="cpu", **overrides)
            model = rebuild_sensor_history(parent, env, args.seed, args.learning_rate)
        else:
            model = race.PPO.load(args.resume_from / "best.zip", env=env, device="cpu", **overrides)
        parent_steps = model.num_timesteps
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(mode=args.mode, seed=args.seed, pace=args.pace, steps=parent_budget + args.steps,
                  parent_checkpoint_step=parent_steps, interval=args.interval,
                  wear=args.wear, tracks=TRAIN, weights=env.weights, speed_cap=SPEED_CAP,
                  visibility_features=args.visibility_features, stall_penalty=args.stall_penalty,
                  learning_rate=args.learning_rate, wear_rate=args.wear_rate, speed_progress=args.speed_progress,
                  straight_progress=args.straight_progress, sensor_frames=frames, laps=laps, validation_cases=args.cases,
                  optimizer_reset=bool(args.resume_from and (args.sensor_frames is not None or args.wear != previous["wear"])),
                  resume_from=str(args.resume_from) if args.resume_from else None)
    race.write_json(args.output / "config.json", config)
    extractor = WholeMapAndVisibility if args.visibility_features else WholeMapFeatures
    if not args.resume_from:
        model = race.PPO("MultiInputPolicy", env, seed=args.seed, n_steps=2048, batch_size=256, device="cpu",
                         learning_rate=args.learning_rate, policy_kwargs=dict(features_extractor_class=extractor,
                                                                             net_arch=dict(pi=[64, 64], vf=[64, 64])))
        with torch.no_grad():
            model.policy.action_net.bias[1] = -.55
            model.policy.log_std.copy_(torch.tensor([-1.8, -1.3]))
    best, history = None, []
    for step in range(0, args.steps + 1, args.interval):
        if step:
            model.learn(args.interval, reset_num_timesteps=False)
        try:
            rows = evaluate(model, VALID, args.mode, args.pace, wear=args.wear,
                            stall_penalty=args.stall_penalty, time_cost=args.time_cost, wear_rate=args.wear_rate,
                            speed_progress=args.speed_progress, straight_progress=args.straight_progress, frames=frames,
                            laps=laps, cases=args.cases)
        finally:
            if env.track is not None:
                env.activate_map()
        total_step = parent_steps + step
        history.append(dict(step=total_step, **summary(rows)))
        race.write_json(args.output / "learning.json", history)
        race.write_json(args.output / "training_exposure.json", env.exposure)
        save_results(args.output / f"validation_{total_step}", rows)
        if (step or args.resume_from) and improves(rows, best):
            model.save(args.output / "best.zip")
            race.write_json(args.output / "selected.json", {"step": total_step})
            best = rows


def read_model(folder):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return race.PPO.load(folder / "best.zip", device="cpu"), config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(folder):
    return {name: digest(folder / name) for name in ("best.zip", "config.json", "selected.json")}


def report_comparison(output):
    folders = sorted(p.parent for p in output.glob("*/episodes.json"))
    reports = []
    for left, right in itertools.combinations(folders, 2):
        if left.name.split("_", 2)[2] != right.name.split("_", 2)[2]:
            continue
        parts = [json.loads((p / "episodes.json").read_text(encoding="utf-8")) for p in (left, right)]
        per_track = {}
        for track in dict.fromkeys(r["track"] for r in parts[0]):
            a, b = ([r for r in rows if r["track"] == track] for rows in parts)
            delta = paired(a, b)
            per_track[track] = dict(common_finishes=len(delta), mean_delta_s=float(np.mean(delta)) if delta else None)
        delta = paired(*parts)
        reports.append(dict(method=left.name, reference=right.name, tracks=per_track,
                            common_finishes=len(delta), mean_delta_s=float(np.mean(delta)) if delta else None))
    race.write_json(output / "paired.json", reports)


def final_test(args):
    folder = args.output
    models = args.models
    entries = [dict(path=str(p.resolve()), signature=signature(p)) for p in models]
    configs = [json.loads((p / "config.json").read_text(encoding="utf-8")) for p in models]
    combinations = {(c["mode"], c["seed"]) for c in configs}
    seeds = {c["seed"] for c in configs}
    if (combinations != set(itertools.product((50, 100), seeds)) or len(configs) != len(combinations)
            or len({(c["steps"], c["interval"], c["pace"], c["wear"], c.get("visibility_features", False),
                     c.get("stall_penalty", 20.), c.get("learning_rate", 3e-4), c.get("speed_progress", 0.),
                     c.get("straight_progress", 0.),
                     c.get("sensor_frames", 4),
                     c.get("laps", 1),
                     c.get("wear_rate", LEGACY_WEAR_RATE) if c["wear"] else 0.)
                    for c in configs}) != 1
            or len({json.dumps(c["weights"], sort_keys=True) for c in configs}) != 1
            or any(c["tracks"] != list(TRAIN) or c["speed_cap"] != SPEED_CAP for c in configs)):
        raise ValueError("Final comparison requires matching 50/100 models for each seed.")
    if not args.confirm:
        validation_counts = []
        for model in models:
            step = json.loads((model / "selected.json").read_text(encoding="utf-8"))["step"]
            report = json.loads((model / f"validation_{step}" / "metrics.json").read_text(encoding="utf-8"))
            validation_counts.append(report["overall"]["finishes"])
        minimum = min(validation_counts)
        raise ValueError(f"Final test opens the reserved tracks. Confirm frozen models with --confirm. Lowest validation: {minimum}/40.")
    manifest = dict(models=entries, cases=CASES, laps=configs[0].get("laps", 1), tracks=FINAL, scenarios=FINAL_SCENARIOS,
                    code={name: digest(race.HERE / name) for name in ("guideline_experiment.py", "run_ppo.py")})
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "manifest.json"
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
            raise ValueError("The final experiment was already frozen with different models or code.")
    else:
        with lock.open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
    for model_path in [None, *models]:
        model, config = read_model(model_path) if model_path else (None, dict(configs[0], mode=0))
        for scenario in FINAL_SCENARIOS:
            out = folder / f"{config['mode']}_{config['seed']}_{scenario}_d100"
            if (out / "metrics.json").exists():
                continue
            traces = out / "commands"
            traces.mkdir(parents=True, exist_ok=True)
            save_results(out, evaluate(model, FINAL, config["mode"], config["pace"], scenario, config["wear"],
                                       100., Phase.FINAL, traces, config.get("stall_penalty", 20.),
                                       config["weights"]["time"], config.get("wear_rate", LEGACY_WEAR_RATE),
                                       config.get("speed_progress", 0.), config.get("straight_progress", 0.),
                                       config.get("sensor_frames", 4), laps=config.get("laps", 1),
                                       observe_durability=bool(model is not None and config["wear"])))
    report_comparison(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    baseline = sub.add_parser("baseline")
    baseline.add_argument("output", type=Path)
    baseline.add_argument("--pace", type=float, nargs="+", default=[8.])
    baseline.add_argument("--scenario", choices=SCENARIOS, default="basic")
    baseline.add_argument("--wear", action="store_true")
    baseline.add_argument("--wear-rate", type=float, default=WEAR_RATE)
    baseline.add_argument("--durability", type=float, choices=(100., 35., 0.), default=100.)
    baseline.add_argument("--laps", type=int, default=1)
    training = sub.add_parser("train")
    training.add_argument("output", type=Path)
    training.add_argument("--mode", type=int, choices=(50, 100), required=True)
    training.add_argument("--pace", type=float, default=8.)
    training.add_argument("--seed", type=int, default=19)
    training.add_argument("--steps", type=int, default=65536)
    training.add_argument("--interval", type=int, default=16384)
    training.add_argument("--wear", action="store_true")
    training.add_argument("--wear-rate", type=float, default=WEAR_RATE)
    training.add_argument("--laps", type=int)
    training.add_argument("--visibility-features", action="store_true")
    training.add_argument("--resume-from", type=Path)
    training.add_argument("--stall-penalty", type=float, default=20.)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--time-cost", type=float, default=WEIGHTS["time"])
    training.add_argument("--speed-progress", type=float, default=0.,
                          help="Training bonus per forward meter, weighted by actual speed relative to the vehicle cap")
    training.add_argument("--straight-progress", type=float, default=0.,
                          help="Additional speed-weighted forward progress reward on straights")
    training.add_argument("--sensor-frames", type=int, choices=(4, 8),
                          help="LiDAR/speed history size; explicitly setting it on resume also resets optimizer state")
    validate = sub.add_parser("validate")
    validate.add_argument("model", type=Path)
    validate.add_argument("output", type=Path)
    validate.add_argument("--scenario", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    validate.add_argument("--traces", action="store_true")
    validate.add_argument("--laps", type=int)
    validate.add_argument("--wear-physics", action=argparse.BooleanOptionalAction, default=None,
                          help="Override test physics while retaining the checkpoint's observation space")
    for command in (baseline, training, validate):
        command.add_argument("--cases", type=int, default=CASES)
    final = sub.add_parser("final")
    final.add_argument("output", type=Path)
    final.add_argument("models", nargs="+", type=Path)
    final.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage != "final" and (args.cases < 1 or (args.laps is not None and args.laps < 1)):
        parser.error("cases and laps must be positive")
    if args.stage in ("train", "baseline") and (not math.isfinite(args.wear_rate) or args.wear_rate < 0):
        parser.error("wear rate must be finite and nonnegative")
    if args.stage == "baseline":
        if args.durability < 100 and not args.wear:
            parser.error("--durability below 100 requires --wear")
        if args.laps > 1 and args.durability != 100:
            parser.error("Continuous races start on fresh tires.")
        best, selected = None, None
        for pace in args.pace:
            rows = evaluate(None, VALID, 0, pace, args.scenario, args.wear, args.durability,
                            wear_rate=args.wear_rate, laps=args.laps, cases=args.cases)
            save_results(args.output / f"pace_{pace:g}", rows)
            if improves(rows, best):
                best, selected = rows, pace
        race.write_json(args.output / "selected.json", dict(pace=selected, scenario=args.scenario,
                                                             wear=args.wear, durability=args.durability,
                                                             wear_rate=args.wear_rate, laps=args.laps, cases=args.cases))
    elif args.stage == "train":
        if args.interval <= 0 or args.interval % 2048 or args.steps < args.interval or args.steps % args.interval:
            parser.error("steps and interval must align with 2048-step rollouts and full validations")
        if not math.isfinite(args.stall_penalty) or args.stall_penalty <= 0:
            parser.error("stall penalty must be finite and positive")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("learning rate must be finite and positive")
        if not math.isfinite(args.time_cost) or args.time_cost < 0:
            parser.error("time cost must be finite and nonnegative")
        if not math.isfinite(args.speed_progress) or args.speed_progress < 0:
            parser.error("speed-progress weight must be finite and nonnegative")
        if not math.isfinite(args.straight_progress) or args.straight_progress < 0:
            parser.error("straight-progress weight must be finite and nonnegative")
        train(args)
    elif args.stage == "validate":
        model, config = read_model(args.model)
        wear = config["wear"] if args.wear_physics is None else args.wear_physics
        laps = args.laps if args.laps is not None else config.get("laps", 1)
        for scenario in args.scenario:
            out = args.output / f"{config['mode']}_{config['seed']}_{scenario}_d100"
            traces = out / "commands" if args.traces else None
            if traces is not None:
                traces.mkdir(parents=True, exist_ok=True)
            save_results(out, evaluate(model, VALID, config["mode"], config["pace"], scenario,
                                       wear, traces=traces,
                                       stall_penalty=config.get("stall_penalty", 20.),
                                       time_cost=config["weights"]["time"],
                                       wear_rate=config.get("wear_rate", LEGACY_WEAR_RATE if config["wear"] else WEAR_RATE),
                                       speed_progress=config.get("speed_progress", 0.),
                                       straight_progress=config.get("straight_progress", 0.),
                                       frames=config.get("sensor_frames", 4), laps=laps, cases=args.cases,
                                       observe_durability=config["wear"]))
    else:
        final_test(args)


if __name__ == "__main__":
    main()
