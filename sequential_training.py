"""Train on dry tracks, then transfer the validation-approved driver to tire wear and pit stops."""

import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import json
from math import cos, pi
from time import perf_counter
from pathlib import Path
from shutil import copyfile

from gymnasium.wrappers import TimeLimit
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import guideline_experiment as race
from pit_strategy import (PIT_SECONDS, TRANSITION_ACCEL_MPS2, JointPitEnv, PitEnv, PitManeuver,
                          durability_report, grip_loss, read_json)
from robust_racing import CORNER_FRACTIONS, RecoveryEnv, StressStarts
from in_line_pit import InLinePitEnv
from lap_ppo import LapPPO


MODES = (50, 100)
DRY_REWARD = dict(collision=120., timeout=120., finish=75.)
WEAR_REWARD = dict(collision=160., timeout=160., finish=100.)
PIT_PRIORITY_REWARD = dict(wait_per_second=1.5, progress_cost_per_meter=1.25,
                           braking_per_mps=1.2, service_bonus=12.)
INITIAL_PIT_EXPLORATION = dict(bias=-.10, standard_deviation=.45)
PIT_MOTION = dict(restart_seconds=2., collision_cost=60., restart_acceleration_mps2=4.)
PIT_TIMING_REWARD = dict(request_cost=6., safe_restart_bonus=4., forecast_laps=3,
                         cliff_durability=50., restart_progress_m=.5)
EARLY_PIT_SIGNAL_COST = .20
PERIODIC_PIT_TIMING = dict(defer_cost=.20)
DRY_CURRICULUM = ((10., 32768), (14., 65536), (20., 32768))
COMPLETION_REWARD = dict(collision=150., timeout=120., finish=105.)
# Each level defines the shared elapsed-time cost and straight progress bonus.
COMPLETION_LEVELS = ((.5, 0.), (1., .5), (1.5, 1.), (2., 1.5), (2., 2.5))
STAGED_LEVELS = (*COMPLETION_LEVELS[:2], *COMPLETION_LEVELS[1:])
STAGED_NAMES = ("ordinary starts", "modest straight-line speed", "corner recovery", "gradual lap-time improvement")
STAGED_ORDINARY_START_FRACTION = .5
STAGED_TRAINING_SPEED_CAPS = (4., 7., 10., 13., 16., race.SPEED_CAP)
COMPLETION_STEPS = 32768
COMPLETION_SPEED_STEPS = 16384
COMPLETIONS_PER_TRACK = 3
DRY_SPEED_PROFILES = ((1.5, .5, 2.), (2., 1.5, 5.), (2.5, 2., 8.), (3., 3., 12.))
DRY_SPEED_TARGET = dict(scenario="combined", all_validation_starts_required=True,
                        faster_than_classical_modes_required=1)


class ResidualControl:
    def corrected_command(self, classical, action):
        limit = race.race.PARAMS["s_max"]
        delta = np.clip(action, -1., 1.) * np.array([limit, self.speed_cap])
        applied = np.clip(np.asarray(classical) + .5 * delta, [-limit, 0.], [limit, self.speed_cap])
        self.commands = dict(map=list(classical), ppo=None, ppo_residual=delta.tolist(), final=applied.tolist())
        return tuple(map(float, applied))


class ResidualDryEnv(ResidualControl, race.GuidelineEnv):
    def command(self, action):
        if self.mode == 50:
            return self.corrected_command(self.map_control(0., 1.), action)
        return super().command(action)


class ResidualDryStress(StressStarts, ResidualDryEnv):
    pass


class ResidualDryTrainingEnv(RecoveryEnv, ResidualDryEnv):
    speed_limit = race.SPEED_CAP
    braking_risk_weight = 5.

    def command(self, action):
        steering, speed = super().command(action)
        speed = min(speed, self.speed_limit)
        self.commands["final"][1] = speed
        return steering, speed


class AlignedDryTrainingEnv(ResidualDryTrainingEnv):
    def step(self, action):
        start = self.simulated_seconds
        obs, reward, done, timeout, info = super().step(action)
        _, x, y, yaw, _ = self.pose_row()
        index = self.segment
        tangent = self.vec[index] / self.lens[index]
        offset = np.asarray((x, y)) - self.points[index]
        lateral = abs(tangent[0] * offset[1] - tangent[1] * offset[0])
        alignment = float(tangent @ np.asarray((np.cos(yaw), np.sin(yaw))))
        penalty = 4. * (1. - alignment) + 2. * float(np.clip((lateral - .25) / .65, 0., 1.)) ** 2
        return obs, reward - (self.simulated_seconds - start) * penalty, done, timeout, info


class CompletionTrainingEnv(RecoveryEnv):
    recovery_starts = False
    braking_risk_weight = 5.

    def reset(self, **kwargs):
        if self.recovery_starts:
            return super().reset(**kwargs)
        return race.GuidelineEnv.reset(self, **kwargs)

    def training_index(self):
        if self.recovery_starts:
            return super().training_index()
        return race.GuidelineEnv.training_index(self)


class GeneralizationTrainingEnv(CompletionTrainingEnv):
    """Practice corner entry and recovery with the same actions and observations in both modes."""

    map_turns = 0
    ordinary_start_fraction = 0.

    def __init__(self, *args, **kwargs):
        self.rotated_images = {}
        super().__init__(*args, **kwargs)

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng(seed) if seed is not None else self.np_random
        if self.ordinary_start_fraction:
            ordinary_start = rng.random() < self.ordinary_start_fraction
            self.recovery_starts = self.vary_training_starts = not ordinary_start
            if ordinary_start:
                self.map_turns = 0
                return super().reset(seed=seed, options=options)
        self.map_turns = int(rng.integers(4))
        return super().reset(seed=seed, options=options)

    def observation(self):
        obs = super().observation()
        key = (self.track, self.map_turns)
        if key not in self.rotated_images:
            self.rotated_images[key] = np.rot90(obs["map"], self.map_turns, axes=(-2, -1)).copy()
        obs["map"] = self.rotated_images[key]
        return obs

    def step(self, action):
        previous_time = self.simulated_seconds
        obs, reward, done, timeout, info = super().step(action)
        _, x, y, yaw, speed = self.pose_row()
        tangent = self.vec[self.segment] / self.lens[self.segment]
        delta = np.array((x, y)) - self.points[self.segment]
        lateral = abs(tangent[0] * delta[1] - tangent[1] * delta[0])
        aligned = float(tangent @ np.array((np.cos(yaw), np.sin(yaw))))
        distances = (0., 1.5, 3., 5.)
        # Curvature is used in the common training reward. The policy receives no centerline values.
        lateral_load = max(max(0., speed ** 2 - 10. * distance) * self.curvature[self.ahead_segment(distance)[0]]
                           for distance in distances)
        excess_load = float(np.clip((lateral_load - 6.5) / 6.5, 0., 1.))
        line_error = float(np.clip((lateral - .20) / .55, 0., 1.))
        cost = 4. * (1. - aligned) + 3. * line_error ** 2 + 6. * excess_load ** 2
        return obs, reward - cost * (self.simulated_seconds - previous_time), done, timeout, info


class LearnedControlWearEnv(ResidualControl, JointPitEnv):
    """Learn pit decisions and motion at the same control fraction as ordinary driving."""

    line_clearance = InLinePitEnv.line_clearance
    coordinate = True
    replacement_bonus = 12.
    early_pit_signal_cost = 0.

    def __init__(self, tracks, mode, seed, pace, *args, residual_mix=False, pit_motion=None, lap_policy=None,
                 pit_decision_interval=0, **kwargs):
        self.lap_policy = lap_policy
        if lap_policy is not None:
            self.action_space = race.race.gym.spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
        self.worn_starts = False
        self.start_schedule = None
        self.training_starts = []
        self.residual_mix = residual_mix
        self.pit_motion = pit_motion
        self.site_learning = (pit_motion or {}).get("site_learning")
        self.brake_policy = (pit_motion or {}).get("brake_policy")
        if self.brake_policy:
            self.action_space = race.race.gym.spaces.Box(-1., 1., shape=(4,), dtype=np.float32)
        self.pit_forecast_pace = pace
        self.pit_decision_interval = pit_decision_interval
        self.pit_decision = None
        self.pit_signal_cost = 0.
        self.training_pit_signal_cost = 0.
        self.pit_mix = mode
        self.site_check = "classical component" if mode == 50 else "policy"
        super().__init__(tracks, mode, seed, pace, *args, cliff=True, wear_aware_map=mode == 50, **kwargs)
        self.training_pit_requests = 0
        self.request_value = (pit_motion or {}).get("request_value")
        self.brake_history = np.zeros(((pit_motion or {}).get("history_frames", 0), 4), dtype=np.float32)
        self.history_step = -1
        if self.request_value:
            self.observation_space.spaces["pit_value"] = race.race.gym.spaces.Box(
                -1., 1., (1,), dtype=np.float32)
        if pit_motion:
            sensors = self.observation_space["sensors"]
            added = (4 if self.site_learning else 1) + int(bool(self.brake_policy))
            added += self.brake_history.size
            self.observation_space["sensors"] = race.race.gym.spaces.Box(0, 1, (sensors.shape[0] + added,), np.float32)

    def pit_site(self):
        speed, room, aligned = self.line_clearance()
        margin = room - (.2 * speed + speed ** 2 / (12. * self.grip_fraction()) + 2.5)
        return room, margin, aligned

    def brake_context(self):
        # Freeze the last approach samples across service; the restart channel
        # distinguishes these from live samples. Never mix consecutive stops.
        if self.pending_stop is not None or self.pit_requested_at is not None:
            if self.steps != self.history_step:
                self.history_step = self.steps
                dx, dy = self.vec[self.segment]
                yaw = float(self.raw["poses_theta"][0])
                error = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
                rate = float(self.raw["ang_vels_z"][0])
                steer = self.previous_control[0]
                self.brake_history[:-1] = self.brake_history[1:]
                self.brake_history[-1] = (
                    .5 + .5 * error / np.pi,
                    .5 + .5 * np.clip(rate / 6., -1., 1.),
                    .5 + .5 * np.clip(steer / race.race.PARAMS["s_max"], -1., 1.), 1.)
        elif not self.restart_fraction():
            self.brake_history.fill(0.)
        return self.brake_history.ravel()

    def restart_fraction(self):
        if not self.pit_motion or not self.pit_stops:
            return 0.
        service_end = self.pit_stops[-1].get("service_finished_at_s", self.simulated_seconds)
        return float(np.clip(1. - (self.simulated_seconds - service_end) / self.pit_motion["restart_seconds"], 0., 1.))

    def observation(self):
        obs = super().observation()
        if self.request_value:
            # Forecast before the action that triggers a periodic decision.
            value = -1.
            if (self.pending_stop is None and self.pit_requested_at is None
                    and self.steps + 1 >= self.next_pit_decision_step):
                saved, cost = self.pit_time_estimate(self.request_value["forecast_laps"])
                value = np.clip((saved - cost) / cost, -1., 1.)
            obs["pit_value"] = np.float32([value])
        if self.pit_motion:
            sensors = obs["sensors"]
            extra = [self.restart_fraction()]
            if self.site_learning:
                room, margin, aligned = self.pit_site()
                extra = [np.clip(room / 20., 0., 1.), np.clip(.5 + margin / 20., 0., 1.), aligned, *extra]
            if self.brake_policy:
                extra.insert(-1, float(self.pit_requested_at is not None))
            if self.brake_history.size:
                extra = [*self.brake_context(), *extra]
            obs["sensors"] = np.concatenate((sensors[:-1], np.float32(extra), sensors[-1:]))
        return obs

    def reset(self, *, seed=None, options=None):
        self.classical_braking = False
        self.pit_requested_at = None
        self.brake_history.fill(0.)
        self.history_step = -1
        self.next_brake_check = 0
        self.pit_attempts = []
        self.next_pit_decision_step = self.pit_decision_interval
        rng = self.np_random if seed is None else np.random.default_rng(seed)
        if self.start_schedule and options is None:
            options = dict(durability=self.sample_start())
        elif self.worn_starts and options is None and rng.random() < .55:
            options = dict(durability=float(rng.uniform(58., 86.)))
        obs, info = super().reset(seed=seed, options=options)
        self.tire_initial_durability = self.durability
        if self.start_schedule:
            self.training_starts.append(float(self.durability))
        return obs, info

    def configure_starts(self, schedule, seed, block):
        self.start_schedule = schedule
        self.start_rng = np.random.default_rng(seed)
        blocks = schedule["blocks"]
        self.worn_scale = min(1., (blocks - block) / max(1, blocks // 2))

    def sample_start(self):
        draw = self.start_rng.random()
        for probability, low, high in self.start_schedule["bands"]:
            draw -= probability * self.worn_scale
            if draw < 0:
                return float(self.start_rng.uniform(low, high))
        return 100.

    def decide_stop(self, action):
        ppo_score = score = self.lap_policy.decide(self) if self.lap_policy else float(action[2])
        classical_score = None
        if self.mode == 50:
            threshold = (self.pit_motion or {}).get("classical_threshold", 60.)
            classical_score = float(np.clip((threshold - self.durability) / 20., -1., 1.))
            score = classical_score + .5 * score if self.residual_mix else .5 * (classical_score + score)
        if self.pit_decision_interval:
            if self.steps < self.next_pit_decision_step:
                return
            self.next_pit_decision_step = self.steps + self.pit_decision_interval
            self.pit_decision = score
        elif self.pit_every_step:
            if score > 0. and self.early_pit_signal_cost:
                timing = self.pit_priority_reward["timing"]
                self.pit_signal_cost = self.early_pit_signal_cost * (1. - self.pit_grip_benefit(timing))
            self.pit_streak = self.pit_streak + 1 if score > 0. else 0
            if self.pit_streak < self.pit_every_step:
                return
            self.pit_streak = 0
        else:
            self.lap_records[-1].update(pit_score=score, ppo_pit_score=ppo_score, classical_pit_score=classical_score)
        if score > 0.:
            self.training_pit_requests += 1
            self.pit_attempts.append(dict(before_lap=len(self.lap_records) + 1, time=self.simulated_seconds,
                                          durability=self.durability, pit_score=score))
            if self.brake_policy:
                self.brake_history.fill(0.)
                self.pit_requested_at = self.simulated_seconds
            else:
                self.request_stop(pit_score=score)

    def stop_corridor(self, distance, speed):
        """Check predicted swept body against the occupancy map, not a steering command."""
        _, x, y, yaw, _ = self.pose_row()
        scan = self.scanners[self.track]
        ds = np.linspace(0., distance, int(np.ceil(distance / .15)) + 1)
        # Bracket immediate straightening and a short persistence of current yaw rate.
        rate = float(self.raw["ang_vels_z"][0])
        headings = yaw + np.array([[0.], [rate]]) * np.minimum(ds / max(speed, 1.), .4)
        mid = (headings[:, 1:] + headings[:, :-1]) / 2
        def integrate(f):
            return np.pad(np.cumsum(f(mid) * np.diff(ds), axis=1), ((0, 0), (1, 0)))
        dx = x + integrate(np.cos) - scan.origin[0]
        dy = y + integrate(np.sin) - scan.origin[1]
        col = np.floor((dx * scan.orig_c + dy * scan.orig_s) / scan.map_resolution).astype(int)
        row = np.floor((-dx * scan.orig_s + dy * scan.orig_c) / scan.map_resolution).astype(int)
        if np.any((col < 0) | (row < 0) | (col >= scan.map_width) | (row >= scan.map_height)):
            return -1.
        car = race.race.PARAMS
        radius = .5 * np.hypot(car["length"], car["width"])
        return float(np.min(scan.dt[row, col]) - radius - .075 - np.sqrt(2.) * scan.map_resolution)

    def consider_braking(self, ppo):
        cfg = self.brake_policy
        if self.steps < self.next_brake_check:
            return 0.
        room, margin, aligned = self.pit_site()
        distance = room - margin
        retry = cfg.get("retry_seconds", 0.)
        dt = race.race.DT * race.race.CONTROL_REPEAT
        if retry:
            # Assess immediate risk, without requiring a full straight stopping corridor.
            speed = max(0., self.pose_row()[4])
            safe = bool(aligned and room >= max(1., cfg["forward_seconds"] * speed)
                        and self.curvature[self.segment] <= cfg["max_curvature"])
        else:
            safe = bool(aligned and margin >= 0. and all(
                self.curvature[self.ahead_segment(m)[0]] <= .07
                for m in np.arange(0., distance + 1.5, .5)))
        classical = cfg["map_vote"] * (1 if safe else -1)
        if "corridor_buffer" in cfg:
            clearance = self.stop_corridor(distance, speed)
            safe = bool(safe and clearance >= cfg["corridor_buffer"])
            attempt = self.pit_attempts[-1]
            normalized = float(np.tanh(ppo / cfg["vote_scale"]))
            classical = float(np.clip((clearance - cfg["corridor_buffer"]) / .8, 0., 1.)) if safe else -1.
            attempt.update(corridor_m=clearance, predicted_distance_m=float(distance),
                           normalized_ppo=normalized, map_brake_vote=classical if self.mode == 50 else None)
            if not safe:
                attempt["corridor_deferrals"] = attempt.get("corridor_deferrals", 0) + 1
                self.next_brake_check = self.steps + max(1, round(retry / dt))
                return cfg["risk_score_penalty"] * max(0., normalized)
        # Adjust only the brake decision. Keep the request and the 50/50 mix intact.
        penalty = 0. if safe else cfg.get("risk_score_penalty", 0.)
        adjusted = max(-1., ppo - penalty)
        if "corridor_buffer" in cfg:
            adjusted = normalized
        score = (classical + adjusted) * .5 if self.mode == 50 else adjusted
        if penalty:
            attempt = self.pit_attempts[-1]
            attempt["risk_checks"] = attempt.get("risk_checks", 0) + 1
            raw_score = (classical + ppo) * .5 if self.mode == 50 else ppo
            if raw_score > 0. and score <= 0.:
                attempt["risk_deferrals"] = attempt.get("risk_deferrals", 0) + 1
        if score <= 0.:
            if retry:
                self.next_brake_check = self.steps + max(1, round(retry / dt))
                attempt = self.pit_attempts[-1]
                attempt["deferrals"] = attempt.get("deferrals", 0) + 1
            return cfg["delay_per_s"] * (retry or dt) if safe else 0.
        attempt = self.pit_attempts[-1]
        attempt.update(approach_s=self.simulated_seconds - self.pit_requested_at,
                       brake_score=score, ppo_brake=ppo, brake_margin_m=float(margin),
                       brake_aligned=bool(aligned), safe_brake=safe)
        self.pit_requested_at = None
        self.request_stop(pit_score=attempt["pit_score"], approach_s=attempt["approach_s"])
        return 0. if safe else cfg["unsafe_start_cost"]

    def command(self, action):
        steering, throttle = np.clip(action, -1., 1.)
        # The actuator dead band lets both policies request zero speed.
        target = 0. if throttle <= -.95 else (1. + throttle) * self.speed_cap / 2.
        if (self.pit_motion and self.pending_stop is not None
                and self.pit_motion.get("braking_assist", not self.site_learning)):
            target *= np.clip(abs(self.pose_row()[4]) / self.speed_cap, 0., 1.)
        ppo = (float(steering * race.race.PARAMS["s_max"]), float(target))
        classical = None
        applied = ppo
        if self.mode == 50:
            steer, target = self.map_control(0., 1.)
            if self.pending_stop is not None:
                speed, room, aligned = self.line_clearance()
                distance = .2 * speed + speed ** 2 / (12. * self.grip_fraction())
                if aligned and speed <= 7. and room >= distance + 2.5:
                    self.classical_braking = True
                if self.classical_braking:
                    target = 0.
                elif aligned and room >= max(4., .75 * speed):
                    target = min(target, max(5.5, speed - .6))
            elif self.pit_stops:
                elapsed = self.simulated_seconds - self.pit_stops[-1]["service_finished_at_s"]
                if elapsed < 1.25:
                    target = min(target, 1.5 + 4. * elapsed)
            classical = (float(steer), float(target))
            if self.residual_mix:
                return self.corrected_command(classical, action)
            applied = tuple((a + b) / 2. for a, b in zip(classical, ppo))
        self.commands = dict(map=list(classical) if classical is not None else None, ppo=list(ppo),
                             final=list(applied))
        return applied

    def finish_stop(self):
        obs = super().finish_stop()
        self.tire_initial_durability = self.durability
        self.pit_stops[-1]["service_finished_at_s"] = self.simulated_seconds
        self.classical_braking = False
        return obs

    def pit_grip_benefit(self, timing):
        if self.pit_every_step:
            distance = max(1., self.progress - self.tire_start_progress)
            wear_per_lap = (self.tire_initial_durability - self.durability) * self.length / distance
            remaining = min(timing["forecast_laps"], max(0., self.race_laps - self.progress / self.length))
            weights = np.clip(remaining - np.arange(timing["forecast_laps"]), 0., 1.)
            laps = np.cumsum(weights)
        else:
            lap = self.lap_records[-1]
            wear_per_lap = max(0., lap["start_durability"] - lap["end_durability"])
            remaining = self.race_laps - len(self.lap_records)
            laps = np.arange(1, min(remaining, timing["forecast_laps"]) + 1)
            weights = 1.
        old = self.durability - wear_per_lap * laps
        fresh = 100. - wear_per_lap * laps
        cliff = timing["cliff_durability"]
        lost_grip = lambda durability: np.clip((cliff + 10. - durability) / 20., 0., 1.)
        return float(np.sum(weights * (lost_grip(old) - lost_grip(fresh))) / timing["forecast_laps"])

    def pit_time_estimate(self, forecast_laps):
        remaining = max(0., self.race_laps - self.progress / self.length)
        fractions = np.clip(remaining - np.arange(forecast_laps), 0., 1.)
        midpoints = np.cumsum(fractions) - .5 * fractions
        distance = max(0., self.progress - self.tire_start_progress)
        prior_distance = 10.
        wear_per_lap = ((self.tire_initial_durability - self.durability + prior_distance * self.wear_rate)
                        / (distance + prior_distance) * self.length)
        serviced_laps = {stop["before_lap"] for stop in self.pit_stops}
        fresh_laps = [lap["seconds"] for lap in self.lap_records[1:]
                      if lap["end_durability"] >= 70. and lap["lap"] not in serviced_laps]
        fresh_seconds = float(np.median(fresh_laps)) if fresh_laps else self.length / self.pit_forecast_pace
        corner_fraction = float(self.lens[self.curvature >= .03].sum() / self.length)
        old_grip = 1. - grip_loss(self.durability - wear_per_lap * midpoints, cliff=self.cliff)
        new_grip = 1. - grip_loss(100. - wear_per_lap * midpoints, cliff=self.cliff)
        saved = fresh_seconds * corner_fraction * float(
            np.sum(fractions * (1. / np.sqrt(old_grip) - 1. / np.sqrt(new_grip))))
        speed = max(0., self.pose_row()[4])
        stop = PIT_SECONDS + speed / TRANSITION_ACCEL_MPS2
        return saved, stop

    def step(self, action):
        self.pit_signal_cost = 0.
        self.pit_decision = None
        completed_stops = len(self.pit_stops)
        requests = len(self.pit_attempts)
        brake_cost = 0.
        if self.brake_policy and self.pit_requested_at is not None:
            brake_cost = self.consider_braking(float(action[3]))
        was_braking = self.pending_stop is not None
        ready = True
        if was_braking and self.site_learning:
            _, margin, aligned = self.pit_site()
            ready = aligned and margin >= 0.
        restarting = self.restart_fraction() > 0.
        speed_before = max(0., self.pose_row()[4]) if was_braking or restarting else 0.
        start = self.simulated_seconds
        progress_before = self.progress
        stabilize = was_braking and (self.brake_policy or {}).get("stability_per_s", 0.)
        if stabilize:
            prior_steer = float(self.previous_control[0])
        obs, reward, done, truncated, info = super().step(action)
        if stabilize:
            dx, dy = self.vec[self.segment]
            error = np.arctan2(dy, dx) - float(self.raw["poses_theta"][0])
            rate = abs(float(self.raw["ang_vels_z"][0]))
            change = abs(self.previous_control[0] - prior_steer)
            instability = (min(2., abs(np.arctan2(np.sin(error), np.cos(error))) / .2)
                           + .5 * min(2., rate / 1.5) + .25 * min(2., change / .12))
            cost = stabilize * race.race.DT * race.race.CONTROL_REPEAT * instability
            reward -= cost
            attempt = self.pit_attempts[-1]
            attempt["stability_cost"] = float(attempt.get("stability_cost", 0.) + cost)
        if self.brake_policy:
            obs["sensors"][-3] = float(self.pit_requested_at is not None)
        reward -= self.pit_signal_cost + brake_cost
        self.training_pit_signal_cost += self.pit_signal_cost
        serviced = len(self.pit_stops) > completed_stops
        priority = getattr(self, "pit_priority_reward", None)
        timing = priority.get("timing") if priority else None
        if timing and self.pit_decision_interval and self.pit_decision is not None:
            saved_s, stop_s = self.pit_time_estimate(timing["forecast_laps"])
            net = float(np.clip((saved_s - stop_s) / stop_s, -1., 1.))
            if self.pit_decision > 0.:
                self.pit_attempts[-1].update(estimated_time_saved_s=saved_s, estimated_stop_cost_s=stop_s,
                                             forecast_grip_benefit=max(0., net))
                reward += timing["request_cost"] * net
            else:
                reward -= timing["defer_cost"] * max(0., net)
        elif timing and len(self.pit_attempts) > requests:
            benefit = self.pit_grip_benefit(timing)
            self.pit_attempts[-1]["forecast_grip_benefit"] = benefit
            if self.lap_policy is None:
                reward -= timing["request_cost"] * (1. - benefit)
        if was_braking and not info["collision"]:
            if not timing:
                speed_after = max(0., self.pose_row()[4])
                reward += (priority["braking_per_mps"] if priority else .4) * (speed_before - speed_after)
            if priority:
                elapsed_driving = self.simulated_seconds - start
                if serviced:
                    elapsed_driving -= self.pit_stops[-1]["seconds"]
                reward -= priority["wait_per_second"] * max(0., elapsed_driving)
                if ready:
                    reward -= priority["progress_cost_per_meter"] * max(0., self.progress - progress_before)
                if self.site_learning:
                    # Keep emergency braking available. Penalize unsafe service, not collision avoidance.
                    if serviced:
                        _, margin, aligned = self.pit_site()
                        if not aligned or margin < 0.:
                            reward -= self.site_learning["unsafe_stop_cost"]
                    elif ready:
                        reward -= self.site_learning["target_cost_per_s"] * elapsed_driving * (
                            self.commands["ppo"][1] / self.speed_cap)
        if serviced:
            if timing:
                self.pit_stops[-1]["restart_progress_m"] = self.progress
            else:
                durability = self.pit_stops[-1]["swap_durability"]
                bonus = priority["service_bonus"] if priority else self.replacement_bonus
                reward += bonus * float(np.clip((82. - durability) / 30., 0., 1.))
        if self.pit_motion:
            obs["sensors"][-2] = self.restart_fraction()
            if (was_braking or restarting) and info["collision"]:
                reward -= self.pit_motion["collision_cost"]
            if restarting and not (serviced or info["collision"]):
                elapsed = self.simulated_seconds - start
                speed_after = max(0., self.pose_row()[4])
                reward -= max(0., speed_after - speed_before - self.pit_motion["restart_acceleration_mps2"] * elapsed)
                if timing and not (done or truncated) and obs["sensors"][-2] == 0.:
                    distance = self.progress - self.pit_stops[-1]["restart_progress_m"]
                    if distance >= timing["restart_progress_m"] and speed_after >= .5:
                        reward += timing["safe_restart_bonus"] * self.pit_attempts[-1]["forecast_grip_benefit"]
        if self.lap_policy and (done or truncated):
            self.lap_policy.finish(self, info["finished"])
        return obs, reward, done, truncated, info


WEAR_DRIVING = dict(low_mps=1.2, grace_s=.4, cost_per_s=4., recovery_mps=2.,
                    refund_fraction=.5, refund_cap=1.5, corner_per_m=.45,
                    clearance_m=.28, corner_curvature=.20, lateral_g=.85)


def sustained_grip_cost(loss, distance_laps, dt, config):
    exposure = np.clip((distance_laps - config["grace_laps"]) / config["ramp_laps"], 0., 1.)
    return float(dt * config["max_cost_per_s"] * exposure * np.clip(loss / .55, 0., 1.))


def timing_references():
    """Measure rolling lap splits on training maps only, never send them to the actor."""
    refs = {}
    for track in race.TRAIN:
        for pace in (8., 7., 6.):
            env = race.GuidelineEnv((track,), 0, 1827, pace, frames=4, laps=2)
            try:
                env.reset(seed=1827, options=dict(index=0, yaw_offset=0., initial_speed_mps=0.))
                origin = env.arc / env.length
                dist, times = [0.], [0.]
                while True:
                    _, _, done, timeout, info = env.step((0., 1.))
                    if env.progress / env.length > dist[-1]:
                        dist.append(env.progress / env.length)
                        times.append(env.simulated_seconds)
                    if done or timeout:
                        break
                if info["finished"] and dist[-1] >= 2.:
                    clock = np.interp(np.linspace(1., 2., 257), dist, times)
                    refs[track] = dict(origin=origin, pace=pace, clock=(clock - clock[0]).tolist())
                    break
            finally:
                env.close()
        if track not in refs:
            raise RuntimeError(f"No complete training reference for {track}")
    return refs


class CommonWearTrainingEnv(RecoveryEnv, LearnedControlWearEnv):
    braking_risk_weight = 5.
    driving_reward = None
    below_70_steps = below_50_steps = 0
    sustained_wear = None
    grip_cost_total = 0.
    timing_reward = None

    def timing_bonus(self, elapsed, pit, grip, info):
        cfg = self.timing_reward
        self.split_time += elapsed
        self.split_adjustment += elapsed * (1. - np.sqrt(grip))
        self.split_pit |= pit
        if info["collision"] or self.progress < self.next_split * self.length / cfg["sections"]:
            return 0.
        i = (self.next_split - 1) % cfg["sections"]
        self.next_split += 1
        corrected = self.split_time - self.split_adjustment
        target = self.split_targets[i]
        segment = 0.
        if not self.split_pit:
            self.lap_time_adjusted += corrected
            self.lap_target += target
            segment = cfg["segment_scale"] * (target - corrected) / (target + corrected)
        else:
            self.timing_stats["excluded_segments"] += 1
        self.split_time = self.split_adjustment = 0.
        self.split_pit = False
        lap = 0.
        if i == cfg["sections"] - 1:
            if self.lap_target > 0.:
                lap = cfg["lap_scale"] * (self.lap_target - self.lap_time_adjusted) / (
                    self.lap_target + self.lap_time_adjusted)
                self.timing_stats["scored_laps"] += 1
                self.timing_stats["min_lap"] = min(self.timing_stats["min_lap"], float(lap))
                self.timing_stats["max_lap"] = max(self.timing_stats["max_lap"], float(lap))
            self.lap_time_adjusted = self.lap_target = 0.
        self.timing_stats["segment_reward"] += float(segment)
        self.timing_stats["lap_reward"] += float(lap)
        return float(segment + lap)

    def reset(self, **kwargs):
        self.slow_time = self.slow_cost = 0.
        self.worn_distance = 0.
        if self.sustained_wear:
            order = self.sustained_wear["race_order"]
            self.race_laps = order[self.race_index % len(order)]
            self.race_index += 1
            self.horizons[self.race_laps]["starts"] += 1
        result = super().reset(**kwargs)
        if self.timing_reward:
            ref = self.timing_reward["references"][self.track]
            n = self.timing_reward["sections"]
            # Rotate the reference clock to this episode's actual random start.
            x = self.arc / self.length - ref["origin"] + np.arange(n + 1) / n
            clock = np.asarray(ref["clock"])
            self.split_targets = np.diff(np.floor(x) * clock[-1] +
                                         np.interp(x % 1., np.linspace(0., 1., len(clock)), clock))
            self.next_split = 1
            self.split_time = self.split_adjustment = self.lap_time_adjusted = 0.
            self.split_pit = False
            self.lap_target = 0.
        return result

    def step(self, action):
        cfg = self.driving_reward
        self.below_70_steps += int(self.durability < 70.)
        self.below_50_steps += int(self.durability < 50.)
        if not cfg:
            return super().step(action)
        start, progress = self.simulated_seconds, self.progress
        pit = self.pending_stop is not None or self.restart_fraction() > 0.
        curvature = float(self.curvature[self.segment])
        entry = max(0., self.pose_row()[4])
        loss = 1. - self.grip_fraction() if self.sustained_wear else 0.
        obs, reward, done, timeout, info = super().step(action)
        if self.timing_reward:
            reward += self.timing_bonus(self.simulated_seconds - start,
                                        pit or self.pending_stop is not None or self.restart_fraction() > 0.,
                                        1. - loss, info)
        if self.sustained_wear:
            stats = self.horizons[self.race_laps]
            stats["steps"] += 1
            stats["finishes"] += int(info["finished"])
            stats["collisions"] += int(info["collision"])
            stats["stalls"] += int(info["stalled"])
            stats["below_70_steps"] += int(loss > 0.)
            stats["max_laps"] = max(stats["max_laps"], len(self.lap_records))
            if loss <= 0. or self.durability >= 70.:
                self.worn_distance = 0.
            elif not pit and self.pending_stop is None and not self.restart_fraction():
                self.worn_distance += max(0., self.progress - progress)
                cost = sustained_grip_cost(loss, self.worn_distance / self.length,
                                           self.simulated_seconds - start, self.sustained_wear)
                self.grip_cost_total += cost
                reward -= cost
        if pit or self.pending_stop is not None or self.restart_fraction() > 0. or done or timeout:
            self.slow_time = self.slow_cost = 0.
            return obs, reward, done, timeout, info

        dt = self.simulated_seconds - start
        speed = max(0., self.pose_row()[4])
        advance = max(0., self.progress - progress)
        car = self.sim.agents[0]
        clear = np.min(self.raw["scans"][0] - car.side_distances) >= cfg["clearance_m"]
        safe = clear and max(entry, speed)**2 * curvature <= cfg["lateral_g"] * 9.81 * self.mu
        if speed < cfg["low_mps"]:
            self.slow_time += dt
            # Allow brief braking. Avoid encouraging acceleration into an obstacle.
            if clear and self.slow_time > cfg["grace_s"]:
                cost = dt * cfg["cost_per_s"] * (1. - speed / cfg["low_mps"])
                reward -= cost
                self.slow_cost += cost
        else:
            self.slow_time = 0.
            if speed >= cfg["recovery_mps"]:
                if safe and advance > 0.:
                    reward += min(cfg["refund_cap"], cfg["refund_fraction"] * self.slow_cost)
                self.slow_cost = 0.
        if safe and curvature >= cfg["corner_curvature"]:
            reward += cfg["corner_per_m"] * min(advance, max(entry, speed) * dt)
        return obs, reward, done, timeout, info


def train_wear(root, mode, steps, *, common_protocol=True):
    race.torch.set_num_threads(1)
    dry = root / f"ppo{mode}" / "phase_1"
    parent, config = race.read_model(dry)
    approval = read_json(dry / "selected.json")
    if race.digest(dry / "best.zip") != approval["checkpoint_sha256"]:
        raise ValueError("Phase 2 requires the exact validation-selected dry checkpoint.")
    output = root / f"ppo{mode}" / "phase_2"
    output.mkdir(parents=True, exist_ok=True)
    config.update(wear=True, wear_rate=race.CLIFF_WEAR_RATE, weights=dict(config["weights"], **WEAR_REWARD),
                  parent_sha256=approval["checkpoint_sha256"], wear_aware_map=mode == 50,
                  mixed_horizons=[10, 20])
    env = CommonWearTrainingEnv(race.TRAIN, mode, config["seed"], config["pace"], wear=True,
                          wear_rate=config["wear_rate"], frames=config["sensor_frames"], mixed_horizons=True,
                          stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                          residual_mix=config.get("residual_mix", True))
    env.stage = 1
    env.worn_starts = True
    env.weights.update(WEAR_REWARD)
    try:
        model = race.rebuild_sensor_history(parent, env, config["seed"], 1.5e-5, gamma=.999, gae_lambda=.98)
        if steps <= 0 or steps % model.n_steps:
            raise ValueError(f"Wear steps must be a positive multiple of {model.n_steps}.")
        with race.torch.no_grad():
            model.policy.log_std.copy_(race.torch.tensor([.045, .09, .18]).log())
            model.policy.action_net.bias[-1] = -.15
        model.save(output / "transferred.zip")
        model.learn(steps, reset_num_timesteps=False)
        model.save(output / "candidate.zip")
        race.race.write_json(output / "config.json", dict(config, training_steps=steps))
        race.race.write_json(output / "training_exposure.json", dict(tracks=env.exposure,
                             pit_stops=env.training_stops, min_durability=env.training_min_durability))
    finally:
        env.close()


def cover_training_tracks(root, mode):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_2"
    config = read_json(output / "config.json")
    env = CommonWearTrainingEnv(race.TRAIN, mode, config["seed"] + 1, config["pace"], wear=True,
                          wear_rate=config["wear_rate"], frames=config["sensor_frames"], mixed_horizons=True,
                          stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                          residual_mix=config.get("residual_mix", True))
    env.stage = 1
    env.worn_starts = True
    env.weights.update(WEAR_REWARD)
    try:
        # Short training segments cover every track even when a car can complete a long race.
        segment_steps = 2048
        source = output / "candidate.zip"
        model = race.race.PPO.load(source, env=TimeLimit(env, max_episode_steps=segment_steps), device="cpu",
                                  seed=config["seed"] + 1, learning_rate=5e-6)
        steps = len(race.TRAIN) * segment_steps
        model.learn(steps, reset_num_timesteps=False)
        if any(exposure["starts"] == 0 for exposure in env.exposure.values()):
            raise ValueError("Track coverage stage did not visit every training track.")
        model.save(output / "coverage_candidate.zip")
        race.race.write_json(output / "coverage_training.json", dict(steps=steps, tracks=env.exposure,
                             source_sha256=race.digest(source), checkpoint_sha256=race.digest(output / "coverage_candidate.zip"),
                             pit_stops=env.training_stops))
    finally:
        env.close()


def checked_lap_path(checkpoint):
    path = checkpoint.with_suffix(".pit.pt")
    if race.digest(path) != read_json(checkpoint.with_suffix(".json"))["pit_sha256"]:
        raise ValueError("Pit checkpoint does not match the driving checkpoint record.")
    return path


def evaluate_wear(root, mode, snapshot, split, laps, track, record_replays=True, *, cases=race.CASES, start_slots=None, save_root=None):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_2"
    case_folder = f"{laps:02}_laps" if cases == race.CASES else f"{laps:02}_laps_{cases}_cases"
    folder = (output if save_root is None else save_root / f"ppo{mode}") / split / case_folder / snapshot / track
    if (folder / "metrics.json").is_file():
        return read_json(folder / "episodes.json")
    config = read_json(output / "config.json")
    model = race.race.PPO.load(output / f"{snapshot}.zip", device="cpu") if mode else None
    lap_policy = None
    if mode and config.get("lap_ppo"):
        lap_policy = LapPPO(config["lap_ppo"], 0, training=False).load(
            checked_lap_path(output / f"{snapshot}.zip"))
    factory = (partial(LearnedControlWearEnv, residual_mix=config.get("residual_mix", True),
                       pit_motion=config.get("pit_motion"), lap_policy=lap_policy,
                       pit_decision_interval=config.get("pit_decision_interval", 0)) if mode else
               partial(InLinePitEnv, threshold=config.get("pit_motion", {}).get("classical_threshold", 60.)))
    factory = partial(factory, pit_every_step=config.get("pit_decision_interval") or config.get("pit_confirm_steps", 0))
    phase = race.test_phase((track,)) if split == "final" else race.Phase.DEVELOPMENT
    scenario = config.get("final_scenario", "combined") if split == "final" else "combined"
    rows = race.evaluate(model, (track,), mode, config["pace"], scenario, wear=True,
                         wear_rate=config["wear_rate"], frames=config["sensor_frames"], laps=laps, cases=cases,
                         phase=phase, start_slots=start_slots,
                         stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                         env_factory=factory, observe_dynamics=config.get("observe_dynamics", False),
                         replay_dir=folder / "replays" if split == "final" and record_replays else None)
    race.save_results(folder, rows)
    return rows


def report(rows, laps):
    return dict(**race.summary(rows), pit_stops=sum(len(row["pit_stops"]) for row in rows),
                pit_attempts=sum(len(row.get("pit_attempts", row["pit_stops"])) for row in rows),
                finishes_with_pit=sum(row["result"] == "finish" and bool(row["pit_stops"]) for row in rows),
                durability_bands=durability_report(rows),
                tracks={track: race.summary([row for row in rows if row["track"] == track])
                        for track in dict.fromkeys(row["track"] for row in rows)})


def common_dry_config(mode):
    return dict(mode=mode, seed=571, pace=8., sensor_frames=8, stall_penalty=60., tracks=race.TRAIN,
                stages=DRY_CURRICULUM, weights=dict(race.WEIGHTS, **DRY_REWARD, time=2.),
                initialization="random weights; PPO only")


def train_common_dry(root, mode):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_1"
    output.mkdir(parents=True, exist_ok=True)
    config = common_dry_config(mode)
    race.race.write_json(output / "config.json", config)
    env = ResidualDryTrainingEnv(race.TRAIN, mode, config["seed"], config["pace"], frames=config["sensor_frames"],
                                 stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                                 straight_progress=2.)
    env.stage = 1
    env.weights.update(DRY_REWARD)
    try:
        model = race.race.PPO("MultiInputPolicy", TimeLimit(env, max_episode_steps=2048), seed=config["seed"],
                             device="cpu", learning_rate=1.2e-4, n_steps=2048, batch_size=256,
                             gamma=.995, gae_lambda=.97, policy_kwargs=dict(
                                 features_extractor_class=race.WholeMapAndVisibility,
                                 net_arch=dict(pi=[64, 64], vf=[64, 64])))
        with race.torch.no_grad():
            model.policy.action_net.bias[1] = -.15
            model.policy.log_std.copy_(race.torch.tensor([-1.8, -1.35]))
        trials = []
        for index, (limit, steps) in enumerate(DRY_CURRICULUM, 1):
            env.speed_limit = limit
            model.set_env(model.get_env(), force_reset=True)
            model.learn(steps, reset_num_timesteps=False)
            trials.append(record_dry_stage(model, config, output, index))
            race.race.write_json(output / "training_exposure.json", env.exposure)
        race.race.write_json(output / "stages.json", trials)
    finally:
        env.close()


def record_dry_stage(model, config, output, index):
    folder = output / f"stage_{index}"
    folder.mkdir(exist_ok=True)
    model.save(folder / "checkpoint.zip")
    metrics = {}
    for name, factory in (("validation", ResidualDryEnv), ("stress_validation", ResidualDryStress)):
        rows = race.evaluate(model, race.VALID, config["mode"], config["pace"], "combined",
                             stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                             frames=config["sensor_frames"], env_factory=factory)
        race.save_results(folder / name, rows)
        metrics[name] = race.summary(rows)
    return dict(stage=index, step=model.num_timesteps, **metrics)


def refine_dry(root, mode, source_stage, steps):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_1"
    trials = read_json(output / "stages.json")
    if len(trials) > len(DRY_CURRICULUM):
        return
    config = read_json(output / "config.json")
    env = AlignedDryTrainingEnv(race.TRAIN, mode, config["seed"], config["pace"], frames=config["sensor_frames"],
                                stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                                straight_progress=2.)
    env.stage = 1
    env.speed_limit = 14.
    env.weights.update(DRY_REWARD)
    try:
        source = output / f"stage_{source_stage}" / "checkpoint.zip"
        model = race.race.PPO.load(source, env=TimeLimit(env, max_episode_steps=2048), device="cpu",
                                  seed=config["seed"], learning_rate=5e-5)
        model.learn(steps, reset_num_timesteps=False)
        trials.append(record_dry_stage(model, config, output, len(DRY_CURRICULUM) + 1))
        race.race.write_json(output / "stages.json", trials)
        race.race.write_json(output / "refinement_exposure.json", env.exposure)
    finally:
        env.close()


def choose_common_dry(root):
    trials = {mode: read_json(root / f"ppo{mode}" / "phase_1" / "stages.json") for mode in MODES}
    paired_trials = list(zip(*(trials[mode] for mode in MODES), strict=True))

    def rank(pair):
        basic = [t["validation"]["finishes"] for t in pair]
        stress = [t["stress_validation"]["finishes"] for t in pair]
        timing = sum(t["validation"]["mean_race_s"] or 1000. for t in pair)
        return min(basic), sum(basic), min(stress), sum(stress), -timing

    pair = max(paired_trials, key=rank)
    selections = {}
    for mode, pick in zip(MODES, pair, strict=True):
        target = root / f"ppo{mode}" / "phase_1"
        source = target / f"stage_{pick['stage']}" / "checkpoint.zip"
        (target / "best.zip").write_bytes(source.read_bytes())
        selections[mode] = dict(pick, checkpoint_sha256=race.digest(source))
        race.race.write_json(target / "selected.json", selections[mode])
    return selections


def evaluate_common_dry(root, mode, track):
    race.torch.set_num_threads(1)
    config = read_json(root / f"ppo{mode or 50}" / "phase_1" / "config.json")
    output = root / f"ppo{mode}" / "phase_1"
    pick = read_json(output / "selected.json") if mode else None
    subdirectory = output / "final" / f"stage_{pick['stage']}" if pick is not None else output / "final"
    path = subdirectory / track
    if (path / "metrics.json").is_file():
        return read_json(path / "episodes.json")
    model = race.race.PPO.load(root / f"ppo{mode}" / "phase_1" / "best.zip", device="cpu") if mode else None
    rows = race.evaluate(model, (track,), mode, config["pace"], "combined", phase=race.test_phase((track,)),
                         stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                         frames=config["sensor_frames"], env_factory=ResidualDryEnv, replay_dir=path / "replays")
    race.save_results(path, rows)
    return rows


def same_starts(groups):
    starts = [tuple((row["track"], row["case"], row["seed"], row["start_index"], row["yaw_rad"],
                     row["initial_speed_mps"], row["initial_durability"]) for row in rows) for rows in groups]
    if len(set(starts)) != 1:
        raise ValueError("The compared policies must use the same starts.")


def run_common(root, steps, workers):
    configs = {mode: common_dry_config(mode) for mode in MODES}
    baseline = root / "ppo0" / "phase_2"
    baseline.mkdir(parents=True, exist_ok=True)
    race.race.write_json(baseline / "config.json", dict(configs[50], mode=0, wear_rate=race.CLIFF_WEAR_RATE))
    lock = root / "protocol.json"
    final_tracks = tuple(read_json(lock).get("test_tracks", race.PREVIOUS_FINAL)) if lock.exists() else race.FINAL
    race.test_phase(final_tracks)
    plan = dict(dry_curriculum=DRY_CURRICULUM, common_dry_rewards=DRY_REWARD,
                dry_initialization="random weights; no teacher commands", learned_residual_fraction=.5,
                training_tracks=race.TRAIN, validation_tracks=race.VALID, test_tracks=final_tracks,
                cases_per_track=race.CASES, wear_rate=race.CLIFF_WEAR_RATE, wear_steps=steps,
                coverage_steps=len(race.TRAIN) * 2048, wear_rewards=WEAR_REWARD,
                pit_service_seconds=2., dry_speed_cap=race.SPEED_CAP)
    if lock.exists() and read_json(lock) != json.loads(json.dumps(plan)):
        raise ValueError("This output directory is already locked to a different protocol.")
    race.race.write_json(lock, plan)
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
        dry_training = [pool.submit(train_common_dry, root, mode) for mode in MODES
                        if not (root / f"ppo{mode}" / "phase_1" / "stages.json").is_file()]
        for future in dry_training:
            future.result()
    sources = choose_common_dry(root)
    ready = all(sources[mode]["validation"]["finishes"] == 40 for mode in MODES)
    race.race.write_json(root / "phase_1_gate.json", dict(reached_40_of_40=ready, policies=sources))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dry_trials = {mode: [pool.submit(evaluate_common_dry, root, mode, track) for track in final_tracks]
                      for mode in (0, *MODES)}
        dry_rows = {mode: [row for future in tasks for row in future.result()] for mode, tasks in dry_trials.items()}
    same_starts(dry_rows.values())
    dry_result = {mode: report(rows, 1) for mode, rows in dry_rows.items()}
    race.race.write_json(root / "phase_1_comparison.json", dry_result)
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
        trainings = [pool.submit(train_wear, root, mode, steps) for mode in MODES
                     if not (root / f"ppo{mode}" / "phase_2" / "training_exposure.json").is_file()]
        for future in trainings:
            future.result()
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
        coverage = [pool.submit(cover_training_tracks, root, mode) for mode in MODES
                    if not (root / f"ppo{mode}" / "phase_2" / "coverage_training.json").is_file()]
        for future in coverage:
            future.result()
    selected = {0: "classical", 50: "coverage_candidate", 100: "coverage_candidate"}
    for mode in MODES:
        target = root / f"ppo{mode}" / "phase_2"
        trace = read_json(target / "coverage_training.json")
        if trace["checkpoint_sha256"] != race.digest(target / "coverage_candidate.zip"):
            raise ValueError("The matched checkpoint changed after training.")
    race.race.write_json(root / "phase_2_checkpoints.json", {mode: read_json(
        root / f"ppo{mode}" / "phase_2" / "coverage_training.json") for mode in MODES})
    wear_result = {}
    for split, laps, tracks in (("validation", 20, race.VALID), ("final", 10, final_tracks),
                                ("final", 20, final_tracks)):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            trials = {mode: [pool.submit(evaluate_wear, root, mode, selected[mode], split, laps, track)
                             for track in tracks] for mode in (0, *MODES)}
            rows = {mode: [row for future in futures for row in future.result()] for mode, futures in trials.items()}
        same_starts(rows.values())
        wear_result.setdefault(split, {})[laps] = {mode: report(group, laps) for mode, group in rows.items()}
        race.race.write_json(root / "comparison.json", dict(dry=dry_result, wear=wear_result))


class DryPPOUpdateLog(BaseCallback):
    """Save SB3's policy diagnostics after each completed rollout update."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream
        self.last_written_step = None

    def _write_update(self):
        values = self.model.logger.name_to_value
        step = self.model.num_timesteps
        if step == self.last_written_step or "train/approx_kl" not in values:
            return
        record = dict(step=step, approx_kl=float(values["train/approx_kl"]),
                      clip_fraction=float(values["train/clip_fraction"]),
                      learning_rate=float(values["train/learning_rate"]))
        self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()
        self.last_written_step = step

    def _on_rollout_start(self):
        self._write_update()

    def _on_training_end(self):
        self._write_update()

    def _on_step(self):
        return True


def evaluate_dry_checkpoint_track(checkpoint, mode, track, pace, frames, stall_penalty, time_cost,
                                  speed_cap, observe_dynamics):
    race.torch.set_num_threads(1)
    model = race.race.PPO.load(checkpoint, device="cpu")
    return race.evaluate(model, (track,), mode, pace, "combined", frames=frames,
                         stall_penalty=stall_penalty, time_cost=time_cost,
                         env_factory=partial(race.GuidelineEnv, speed_cap=speed_cap),
                         observe_dynamics=observe_dynamics)


def finish_dry_validation(folder, result, rows):
    race.save_results(folder / "validation", rows)
    result["validation"] = race.summary(rows)
    race.race.write_json(folder / "checkpoint.json", result)
    return result


def validate_dry_blocks(root, block, pair, workers):
    started = perf_counter()
    jobs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for mode, result in pair.items():
            if "validation" in result:
                continue
            folder = root / f"ppo{mode}" / "phase_1" / f"block_{block:02}"
            config = read_json(folder / "config.json")
            jobs[mode] = (folder, [pool.submit(
                evaluate_dry_checkpoint_track, folder / "checkpoint.zip", mode, track, config["pace"],
                config["sensor_frames"], config["stall_penalty"], config["weights"]["time"],
                result.get("training_speed_cap", race.SPEED_CAP), config["observe_dynamics"])
                for track in race.VALID])
        for mode, (folder, tracks) in jobs.items():
            rows = [row for job in tracks for row in job.result()]
            finish_dry_validation(folder, pair[mode], rows)
    if jobs:
        print(dict(dry_validation_block=block, workers=workers,
                   wall_seconds=round(perf_counter() - started, 2)), flush=True)


def train_completion_block(root, mode, block, level, parent_block, steps_before, steps, speed_profile=None,
                           generalization=False, observe_dynamics=False, recovery_learning_rate=None, staged=False,
                           reverse_probability=None, defer_validation=False):
    race.torch.set_num_threads(1)
    protocol = read_json(root / "completion_protocol.json")
    observe_start_xy = bool(protocol.get("start_xy_png"))
    observe_map_features = bool(protocol.get("map_feature_observation"))
    observe_map_pose = bool(protocol.get("map_pose_observation"))
    observe_road_geometry = bool(protocol.get("road_geometry_observation"))
    cosine = protocol.get("cosine_learning_rate")
    fixed_rate = protocol.get("fixed_learning_rate")
    speed_caps = protocol.get("training_speed_caps")
    speed_cap = speed_caps[level] if speed_caps else race.SPEED_CAP
    if reverse_probability is None:
        reverse_probability = protocol.get("reverse_training_probability", 0.)
    output = root / f"ppo{mode}" / "phase_1"
    folder = output / f"block_{block:02}"
    measurement = folder / "checkpoint.json"
    pending = folder / "training_checkpoint.json"
    if defer_validation and not measurement.is_file() and pending.is_file():
        measurement = pending
    if measurement.is_file():
        saved = read_json(measurement)
        if (saved["level"] != level or saved["parent_block"] != parent_block
                or saved["step"] != steps_before + steps or saved["block_steps"] != steps
                or saved.get("speed_profile") != (list(speed_profile) if speed_profile else None)
                or saved.get("generalization", False) != generalization
                or saved.get("observe_dynamics", False) != observe_dynamics
                or saved.get("observe_start_xy", False) != observe_start_xy
                or saved.get("observe_map_features", False) != observe_map_features
                or saved.get("observe_map_pose", False) != observe_map_pose
                or saved.get("observe_road_geometry", False) != observe_road_geometry
                or saved.get("cosine_learning_rate") != cosine
                or saved.get("fixed_learning_rate") != fixed_rate
                or saved.get("training_speed_cap", race.SPEED_CAP) != speed_cap
                or saved.get("reverse_training_probability", 0.) != reverse_probability
                or saved.get("recovery_learning_rate") != recovery_learning_rate
                or saved.get("staged", False) != staged
                or saved["checkpoint_sha256"] != race.digest(folder / "checkpoint.zip")):
            raise ValueError("The completion checkpoint no longer matches the training plan.")
        return saved
    setup_started = perf_counter()
    levels = STAGED_LEVELS if staged else COMPLETION_LEVELS
    time_cost, straight_bonus = levels[level]
    speed_bonus = 0.
    if speed_profile is not None:
        time_cost, speed_bonus, straight_bonus = speed_profile
    config = common_dry_config(mode)
    config.update(seed=827, sensor_frames=4, residual_mix=False, stages=levels,
                  weights=dict(race.WEIGHTS, **COMPLETION_REWARD, time=time_cost),
                  observe_dynamics=observe_dynamics)
    folder.mkdir(parents=True, exist_ok=True)
    corner_practice = generalization and (not staged or level >= 2)
    environment = GeneralizationTrainingEnv if corner_practice else CompletionTrainingEnv
    env = environment(race.TRAIN, mode, config["seed"] + block - 1, config["pace"],
                      frames=config["sensor_frames"], stall_penalty=config["stall_penalty"],
                      time_cost=time_cost, speed_progress=speed_bonus, straight_progress=straight_bonus,
                      observe_dynamics=observe_dynamics, observe_start_xy=observe_start_xy, speed_cap=speed_cap,
                      observe_map_features=observe_map_features, observe_map_pose=observe_map_pose,
                      observe_road_geometry=observe_road_geometry)
    env.recovery_starts = corner_practice if staged else generalization or level > 0
    env.reverse_probability = reverse_probability
    env.vary_training_starts = env.recovery_starts
    if corner_practice:
        env.stage = int(level >= (3 if staged else 1))
        if staged:
            env.ordinary_start_fraction = STAGED_ORDINARY_START_FRACTION
    env.weights.update(COMPLETION_REWARD)
    try:
        wrapped = TimeLimit(env, max_episode_steps=4096)
        if block == 1 and not (output / "block_00" / "checkpoint.json").is_file():
            model = race.race.PPO("MultiInputPolicy", wrapped, seed=config["seed"], device="cpu",
                                 learning_rate=fixed_rate or 1.2e-4, n_steps=2048, batch_size=256, gamma=.999,
                                 gae_lambda=.98, clip_range=.15, target_kl=.015,
                                 policy_kwargs=dict(features_extractor_class=race.WholeMapAndVisibility,
                                                                  net_arch=dict(pi=[64, 64], vf=[64, 64])))
            with race.torch.no_grad():
                model.policy.action_net.bias[1] = -.35
                model.policy.log_std.copy_(race.torch.tensor([-1.8, -1.35]))
        else:
            previous = output / f"block_{parent_block:02}"
            weights = previous / "checkpoint.zip"
            previous_record = read_json(previous / "checkpoint.json")
            if race.digest(weights) != previous_record["checkpoint_sha256"]:
                raise ValueError("The previous block must come from this completion study.")
            seed = config["seed"] + block - 1
            if observe_dynamics and not previous_record.get("observe_dynamics", False):
                parent = race.race.PPO.load(weights, device="cpu", clip_range=.15, target_kl=.015)
                model = race.rebuild_sensor_history(parent, wrapped, seed, parent.learning_rate, preserve_optimizer=True)
            else:
                optimizer_settings = ({"learning_rate": recovery_learning_rate}
                                      if recovery_learning_rate is not None else {})
                model = race.race.PPO.load(weights, env=wrapped, device="cpu", seed=seed,
                                          clip_range=.15, target_kl=.015, **optimizer_settings)
            model.num_timesteps = steps_before
        model.observe_start_xy = observe_start_xy
        model.observe_map_features = observe_map_features
        model.observe_map_pose = observe_map_pose
        model.observe_road_geometry = observe_road_geometry
        if fixed_rate is not None:
            model.learning_rate = fixed_rate
            model._setup_lr_schedule()
            for group in model.policy.optimizer.param_groups:
                group["lr"] = fixed_rate
        if cosine:
            # SB3 progress is relative to this learn() call's cumulative endpoint.
            # Rebind it even when the selected parent came from an earlier block.
            endpoint = steps_before + steps
            schedule = partial(cumulative_cosine_rate, block_end_step=endpoint, **cosine)
            model.learning_rate = schedule
            model._setup_lr_schedule()
            start_rate = schedule(1. - steps_before / endpoint)
            for group in model.policy.optimizer.param_groups:
                group["lr"] = start_rate
        learning_started = perf_counter()
        with (folder / "ppo_updates.jsonl").open("w", encoding="utf-8") as diagnostics:
            model.learn(steps, reset_num_timesteps=False, callback=DryPPOUpdateLog(diagnostics))
        learning_seconds = perf_counter() - learning_started
        if model.num_timesteps != steps_before + steps:
            raise ValueError("The training block did not use the planned step budget.")
        model.save(folder / "checkpoint.zip")
        exposure = env.exposure
    finally:
        env.close()
    result = dict(block=block, level=level, parent_block=parent_block, step=model.num_timesteps, block_steps=steps,
                  speed_profile=speed_profile, generalization=generalization,
                  observe_dynamics=observe_dynamics, observe_start_xy=observe_start_xy,
                  corner_starts=env.corner_starts, offset_starts=env.offset_starts,
                  target_kl=.015, clip_range=.15,
                  setup_wall_seconds=round(learning_started - setup_started, 2),
                  learning_wall_seconds=round(learning_seconds, 2),
                  training_finishes={track: exposure[track]["finishes"] for track in race.TRAIN},
                  checkpoint_sha256=race.digest(folder / "checkpoint.zip"))
    if cosine:
        end_rate = model.policy.optimizer.param_groups[0]["lr"]
        if abs(end_rate - schedule(0.)) > 1.e-12:
            raise ValueError("Dry optimizer did not follow the cumulative cosine schedule.")
        result.update(cosine_learning_rate=cosine, learning_rate_start=start_rate, learning_rate_end=end_rate)
        config.update(cosine_learning_rate=cosine, learning_rate=end_rate)
    if fixed_rate is not None:
        end_rate = model.policy.optimizer.param_groups[0]["lr"]
        if abs(end_rate - fixed_rate) > 1.e-12:
            raise ValueError("Dry optimizer did not preserve the fixed learning rate.")
        result.update(fixed_learning_rate=fixed_rate, learning_rate_start=fixed_rate, learning_rate_end=end_rate)
        config.update(learning_rate=end_rate)
    if recovery_learning_rate is not None:
        result["recovery_learning_rate"] = recovery_learning_rate
        config["learning_rate"] = recovery_learning_rate
    if staged:
        result["staged"] = True
    if observe_map_features:
        result["observe_map_features"] = config["observe_map_features"] = True
    if observe_map_pose:
        result["observe_map_pose"] = config["observe_map_pose"] = True
    if observe_road_geometry:
        result["observe_road_geometry"] = config["observe_road_geometry"] = True
    if speed_caps:
        result["training_speed_cap"] = config["training_speed_cap"] = speed_cap
    if reverse_probability or protocol.get("reverse_curriculum"):
        result.update(reverse_training_probability=reverse_probability, training_direction_starts=env.direction_starts)
        config["reverse_training_probability"] = reverse_probability
    if staged and corner_practice:
        result["ordinary_start_fraction"] = env.ordinary_start_fraction
    race.race.write_json(folder / "training_exposure.json", exposure)
    race.race.write_json(folder / "config.json", config)
    if defer_validation:
        race.race.write_json(pending, result)
        return result
    rows = race.evaluate(model, race.VALID, mode, config["pace"], "combined", frames=config["sensor_frames"],
                         stall_penalty=config["stall_penalty"], time_cost=time_cost,
                         env_factory=partial(race.GuidelineEnv, speed_cap=speed_cap),
                         observe_dynamics=observe_dynamics)
    return finish_dry_validation(folder, result, rows)


def completion_validation_rows(root, mode, block):
    return read_json(root / f"ppo{mode}" / "phase_1" / f"block_{block:02}" / "validation" / "episodes.json")


def completion_speed_delta(root, mode, candidate, reference):
    rows = completion_validation_rows(root, mode, candidate)
    previous = completion_validation_rows(root, mode, reference)
    same_starts((rows, previous))
    difference = race.paired(rows, previous)
    if len(difference) != len(race.VALID) * race.CASES:
        raise ValueError("The speed gate requires all paired validation starts to finish.")
    return float(np.mean(difference))


def completion_speed_deltas(root, candidate, reference):
    return {mode: completion_speed_delta(root, mode, candidate, reference) for mode in MODES}


def dry_speed_baseline(root):
    folder = root / "phase_1_baseline"
    if not (folder / "metrics.json").is_file():
        race.torch.set_num_threads(1)
        rows = race.evaluate(None, race.VALID, 0, 8., DRY_SPEED_TARGET["scenario"], stall_penalty=60., frames=4)
        race.save_results(folder, rows)
    return read_json(folder / "episodes.json")


def load_dry_resume_decisions(root):
    path = root / "phase_1_manual_resumes.json"
    if not path.exists():
        return {}
    entries = read_json(path)
    decisions = {entry["after_block"]: entry["checkpoint_block"] for entry in entries}
    if len(decisions) != len(entries) or any(not 1 <= source <= after for after, source in decisions.items()):
        raise ValueError("Each manually approved checkpoint must already exist at its resume boundary.")
    return decisions


def evaluate_completion_stress(root, mode, block, observe_dynamics=False):
    race.torch.set_num_threads(1)
    folder = root / "phase_1_qualification" / f"block_{block:02}" / str(mode)
    if (folder / "metrics.json").is_file():
        return read_json(folder / "episodes.json")
    source = root / f"ppo{mode}" / "phase_1" / f"block_{block:02}" / "checkpoint.zip"
    model = race.race.PPO.load(source, device="cpu")
    speed_cap = read_json(source.with_suffix(".json")).get("training_speed_cap", race.SPEED_CAP)
    rows = race.evaluate(model, race.VALID, mode, 8., "combined", frames=4, stall_penalty=60.,
                         env_factory=partial(StressStarts, speed_cap=speed_cap), observe_dynamics=observe_dynamics)
    for row in rows:
        row["yaw_rad"] *= 2.
        row["initial_speed_mps"] += 2.
    race.save_results(folder, rows)
    return rows


def completion_stress_metrics(root, block, workers, observe_dynamics=False):
    cached = root / "phase_1_qualification" / f"block_{block:02}"
    if all((cached / str(mode) / "metrics.json").is_file() for mode in MODES):
        qualification = {mode: read_json(cached / str(mode) / "episodes.json") for mode in MODES}
    else:
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
            jobs = {mode: pool.submit(evaluate_completion_stress, root, mode, block, observe_dynamics) for mode in MODES}
            qualification = {mode: job.result() for mode, job in jobs.items()}
    same_starts(qualification.values())
    return {mode: race.summary(rows) for mode, rows in qualification.items()}


def independent_stress_metrics(root, parents, workers, observe_dynamics):
    with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
        jobs = {mode: pool.submit(evaluate_completion_stress, root, mode, parents[mode], observe_dynamics)
                for mode in MODES}
        rows = {mode: job.result() for mode, job in jobs.items()}
    same_starts(rows.values())
    return {mode: race.summary(group) for mode, group in rows.items()}


def select_dry_parents(root, parents, block, *, first_block_at_cap=None):
    selected = parents.copy()
    for mode in MODES:
        rows = completion_validation_rows(root, mode, block)
        if first_block_at_cap is not None and parents[mode] and parents[mode] < first_block_at_cap:
            if all(row["result"] == "finish" for row in rows):
                selected[mode] = block
            continue
        previous = completion_validation_rows(root, mode, parents[mode]) if parents[mode] else None
        if previous is not None:
            same_starts((rows, previous))
        if race.improves(rows, previous):
            selected[mode] = block
    return selected


def copy_dry_refinement_parent(root, source, selection):
    for mode in MODES:
        stats = selection["models"][str(mode)]
        block = selection.get("checkpoint_blocks", {}).get(str(mode), selection["block"])
        old = source / f"ppo{mode}" / "phase_1" / f"block_{block:02}"
        if stats["validation"]["finishes"] != len(race.VALID) * race.CASES:
            raise ValueError("The refinement parent must already pass all dry validation cases.")
        if race.digest(old / "checkpoint.zip") != stats["checkpoint_sha256"]:
            raise ValueError("The refinement parent does not match the validation selection.")
        new = root / f"ppo{mode}" / "phase_1" / "block_00"
        (new / "validation").mkdir(parents=True, exist_ok=True)
        if not (new / "checkpoint.zip").exists():
            copyfile(old / "checkpoint.zip", new / "checkpoint.zip")
        if race.digest(new / "checkpoint.zip") != stats["checkpoint_sha256"]:
            raise ValueError("The stored refinement parent has a different hash.")
        copyfile(old / "validation" / "episodes.json", new / "validation" / "episodes.json")
        race.race.write_json(new / "checkpoint.json", stats)


def run_completion_study(root, blocks, workers, *, train_to_target=False, generalization=False, refine_from=None,
                         observe_dynamics=False, staged=False, observe_start_xy=False, initial_learning_rate=None,
                         fixed_learning_rate=None, speed_cap_curriculum=False, reverse_training=False,
                         map_feature_observation=False, road_geometry_observation=False, reverse_curriculum=False,
                         map_pose_observation=False, validation_workers=1, review_after=None):
    budget = blocks * COMPLETION_STEPS
    levels = STAGED_LEVELS if staged else COMPLETION_LEVELS
    first_speed_level = 3 if staged else 1
    lock = root / "completion_protocol.json"
    registered = read_json(lock) if lock.is_file() else None
    selection_rule = root / "phase_1_independent_selection.json"
    independent = read_json(selection_rule) if selection_rule.is_file() else None
    if independent is None and staged and registered is None:
        independent = dict(after_block=0)
    plan = dict(modes=list(MODES), seed=827, initialization="random; no teacher or prior checkpoint",
                mix_50="arithmetic mean of classical and PPO commands", sensor_frames=4,
                steps_per_model=budget, initial_block_steps=COMPLETION_STEPS,
                speed_block_steps=COMPLETION_SPEED_STEPS, completion_reward=COMPLETION_REWARD,
                levels=levels, train_tracks=race.TRAIN, validation_tracks=race.VALID,
                completions_per_track=COMPLETIONS_PER_TRACK, validation_cases_per_track=race.CASES,
                speed_gate="both policies must finish all validation starts and maintain paired mean lap time",
                vehicle_speed_cap=race.SPEED_CAP)
    if registered is None:
        plan.update(test_tracks=race.FINAL, reserve_tracks=race.RESERVE, test_scenarios=race.FINAL_SCENARIOS)
    elif "test_tracks" in registered:
        final_tracks, reserve_tracks = completion_test_tracks(registered)
        plan.update(test_tracks=final_tracks, reserve_tracks=reserve_tracks)
        if "test_scenarios" in registered:
            plan["test_scenarios"] = registered["test_scenarios"]
    if generalization:
        plan["generalization"] = dict(training_map_rotations_deg=[0, 90, 180, 270],
                                      reward="common corner load and alignment costs",
                                      corner_start_probability=CORNER_FRACTIONS,
                                      stress_validation="double yaw error and add 2 m/s to initial speed")
    if observe_dynamics:
        plan["dynamics_observation"] = list(race.DYNAMICS_CHANNELS)
    if observe_start_xy:
        plan["start_xy_png"] = "fixed normalized spawn xy in the padded and rotated PNG, top-left origin"
    if map_feature_observation or (registered or {}).get("map_feature_observation"):
        plan["map_feature_observation"] = dict(occupancy_grid_size=race.MAP_FEATURE_SIZE,
                                               pose_channels=list(race.MAP_POSE_CHANNELS))
    if map_pose_observation or (registered or {}).get("map_pose_observation"):
        plan["map_pose_observation"] = list(race.MAP_POSE_CHANNELS)
    if road_geometry_observation or (registered or {}).get("road_geometry_observation"):
        plan["road_geometry_observation"] = dict(preview_m=race.ROAD_PREVIEW_METERS,
                                                 side_clearance="left and right LiDAR clearance from body")
    if staged:
        plan["training_stages"] = list(STAGED_NAMES)
        if speed_cap_curriculum or (registered or {}).get("training_speed_caps"):
            plan["training_speed_caps"] = STAGED_TRAINING_SPEED_CAPS
        if reverse_training or (registered or {}).get("reverse_training_probability"):
            plan["reverse_training_probability"] = .5
        if reverse_curriculum or (registered or {}).get("reverse_curriculum"):
            plan["reverse_curriculum"] = [0., .10, .20, .30]
        fixed_rate = fixed_learning_rate if fixed_learning_rate is not None else (registered or {}).get("fixed_learning_rate")
        if fixed_rate is not None:
            plan["fixed_learning_rate"] = fixed_rate
        elif registered is None or "cosine_learning_rate" in registered or initial_learning_rate is not None:
            saved_schedule = (registered or {}).get("cosine_learning_rate", {})
            start_rate = (initial_learning_rate if initial_learning_rate is not None
                          else saved_schedule.get("start_rate", 1.2e-4))
            plan["cosine_learning_rate"] = dict(start_step=0, end_step=budget,
                                                start_rate=start_rate, end_rate=3.e-5)
    selection = None
    if refine_from is not None:
        selection = read_json(refine_from / "phase_1_selection.json")
        plan["initialization"] = "continue jointly validated dry weights"
        plan["refinement_parent"] = dict(run=str(refine_from.resolve()), block=selection["block"],
                                         sha256={mode: selection["models"][str(mode)]["checkpoint_sha256"]
                                                 for mode in MODES})
    if registered is not None and registered != json.loads(json.dumps(plan)):
        raise ValueError("The output folder uses a different completion protocol.")
    if not lock.is_file() and any(root.iterdir()):
        raise ValueError("Use a new output folder for the fresh completion study.")
    race.race.write_json(lock, plan)
    if independent is not None:
        if not staged or refine_from is not None:
            raise ValueError("Independent checkpoint selection requires the staged study.")
        race.race.write_json(selection_rule, independent)
    if selection is not None:
        copy_dry_refinement_parent(root, refine_from, selection)
    race.race.write_json(root / "update_policy.json", dict(target_kl=.015, clip_range=.15,
                         required_consecutive_validations=2, speed_gate=plan["speed_gate"],
                         rollback="best validated checkpoint per policy"
                                  if independent is not None else "last accepted pair with full validation"))
    target = None
    baseline = None
    if train_to_target:
        target_path = root / "phase_1_target_protocol.json"
        if (root / "phase_1_selection.json").exists() and not target_path.exists():
            raise ValueError("The speed target must be declared before the final test is opened.")
        race.race.write_json(target_path, DRY_SPEED_TARGET)
        baseline = dry_speed_baseline(root)
    level = int(selection is not None)
    progress = []
    counts = {mode: dict.fromkeys(race.TRAIN, 0) for mode in MODES}
    complete = False
    streak = 0
    stable = dict(block=0, level=level) if selection is not None else None
    parent_block = 0
    parents = None
    target_blocks = None
    expected = len(race.VALID) * race.CASES
    executed_steps = 0
    speed_trials = 0
    reverse_schedule = plan.get("reverse_curriculum")
    reverse_level = reverse_streak = 0
    speed_caps = plan.get("training_speed_caps")
    first_block_at_cap = 1 if speed_caps else None
    manual_resumes = load_dry_resume_decisions(root)
    recovery_path = root / "phase_1_recovery_protocol.json"
    recovery = read_json(recovery_path) if recovery_path.is_file() else None
    while executed_steps < budget or (train_to_target and target is None):
        if train_to_target and selection is not None and executed_steps >= budget:
            # Retaining a pair for the next update and qualifying it for evaluation use different criteria.
            choice = select_corner_refinement(root, progress, workers, observe_dynamics, required=False)
            if choice is not None:
                target = choice["block"]
                break
        block = len(progress) + 1
        if independent is not None and block == independent["after_block"] + 1:
            parents = dict.fromkeys(MODES, parent_block)
            for record in progress:
                if record["level"] == level:
                    parents = select_dry_parents(root, parents, record["block"])
            print(dict(independent_checkpoints_from_block=block, parent_blocks=parents), flush=True)
        block_steps = COMPLETION_SPEED_STEPS if level else COMPLETION_STEPS
        recovery_learning_rate = None
        if recovery is not None and block > recovery["after_block"]:
            block_steps = COMPLETION_SPEED_STEPS
            if "cosine_learning_rate" not in plan and "fixed_learning_rate" not in plan:
                recovery_learning_rate = recovery["learning_rate"]
        if executed_steps < budget:
            block_steps = min(block_steps, budget - executed_steps)
        speed_profile = None
        speed_stage = level >= first_speed_level
        if speed_caps:
            speed_stage = speed_caps[level] == race.SPEED_CAP
        if speed_stage and (executed_steps >= budget or selection is not None) and not staged:
            speed_profile = DRY_SPEED_PROFILES[min(speed_trials // 3, len(DRY_SPEED_PROFILES) - 1)]
            speed_trials += 1
        args = {mode: (block, level, parents[mode] if parents is not None else parent_block, executed_steps,
                       block_steps, speed_profile, generalization, observe_dynamics, recovery_learning_rate, staged,
                       reverse_schedule[reverse_level] if reverse_schedule else None, validation_workers > 1)
                for mode in MODES}
        if all((root / f"ppo{mode}/phase_1/block_{block:02}/checkpoint.json").exists() for mode in MODES):
            pair = {mode: train_completion_block(root, mode, *args[mode]) for mode in MODES}
        else:
            with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
                jobs = {mode: pool.submit(train_completion_block, root, mode, *args[mode]) for mode in MODES}
                pair = {mode: job.result() for mode, job in jobs.items()}
            if validation_workers > 1:
                validate_dry_blocks(root, block, pair, validation_workers)
        executed_steps += block_steps
        full = all(pair[mode]["validation"]["finishes"] == expected for mode in MODES)
        if parents is not None:
            selected = select_dry_parents(root, parents, block, first_block_at_cap=first_block_at_cap)
            adopted = [mode for mode in MODES if selected[mode] == block]
            parents = selected
            for mode in MODES:
                for track, finishes in pair[mode]["training_finishes"].items():
                    counts[mode][track] += finishes
            streak = streak + 1 if full else 0
            enough = streak >= 2 and all(min(values.values()) >= COMPLETIONS_PER_TRACK for values in counts.values())
            record = dict(block=block, level=level, models=pair, accepted=bool(adopted), accepted_modes=adopted,
                          selected_blocks=parents, consecutive_full_validations=streak,
                          level_training_finishes={mode: values.copy() for mode, values in counts.items()})
            progress.append(record)
            if reverse_schedule:
                record["reverse_training_probability"] = reverse_schedule[reverse_level]
                reverse_streak = reverse_streak + 1 if full else 0
                if reverse_streak >= 2 and reverse_level < len(reverse_schedule) - 1:
                    stable_speed = reverse_level == 0 or all(
                        delta <= 1e-8 for delta in completion_speed_deltas(root, block, block - 1).values())
                    if stable_speed:
                        reverse_level += 1
                        reverse_streak = 0
                record["next_reverse_training_probability"] = reverse_schedule[reverse_level]
            selected_full = all(progress[parents[mode] - 1]["models"][mode]["validation"]["finishes"] == expected
                                for mode in MODES)
            if speed_caps:
                selected_full = selected_full and min(parents.values()) >= first_block_at_cap
            if baseline is not None and speed_stage and selected_full:
                deltas = {}
                for mode in MODES:
                    rows = completion_validation_rows(root, mode, parents[mode])
                    same_starts((rows, baseline))
                    paired = race.paired(rows, baseline)
                    if len(paired) != expected:
                        raise ValueError("The dry baseline must finish all validation starts.")
                    deltas[mode] = float(np.mean(paired))
                record["paired_delta_vs_classical_s"] = deltas
            faster = any(delta < -1e-8 for delta in record.get("paired_delta_vs_classical_s", {}).values())
            if generalization and ((enough and level >= 2) or faster):
                stress = independent_stress_metrics(root, parents, workers, observe_dynamics)
                record["stress_validation"] = stress
                robust = all(metrics["finishes"] == expected for metrics in stress.values())
                enough = enough and robust
                faster = faster and robust
            record["advancement_gate"] = enough
            if faster:
                target = block
                target_blocks = parents.copy()
            if enough and level < len(levels) - 1:
                level += 1
                if speed_caps:
                    first_block_at_cap = block + 1
                streak = 0
                counts = {mode: dict.fromkeys(race.TRAIN, 0) for mode in MODES}
            complete |= enough and record["level"] == len(levels) - 1
            race.race.write_json(root / "completion_progress.json", progress)
            print(dict(block=block, level=record["level"], steps_per_model=executed_steps,
                       validation={mode: pair[mode]["validation"]["finishes"] for mode in MODES},
                       accepted_modes=adopted, next_parent_blocks=parents, next_level=level), flush=True)
            if block == review_after:
                return
            continue
        compare_speed = speed_stage or (staged and level == 1)
        speed_delta = completion_speed_deltas(root, block, stable["block"]) if full and compare_speed else None
        speed_ok = speed_delta is None or all(delta <= 1e-8 for delta in speed_delta.values())
        accepted = stable is None or (full and speed_ok)
        if accepted:
            for mode in MODES:
                for track, finishes in pair[mode]["training_finishes"].items():
                    counts[mode][track] += finishes
        streak = streak + 1 if full and accepted else 0
        enough = streak >= 2 and all(min(counts[mode].values()) >= COMPLETIONS_PER_TRACK for mode in MODES)
        stress = None
        if enough and generalization and (not staged or level >= 2):
            stress = completion_stress_metrics(root, block, workers, observe_dynamics)
            enough = all(v["finishes"] == len(race.VALID) * race.CASES for v in stress.values())
        progress.append(dict(block=block, level=level, models=pair,
                             level_training_finishes={mode: values.copy() for mode, values in counts.items()},
                             consecutive_full_validations=streak, advancement_gate=enough,
                             accepted=accepted, paired_delta_vs_accepted_s=speed_delta))
        if stress is not None:
            progress[-1]["stress_validation"] = stress
        if baseline is not None and full and accepted:
            compared = {}
            for mode in MODES:
                validation = completion_validation_rows(root, mode, block)
                same_starts((validation, baseline))
                paired = race.paired(validation, baseline)
                if len(paired) != len(race.VALID) * race.CASES:
                    raise ValueError("The dry baseline must finish all validation starts.")
                compared[mode] = float(np.mean(paired))
            progress[-1]["paired_delta_vs_classical_s"] = compared
            if (not staged or speed_stage) and any(delta < -1e-8 for delta in compared.values()):
                if generalization:
                    if stress is None:
                        stress = completion_stress_metrics(root, block, workers, observe_dynamics)
                    progress[-1]["stress_validation"] = stress
                    if all(v["finishes"] == len(race.VALID) * race.CASES for v in stress.values()):
                        target = block
                else:
                    target = block
        if accepted:
            parent_block = block
            if full:
                stable = dict(block=block, level=level)
        else:
            progress[-1]["rollback_to_block"] = parent_block
            progress[-1]["rejection_reason"] = "lap_time_regression" if full else "incomplete_validation"
        if (recovery is not None and not level and not accepted
                and block >= recovery.get("exploration_boundary", float("inf"))):
            # Keep a separate training branch while the fully validated pair remains protected.
            boundary = recovery["exploration_boundary"]
            if (block - boundary) % 4 == 0:
                def exploratory_rank(record):
                    validations = [model["validation"] for model in record["models"].values()]
                    return (min(report["finishes"] for report in validations),
                            sum(report["mean_progress"] for report in validations), record["block"])

                candidates = [record for record in progress[-4:] if not record["accepted"]]
                parent_block = max(candidates, key=exploratory_rank)["block"]
            else:
                parent_block = block
            progress[-1].pop("rollback_to_block", None)
            progress[-1]["exploratory_parent"] = parent_block
        if enough and level < len(levels) - 1:
            level += 1
            streak = 0
            counts = {mode: dict.fromkeys(race.TRAIN, 0) for mode in MODES}
        complete |= enough and progress[-1]["level"] == len(levels) - 1
        if block in manual_resumes:
            parent_block = manual_resumes[block]
            approved = progress[parent_block - 1]
            if any(m["validation"]["finishes"] != len(race.VALID) * race.CASES for m in approved["models"].values()):
                raise ValueError("A manually approved speed checkpoint must finish every validation start.")
            level = approved["level"]
            counts = {mode: values.copy() for mode, values in approved["level_training_finishes"].items()}
            if not approved["accepted"]:
                for mode, model in approved["models"].items():
                    for track, finishes in model["training_finishes"].items():
                        counts[mode][track] += finishes
            stable = dict(block=parent_block, level=level)
            streak = 1
            approved["manually_adopted_after_block"] = block
            progress[-1]["manual_resume_from_block"] = parent_block
        race.race.write_json(root / "completion_progress.json", progress)
        print(dict(block=block, level=progress[-1]["level"], steps_per_model=executed_steps,
                   validation={mode: pair[mode]["validation"]["finishes"] for mode in MODES},
                   accepted=accepted, paired_delta_vs_accepted_s=speed_delta,
                   paired_delta_vs_classical_s=progress[-1].get("paired_delta_vs_classical_s"),
                   manual_resume_from_block=progress[-1].get("manual_resume_from_block"),
                   fewest_training_finishes={mode: min(progress[-1]["level_training_finishes"][mode].values()) for mode in MODES},
                   next_parent_block=parent_block, next_level=level), flush=True)
        if block == review_after:
            return
    race.race.write_json(root / "completion_status.json", dict(completed_all_levels=complete, blocks=len(progress),
                         steps_per_model=executed_steps, level=level, latest=progress[-1], stable_pair=stable,
                         speed_target_block=target, speed_target_blocks=target_blocks))


def completion_test_tracks(protocol):
    final = tuple(protocol.get("test_tracks", race.PREVIOUS_FINAL))
    reserve = tuple(protocol.get("reserve_tracks", race.PREVIOUS_RESERVE))
    if (final, reserve) not in ((race.FINAL, race.RESERVE), (race.PREVIOUS_FINAL, race.PREVIOUS_RESERVE)):
        raise ValueError("The completion protocol has an unrecognized final/reserve split.")
    return final, reserve


def evaluate_completion_final(root, mode, scenario, block, observe_dynamics=False, *, tracks=race.FINAL, sochi_trial=False):
    race.torch.set_num_threads(1)
    suite = "phase_1_sochi" if sochi_trial else "phase_1_final"
    folder = root / suite / scenario / str(mode)
    if (folder / "metrics.json").is_file():
        rows = read_json(folder / "episodes.json")
        if tuple(dict.fromkeys(row["track"] for row in rows)) != tracks:
            raise ValueError("The stored evaluation uses a different track list.")
        return rows
    model = (race.race.PPO.load(root / f"ppo{mode}" / "phase_1" / f"block_{block:02}" / "checkpoint.zip",
                               device="cpu") if mode else None)
    traces = folder / "commands" if scenario == "basic" else None
    if traces is not None:
        traces.mkdir(parents=True, exist_ok=True)
    phase = race.test_phase(tracks, reserve=sochi_trial)
    rows = race.evaluate(model, tracks, mode, 8., scenario, phase=phase,
                         stall_penalty=60., time_cost=.5, frames=4, traces=traces,
                         replay_dir=folder / "replays" if scenario == "basic" else None,
                         observe_dynamics=observe_dynamics)
    race.save_results(folder, rows)
    return rows


def select_corner_refinement(root, progress, workers, observe_dynamics=False, *, required=True):
    baseline = read_json(root / "phase_1_baseline" / "episodes.json")
    expected = len(race.VALID) * race.CASES
    candidates = []
    qualification = []
    for record in progress:
        if any(m["validation"]["finishes"] != expected for m in record["models"].values()):
            continue
        block = record["block"]
        deltas = {}
        for mode in MODES:
            rows = completion_validation_rows(root, mode, block)
            same_starts((rows, baseline))
            paired = race.paired(rows, baseline)
            if len(paired) != expected:
                raise ValueError("The dry baseline must finish all validation starts.")
            deltas[str(mode)] = float(np.mean(paired))
        if all(delta >= -1e-8 for delta in deltas.values()):
            continue
        stress = {str(mode): metrics for mode, metrics in
                  completion_stress_metrics(root, block, workers, observe_dynamics).items()}
        qualification.append(dict(block=block, paired_delta_vs_classical_s=deltas, stress_validation=stress))
        if all(metrics["finishes"] == expected for metrics in stress.values()):
            models = {str(mode): metrics for mode, metrics in record["models"].items()}
            candidates.append(dict(record, models=models, paired_delta_vs_classical_s=deltas, stress_validation=stress))
    race.race.write_json(root / "phase_1_candidate_comparison.json", qualification)
    if not candidates:
        if required:
            raise ValueError("No pair qualified for final testing on completion, speed and stress validation.")
        return None
    return min(candidates, key=lambda record: tuple(record["models"][mode]["validation"]["mean_lap_s"]
                                                    for mode in ("100", "50")))


def dry_test_rows(root, block, workers, observe_dynamics, *, tracks=race.FINAL,
                  scenarios=race.FINAL_SCENARIOS, sochi_trial=False, checkpoint_blocks=None):
    results = {}
    checkpoint_blocks = checkpoint_blocks or {}
    for scenario in scenarios:
        with ProcessPoolExecutor(max_workers=min(workers, 3)) as pool:
            jobs = {mode: pool.submit(evaluate_completion_final, root, mode, scenario,
                                      checkpoint_blocks.get(str(mode), block), observe_dynamics,
                                      tracks=tracks, sochi_trial=sochi_trial) for mode in (0, *MODES)}
            results[scenario] = {mode: job.result() for mode, job in jobs.items()}
        same_starts(results[scenario].values())
    return results


def compare_dry_test_rows(results):
    comparison = {}
    for scenario, rows in results.items():
        comparison[scenario] = {}
        for mode, group in rows.items():
            difference = race.paired(group, rows[0])
            comparison[scenario][mode] = dict(**report(group, 1), common_classical_finishes=len(difference),
                                              mean_delta_vs_classical_s=float(np.mean(difference)) if difference else None)
    return comparison


def apply_sochi_test_rule(root, block, workers, observe_dynamics, original_rows, final_tracks, reserve_tracks):
    rule = read_json(root / "phase_1_sochi_protocol.json")
    if (rule["test_track"] != "Montreal" or rule["reserve_track"] != "Sochi"
            or "Montreal" not in final_tracks or "Sochi" not in reserve_tracks
            or rule["sochi_required_finishes"] != race.CASES):
        raise ValueError("The test rule must compare Montreal with its designated reserve track, Sochi.")
    record = dict(block=block, final_tracks=final_tracks, reserve_tracks=reserve_tracks, substituted=False,
                  original_montreal_finishes={scenario: {
                      mode: sum(row["track"] == "Montreal" and row["result"] == "finish" for row in rows[mode])
                      for mode in MODES} for scenario, rows in original_rows.items()})
    if all(finish > rule["montreal_trigger_finishes"]
           for modes in record["original_montreal_finishes"].values() for finish in modes.values()):
        race.race.write_json(root / "phase_1_effective_split.json", record)
        return None

    rows = dry_test_rows(root, block, workers, observe_dynamics, tracks=("Sochi",),
                         scenarios=tuple(original_rows), sochi_trial=True)
    comparison = compare_dry_test_rows(rows)
    race.race.write_json(root / "phase_1_sochi_comparison.json", comparison)
    record["sochi_finishes"] = {scenario: {mode: modes[mode]["finishes"] for mode in MODES}
                                for scenario, modes in comparison.items()}
    record["substituted"] = all(modes[mode]["cases"] == race.CASES and modes[mode]["finishes"] == race.CASES
                                for modes in comparison.values() for mode in MODES)
    if record["substituted"]:
        record["final_tracks"] = tuple("Sochi" if track == "Montreal" else track for track in final_tracks)
        record["reserve_tracks"] = tuple("Montreal" if track == "Sochi" else track for track in reserve_tracks)
    race.race.write_json(root / "phase_1_effective_split.json", record)
    if not record["substituted"]:
        return None
    return {scenario: {mode: [row for track in record["final_tracks"]
                              for row in (rows[scenario][mode] if track == "Sochi" else methods[mode])
                              if row["track"] == track] for mode in methods}
            for scenario, methods in original_rows.items()}


def dry_test_acceptance(block, results, scope):
    incomplete = [dict(scenario=scenario, mode=mode, track=track, finishes=stats["finishes"], cases=stats["cases"])
                  for scenario, modes in results.items() for mode in MODES
                  for track, stats in modes[mode]["tracks"].items() if stats["finishes"] != stats["cases"]]
    faster = [mode for mode in MODES if results["basic"][mode]["common_classical_finishes"] == len(race.FINAL) * race.CASES
              and results["basic"][mode]["mean_delta_vs_classical_s"] < -1e-8]
    return dict(block=block, accepted=not incomplete and bool(faster), incomplete=incomplete,
                faster_than_classical_on_basic=faster, scope=scope)


def report_completion_study(root, workers):
    status = read_json(root / "completion_status.json")
    progress = read_json(root / "completion_progress.json")
    protocol = read_json(root / "completion_protocol.json")
    final_tracks, reserve_tracks = completion_test_tracks(protocol)
    scenarios = tuple(protocol.get("test_scenarios", race.SCENARIOS))
    if scenarios not in (race.FINAL_SCENARIOS, race.SCENARIOS):
        raise ValueError("The completion protocol has an unrecognized final-test scenario list.")
    observe_dynamics = bool(protocol.get("dynamics_observation"))
    target_block = status.get("speed_target_block")
    checkpoint_blocks = status.get("speed_target_blocks") or {}
    if (root / "phase_1_target_protocol.json").exists() and target_block is None:
        raise ValueError("Dry final evaluation is pending the validation speed target.")
    planned = protocol.get("steps_per_model")
    executed = status.get("steps_per_model")
    if (status["blocks"] != len(progress) or protocol["sensor_frames"] != 4
            or (planned is not None and (executed is None or executed < planned))):
        raise ValueError("Report only a completed four-frame comparison run.")

    if checkpoint_blocks:
        choice = dict(block=target_block, checkpoint_blocks=checkpoint_blocks, models={
            str(mode): progress[checkpoint_blocks[str(mode)] - 1]["models"][str(mode)] for mode in MODES})
    elif "refinement_parent" in protocol:
        choice = select_corner_refinement(root, progress, workers, observe_dynamics)
    else:
        eligible = [record for record in progress if record.get("accepted", True) or "manually_adopted_after_block" in record]
        choice = eligible[0]
        for trial in eligible[1:]:
            for mode in (100, 50):
                candidate = completion_validation_rows(root, mode, trial["block"])
                prior = completion_validation_rows(root, mode, choice["block"])
                same_starts((candidate, prior))
                if race.improves(candidate, prior):
                    choice = trial
                    break
                if race.improves(prior, candidate):
                    break
        if target_block is not None:
            choice = next(record for record in eligible if record["block"] == target_block)
    block = choice["block"]
    for mode in MODES:
        model_block = checkpoint_blocks.get(str(mode), block)
        file = root / f"ppo{mode}" / "phase_1" / f"block_{model_block:02}" / "checkpoint.zip"
        if race.digest(file) != choice["models"][str(mode)]["checkpoint_sha256"]:
            raise ValueError("The validation-selected policy changed before final testing.")
    lock = root / "phase_1_selection.json"
    if lock.exists() and read_json(lock) != choice:
        raise ValueError("The final test is already locked to a different checkpoint pair.")
    race.race.write_json(lock, choice)
    original_rows = dry_test_rows(root, block, workers, observe_dynamics, tracks=final_tracks,
                                 scenarios=scenarios, checkpoint_blocks=checkpoint_blocks)
    results = compare_dry_test_rows(original_rows)
    race.race.write_json(root / "phase_1_final_comparison.json", results)
    scope = "regression on previously evaluated test tracks" if "generalization" in protocol else "test tracks"
    acceptance = dry_test_acceptance(block, results, scope)
    if checkpoint_blocks:
        acceptance["checkpoint_blocks"] = checkpoint_blocks
    if (root / "phase_1_sochi_protocol.json").exists():
        revised_rows = apply_sochi_test_rule(root, block, workers, observe_dynamics, original_rows,
                                              final_tracks, reserve_tracks)
        if revised_rows is not None:
            revised = compare_dry_test_rows(revised_rows)
            race.race.write_json(root / "phase_1_final_with_sochi_comparison.json", revised)
            original = acceptance
            acceptance = dry_test_acceptance(block, revised, "revised test split after seeing Montreal results")
            acceptance["original_split"] = original
    race.race.write_json(root / "phase_1_acceptance.json", acceptance)


class WearStudyProgress(BaseCallback):
    def __init__(self, path, env, block, pit_schedule=None):
        super().__init__()
        self.path = path
        self.env = env
        self.block = block
        self.pit_schedule = pit_schedule
        self.pit_trace = []

    def _set_pit_std(self):
        if self.pit_schedule:
            steps, values = zip(*self.pit_schedule)
            step = self.model.num_timesteps
            sigma = float(np.interp(step, steps, values))
            if self.env.lap_policy:
                self.env.lap_policy.std = sigma
            else:
                with race.torch.no_grad():
                    self.model.policy.log_std[2].fill_(float(np.log(sigma)))
            self.pit_trace.append([step, sigma])

    def _on_rollout_start(self):
        # Use one distribution for the entire rollout, including its stored log probabilities.
        self._set_pit_std()

    def _on_training_end(self):
        # Save the boundary value so a resumed block starts on the same schedule.
        self._set_pit_std()

    def _on_step(self):
        if self.num_timesteps % COMPLETION_STEPS == 0:
            race.race.write_json(self.path, dict(block=self.block, steps_per_model=self.num_timesteps,
                                 tracks=self.env.exposure, pit_stops=self.env.training_stops,
                                 pit_requests=self.env.training_pit_requests,
                                 min_durability=self.env.training_min_durability))
        return True


def cumulative_cosine_rate(progress_remaining, *, block_end_step, start_step, end_step, start_rate, end_rate):
    elapsed_steps = block_end_step * (1. - progress_remaining) - start_step
    fraction = float(np.clip(elapsed_steps / (end_step - start_step), 0., 1.))
    return end_rate + (start_rate - end_rate) * (1. + cos(pi * fraction)) / 2.


# Legacy wear checkpoint schedules reference this name.
wear_cosine_rate = cumulative_cosine_rate


def train_wear_study_block(root, mode, block, steps, dry_choice):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_2"
    config = read_json(output / "config.json")
    record = output / f"checkpoint_{block:02}.json"
    target = output / f"checkpoint_{block:02}.zip"
    cosine = config.get("cosine_learning_rate")
    cosine = cosine if cosine and (block - 1) * steps >= cosine["start_step"] else None
    if block == 1:
        dry_block = dry_choice.get("checkpoint_blocks", {}).get(str(mode), dry_choice["block"])
        source = root / f"ppo{mode}" / "phase_1" / f"block_{dry_block:02}" / "checkpoint.zip"
        source_sha = dry_choice["models"][str(mode)]["checkpoint_sha256"]
    else:
        source = output / f"checkpoint_{block - 1:02}.zip"
        source_sha = read_json(source.with_suffix(".json"))["checkpoint_sha256"]
    if race.digest(source) != source_sha:
        raise ValueError("The wear training source does not match its checkpoint record.")
    if record.is_file():
        result = read_json(record)
        if config.get("lap_ppo"):
            checked_lap_path(target)
        if (result["steps"] != block * steps or result["source_sha256"] != source_sha
                or result.get("cosine_learning_rate") != cosine
                or result["checkpoint_sha256"] != race.digest(target)):
            raise ValueError("The wear checkpoint does not match the study protocol.")
        return result

    seed = config["seed"] + block - 1
    reward = config["weights"]
    lap_policy = None
    if config.get("lap_ppo"):
        lap_policy = LapPPO(config["lap_ppo"], seed)
        if block > 1:
            lap_policy.load(checked_lap_path(source))
    env = CommonWearTrainingEnv(race.TRAIN, mode, seed, config["pace"], wear=True,
                                wear_rate=config["wear_rate"], frames=config["sensor_frames"],
                                mixed_horizons="race_laps" not in config, laps=config.get("race_laps", 1),
                                stall_penalty=config["stall_penalty"],
                                time_cost=reward["time"], straight_progress=config["straight_progress"],
                                observe_dynamics=config.get("observe_dynamics", False),
                                observe_start_xy=config.get("observe_start_xy", False),
                                observe_map_features=config.get("observe_map_features", False),
                                observe_map_pose=config.get("observe_map_pose", False),
                                observe_road_geometry=config.get("observe_road_geometry", False),
                                pit_every_step=config.get("pit_decision_interval") or config.get("pit_confirm_steps", 0),
                                pit_decision_interval=config.get("pit_decision_interval", 0),
                                pit_motion=config.get("pit_motion"), lap_policy=lap_policy)
    env.stage = 1
    env.weights.update(reward)
    env.replacement_bonus = 6. if (block - 1) * steps < config.get("replacement_bonus_steps", steps) else 0.
    env.pit_priority_reward = config.get("pit_priority_reward")
    if "training_start_schedule" in config:
        env.configure_starts(config["training_start_schedule"], seed, block)
    env.early_pit_signal_cost = config.get("early_pit_signal_cost", 0.)
    env.driving_reward = config.get("driving_reward")
    if "timing_reward" in config:
        refs = root / "timing_references.json"
        if race.digest(refs) != config["timing_reward"]["sha256"]:
            raise ValueError("Timing reference changed during training")
        env.timing_reward = dict(config["timing_reward"], references=read_json(refs))
        if block >= env.timing_reward.get("boost_from_block", block + 1):
            for key in ("segment_scale", "lap_scale"):
                env.timing_reward[key] *= env.timing_reward["boost_factor"]
        scale = env.timing_reward["lap_scale"]
        env.timing_stats = dict(scored_laps=0, segment_reward=0., lap_reward=0.,
                                excluded_segments=0, min_lap=scale, max_lap=-scale,
                                segment_scale=env.timing_reward["segment_scale"], lap_scale=scale)
    env.sustained_wear = config.get("sustained_wear")
    if env.sustained_wear:
        env.mixed_horizons = False
        env.race_index = 0 if block == 1 else read_json(source.with_suffix(".json"))["next_race_index"]
        env.horizons = {k: dict(starts=0, steps=0, finishes=0, collisions=0, stalls=0,
                                below_70_steps=0, max_laps=0) for k in env.sustained_wear["race_order"]}
    learning_rate = 7.5e-5 if block == 1 or env.replacement_bonus else 5e-5
    if cosine:
        learning_rate = partial(wear_cosine_rate, block_end_step=block * steps, **cosine)
    try:
        if block == 1:
            parent = race.race.PPO.load(source, device="cpu")
            model = race.rebuild_sensor_history(parent, env, seed, learning_rate)
            pit_start = config.get("initial_pit_exploration", {"bias": -.30, "standard_deviation": .35})
            with race.torch.no_grad():
                driving_std = config.get("initial_driving_std", [.075, .25])
                std = driving_std if lap_policy else [*driving_std, pit_start["standard_deviation"]]
                if env.brake_policy:
                    std.append(env.brake_policy["std"])
                    model.policy.action_net.bias[3] = 0.
                model.policy.log_std.copy_(race.torch.tensor(std).log())
                if not lap_policy:
                    model.policy.action_net.bias[2] = pit_start["bias"]
                    if env.request_value:
                        model.policy.action_net.weight[2, 0] = env.request_value["initial_gain"]
        else:
            model = race.race.PPO.load(source, env=env, device="cpu", seed=seed, learning_rate=learning_rate)
        model.num_timesteps = (block - 1) * steps
        model.observe_start_xy = env.observe_start_xy
        model.observe_map_features = env.observe_map_features
        model.observe_map_pose = env.observe_map_pose
        model.observe_road_geometry = env.observe_road_geometry
        start_std = model.policy.log_std.detach().exp().tolist()
        callback = WearStudyProgress(output / "training_progress.json", env, block, config.get("pit_std_schedule"))
        model.learn(steps, reset_num_timesteps=False, callback=callback)
        if model.num_timesteps != block * steps:
            raise ValueError("The wear block did not use the planned step budget.")
        model.save(target)
        result = dict(steps=model.num_timesteps, source_sha256=source_sha, checkpoint_sha256=race.digest(target),
                      start_action_std=start_std, below_70_steps=env.below_70_steps, below_50_steps=env.below_50_steps,
                      replacement_bonus=env.replacement_bonus, tracks=env.exposure,
                      pit_stops=env.training_stops, pit_requests=env.training_pit_requests,
                      min_durability=env.training_min_durability)
        if env.timing_reward:
            result["timing_stats"] = env.timing_stats
        if env.start_schedule:
            result["training_start_durabilities"] = env.training_starts
        if env.early_pit_signal_cost:
            result["pit_signal_cost_total"] = env.training_pit_signal_cost
        if callback.pit_trace:
            result["pit_std_trace"] = callback.pit_trace
        if lap_policy:
            result["lap_ppo"] = lap_policy.update(learning_rate(0.) / cosine["start_rate"] if cosine else 1.)
            pit_path = target.with_suffix(".pit.pt")
            lap_policy.save(pit_path)
            result["pit_sha256"] = race.digest(pit_path)
        if env.sustained_wear:
            result["grip_cost_total"] = env.grip_cost_total
            result.update(horizons=env.horizons, next_race_index=env.race_index)
        if cosine:
            result["cosine_learning_rate"] = cosine
            result["learning_rate_end"] = learning_rate(0.)
        race.race.write_json(record, result)
        return result
    finally:
        env.close()


def wear_study_final_tracks(root):
    effective = root / "phase_1_effective_split.json"
    if effective.is_file():
        tracks = tuple(read_json(effective)["final_tracks"])
    else:
        tracks, _ = completion_test_tracks(read_json(root / "completion_protocol.json"))
    race.test_phase(tracks)
    return tracks


def wear_study_rows(root, workers, snapshots, split, laps, *, cases=race.CASES, shared_pool=None):
    tracks = wear_study_final_tracks(root) if split == "final" else race.VALID
    executor = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    with (nullcontext(shared_pool) if shared_pool else executor(max_workers=workers)) as pool:
        work = {mode: [pool.submit(evaluate_wear, root, mode, name, split, laps, track, False, cases=cases)
                       for track in tracks] for mode, name in snapshots.items()}
        rows = {mode: [row for job in jobs for row in job.result()] for mode, jobs in work.items()}
    same_starts(rows.values())
    return rows


def wear_study_comparison(rows, laps):
    stats = {}
    for mode, group in rows.items():
        paired = race.paired(group, rows[0])
        summary = report(group, laps)
        stats[mode] = dict(**summary, mean_lap_s_per_finished_race=(
            summary["mean_race_s"] / laps if summary["mean_race_s"] is not None else None),
            common_classical_finishes=len(paired), mean_delta_vs_classical_per_lap_s=(
                float(np.mean(paired)) / laps if paired else None))
        for track, metrics in summary["tracks"].items():
            metrics["track_type"] = race.TRACK_TYPES[track]
            if metrics["mean_race_s"] is not None:
                metrics["mean_lap_s_per_finished_race"] = metrics["mean_race_s"] / laps
    return stats


def run_wear_study(root, steps, workers, *, tested_dry_checkpoints=False, validation_interval=None, review_after=None,
                   final_after=None,
                   prioritize_pit=False, explore_pit_initially=False, learn_pit_motion=False, cosine_from_block=None,
                   learn_pit_timing=False, learn_recovery=False, narrow_driving=False, decay_pit_std=False,
                   sustained_wear=False, split_pit=False, step_pit=False, penalize_early_pit_signals=False,
                   periodic_pit_decisions=False, stop_corridor=False):
    dry_choice = read_json(root / "phase_1_selection.json")
    acceptance = read_json(root / "phase_1_acceptance.json")
    if tested_dry_checkpoints:
        checkpoints = dry_choice.get("checkpoint_blocks")
        completed_dry = (bool(checkpoints) and checkpoints == acceptance.get("checkpoint_blocks")
                         and all(dry_choice["models"][str(mode)]["validation"]["finishes"]
                                 == len(race.VALID) * race.CASES for mode in MODES))
    else:
        completed_dry = read_json(root / "completion_status.json").get("speed_target_block") is not None
    if not completed_dry or acceptance["block"] != dry_choice["block"] or not acceptance["accepted"]:
        raise ValueError("Wear training requires the dry checkpoint that passed the validation and test criteria.")
    steps_per_block = validation_interval or steps // 2
    blocks = steps // steps_per_block
    screening_cases = 2 if validation_interval else race.CASES
    lock = root / "phase_2_protocol.json"
    # Keep the original race lengths when resuming an existing study.
    laps = read_json(lock)["laps"] if lock.exists() else [20]
    primary_laps = laps[0]
    mixed_lengths = len(laps) > 1
    plan = dict(dry_block=dry_choice["block"], steps_per_model=steps, blocks=blocks,
                seed=1827, wear_rate=race.CLIFF_WEAR_RATE, start_durability=100.,
                cliff_below=50., pit_service_seconds=2., classical_threshold=60.,
                laps=laps, cases_per_track=race.CASES, sensor_frames=4,
                speed_cap=race.SPEED_CAP, training_tracks=race.TRAIN, validation_tracks=race.VALID,
                mix_50="arithmetic mean including the pit signal", initialization="validation-selected dry weights")
    if validation_interval:
        plan.update(validation_interval=validation_interval, screening_cases_per_track=screening_cases)
    if prioritize_pit:
        plan.update(pit_priority_reward=PIT_PRIORITY_REWARD, screening_laps=laps)
    if learn_pit_timing:
        timing = dict(PIT_TIMING_REWARD)
        if periodic_pit_decisions:
            timing.update(PERIODIC_PIT_TIMING)
        plan["pit_priority_reward"] = dict(PIT_PRIORITY_REWARD, timing=timing)
    if penalize_early_pit_signals:
        plan["early_pit_signal_cost"] = EARLY_PIT_SIGNAL_COST
    if learn_recovery:
        plan["driving_reward"] = WEAR_DRIVING
    refs = root / "timing_references.json"
    if refs.exists():
        if not (learn_recovery and sustained_wear) or set(read_json(refs)) != set(race.TRAIN):
            raise ValueError("Timing rewards require the sustained wear study and all training tracks.")
        plan["timing_reward"] = dict(sections=8, segment_scale=1., lap_scale=10.,
                                     formula="symmetric_relative_time", sha256=race.digest(refs))
        if not lock.exists() or "boost_from_block" in read_json(lock).get("timing_reward", {}):
            plan["timing_reward"].update(boost_from_block=2, boost_factor=1.25)
    if narrow_driving:
        plan["initial_driving_std"] = [.015, .05]
    if decay_pit_std:
        plan["pit_std_schedule"] = [[steps * i // 4, value]
                                    for i, value in enumerate((.45, .30, .20, .15, .10))]
    if explore_pit_initially:
        plan["initial_pit_exploration"] = INITIAL_PIT_EXPLORATION
    if sustained_wear:
        plan["sustained_wear"] = dict(race_order=laps[::-1], grace_laps=1., ramp_laps=2., max_cost_per_s=.30)
        plan["pit_std_schedule"] = [[0, plan["initial_pit_exploration"]["standard_deviation"]], [steps, .04]]
    if split_pit:
        plan["lap_ppo"] = dict(seed=plan["seed"], initial_std=plan["pit_std_schedule"][0][1],
                               bias=plan["initial_pit_exploration"]["bias"], lr=.001, gamma=.995,
                               gae=.95, clip=.2, epochs=10, seconds_scale=5., grip_scale=10.,
                               finish=2., failure=30.)
    if periodic_pit_decisions:
        plan["pit_decision_interval"] = 12
        if not lock.exists() or "training_start_schedule" in read_json(lock):
            plan["training_start_schedule"] = dict(
                blocks=blocks, bands=[[.20, 60., 80.], [.15, 40., 60.], [.05, 25., 40.]],
                decay="linear to fresh over second half")
    elif step_pit:
        plan["pit_confirm_steps"] = 12
    if learn_pit_motion:
        plan["pit_motion"] = PIT_MOTION
        if periodic_pit_decisions and (not lock.exists() or
                "site_learning" in read_json(lock).get("pit_motion", {})):
            from statistics import NormalDist
            interval = plan["pit_decision_interval"] * race.race.DT * race.race.CONTROL_REPEAT
            # Initial Gaussian prior only, before the first PPO update.
            sigma = .10
            bias = sigma * NormalDist().inv_cdf(1. - np.exp(-interval / 300.))
            plan["initial_pit_exploration"] = dict(bias=bias, standard_deviation=sigma)
            plan["pit_std_schedule"] = [[0, sigma], [steps, .04]]
            plan["pit_motion"] = dict(PIT_MOTION, site_learning=dict(
                unsafe_stop_cost=12., target_cost_per_s=3., initial_request_seconds=300.))
            # Preserve the original unassisted protocol for existing checkpoints.
            if not lock.exists() or read_json(lock)["pit_motion"].get("braking_assist"):
                plan["pit_motion"]["braking_assist"] = True
                if not lock.exists() or "brake_policy" in read_json(lock)["pit_motion"]:
                    plan["pit_motion"]["brake_policy"] = dict(
                        map_vote=.6, std=.2, unsafe_start_cost=8., delay_per_s=1.5)
                    if not lock.exists() or "retry_seconds" in read_json(lock)["pit_motion"]["brake_policy"]:
                        plan["pit_motion"]["brake_policy"].update(
                            retry_seconds=2., forward_seconds=.55, max_curvature=.07)
                        if not lock.exists() or "request_value" in read_json(lock)["pit_motion"]:
                            plan["classical_threshold"] = plan["cliff_below"]
                            plan["pit_motion"]["classical_threshold"] = plan["cliff_below"]
                            plan["pit_motion"]["request_value"] = dict(
                                forecast_laps=plan["pit_priority_reward"]["timing"]["forecast_laps"],
                                initial_gain=.32, straight_progress=2.5, time_cost=2.25)
                            plan["initial_pit_exploration"] = dict(bias=-.025, standard_deviation=.10)
                            if not lock.exists() or "risk_score_penalty" in read_json(lock)["pit_motion"]["brake_policy"]:
                                plan["pit_motion"]["brake_policy"]["risk_score_penalty"] = .10
                            if not lock.exists() or "history_frames" in read_json(lock)["pit_motion"]:
                                plan["pit_motion"]["history_frames"] = 6
    dry_protocol = read_json(root / "completion_protocol.json")
    if stop_corridor:
        if "brake_policy" not in plan.get("pit_motion", {}) or "timing_reward" not in plan:
            raise ValueError("Stop corridor requires brake policy and training timing references.")
        plan["pit_motion"]["brake_policy"].update(corridor_buffer=.12, vote_scale=.05,
                                                 stability_per_s=1.5, retry_seconds=.8)
        plan["timing_reward"].update(segment_scale=1.25, lap_scale=15., boost_factor=1.)
    if "checkpoint_blocks" in dry_choice:
        plan["dry_checkpoint_blocks"] = dry_choice["checkpoint_blocks"]
    if tested_dry_checkpoints:
        plan["dry_selection_scope"] = acceptance["scope"]
    if dry_protocol.get("dynamics_observation"):
        plan["dynamics_observation"] = list(race.DYNAMICS_CHANNELS)
    if dry_protocol.get("start_xy_png"):
        plan["start_xy_png"] = dry_protocol["start_xy_png"]
    if dry_protocol.get("map_feature_observation"):
        plan["map_feature_observation"] = dry_protocol["map_feature_observation"]
    if dry_protocol.get("map_pose_observation"):
        plan["map_pose_observation"] = dry_protocol["map_pose_observation"]
    if dry_protocol.get("road_geometry_observation"):
        plan["road_geometry_observation"] = dry_protocol["road_geometry_observation"]
    if tuple(dry_protocol.get("test_scenarios", ())) == race.FINAL_SCENARIOS:
        plan["final_scenario"] = race.FINAL_SCENARIOS[0]
    effective = root / "phase_1_effective_split.json"
    if effective.is_file() or not lock.exists() or "final_tracks" in read_json(lock):
        plan["final_tracks"] = wear_study_final_tracks(root)
    # Preserve previously locked protocols. New studies use screening for
    # selection and go directly to five evenly spaced final starts per track.
    if not lock.exists() or read_json(lock).get("screening_only"):
        plan.update(screening_only=True, cases_per_track=5)
    if lock.exists() and read_json(lock) != json.loads(json.dumps(plan)):
        raise ValueError("This wear run already uses a different protocol.")
    race.race.write_json(lock, plan)
    cosine_lock = root / "phase_2_learning_rate.json"
    cosine = read_json(cosine_lock) if cosine_lock.is_file() else None
    if cosine_from_block is not None:
        proposed = dict(start_step=(cosine_from_block - 1) * steps_per_block, end_step=steps,
                        start_rate=7.5e-5, end_rate=5e-5)
        if cosine is not None and cosine != proposed:
            raise ValueError("The wear learning-rate schedule is already recorded.")
        if cosine is None:
            for mode in MODES:
                for path in (root / f"ppo{mode}" / "phase_2").glob("checkpoint_*.json"):
                    if read_json(path)["steps"] > proposed["start_step"]:
                        raise ValueError("The cosine schedule must begin after the saved checkpoints.")
            race.race.write_json(cosine_lock, proposed)
            cosine = proposed
    for mode in (0, *MODES):
        directory = root / f"ppo{mode}" / "phase_2"
        directory.mkdir(parents=True, exist_ok=True)
        config = dict(mode=mode, pace=8., sensor_frames=4,
                             seed=plan["seed"], wear_rate=plan["wear_rate"], residual_mix=False,
                             observe_dynamics=bool(plan.get("dynamics_observation")),
                             observe_start_xy=bool(plan.get("start_xy_png")),
                             observe_map_features=bool(plan.get("map_feature_observation")),
                             observe_map_pose=bool(plan.get("map_pose_observation")),
                             observe_road_geometry=bool(plan.get("road_geometry_observation")),
                             final_scenario=plan.get("final_scenario", "combined"),
                             replacement_bonus_steps=steps // 2,
                             stall_penalty=60., weights=dict(WEAR_REWARD, time=2.), straight_progress=2.)
        if "request_value" in plan.get("pit_motion", {}):
            settings = plan["pit_motion"]["request_value"]
            config["straight_progress"] = settings["straight_progress"]
            config["weights"]["time"] = settings["time_cost"]
        if prioritize_pit:
            config["pit_priority_reward"] = plan["pit_priority_reward"]
        if penalize_early_pit_signals and mode:
            config["early_pit_signal_cost"] = plan["early_pit_signal_cost"]
        if learn_recovery and mode:
            config["driving_reward"] = plan["driving_reward"]
            if "timing_reward" in plan:
                config["timing_reward"] = plan["timing_reward"]
        if narrow_driving and mode:
            config["initial_driving_std"] = plan["initial_driving_std"]
        if decay_pit_std and mode:
            config["pit_std_schedule"] = plan["pit_std_schedule"]
        if explore_pit_initially:
            config["initial_pit_exploration"] = plan["initial_pit_exploration"]
        if sustained_wear and mode:
            config["sustained_wear"] = plan["sustained_wear"]
        if split_pit and mode:
            config["lap_ppo"] = plan["lap_ppo"]
        if periodic_pit_decisions:
            if mode:
                config["pit_decision_interval"] = plan["pit_decision_interval"]
                if "training_start_schedule" in plan:
                    config["training_start_schedule"] = plan["training_start_schedule"]
            else:
                config["pit_confirm_steps"] = 1
        elif step_pit:
            config["pit_confirm_steps"] = plan["pit_confirm_steps"] if mode else 1
        if learn_pit_motion:
            config["pit_motion"] = plan["pit_motion"]
            if mode and "site_learning" in plan["pit_motion"]:
                config["initial_pit_exploration"] = plan["initial_pit_exploration"]
                config["pit_std_schedule"] = plan["pit_std_schedule"]
        if cosine:
            config["cosine_learning_rate"] = cosine
        if not mixed_lengths:
            config["race_laps"] = primary_laps
        race.race.write_json(directory / "config.json", config)

    # Cap execution and selection without rescaling any existing training schedules.
    if final_after is not None:
        if not validation_interval or not 1 <= final_after <= blocks:
            raise ValueError("Final block must be within the scheduled screening blocks.")
        blocks = final_after
    validation = {}
    pit_validation = {}
    training = {}
    # Validation reads immutable snapshots. Training depends only on the previous
    # checkpoint, so prefetch one block within the configured process budget.
    overlap = workers >= 6
    executor = ThreadPoolExecutor if workers == 1 else ProcessPoolExecutor
    validation_workers = workers - 2 if overlap else workers
    with executor(max_workers=min(workers, 2)) as trainers, executor(max_workers=validation_workers) as validators:
        def submit(number):
            return {mode: trainers.submit(train_wear_study_block, root, mode, number, steps_per_block, dry_choice)
                    for mode in MODES}

        jobs = submit(1)
        for block in range(1, blocks + 1):
            training[block] = {mode: job.result() for mode, job in jobs.items()}
            if overlap and block < blocks and block != review_after:
                jobs = submit(block + 1)
            started_validation = perf_counter()
            print(dict(wear_block=block, steps_per_model=block * steps_per_block,
                       learning_rate_end=training[block][MODES[0]].get("learning_rate_end"),
                       training_pit_stops={mode: training[block][mode]["pit_stops"] for mode in MODES},
                       training_pit_requests={mode: training[block][mode].get("pit_requests") for mode in MODES}), flush=True)
            snapshots = {mode: f"checkpoint_{block:02}" for mode in MODES}
            rows = wear_study_rows(root, workers, {0: "classical", **snapshots}, "validation", primary_laps,
                                   cases=screening_cases, shared_pool=validators)
            validation[block] = rows
            race.race.write_json(root / f"phase_2_validation_block_{block:02}.json", wear_study_comparison(rows, primary_laps))
            if prioritize_pit and mixed_lengths:
                rows = wear_study_rows(root, workers, {0: "classical", **snapshots}, "validation", 20, cases=screening_cases, shared_pool=validators)
                pit_validation[block] = rows
                race.race.write_json(root / f"phase_2_validation_20_laps_block_{block:02}.json", wear_study_comparison(rows, 20))
            if block == review_after:
                return
            print(dict(validated_block=block, validation_s=round(perf_counter() - started_validation, 2),
                       overlap=overlap), flush=True)
            if not overlap and block < blocks:
                jobs = submit(block + 1)
    independent = prioritize_pit or validation_interval is not None or "dry_checkpoint_blocks" in plan
    if independent:
        selected = {}
        for mode in MODES:
            selected[mode] = 1
            for block in range(2, blocks + 1):
                candidate, current = validation[block][mode], validation[selected[mode]][mode]
                same_starts((candidate, current))
                if prioritize_pit and mixed_lengths:
                    long_candidate = pit_validation[block][mode]
                    long_current = pit_validation[selected[mode]][mode]
                    same_starts((long_candidate, long_current))
                    long_finishes = lambda rows: sum(row["result"] == "finish" for row in rows)
                    if long_finishes(long_candidate) != long_finishes(long_current):
                        if long_finishes(long_candidate) > long_finishes(long_current):
                            selected[mode] = block
                        continue
                if race.improves(candidate, current):
                    selected[mode] = block
        choice = dict(checkpoint_blocks=selected, steps_per_model=blocks * steps_per_block)
        if final_after is not None:
            choice.update(final_after=blocks, final_cases_per_track=plan["cases_per_track"])
    else:
        def validation_rank(block):
            outcomes = [race.summary(validation[block][mode]) for mode in MODES]
            return min(m["finishes"] for m in outcomes), sum(m["finishes"] for m in outcomes)

        first, second = (validation_rank(block) for block in (1, 2))
        block = 1 if first >= second else 2
        if first == second:
            for mode in (100, 50):
                a, b = validation[1][mode], validation[2][mode]
                same_starts((a, b))
                if race.improves(b, a):
                    block = 2
                    break
                if race.improves(a, b):
                    break
        selected = dict.fromkeys(MODES, block)
        choice = dict(block=block, steps_per_model=block * steps_per_block)

    lock = root / "phase_2_selection.json"
    choice["checkpoint_sha256"] = {str(mode): training[selected[mode]][mode]["checkpoint_sha256"] for mode in MODES}
    if split_pit:
        choice["pit_sha256"] = {str(mode): training[selected[mode]][mode]["pit_sha256"] for mode in MODES}
    for mode in MODES:
        path = root / f"ppo{mode}" / "phase_2" / f"checkpoint_{selected[mode]:02}.zip"
        if split_pit:
            checked_lap_path(path)
        if race.digest(path) != choice["checkpoint_sha256"][str(mode)]:
            raise ValueError("The validation-selected wear checkpoint changed before final evaluation.")
    if lock.exists() and read_json(lock) != json.loads(json.dumps(choice)):
        raise ValueError("The wear final test is locked to a different checkpoint pair.")
    race.race.write_json(lock, choice)
    snapshots = {0: "classical", **{mode: f"checkpoint_{selected[mode]:02}" for mode in MODES}}
    screening_only = plan.get("screening_only", False)
    if not screening_only and screening_cases < race.CASES:
        selected_validation = wear_study_rows(root, workers, snapshots, "validation", primary_laps)
    else:
        selected_validation = {0: validation[1][0], **{mode: validation[selected[mode]][mode] for mode in MODES}}
    same_starts(selected_validation.values())
    results = {"validation": {primary_laps: wear_study_comparison(selected_validation, primary_laps)}, "final": {}}
    if screening_only:
        results["validation_scope"] = "block screening only"
    evaluations = [] if screening_only else [("validation", count) for count in laps[1:]]
    evaluations.extend(("final", count) for count in laps)
    for split, count in evaluations:
        cases = plan["cases_per_track"] if split == "final" else race.CASES
        rows = wear_study_rows(root, workers, snapshots, split, count, cases=cases)
        results[split][count] = wear_study_comparison(rows, count)
        race.race.write_json(root / "phase_2_comparison.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wear-steps", type=int, default=32768)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refine-dry", action="store_true", help="Run one equal-budget dry refinement stage")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--completion-study", action="store_true", help="Train fresh matched policies in dry conditions only (default)")
    route.add_argument("--report-completion", action="store_true", help="Freeze and test the completed dry study")
    route.add_argument("--train-to-speed-target", action="store_true",
                       help="Continue on validation until at least one policy beats the classical lap time")
    route.add_argument("--generalization-study", action="store_true",
                       help="Train fresh policies with common corner recovery and stricter validation")
    route.add_argument("--staged-study", action="store_true",
                       help="Train fresh policies in order: ordinary starts, modest speed, corners, lap times")
    route.add_argument("--corner-refine-from", type=Path,
                       help="Continue corner practice from both validation-selected dry controllers in this run")
    route.add_argument("--wear-study", action="store_true", help="Train and test tire wear with pit stops after the dry speed target")
    parser.add_argument("--tested-dry-checkpoints", action="store_true",
                        help="Start the wear study from independently chosen dry checkpoints that passed their test")
    parser.add_argument("--wear-validation-interval", type=int, help="Wear training steps between short validations")
    parser.add_argument("--wear-review-after", type=int, help="Pause after this wear checkpoint and validation")
    parser.add_argument("--wear-final-after", type=int, help="Select and test after this block, keeping the original schedules")
    parser.add_argument("--wear-prioritize-pit", action="store_true",
                        help="Reward safe pit service after a request and validate both race lengths")
    parser.add_argument("--wear-explore-pit-initially", action="store_true",
                        help="Initialize the learned pit output closer to neutral and increase its exploration")
    parser.add_argument("--wear-learn-pit-motion", action="store_true",
                        help="Learn braking and restart with a pit phase input and additional collision cost")
    parser.add_argument("--wear-learn-recovery", action="store_true")
    parser.add_argument("--wear-stop-corridor", action="store_true", help="Screen PPO pit braking paths and train stable braking")
    parser.add_argument("--wear-step-pit", action="store_true", help="Evaluate the joint policy pit signal every control step")
    parser.add_argument("--wear-split-pit", action="store_true", help="Use a separate lap-level PPO for pit decisions")
    parser.add_argument("--wear-sustained", action="store_true", help="Alternate 20/10 laps and penalize prolonged grip loss")
    parser.add_argument("--wear-decay-pit-std", action="store_true",
                        help="Reduce pit action exploration by cumulative wear steps at rollout boundaries")
    parser.add_argument("--wear-narrow-driving", action="store_true",
                        help="Initialize steering and speed exploration at one fifth of their original std")
    parser.add_argument("--wear-learn-pit-timing", action="store_true",
                        help="Use a wear-dependent request cost and reward safe restart instead of speed reduction")
    parser.add_argument("--wear-penalize-early-pit-signals", action="store_true",
                        help="Charge low-benefit positive pit signals while they accumulate before a request")
    parser.add_argument("--wear-periodic-pit-decisions", action="store_true",
                        help="Decide once per 12 control steps and score pit decisions by estimated time saved")
    parser.add_argument("--wear-cosine-from-block", type=int, help="Start cosine learning-rate decay at this wear block")
    route.add_argument("--legacy-sequential", action="store_true", help="Run the previous sequential protocol")
    parser.add_argument("--completion-blocks", type=int, default=16, metavar="BUDGET_UNITS",
                        help="Dry training budget per model in units of 32,768 steps")
    dry_rates = parser.add_mutually_exclusive_group()
    dry_rates.add_argument("--dry-fixed-learning-rate", type=float,
                           help="Use a constant learning rate in the staged dry study")
    dry_rates.add_argument("--dry-initial-learning-rate", type=float,
                        help="Initial cosine learning rate for the staged dry study")
    reverse_options = parser.add_mutually_exclusive_group()
    reverse_options.add_argument("--dry-reverse-curriculum", action="store_true",
                                 help="Increase reverse training after consecutive full forward validations")
    reverse_options.add_argument("--dry-reverse-training", action="store_true",
                        help="Reverse direction in half of the staged dry training episodes")
    parser.add_argument("--dry-speed-cap-curriculum", action="store_true",
                        help="Increase the speed cap after each validated dry training stage")
    parser.add_argument("--observe-road-geometry", action="store_true",
                        help="Include centerline direction, curvature and side clearances")
    parser.add_argument("--dry-review-after", type=int,
                        help="Pause dry training after the named block has been validated")
    parser.add_argument("--dry-validation-workers", type=int, default=1,
                        help="Independent processes for the per-track dry block validation")
    parser.add_argument("--observe-map-pose", action="store_true",
                        help="Include live map-relative position, heading and direction")
    parser.add_argument("--observe-map-features", action="store_true",
                        help="Use cached pooled map occupancy and live map-relative vehicle pose")
    parser.add_argument("--observe-start-xy", action="store_true",
                        help="Include the fixed starting position in normalized PNG coordinates")
    parser.add_argument("--observe-dynamics", action="store_true",
                        help="Add yaw rate and the previously applied steering and target speed to PPO input")
    args = parser.parse_args()
    if args.dry_review_after is not None and (not args.staged_study or args.dry_review_after < 1):
        parser.error("--dry-review-after requires --staged-study and a positive block number.")
    if not 1 <= args.dry_validation_workers <= len(race.VALID):
        parser.error("--dry-validation-workers must be between one and the number of validation tracks.")
    if (args.observe_road_geometry or args.dry_reverse_curriculum) and not args.staged_study:
        parser.error("--observe-road-geometry and --dry-reverse-curriculum require --staged-study.")
    if (args.observe_map_features or args.observe_map_pose) and not args.staged_study:
        parser.error("--observe-map-features and --observe-map-pose require --staged-study.")
    if args.dry_reverse_training and not args.staged_study:
        parser.error("--dry-reverse-training requires --staged-study.")
    if args.dry_speed_cap_curriculum and not args.staged_study:
        parser.error("--dry-speed-cap-curriculum requires --staged-study.")
    if args.dry_fixed_learning_rate is not None and (
            not args.staged_study or not np.isfinite(args.dry_fixed_learning_rate)
            or args.dry_fixed_learning_rate <= 0.):
        parser.error("--dry-fixed-learning-rate requires --staged-study and a positive finite value.")
    if args.dry_initial_learning_rate is not None and (
            not args.staged_study or not np.isfinite(args.dry_initial_learning_rate)
            or args.dry_initial_learning_rate <= 3.e-5):
        parser.error("--dry-initial-learning-rate requires --staged-study and a finite value above 0.00003.")
    if args.observe_start_xy and not args.staged_study:
        parser.error("--observe-start-xy requires --staged-study. Other phases inherit it from the checkpoint.")
    if (args.tested_dry_checkpoints or args.wear_validation_interval is not None
            or args.wear_review_after is not None or args.wear_final_after is not None or args.wear_prioritize_pit
            or args.wear_explore_pit_initially or args.wear_learn_pit_motion
            or args.wear_cosine_from_block is not None or args.wear_learn_pit_timing) and not args.wear_study:
        parser.error("Wear checkpoint and validation options require --wear-study.")
    if args.wear_step_pit and (not args.wear_study or not args.wear_learn_pit_motion or args.wear_split_pit):
        parser.error("--wear-step-pit requires a joint wear study with learned pit motion.")
    if args.wear_penalize_early_pit_signals and not (args.wear_step_pit and args.wear_learn_pit_timing):
        parser.error("--wear-penalize-early-pit-signals requires step-level pit decisions and timing rewards.")
    if args.wear_periodic_pit_decisions and not (
            args.wear_step_pit and args.wear_learn_pit_timing and not args.wear_penalize_early_pit_signals):
        parser.error("--wear-periodic-pit-decisions requires step-level pit timing without per-step signal costs.")
    if args.wear_split_pit and not args.wear_sustained:
        parser.error("--wear-split-pit requires --wear-sustained.")
    if args.wear_sustained and not (args.wear_decay_pit_std and args.wear_learn_recovery):
        parser.error("--wear-sustained requires pit decay and recovery.")
    if args.wear_decay_pit_std and not (args.wear_study and args.wear_explore_pit_initially):
        parser.error("--wear-decay-pit-std requires --wear-study and --wear-explore-pit-initially.")
    if args.wear_narrow_driving and not args.wear_study:
        parser.error("--wear-narrow-driving requires --wear-study.")
    if args.wear_learn_recovery and not args.wear_learn_pit_timing:
        parser.error("--wear-learn-recovery requires --wear-learn-pit-timing.")
    if args.wear_learn_pit_timing and not (args.wear_prioritize_pit and args.wear_learn_pit_motion):
        parser.error("--wear-learn-pit-timing requires the pit priority and motion options.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_completion:
        report_completion_study(args.output, args.workers)
        return
    if args.wear_study:
        if args.wear_steps < 4096 or args.wear_steps % 4096:
            parser.error("--wear-steps must be a positive multiple of 4096 for the two wear blocks.")
        interval = args.wear_validation_interval
        if interval is not None and (interval < 2048 or interval % 2048 or args.wear_steps % interval):
            parser.error("--wear-validation-interval must be a positive multiple of 2048 that divides --wear-steps.")
        if args.wear_review_after is not None and not 1 <= args.wear_review_after <= args.wear_steps // (interval or args.wear_steps // 2):
            parser.error("--wear-review-after must name a scheduled wear block.")
        if args.wear_cosine_from_block is not None and not 1 <= args.wear_cosine_from_block <= args.wear_steps // (interval or args.wear_steps // 2):
            parser.error("--wear-cosine-from-block must name a scheduled wear block.")
        run_wear_study(args.output, args.wear_steps, args.workers, tested_dry_checkpoints=args.tested_dry_checkpoints,
                       validation_interval=interval, review_after=args.wear_review_after, final_after=args.wear_final_after,
                       prioritize_pit=args.wear_prioritize_pit, explore_pit_initially=args.wear_explore_pit_initially,
                       learn_pit_motion=args.wear_learn_pit_motion, cosine_from_block=args.wear_cosine_from_block,
                       learn_pit_timing=args.wear_learn_pit_timing, learn_recovery=args.wear_learn_recovery,
                       narrow_driving=args.wear_narrow_driving, decay_pit_std=args.wear_decay_pit_std,
                       sustained_wear=args.wear_sustained, split_pit=args.wear_split_pit, step_pit=args.wear_step_pit,
                       penalize_early_pit_signals=args.wear_penalize_early_pit_signals,
                       periodic_pit_decisions=args.wear_periodic_pit_decisions, stop_corridor=args.wear_stop_corridor)
        return
    if not args.legacy_sequential:
        if args.refine_dry or args.completion_blocks < 1:
            parser.error("The completion study requires at least one block and starts from fresh weights.")
        generalization = args.generalization_study or args.staged_study or args.corner_refine_from is not None
        run_completion_study(args.output, args.completion_blocks, args.workers,
                             train_to_target=args.train_to_speed_target or generalization,
                             generalization=generalization, refine_from=args.corner_refine_from,
                             observe_dynamics=args.observe_dynamics, staged=args.staged_study,
                             observe_start_xy=args.observe_start_xy,
                             initial_learning_rate=args.dry_initial_learning_rate,
                             fixed_learning_rate=args.dry_fixed_learning_rate,
                             speed_cap_curriculum=args.dry_speed_cap_curriculum,
                             reverse_training=args.dry_reverse_training,
                             map_feature_observation=args.observe_map_features,
                             road_geometry_observation=args.observe_road_geometry,
                             reverse_curriculum=args.dry_reverse_curriculum,
                             map_pose_observation=args.observe_map_pose,
                             validation_workers=args.dry_validation_workers,
                             review_after=args.dry_review_after)
        return
    if args.refine_dry:
        configuration = args.output / "dry_refinement.json"
        if configuration.is_file():
            plan = read_json(configuration)
        else:
            selected = choose_common_dry(args.output)
            plan = dict(source_stage=selected[50]["stage"], steps=32768, training_speed_limit=14.)
            race.race.write_json(configuration, plan)
        with ProcessPoolExecutor(max_workers=2) as pool:
            trials = [pool.submit(refine_dry, args.output, mode, plan["source_stage"], plan["steps"]) for mode in MODES]
            for trial in trials:
                trial.result()
    run_common(args.output, args.wear_steps, args.workers)


if __name__ == "__main__":
    main()
