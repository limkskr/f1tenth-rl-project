"""Train pit movement with PPO and evaluate it with separate driving policies."""

import argparse
from functools import partial
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

import guideline_experiment as race
from pit_strategy import (LapStrategy, PitManeuver, WearEnv, durability_report, minimum_durability, read_json,
                          restart_failures, study_prefix, study_settings)


PIT_SPEED = 7.
PIT_EXIT_DISTANCE = 6.
PIT_CONTEXT_SIZE = 8
HANDOFF_DISTANCE = 12.
HANDOFF_MAX_SECONDS = 5.


class LearnedPitEnv(PitManeuver):
    """The pit PPO commands both steering and speed. The simulator handles service."""

    def __init__(self, *args, motion_policy=None, coordinate=False, site_check="corridor", pit_mix=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.motion_policy = motion_policy
        self.coordinate = coordinate
        self.site_check = site_check
        self.pit_mix = self.mode if pit_mix is None else pit_mix
        if self.pit_mix not in (50, 100) or (self.mode == 100 and self.pit_mix != 100):
            raise ValueError("The 100% driver can only use 100% PPO pit motion.")
        self.practice_action = None

    def reset(self, **kwargs):
        self.pit_attempts = []
        self.handoff = None
        return super().reset(**kwargs)

    def motion_observation(self, *, braking=False):
        raw = self.raw
        vehicle = self.sim.agents[0]
        context = np.array([
            np.clip(raw["linear_vels_x"][0] / race.SPEED_CAP, 0., 1.),
            np.clip(raw["ang_vels_z"][0] / 6., -1., 1.),
            vehicle.state[2] / race.race.PARAMS["s_max"],
            self.durability / 100.,
            self.pending_stop is not None or braking,
            self.restart is not None,
            np.clip((self.progress - self.restart["progress"]) / PIT_EXIT_DISTANCE, 0., 1.) if self.restart else 0.,
            np.clip((self.simulated_seconds - self.restart["time"]) / 5., 0., 1.) if self.restart else 0.,
        ], dtype=np.float32)
        ranges = np.clip(raw["scans"][0][race.race.BEAMS], 0., 12.) / 12.
        return np.concatenate((ranges.astype(np.float32), context))

    def request_stop(self, **prediction):
        if self.pending_stop is None and self.restart is None:
            if self.coordinate:
                super().request_stop(**prediction)
            else:
                LapStrategy.request_stop(self, **prediction)

    def begin_pit_if_clear(self):
        if self.queued_stop is None or self.handoff is not None:
            return
        speed = max(0., float(self.raw["linear_vels_x"][0]))
        if self.site_check == "swept":
            feasible, braking_distance = self.swept_stop_site(speed)
        else:
            deceleration = .75 * race.race.PARAMS["a_max"] * self.grip_fraction()
            braking_distance = speed ** 2 / (2. * deceleration)
            corridor = self.corridor()
            feasible = (corridor is not None and abs(corridor[0]) <= .22 and abs(corridor[1]) <= .5
                        and abs(self.raw["ang_vels_z"][0]) <= .45 and self.forward_room() >= braking_distance + 3.5)
        if not feasible or self.finish_distance - self.progress < braking_distance + PIT_EXIT_DISTANCE + HANDOFF_DISTANCE:
            return
        request = self.queued_stop
        self.queued_stop = None
        request["approach_s"] = self.simulated_seconds - request.pop("request_time")
        self.pit_attempts.append(dict(before_lap=len(self.lap_records) + 1, time=self.simulated_seconds,
                                      durability=self.durability, **request))
        LapStrategy.request_stop(self, **request)

    def swept_stop_site(self, speed):
        deceleration = .85 * race.race.PARAMS["a_max"] * self.grip_fraction()
        braking_distance = speed ** 2 / (2. * deceleration)
        required = braking_distance + 2.8
        if abs(self.raw["ang_vels_z"][0]) > .75:
            return False, braking_distance
        observation = self.motion_observation(braking=True)
        proposed = self.decode_motion(self.motion_policy.predict(observation, deterministic=True)[0])
        _, (planned, target) = self.blend_motion(proposed, braking=True, record=False)
        if target > 1.:
            return False, braking_distance
        current = self.sim.agents[0].state[2]
        steer = np.array([planned, (planned + current) / 2.])
        wheelbase = race.race.PARAMS["lf"] + race.race.PARAMS["lr"]
        if np.max(np.abs(np.tan(steer))) * braking_distance / wheelbase > .65:
            return False, braking_distance
        distance = np.linspace(.15, required + .25, math.ceil(required / .20) + 1)
        return bool(np.min(self.swept_clearance(steer, distance)) >= required), braking_distance

    @staticmethod
    def decode_motion(motion):
        steer, throttle = np.clip(motion, -1., 1.)
        return float(steer * race.race.PARAMS["s_max"]), float(PIT_SPEED * max(0., (throttle + .85) / 1.85))

    def blend_motion(self, proposed, *, braking=False, record=True):
        if self.pit_mix == 100:
            return None, proposed
        steering, target = self.map_control(0., 1., record=record)
        classical = (steering, 0. if braking else target)
        return classical, tuple((a + b) / 2. for a, b in zip(classical, proposed))

    def command(self, action):
        if self.pending_stop is None and self.restart is None:
            return LapStrategy.command(self, action)
        if self.motion_policy is None:
            motion = self.practice_action
        else:
            motion = self.motion_policy.predict(self.motion_observation(), deterministic=True)[0]
        proposed = self.decode_motion(motion)
        classical, combined = self.blend_motion(proposed, braking=self.pending_stop is not None)
        self.commands = {"map": list(classical) if classical is not None else None,
                         "ppo": list(proposed), "final": list(combined)}
        return combined

    def measure_handoff(self, done, timeout, info):
        if self.handoff is None:
            return
        state = self.handoff
        corner = self.curvature[self.segment] >= .20
        state["entered_corner"] |= corner
        elapsed = self.simulated_seconds - state["time"]
        cleared = self.progress - state["progress"] >= HANDOFF_DISTANCE and (not state["entered_corner"] or not corner)
        failure = info["collision"] or info["stalled"] or timeout
        if failure or done or cleared or elapsed >= HANDOFF_MAX_SECONDS:
            self.pit_stops[-1].update(handoff_safe=bool(not failure and (done or cleared)), handoff_s=elapsed)
            self.handoff = None

    def step(self, action):
        # Use the shared stationary-service logic, then release control after the rollout.
        obs, reward, done, timeout, info = LapStrategy.step(self, action)
        self.measure_handoff(done, timeout, info)
        if not (done or timeout) and self.restart is not None:
            if self.progress - self.restart["progress"] >= PIT_EXIT_DISTANCE:
                self.pit_stops[-1]["restart_s"] = self.simulated_seconds - self.restart["time"]
                self.restart = None
                if self.coordinate:
                    self.handoff = dict(time=self.simulated_seconds, progress=self.progress, entered_corner=False)
        if self.coordinate and not (done or timeout):
            self.begin_pit_if_clear()
        return obs, reward, done, timeout, info


class MotionPractice(gym.Env):
    def __init__(self, mode, robust=False, driver=None, driver_config=None, pit_mix=None):
        settings = (study_settings(driver_config, "learned") if driver_config is not None else
                    dict(mode=mode, pace=8., wear=True, observe_durability=True,
                         wear_rate=race.CLIFF_WEAR_RATE, stall_penalty=0., frames=4))
        self.track_env = LearnedPitEnv(race.TRAIN, seed=19, cliff=True, laps=2, pit_mix=pit_mix, **settings,
                                       wear_signal=(driver_config or {}).get("wear_signal", "durability"))
        self.driver = driver
        self.observation_space = gym.spaces.Box(-1., 1., (len(race.race.BEAMS) + PIT_CONTEXT_SIZE,), np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (2,), np.float32)
        self.starts = 0
        self.services = 0
        self.exits = 0
        self.collisions = 0
        self.safe_handoffs = 0
        self.handoff_failures = 0
        self.robust = robust

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        env = self.track_env
        limit, spread = (14., .27) if self.robust else (10., .13)
        speed = float(self.np_random.uniform(3., limit)) if self.np_random.random() < .8 else 0.
        env.reset(seed=seed, options=dict(initial_speed_mps=speed,
                                         yaw_offset=float(self.np_random.uniform(-spread, spread))))
        env.request_stop()
        self.starts += 1
        return env.motion_observation(), {}

    def teacher(self):
        """Demonstrations initialize training. They are never used during inference."""
        env = self.track_env
        corridor = env.corridor()
        steer = 0. if corridor is None else float(np.clip(1.2 * corridor[0] + .25 * corridor[1], -.38, .38))
        if env.pending_stop is not None:
            return np.float32([steer / race.race.PARAMS["s_max"], -1.])
        options, rooms = env.restart_routes(steer)
        best = int(np.argmax(np.minimum(rooms, 3.) - 2. * np.abs(options - steer)))
        speed = min(4., 1. + 2. * (env.simulated_seconds - env.restart["time"]),
                    np.sqrt(6. * max(0., rooms[best] - .4)))
        return np.float32([options[best] / race.race.PARAMS["s_max"], 1.85 * speed / PIT_SPEED - .85])

    def check_handoff(self, observation):
        """Score the actual frozen driver from the pose produced by the pit policy."""
        env = self.track_env
        start, position = env.simulated_seconds, env.progress
        entered_corner = False
        while env.simulated_seconds - start < HANDOFF_MAX_SECONDS:
            action = self.driver.predict(observation, deterministic=True)[0]
            observation, _, done, timeout, info = env.step(action)
            if info["collision"] or info["stalled"] or timeout:
                return False
            corner = env.curvature[env.segment] >= .20
            entered_corner |= corner
            if done or (env.progress - position >= HANDOFF_DISTANCE and (not entered_corner or not corner)):
                return True
        return env.progress - position >= HANDOFF_DISTANCE and not entered_corner

    def step(self, action):
        env = self.track_env
        env.practice_action = action
        before = env.progress
        pending = env.pending_stop is not None
        observation, _, done, timeout, info = env.step(action)
        serviced = pending and bool(env.pit_stops)
        exited = bool(env.pit_stops) and env.restart is None and not info["collision"]
        self.services += int(serviced)
        self.exits += int(exited)
        self.collisions += int(info["collision"])
        expired = timeout or env.steps >= 240
        # Dense restart reward plus a terminal cost for contact or failing to complete service.
        reward = -.06 - 35. * info["collision"] - 12. * (expired and not exited) + 4. * serviced
        if not pending:
            reward += 1.5 * (env.progress - before)
        if self.robust and not info["collision"]:
            clearance = float(np.min(env.raw["scans"][0] - env.sim.agents[0].side_distances))
            reward -= .25 * max(0., 1. - clearance / .32)
        if exited:
            if self.driver is None:
                reward += 15.
            else:
                safe = self.check_handoff(observation)
                self.safe_handoffs += int(safe)
                self.handoff_failures += int(not safe)
                info["safe_handoff"] = safe
                reward += 15. if safe else -35.
        return env.motion_observation(), float(reward), bool(done or exited), bool(expired and not exited), info

    def close(self):
        self.track_env.close()


def train_motion(args):
    driver, config = race.read_model(args.driver) if args.driver else (None, None)
    if config is not None and config["mode"] != args.mode:
        raise ValueError("The pit policy and handoff driver must use the same driving mix.")
    env = MotionPractice(args.mode, args.robust, driver, config, args.pit_mix)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.resume_motion:
        model = race.race.PPO.load(args.resume_motion / "best.zip", env=env, device="cpu")
        model.learn(args.steps, reset_num_timesteps=False)
        save_motion(args, env, model, demonstrations=0, demonstration_steps=0)
        return
    model = race.race.PPO("MlpPolicy", env, seed=19, device="cpu", n_steps=1024, batch_size=128,
                          learning_rate=1.e-4, gamma=.995, gae_lambda=.97, target_kl=.025,
                          policy_kwargs=dict(net_arch=[64, 64], log_std_init=-2.1))
    obs, _ = env.reset(seed=19)
    observations, actions = [], []
    trajectory = []
    for _ in range(112 if args.robust else 72):
        while True:
            action = env.teacher()
            trajectory.append((obs, action))
            obs, _, done, timeout, info = env.step(action)
            if done or timeout:
                if not timeout and not info["collision"] and info.get("safe_handoff", True):
                    for state, command in trajectory:
                        observations.append(state)
                        actions.append(command)
                trajectory.clear()
                obs, _ = env.reset()
                break
    if not observations:
        raise RuntimeError("No completed demonstration was collected.")
    demo_count = len(observations)
    x = torch.tensor(np.asarray(observations))
    y = torch.tensor(np.asarray(actions))
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=8.e-4)
    for _ in range(25):
        for index in torch.randperm(len(x)).split(128):
            output = model.policy.get_distribution(x[index]).distribution.mean
            loss = torch.nn.functional.mse_loss(output, y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    demo_exits = env.exits
    env.starts = env.services = env.exits = env.collisions = 0
    env.safe_handoffs = env.handoff_failures = 0
    model.learn(args.steps)
    save_motion(args, env, model, demo_exits, demo_count)


def save_motion(args, env, model, demonstrations, demonstration_steps):
    model.save(args.output / "best.zip")
    race.race.write_json(args.output / "training.json", dict(
        mode=args.mode, pit_mix=env.track_env.pit_mix, robust=args.robust,
        demonstrations=demonstrations, demonstration_steps=demonstration_steps,
        ppo_steps=model.num_timesteps, handoff_driver=str(args.driver) if args.driver else None,
        training_tracks=race.TRAIN, starts=env.starts, services=env.services, exits=env.exits,
        collisions=env.collisions, safe_handoffs=env.safe_handoffs, handoff_failures=env.handoff_failures))
    env.close()


def train_drive(args):
    parent, cfg = race.read_model(args.source)
    signal = "grip-loss" if args.anchored else "durability"
    env = WearEnv(race.TRAIN, cfg["mode"], 19, cfg["pace"], wear=True, observe_durability=True,
                  cliff=True, wear_rate=race.CLIFF_WEAR_RATE, laps=20 if args.anchored else 3,
                  wear_signal=signal, frames=cfg["sensor_frames"],
                  stall_penalty=cfg.get("stall_penalty", 20.), time_cost=cfg["weights"]["time"])
    model = race.rebuild_sensor_history(parent, env, 19, 1.e-4 if args.anchored else 1.e-5)
    model.target_kl = .01
    if args.anchored:
        # A zero grip-loss input keeps the original actor's commands exactly intact.
        model.policy.requires_grad_(False)
        model.policy.value_net.requires_grad_(True)
        model.policy.mlp_extractor.value_net.requires_grad_(True)
        weights = model.policy.features_extractor.sensors[0].weight
        weights.requires_grad_(True)
        mask = torch.zeros_like(weights)
        mask[:, -1] = 1.
        weights.register_hook(lambda gradient: gradient * mask)
    with torch.no_grad():
        model.policy.log_std.copy_(torch.tensor([.035, .075]).log())
    args.output.mkdir(parents=True, exist_ok=False)
    model.learn(args.steps, reset_num_timesteps=False)
    model.save(args.output / "best.zip")
    race.race.write_json(args.output / "config.json", dict(cfg, wear=True, observe_durability=True,
                         wear_rate=race.CLIFF_WEAR_RATE, source_checkpoint=race.digest(args.source / "best.zip"),
                         resume_from=str(args.source), finetune_steps=args.steps, wear_signal=signal,
                         anchored=args.anchored))
    race.race.write_json(args.output / "training_exposure.json", env.exposure)
    env.close()


def collect_strategy(args):
    driver, cfg = race.read_model(args.driver)
    motion = race.race.PPO.load(args.motion / "best.zip", device="cpu")
    runs = (("swap", 68.),) if args.only_swap else (("hold", None), ("swap", 68.))
    for track in race.TRAIN[args.part::4]:
        for trial, threshold in runs:
            out = args.output / "collection" / track / trial
            if (out / "metrics.json").exists():
                continue
            factory = partial(LearnedPitEnv, cliff=True, trial_at=threshold, motion_policy=motion,
                              coordinate=args.coordinate, site_check=args.site_check, pit_mix=args.pit_mix,
                              wear_signal=cfg.get("wear_signal", "durability"))
            rows = race.evaluate(driver, (track,), **study_settings(cfg, "learned"), cases=1, laps=20,
                                 env_factory=factory)
            race.save_results(out, rows)


def validate(args):
    driver, cfg = race.read_model(args.driver)
    motion = race.race.PPO.load(args.motion / "best.zip", device="cpu")
    profile = read_json(args.profile)
    if profile["checkpoint"] != race.digest(args.driver / "best.zip"):
        raise ValueError("Use the driving model that collected the pit strategy data.")
    if args.coordinate and (not profile.get("coordinated") or
                            profile.get("motion_checkpoint") != race.digest(args.motion / "best.zip")):
        raise ValueError("Refit pit timing with the coordinated pit policy before evaluation.")
    if args.coordinate and profile.get("pit_site_check", "corridor") != args.site_check and not args.keep_timing:
        raise ValueError("Use the stop feasibility check that collected the pit strategy data.")
    pit_mix = cfg["mode"] if args.pit_mix is None else args.pit_mix
    if args.coordinate and profile.get("pit_mix", 100) != pit_mix and not args.keep_timing:
        raise ValueError("Use the pit mix that collected the timing data, or explicitly keep timing for a comparison.")
    if not cfg.get("observe_durability") or args.cases < 1:
        raise ValueError("The evaluation requires a durability-aware driver and at least one start.")
    factory = partial(LearnedPitEnv, cliff=True, profile=profile, motion_policy=motion,
                      coordinate=args.coordinate, site_check=args.site_check, pit_mix=pit_mix,
                      wear_signal=cfg.get("wear_signal", "durability"))
    tracks = (args.track,) if args.track else race.VALID
    settings = study_settings(cfg, "learned")
    rows = race.evaluate(driver, tracks, **settings, cases=args.cases, laps=args.laps, env_factory=factory)
    out = args.output / f"validation_{args.laps}_{args.cases}"
    race.save_results(out / args.track if args.track else out, rows)


def validate_no_pit(args):
    if args.map_controller:
        driver, config = None, read_json(args.driver / "config.json")
    else:
        driver, config = race.read_model(args.driver)
    mode = 0 if args.map_controller else config["mode"]
    settings = study_settings(config, "frozen" if args.map_controller else "learned", mode=mode)
    factory = partial(WearEnv, cliff=True, wear_signal=config.get("wear_signal", "durability"))
    tracks = (args.track,) if args.track else race.VALID
    rows = race.evaluate(driver, tracks, **settings, cases=args.cases, laps=20, env_factory=factory)
    output = args.output / str(mode)
    race.save_results(output / args.track if args.track else output, rows)


def compare_pit(args):
    keys = ("track", "case", "seed", "start_index", "yaw_rad", "initial_speed_mps", "initial_durability",
            "wear_rate_per_m", "requested_laps")
    expected = [(track, case) for track in race.VALID for case in range(args.cases)]
    result = {}
    for mode in (0, 50, 100):
        no_pit = [row for track in race.VALID
                  for row in read_json(args.output / str(mode) / track / "episodes.json")]
        if [(r["track"], r["case"]) for r in no_pit] != expected or any(r["pit_stops"] for r in no_pit):
            raise ValueError("The no-pit group must include all matched starts and zero stops.")
        for laps in (10, 20):
            disabled = no_pit if laps == 20 else [study_prefix(row, laps) for row in no_pit]
            if mode == 0:
                scheduled = read_json(args.map_reference / f"validation_{laps}_threshold60_{args.cases}" / "episodes.json")
            else:
                folder = args.with_pit / str(mode) / f"validation_{laps}_{args.cases}"
                scheduled = [row for track in race.VALID for row in read_json(folder / track / "episodes.json")]
            if [tuple(r[k] for k in keys) for r in disabled] != [tuple(r[k] for k in keys) for r in scheduled]:
                raise ValueError("Pit and no-pit groups must share race and start conditions.")
            paired = race.paired(scheduled, disabled)
            lost = sum(a["result"] == "finish" and b["result"] != "finish" for a, b in zip(disabled, scheduled))
            gained = sum(a["result"] != "finish" and b["result"] == "finish" for a, b in zip(disabled, scheduled))
            result[f"{mode}_{laps}"] = dict(
                no_pit=dict(**race.summary(disabled), durability_bands=durability_report(disabled)),
                with_pit=dict(**race.summary(scheduled), durability_bands=durability_report(scheduled),
                              stops=sum(len(r["pit_stops"]) for r in scheduled)),
                no_pit_scored_from_20_lap_prefix=laps == 10,
                finishes_gained_with_pit=gained, finishes_lost_with_pit=lost, common_finishes=len(paired),
                mean_paired_delta_with_pit_s=float(np.mean(paired)) if paired else None,
                tracks={track: dict(track_type=race.TRACK_TYPES[track],
                                    no_pit=race.summary([r for r in disabled if r["track"] == track]),
                                    with_pit=race.summary([r for r in scheduled if r["track"] == track]))
                        for track in race.VALID})
    race.race.write_json(args.output / "pit_ablation.json", result)


def report(args):
    results = {}
    for laps in (10, 20):
        for mode in ((args.mode,) if args.mode is not None else (50, 100)):
            folder = args.output / str(mode) / f"validation_{laps}_{args.cases}"
            rows = [row for t in race.VALID for row in read_json(folder / t / "episodes.json")]
            if [(r["track"], r["case"]) for r in rows] != [(t, i) for t in race.VALID for i in range(args.cases)]:
                raise ValueError("Each validation track must use the same start cases.")
            stops = [s for r in rows for s in r["pit_stops"]]
            per_track = {t: dict(track_type=race.TRACK_TYPES[t], **race.summary([r for r in rows if r["track"] == t]))
                         for t in race.VALID}
            result = dict(
                **race.summary(rows), pit_stops=len(stops), completed_restarts=sum("restart_s" in s for s in stops),
                safe_handoffs=sum(s.get("handoff_safe") is True for s in stops),
                failed_handoffs=sum(s.get("handoff_safe") is False for s in stops),
                min_durability=min(minimum_durability(r) for r in rows), restart_failures=restart_failures(rows),
                worst_track_finish_rate=min(s["finishes"] / s["cases"] for s in per_track.values()), tracks=per_track)
            if all("pit_attempts" in row for row in rows):
                attempts = [attempt for row in rows for attempt in row["pit_attempts"]]
                result["pit_attempts"] = len(attempts)
                result["median_wait_to_brake_s"] = float(np.median([a["approach_s"] for a in attempts])) if attempts else None
                result["requested_without_attempt"] = sum(
                    not r["pit_attempts"] and any(lap.get("pit_score", 0.) > 1.e-8 for lap in r["lap_records"])
                    for r in rows)
            if (laps == 20 and args.reference is not None) or args.previous is not None:
                settings = ("track", "case", "seed", "start_index", "yaw_rad", "initial_speed_mps",
                            "initial_durability", "wear_rate_per_m", "requested_laps")
                current = [tuple(r[k] for k in settings) for r in rows]
                references = {}
                if laps == 20 and args.reference is not None:
                    reference_dir = args.reference / "learned_safe_restart" / str(mode)
                    references.update(rule_restart=[r for t in race.VALID for r in read_json(reference_dir / t / "episodes.json")],
                                      map_controller=read_json(args.reference / "frozen" / "0" / "episodes.json"))
                if args.previous is not None:
                    previous = args.previous / str(mode) / f"validation_{laps}_{args.cases}"
                    references[args.previous_label] = [r for t in race.VALID for r in read_json(previous / t / "episodes.json")]
                result["paired_comparisons"] = {}
                for label, reference in references.items():
                    if [tuple(r[k] for k in settings) for r in reference] != current:
                        raise ValueError("Reference and candidate must share race and start conditions.")
                    deltas = race.paired(rows, reference)
                    result["paired_comparisons"][label] = dict(
                        finishes=sum(r["result"] == "finish" for r in reference), common_finishes=len(deltas),
                        mean_delta_s=float(np.mean(deltas)) if deltas else None)
            results[f"{mode}_{laps}"] = result
    race.race.write_json(args.output / "comparison.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    motion = stages.add_parser("train-motion")
    motion.add_argument("output", type=Path)
    motion.add_argument("--mode", type=int, choices=(50, 100), required=True)
    motion.add_argument("--steps", type=int, default=16384)
    motion.add_argument("--robust", action="store_true")
    motion.add_argument("--driver", type=Path)
    motion.add_argument("--resume-motion", type=Path)
    motion.add_argument("--pit-mix", type=int, choices=(50, 100))
    driving = stages.add_parser("train-drive")
    driving.add_argument("source", type=Path)
    driving.add_argument("output", type=Path)
    driving.add_argument("--steps", type=int, default=32768)
    driving.add_argument("--anchored", action="store_true")
    collection = stages.add_parser("collect-strategy")
    for name in ("driver", "motion", "output"):
        collection.add_argument(name, type=Path)
    collection.add_argument("--part", type=int, choices=range(4), required=True)
    collection.add_argument("--only-swap", action="store_true")
    collection.add_argument("--coordinate", action="store_true")
    collection.add_argument("--site-check", choices=("corridor", "swept"), default="corridor")
    collection.add_argument("--pit-mix", type=int, choices=(50, 100))
    evaluation = stages.add_parser("validate")
    for name in ("driver", "motion", "profile", "output"):
        evaluation.add_argument(name, type=Path)
    evaluation.add_argument("--track", choices=race.VALID)
    evaluation.add_argument("--laps", type=int, choices=(10, 20), required=True)
    evaluation.add_argument("--cases", type=int, default=10)
    evaluation.add_argument("--coordinate", action="store_true")
    evaluation.add_argument("--site-check", choices=("corridor", "swept"), default="corridor")
    evaluation.add_argument("--pit-mix", type=int, choices=(50, 100))
    evaluation.add_argument("--keep-timing", action="store_true",
                            help="Compare stop checks while holding a fitted pit timing model fixed")
    no_pit = stages.add_parser("validate-no-pit")
    no_pit.add_argument("driver", type=Path)
    no_pit.add_argument("output", type=Path)
    no_pit.add_argument("--track", choices=race.VALID)
    no_pit.add_argument("--cases", type=int, default=10)
    no_pit.add_argument("--map-controller", action="store_true")
    ablation = stages.add_parser("compare-pit")
    ablation.add_argument("output", type=Path)
    ablation.add_argument("with_pit", type=Path)
    ablation.add_argument("map_reference", type=Path)
    ablation.add_argument("--cases", type=int, default=10)
    summary = stages.add_parser("report")
    summary.add_argument("output", type=Path)
    summary.add_argument("--cases", type=int, default=10)
    summary.add_argument("--mode", type=int, choices=(50, 100))
    summary.add_argument("--reference", type=Path)
    summary.add_argument("--previous", type=Path)
    summary.add_argument("--previous-label", default="previous")
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"train-motion": train_motion, "train-drive": train_drive, "collect-strategy": collect_strategy,
     "validate": validate, "validate-no-pit": validate_no_pit, "compare-pit": compare_pit,
     "report": report}[args.stage](args)


if __name__ == "__main__":
    main()
