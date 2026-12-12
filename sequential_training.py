"""Train on dry tracks, then transfer the validation-approved driver to tire wear and pit stops."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from shutil import copyfile

from gymnasium.wrappers import TimeLimit
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import guideline_experiment as race
from pit_strategy import JointPitEnv, PitEnv, PitManeuver, durability_report, read_json
from robust_racing import CORNER_FRACTIONS, RecoveryEnv, StressStarts
from in_line_pit import InLinePitEnv


MODES = (50, 100)
DRY_REWARD = dict(collision=120., timeout=120., finish=75.)
WEAR_REWARD = dict(collision=160., timeout=160., finish=100.)
PIT_PRIORITY_REWARD = dict(wait_per_second=1.5, progress_cost_per_meter=1.25,
                           braking_per_mps=1.2, service_bonus=12.)
DRY_CURRICULUM = ((10., 32768), (14., 65536), (20., 32768))
COMPLETION_REWARD = dict(collision=150., timeout=120., finish=105.)
# Each level defines the shared elapsed-time cost and straight progress bonus.
COMPLETION_LEVELS = ((.5, 0.), (1., .5), (1.5, 1.), (2., 1.5), (2., 2.5))
STAGED_LEVELS = (*COMPLETION_LEVELS[:2], *COMPLETION_LEVELS[1:])
STAGED_NAMES = ("ordinary starts", "modest straight-line speed", "corner recovery", "gradual lap-time improvement")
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

    def __init__(self, *args, **kwargs):
        self.rotated_images = {}
        super().__init__(*args, **kwargs)

    def reset(self, *, seed=None, options=None):
        rng = np.random.default_rng(seed) if seed is not None else self.np_random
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

    def __init__(self, tracks, mode, *args, residual_mix=False, **kwargs):
        self.worn_starts = False
        self.residual_mix = residual_mix
        self.pit_mix = mode
        self.site_check = "classical component" if mode == 50 else "policy"
        super().__init__(tracks, mode, *args, cliff=True, wear_aware_map=mode == 50, **kwargs)
        self.training_pit_requests = 0

    def reset(self, *, seed=None, options=None):
        self.classical_braking = False
        self.pit_attempts = []
        rng = self.np_random if seed is None else np.random.default_rng(seed)
        if self.worn_starts and options is None and rng.random() < .55:
            options = dict(durability=float(rng.uniform(58., 86.)))
        return super().reset(seed=seed, options=options)

    def decide_stop(self, action):
        ppo_score = score = float(action[2])
        classical_score = None
        if self.mode == 50:
            classical_score = float(np.clip((60. - self.durability) / 20., -1., 1.))
            score = classical_score + .5 * score if self.residual_mix else .5 * (classical_score + score)
        self.lap_records[-1].update(pit_score=score, ppo_pit_score=ppo_score, classical_pit_score=classical_score)
        if score > 0.:
            self.training_pit_requests += 1
            self.pit_attempts.append(dict(before_lap=len(self.lap_records) + 1, time=self.simulated_seconds,
                                          durability=self.durability, pit_score=score))
            self.request_stop(pit_score=score)

    def command(self, action):
        steering, throttle = np.clip(action, -1., 1.)
        # The actuator dead band lets both policies request zero speed.
        target = 0. if throttle <= -.95 else (1. + throttle) * self.speed_cap / 2.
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
        self.pit_stops[-1]["service_finished_at_s"] = self.simulated_seconds
        self.classical_braking = False
        return obs

    def step(self, action):
        completed_stops = len(self.pit_stops)
        was_braking = self.pending_stop is not None
        speed_before = max(0., self.pose_row()[4]) if was_braking else 0.
        start = self.simulated_seconds
        progress_before = self.progress
        obs, reward, done, truncated, info = super().step(action)
        serviced = len(self.pit_stops) > completed_stops
        priority = getattr(self, "pit_priority_reward", None)
        if was_braking and not info["collision"]:
            speed_after = max(0., self.pose_row()[4])
            reward += (priority["braking_per_mps"] if priority else .4) * (speed_before - speed_after)
            if priority:
                elapsed_driving = self.simulated_seconds - start
                if serviced:
                    elapsed_driving -= self.pit_stops[-1]["seconds"]
                reward -= priority["wait_per_second"] * max(0., elapsed_driving)
                reward -= priority["progress_cost_per_meter"] * max(0., self.progress - progress_before)
        if serviced:
            durability = self.pit_stops[-1]["swap_durability"]
            bonus = priority["service_bonus"] if priority else self.replacement_bonus
            reward += bonus * float(np.clip((82. - durability) / 30., 0., 1.))
        return obs, reward, done, truncated, info


class CommonWearTrainingEnv(RecoveryEnv, LearnedControlWearEnv):
    braking_risk_weight = 5.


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


def evaluate_wear(root, mode, snapshot, split, laps, track, record_replays=True, *, cases=race.CASES):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_2"
    case_folder = f"{laps:02}_laps" if cases == race.CASES else f"{laps:02}_laps_{cases}_cases"
    folder = output / split / case_folder / snapshot / track
    if (folder / "metrics.json").is_file():
        return read_json(folder / "episodes.json")
    config = read_json(output / "config.json")
    model = race.race.PPO.load(output / f"{snapshot}.zip", device="cpu") if mode else None
    factory = partial(LearnedControlWearEnv, residual_mix=config.get("residual_mix", True)) if mode else InLinePitEnv
    phase = race.test_phase((track,)) if split == "final" else race.Phase.DEVELOPMENT
    scenario = config.get("final_scenario", "combined") if split == "final" else "combined"
    rows = race.evaluate(model, (track,), mode, config["pace"], scenario, wear=True,
                         wear_rate=config["wear_rate"], frames=config["sensor_frames"], laps=laps, cases=cases,
                         phase=phase,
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


def train_completion_block(root, mode, block, level, parent_block, steps_before, steps, speed_profile=None,
                           generalization=False, observe_dynamics=False, recovery_learning_rate=None, staged=False):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_1"
    folder = output / f"block_{block:02}"
    measurement = folder / "checkpoint.json"
    if measurement.is_file():
        saved = read_json(measurement)
        if (saved["level"] != level or saved["parent_block"] != parent_block
                or saved["step"] != steps_before + steps or saved["block_steps"] != steps
                or saved.get("speed_profile") != (list(speed_profile) if speed_profile else None)
                or saved.get("generalization", False) != generalization
                or saved.get("observe_dynamics", False) != observe_dynamics
                or saved.get("recovery_learning_rate") != recovery_learning_rate
                or saved.get("staged", False) != staged
                or saved["checkpoint_sha256"] != race.digest(folder / "checkpoint.zip")):
            raise ValueError("The completion checkpoint no longer matches the training plan.")
        return saved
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
                      observe_dynamics=observe_dynamics)
    env.recovery_starts = corner_practice if staged else generalization or level > 0
    env.vary_training_starts = env.recovery_starts
    if corner_practice:
        env.stage = int(level >= (3 if staged else 1))
    env.weights.update(COMPLETION_REWARD)
    try:
        wrapped = TimeLimit(env, max_episode_steps=4096)
        if block == 1 and not (output / "block_00" / "checkpoint.json").is_file():
            model = race.race.PPO("MultiInputPolicy", wrapped, seed=config["seed"], device="cpu",
                                 learning_rate=1.2e-4, n_steps=2048, batch_size=256, gamma=.999,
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
        model.learn(steps, reset_num_timesteps=False)
        if model.num_timesteps != steps_before + steps:
            raise ValueError("The training block did not use the planned step budget.")
        model.save(folder / "checkpoint.zip")
        exposure = env.exposure
    finally:
        env.close()
    rows = race.evaluate(model, race.VALID, mode, config["pace"], "combined", frames=config["sensor_frames"],
                         stall_penalty=config["stall_penalty"], time_cost=time_cost, env_factory=race.GuidelineEnv,
                         observe_dynamics=observe_dynamics)
    race.save_results(folder / "validation", rows)
    result = dict(block=block, level=level, parent_block=parent_block, step=model.num_timesteps, block_steps=steps,
                  speed_profile=speed_profile, generalization=generalization,
                  observe_dynamics=observe_dynamics,
                  corner_starts=env.corner_starts, offset_starts=env.offset_starts,
                  target_kl=.015, clip_range=.15, validation=race.summary(rows),
                  training_finishes={track: exposure[track]["finishes"] for track in race.TRAIN},
                  checkpoint_sha256=race.digest(folder / "checkpoint.zip"))
    if recovery_learning_rate is not None:
        result["recovery_learning_rate"] = recovery_learning_rate
        config["learning_rate"] = recovery_learning_rate
    if staged:
        result["staged"] = True
    race.race.write_json(folder / "training_exposure.json", exposure)
    race.race.write_json(folder / "config.json", config)
    race.race.write_json(measurement, result)
    return result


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
    rows = race.evaluate(model, race.VALID, mode, 8., "combined", frames=4, stall_penalty=60.,
                         env_factory=StressStarts, observe_dynamics=observe_dynamics)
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


def select_dry_parents(root, parents, block):
    selected = parents.copy()
    for mode in MODES:
        rows = completion_validation_rows(root, mode, block)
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
                         observe_dynamics=False, staged=False):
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
    if staged:
        plan["training_stages"] = list(STAGED_NAMES)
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
            recovery_learning_rate = recovery["learning_rate"]
        if executed_steps < budget:
            block_steps = min(block_steps, budget - executed_steps)
        speed_profile = None
        speed_stage = level >= first_speed_level
        if speed_stage and (executed_steps >= budget or selection is not None) and not staged:
            speed_profile = DRY_SPEED_PROFILES[min(speed_trials // 3, len(DRY_SPEED_PROFILES) - 1)]
            speed_trials += 1
        args = {mode: (block, level, parents[mode] if parents is not None else parent_block, executed_steps,
                       block_steps, speed_profile, generalization, observe_dynamics, recovery_learning_rate, staged)
                for mode in MODES}
        if all((root / f"ppo{mode}/phase_1/block_{block:02}/checkpoint.json").exists() for mode in MODES):
            pair = {mode: train_completion_block(root, mode, *args[mode]) for mode in MODES}
        else:
            with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
                jobs = {mode: pool.submit(train_completion_block, root, mode, *args[mode]) for mode in MODES}
                pair = {mode: job.result() for mode, job in jobs.items()}
        executed_steps += block_steps
        full = all(pair[mode]["validation"]["finishes"] == expected for mode in MODES)
        if parents is not None:
            selected = select_dry_parents(root, parents, block)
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
            selected_full = all(progress[parents[mode] - 1]["models"][mode]["validation"]["finishes"] == expected
                                for mode in MODES)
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
                streak = 0
                counts = {mode: dict.fromkeys(race.TRAIN, 0) for mode in MODES}
            complete |= enough and record["level"] == len(levels) - 1
            race.race.write_json(root / "completion_progress.json", progress)
            print(dict(block=block, level=record["level"], steps_per_model=executed_steps,
                       validation={mode: pair[mode]["validation"]["finishes"] for mode in MODES},
                       accepted_modes=adopted, next_parent_blocks=parents, next_level=level), flush=True)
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
    def __init__(self, path, env, block):
        super().__init__()
        self.path = path
        self.env = env
        self.block = block

    def _on_step(self):
        if self.num_timesteps % COMPLETION_STEPS == 0:
            race.race.write_json(self.path, dict(block=self.block, steps_per_model=self.num_timesteps,
                                 tracks=self.env.exposure, pit_stops=self.env.training_stops,
                                 pit_requests=self.env.training_pit_requests,
                                 min_durability=self.env.training_min_durability))
        return True


def train_wear_study_block(root, mode, block, steps, dry_choice):
    race.torch.set_num_threads(1)
    output = root / f"ppo{mode}" / "phase_2"
    config = read_json(output / "config.json")
    record = output / f"checkpoint_{block:02}.json"
    target = output / f"checkpoint_{block:02}.zip"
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
        if (result["steps"] != block * steps or result["source_sha256"] != source_sha
                or result["checkpoint_sha256"] != race.digest(target)):
            raise ValueError("The wear checkpoint does not match the study protocol.")
        return result

    seed = config["seed"] + block - 1
    reward = config["weights"]
    env = CommonWearTrainingEnv(race.TRAIN, mode, seed, config["pace"], wear=True,
                                wear_rate=config["wear_rate"], frames=config["sensor_frames"],
                                mixed_horizons=True, stall_penalty=config["stall_penalty"],
                                time_cost=reward["time"], straight_progress=config["straight_progress"],
                                observe_dynamics=config.get("observe_dynamics", False))
    env.stage = 1
    env.weights.update(reward)
    env.replacement_bonus = 6. if (block - 1) * steps < config.get("replacement_bonus_steps", steps) else 0.
    env.pit_priority_reward = config.get("pit_priority_reward")
    try:
        if block == 1:
            parent = race.race.PPO.load(source, device="cpu")
            model = race.rebuild_sensor_history(parent, env, seed, 7.5e-5)
            with race.torch.no_grad():
                model.policy.log_std.copy_(race.torch.tensor([.075, .25, .35]).log())
                model.policy.action_net.bias[-1] = -.30
        else:
            learning_rate = 7.5e-5 if env.replacement_bonus else 5e-5
            model = race.race.PPO.load(source, env=env, device="cpu", seed=seed, learning_rate=learning_rate)
        model.num_timesteps = (block - 1) * steps
        model.learn(steps, reset_num_timesteps=False,
                    callback=WearStudyProgress(output / "training_progress.json", env, block))
        if model.num_timesteps != block * steps:
            raise ValueError("The wear block did not use the planned step budget.")
        model.save(target)
        result = dict(steps=model.num_timesteps, source_sha256=source_sha, checkpoint_sha256=race.digest(target),
                      replacement_bonus=env.replacement_bonus, tracks=env.exposure,
                      pit_stops=env.training_stops, pit_requests=env.training_pit_requests,
                      min_durability=env.training_min_durability)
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


def wear_study_rows(root, workers, snapshots, split, laps, *, cases=race.CASES):
    tracks = wear_study_final_tracks(root) if split == "final" else race.VALID
    with ProcessPoolExecutor(max_workers=workers) as pool:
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
                   prioritize_pit=False):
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
    plan = dict(dry_block=dry_choice["block"], steps_per_model=steps, blocks=blocks,
                seed=1827, wear_rate=race.CLIFF_WEAR_RATE, start_durability=100.,
                cliff_below=50., pit_service_seconds=2., classical_threshold=60.,
                laps=[10, 20], cases_per_track=race.CASES, sensor_frames=4,
                speed_cap=race.SPEED_CAP, training_tracks=race.TRAIN, validation_tracks=race.VALID,
                mix_50="arithmetic mean including the pit signal", initialization="validation-selected dry weights")
    if validation_interval:
        plan.update(validation_interval=validation_interval, screening_cases_per_track=screening_cases)
    if prioritize_pit:
        plan.update(pit_priority_reward=PIT_PRIORITY_REWARD, screening_laps=[10, 20])
    dry_protocol = read_json(root / "completion_protocol.json")
    if "checkpoint_blocks" in dry_choice:
        plan["dry_checkpoint_blocks"] = dry_choice["checkpoint_blocks"]
    if tested_dry_checkpoints:
        plan["dry_selection_scope"] = acceptance["scope"]
    if dry_protocol.get("dynamics_observation"):
        plan["dynamics_observation"] = list(race.DYNAMICS_CHANNELS)
    if tuple(dry_protocol.get("test_scenarios", ())) == race.FINAL_SCENARIOS:
        plan["final_scenario"] = race.FINAL_SCENARIOS[0]
    lock = root / "phase_2_protocol.json"
    effective = root / "phase_1_effective_split.json"
    if effective.is_file() or not lock.exists() or "final_tracks" in read_json(lock):
        plan["final_tracks"] = wear_study_final_tracks(root)
    if lock.exists() and read_json(lock) != json.loads(json.dumps(plan)):
        raise ValueError("This wear run already uses a different protocol.")
    race.race.write_json(lock, plan)
    for mode in (0, *MODES):
        directory = root / f"ppo{mode}" / "phase_2"
        directory.mkdir(parents=True, exist_ok=True)
        config = dict(mode=mode, pace=8., sensor_frames=4,
                             seed=plan["seed"], wear_rate=plan["wear_rate"], residual_mix=False,
                             observe_dynamics=bool(plan.get("dynamics_observation")),
                             final_scenario=plan.get("final_scenario", "combined"),
                             replacement_bonus_steps=steps // 2,
                             stall_penalty=60., weights=dict(WEAR_REWARD, time=2.), straight_progress=2.)
        if prioritize_pit:
            config["pit_priority_reward"] = PIT_PRIORITY_REWARD
        race.race.write_json(directory / "config.json", config)

    validation = {}
    pit_validation = {}
    training = {}
    for block in range(1, blocks + 1):
        with ProcessPoolExecutor(max_workers=min(workers, 2)) as pool:
            jobs = {mode: pool.submit(train_wear_study_block, root, mode, block, steps_per_block, dry_choice)
                    for mode in MODES}
            training[block] = {mode: job.result() for mode, job in jobs.items()}
        print(dict(wear_block=block, steps_per_model=block * steps_per_block,
                   training_pit_stops={mode: training[block][mode]["pit_stops"] for mode in MODES},
                   training_pit_requests={mode: training[block][mode].get("pit_requests") for mode in MODES}), flush=True)
        snapshots = {mode: f"checkpoint_{block:02}" for mode in MODES}
        rows = wear_study_rows(root, workers, {0: "classical", **snapshots}, "validation", 10, cases=screening_cases)
        validation[block] = rows
        race.race.write_json(root / f"phase_2_validation_block_{block:02}.json", wear_study_comparison(rows, 10))
        if prioritize_pit:
            rows = wear_study_rows(root, workers, {0: "classical", **snapshots}, "validation", 20, cases=screening_cases)
            pit_validation[block] = rows
            race.race.write_json(root / f"phase_2_validation_20_laps_block_{block:02}.json", wear_study_comparison(rows, 20))
        if block == review_after:
            return

    independent = prioritize_pit or validation_interval is not None or "dry_checkpoint_blocks" in plan
    if independent:
        selected = {}
        for mode in MODES:
            selected[mode] = 1
            for block in range(2, blocks + 1):
                candidate, current = validation[block][mode], validation[selected[mode]][mode]
                same_starts((candidate, current))
                if prioritize_pit:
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
        choice = dict(checkpoint_blocks=selected, steps_per_model=steps)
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
    for mode in MODES:
        path = root / f"ppo{mode}" / "phase_2" / f"checkpoint_{selected[mode]:02}.zip"
        if race.digest(path) != choice["checkpoint_sha256"][str(mode)]:
            raise ValueError("The validation-selected wear checkpoint changed before final evaluation.")
    if lock.exists() and read_json(lock) != json.loads(json.dumps(choice)):
        raise ValueError("The wear final test is locked to a different checkpoint pair.")
    race.race.write_json(lock, choice)
    snapshots = {0: "classical", **{mode: f"checkpoint_{selected[mode]:02}" for mode in MODES}}
    if screening_cases < race.CASES:
        selected_validation = wear_study_rows(root, workers, snapshots, "validation", 10)
    else:
        selected_validation = {0: validation[1][0], **{mode: validation[selected[mode]][mode] for mode in MODES}}
    same_starts(selected_validation.values())
    results = {"validation": {10: wear_study_comparison(selected_validation, 10)}, "final": {}}
    for split, laps in (("validation", 20), ("final", 10), ("final", 20)):
        rows = wear_study_rows(root, workers, snapshots, split, laps)
        results[split][laps] = wear_study_comparison(rows, laps)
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
    parser.add_argument("--wear-prioritize-pit", action="store_true",
                        help="Reward safe pit service after a request and validate both race lengths")
    route.add_argument("--legacy-sequential", action="store_true", help="Run the previous sequential protocol")
    parser.add_argument("--completion-blocks", type=int, default=16, metavar="BUDGET_UNITS",
                        help="Dry training budget per model in units of 32,768 steps")
    parser.add_argument("--observe-dynamics", action="store_true",
                        help="Add yaw rate and the previously applied steering and target speed to PPO input")
    args = parser.parse_args()
    if (args.tested_dry_checkpoints or args.wear_validation_interval is not None
            or args.wear_review_after is not None or args.wear_prioritize_pit) and not args.wear_study:
        parser.error("Wear checkpoint and validation options require --wear-study.")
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
        run_wear_study(args.output, args.wear_steps, args.workers, tested_dry_checkpoints=args.tested_dry_checkpoints,
                       validation_interval=interval, review_after=args.wear_review_after,
                       prioritize_pit=args.wear_prioritize_pit)
        return
    if not args.legacy_sequential:
        if args.refine_dry or args.completion_blocks < 1:
            parser.error("The completion study requires at least one block and starts from fresh weights.")
        generalization = args.generalization_study or args.staged_study or args.corner_refine_from is not None
        run_completion_study(args.output, args.completion_blocks, args.workers,
                             train_to_target=args.train_to_speed_target or generalization,
                             generalization=generalization, refine_from=args.corner_refine_from,
                             observe_dynamics=args.observe_dynamics, staged=args.staged_study)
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
