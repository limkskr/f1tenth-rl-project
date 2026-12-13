"""Train for unseen tracks with difficult corner starts and recovery experience."""

import argparse
from pathlib import Path

import numpy as np

from feedback_experiment import DRY_MODELS, read_json
import guideline_experiment as race


CORNER_FRACTIONS = (.35, .55)
OFFSET_METERS = (.12, .22)


class RecoveryEnv(race.GuidelineEnv):
    braking_risk_weight = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage = 0
        self.corner_starts = 0
        self.offset_starts = 0
        self.vary_training_starts = True
        self.weights.update(collision=100., timeout=100., finish=65.)

    def training_index(self):
        if self.np_random.random() >= CORNER_FRACTIONS[self.stage]:
            return super().training_index()
        threshold = max(.10, self.track_curvature_p95[self.track])
        turns = np.flatnonzero(self.curvature >= threshold)
        if not len(turns):
            return super().training_index()
        self.corner_starts += 1
        entry = self.arc_index[self.np_random.choice(turns)] - self.np_random.uniform(3., 11.)
        return int(np.searchsorted(self.arc_index, entry % self.length, side="right") - 1)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if kwargs.get("options") is not None or self.np_random.random() < .25:
            return obs, info
        _, x, y, yaw, speed = self.pose_row()
        offset = self.np_random.uniform(-OFFSET_METERS[self.stage], OFFSET_METERS[self.stage])
        tangent = self.vec[self.segment] / self.lens[self.segment]
        displaced = np.array([x - offset * tangent[1], y + offset * tangent[0], yaw])
        for pose in (displaced, np.array([x, y, yaw])):
            self.sim.reset(pose[None, :])
            self.sim.agents[0].state[3] = speed
            self.previous_control = (0., speed)
            raw = self.sim.step(np.array([self.previous_control]))
            if not raw["collisions"][0]:
                break
        else:
            return super().reset(**kwargs)
        self.offset_starts += int(pose is displaced)
        self.raw = raw
        position = np.array([raw["poses_x"][0], raw["poses_y"][0]])
        self.arc = self.project(position)
        self.peak_pose = self.pose_row()
        self.frames.clear()
        return self.observation(), info

    def step(self, action):
        start = self.simulated_seconds
        obs, reward, done, timeout, info = super().step(action)
        car = self.sim.agents[0]
        lidar = self.raw["scans"][0]
        elapsed = self.simulated_seconds - start
        clearance = float(np.min(lidar - car.side_distances))
        proximity = float(np.clip((.28 - clearance) / .28, 0., 1.))
        forward = float(np.min(lidar[race.race.BEAMS[race.race.STRAIGHT_BEAMS]]))
        speed = max(0., float(car.state[3]))
        stopping = .24 * speed + speed ** 2 / (2. * 7.)
        braking_risk = float(np.clip((stopping - forward) / 5., 0., 1.))
        braking_weight = self.braking_risk_weight
        if braking_weight is None:
            braking_weight = 5. if self.mode == 50 else 3.
        penalty = 8. * proximity ** 2 + braking_weight * braking_risk ** 2
        return obs, reward - elapsed * penalty, done, timeout, info


class StressStarts(race.GuidelineEnv):
    def reset(self, *, seed=None, options=None):
        if options is not None:
            options = dict(options, yaw_offset=options["yaw_offset"] * 2.,
                           initial_speed_mps=options["initial_speed_mps"] + 2.)
        return super().reset(seed=seed, options=options)


def evaluate(model, config, split, output, replay=False, stress=False):
    tracks = race.VALID if split == "validation" else race.FINAL
    rows = race.evaluate(model, tracks, config["mode"], config["pace"], scenario="combined",
                         phase=race.Phase.DEVELOPMENT if split == "validation" else race.Phase.FINAL,
                         stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                         frames=config["sensor_frames"], replay_dir=output / "replays" if replay else None,
                         env_factory=StressStarts if stress else race.GuidelineEnv)
    if stress:
        for row in rows:
            row["yaw_rad"] *= 2.
            row["initial_speed_mps"] += 2.
    race.save_results(output, rows)
    return rows


def train(args):
    source = DRY_MODELS[args.mode]
    parent, config = race.read_model(source)
    env = RecoveryEnv(race.TRAIN, args.mode, args.seed, config["pace"], frames=config["sensor_frames"],
                      stall_penalty=config["stall_penalty"], time_cost=config["weights"]["time"],
                      straight_progress=6.)
    try:
        model = race.rebuild_sensor_history(parent, env, args.seed, 6e-5)
        if any(steps <= 0 or steps % model.n_steps for steps in args.stage_steps):
            raise ValueError(f"Each stage needs a positive multiple of {model.n_steps} steps.")
        args.output.mkdir(parents=True, exist_ok=False)
        config.update(seed=args.seed, parent_sha256=race.digest(source / "best.zip"),
                      resume_from=str(source), tracks=race.TRAIN, new_steps=args.stage_steps,
                      weights=env.weights, learning_rate=6e-5, speed_progress=0., straight_progress=6.,
                      corner_start_fractions=CORNER_FRACTIONS, max_lateral_offsets_m=OFFSET_METERS,
                      stress_validation=dict(max_abs_yaw_deg=16, speed_mps=[2, 6], maximum_nominal_slowdown=.03))
        race.race.write_json(args.output / "config.json", config)
        baseline = [row for track in race.VALID for row in read_json(
            args.reference / "validation" / "experiment_1_dry" / "01_laps" / f"dry_{args.mode}" /
            track / "episodes.json")]
        incumbent_stress = evaluate(parent, config, "validation", args.output / "incumbent_stress", stress=True)
        best, best_stress, selected = baseline, incumbent_stress, None
        for stage, steps in enumerate(args.stage_steps):
            env.stage = stage
            with race.torch.no_grad():
                model.policy.log_std.copy_(race.torch.tensor([-2.1, -1.75]))
            model.set_env(model.get_env(), force_reset=True)
            model.learn(steps, reset_num_timesteps=False)
            folder = args.output / f"stage_{stage + 1}"
            folder.mkdir()
            model.save(folder / "checkpoint.zip")
            validation = evaluate(model, config, "validation", folder)
            stress = evaluate(model, config, "validation", folder / "stress", stress=True)
            radar = dict(stage=stage + 1, ppo_steps=model.num_timesteps, tracks=env.exposure,
                         corner_starts=env.corner_starts, offset_starts=env.offset_starts)
            race.race.write_json(folder / "training_exposure.json", radar)
            delta = race.paired(validation, baseline)
            incumbent_mean = race.summary(baseline)["mean_race_s"]
            nominal_ok = (delta and np.mean(delta) <= .03 * incumbent_mean
                          and all(sum(row["result"] == "finish" and row["track"] == track for row in validation)
                    >= sum(row["result"] == "finish" and row["track"] == track for row in baseline)
                    for track in race.VALID))
            stress_count = race.summary(stress)["finishes"]
            best_stress_count = race.summary(best_stress)["finishes"]
            if nominal_ok and (stress_count > best_stress_count or (
                    stress_count == best_stress_count and race.improves(validation, best))):
                best, best_stress, selected = validation, stress, folder.name
                model.save(args.output / "best.zip")
            print({"stage": stage + 1, "mode": args.mode, "selected": selected}, flush=True)
        if selected is None:
            # Preserve the incumbent when the new curriculum does not beat it on validation.
            (args.output / "best.zip").write_bytes((source / "best.zip").read_bytes())
        race.race.write_json(args.output / "selected.json", dict(stage=selected, incumbent=selected is None,
                              checkpoint_sha256=race.digest(args.output / "best.zip"),
                              validation=race.summary(best), stress_validation=race.summary(best_stress)))
    finally:
        env.close()


def final(args):
    model, config = race.read_model(args.output)
    pick = read_json(args.output / "selected.json")
    if race.digest(args.output / "best.zip") != pick["checkpoint_sha256"]:
        raise ValueError("The selected checkpoint changed after validation.")
    if pick["incumbent"]:
        endpoint = args.output / "stage_2" / "checkpoint.zip"
        trained = race.race.PPO.load(endpoint, device="cpu")
        output = args.output / "final_unselected_endpoint"
        output.mkdir(exist_ok=True)
        race.race.write_json(output / "checkpoint.json", dict(checkpoint_sha256=race.digest(endpoint),
                                                               reason="prespecified last training stage"))
        evaluate(trained, config, "final", output)
    else:
        evaluate(model, config, "final", args.output / "final_followup", replay=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    learning = sub.add_parser("train")
    learning.add_argument("output", type=Path)
    learning.add_argument("reference", type=Path)
    learning.add_argument("--mode", choices=(50, 100), required=True, type=int)
    learning.add_argument("--seed", default=271, type=int)
    learning.add_argument("--stage-steps", nargs=2, type=int, default=(16384, 32768))
    testing = sub.add_parser("final")
    testing.add_argument("output", type=Path)
    args = parser.parse_args()
    race.torch.set_num_threads(1)
    (train if args.command == "train" else final)(args)


if __name__ == "__main__":
    main()
