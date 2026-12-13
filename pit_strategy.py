"""Fit lap-time loss from fresh-tire stints and evaluate a 2 s pit strategy."""

import argparse
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
from gymnasium import spaces

import guideline_experiment as race


PIT_SECONDS = 2.
DEFAULT_LAPS = 10
STOP_SPEED_MPS = .001
TRANSITION_ACCEL_MPS2 = 6.
COLLISION_COST = 120.
RISK_GRID = np.linspace(0., 100., 101)
LAP_BANDS = (("70–100", 70.), ("60–70", 60.), ("50–60", 50.), ("40–50", 40.), ("0–40", 0.))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lap_band(durability):
    return next(label for label, lower in LAP_BANDS if durability >= lower)


def minimum_durability(row):
    return min(row["final_durability"],
               min((lap["end_durability"] for lap in row["lap_records"]), default=100.),
               min((stop["swap_durability"] for stop in row.get("pit_stops", [])), default=100.))


def durability_report(rows):
    bands = {label: dict(attempted=0, completed=0, collisions=0, times=[], deltas=[])
             for label in (*dict(LAP_BANDS), "pit")}
    for row in rows:
        laps = row["lap_records"]
        pit_laps = {stop["before_lap"] for stop in row.get("pit_stops", [])}
        fresh = [lap["seconds"] for lap in laps[1:]
                 if lap["end_durability"] >= 70. and lap["lap"] not in pit_laps]
        reference = float(np.median(fresh)) if fresh else None
        for lap in laps:
            label = "pit" if lap["lap"] in pit_laps else lap_band(lap["start_durability"])
            band = bands[label]
            band["attempted"] += 1
            band["completed"] += 1
            band["times"].append(lap["seconds"])
            if lap["lap"] > 1 and reference is not None and label != "pit":
                band["deltas"].append(lap["seconds"] - reference)
        if row["result"] != "finish":
            start = laps[-1]["end_durability"] if laps else row["initial_durability"]
            label = "pit" if len(laps) + 1 in pit_laps else lap_band(start)
            bands[label]["attempted"] += 1
            bands[label]["collisions"] += int(row["result"] == "collision")
    for band in bands.values():
        times, deltas = band.pop("times"), band.pop("deltas")
        band["completion_rate"] = band["completed"] / band["attempted"] if band["attempted"] else None
        band["mean_lap_s"] = float(np.mean(times)) if times else None
        band["mean_delta_vs_own_fresh_s"] = float(np.mean(deltas)) if deltas else None
    return bands


def summarize_comparison(root, cases, joint_prefix=None):
    summary = {}
    for laps in (10, 20):
        paths = {
            "map60": root / "cliff_w006_map" / f"validation_{laps}_threshold60_{cases}",
            "ppo50": root / "cliff_w006_50" / f"validation_{laps}_learned_{cases}",
            "ppo100": root / "cliff_w006_100" / f"validation_{laps}_learned_{cases}",
        }
        if joint_prefix:
            paths.update({f"ppo{mode}": root / f"{joint_prefix}_{mode}" / f"validation_{laps}_joint_{cases}"
                          for mode in (50, 100)})
        rows = {}
        for method, path in paths.items():
            if (path / "episodes.json").exists():
                rows[method] = read_json(path / "episodes.json")
            else:
                rows[method] = [row for track in race.VALID for row in read_json(path / track / "episodes.json")]
        expected = [(track, case) for track in race.VALID for case in range(cases)]
        conditions = (
            "track", "case", "start_index", "yaw_rad", "initial_speed_mps", "seed",
            "initial_durability", "wear_rate_per_m", "requested_laps",
        )
        reference = [tuple(row[key] for key in conditions) for row in rows["map60"]]
        for records in rows.values():
            if ([(r["track"], r["case"]) for r in records] != expected
                    or [tuple(row[key] for key in conditions) for row in records] != reference):
                raise ValueError("The test methods must use the same validation tracks and starts.")
        common_indices = [i for i in range(len(expected))
                          if all(records[i]["result"] == "finish" for records in rows.values())]
        results = {}
        for method, records in rows.items():
            paired = race.paired(records, rows["map60"])
            stops = [stop for r in records for stop in r.get("pit_stops", [])]
            observed_durability = [minimum_durability(r) for r in records]
            results[method] = dict(
                **race.summary(records), total_pit_stops=len(stops),
                pit_durability_range=[min(s["durability"] for s in stops), max(s["durability"] for s in stops)] if stops else None,
                min_observed_durability=min(observed_durability),
                races_at_or_below_cliff=sum(value <= 50. for value in observed_durability),
                common_finishes_vs_map60=len(paired), mean_paired_race_delta_s=float(np.mean(paired)) if paired else None,
                common_finishes_all_methods=len(common_indices),
                mean_race_s_all_methods_finish=(float(np.mean([records[i]["seconds"] for i in common_indices]))
                                                if common_indices else None),
                durability_bands=durability_report(records),
                tracks={track: dict(track_type=race.TRACK_TYPES[track],
                                    **race.summary([r for r in records if r["track"] == track]),
                                    durability_bands=durability_report([r for r in records if r["track"] == track]))
                        for track in race.VALID})
        summary[laps] = results
    output = root / f"{joint_prefix or 'cliff_w006'}_comparison.json"
    race.race.write_json(output, summary)
    print(output, flush=True)


def policy_settings(config, wear_rate):
    if config["wear"] or config["mode"] not in (50, 100):
        raise ValueError("Use a fixed driving checkpoint trained with the original sensor inputs.")
    return dict(mode=config["mode"], pace=config["pace"], frames=config.get("sensor_frames", 4),
                stall_penalty=config.get("stall_penalty", 20.), wear=True, observe_durability=False,
                wear_rate=wear_rate)


def grip_loss(durability, cliff=False):
    gradual = .35 * np.clip((70. - durability) / 70., 0., 1.)
    return gradual + .20 * np.clip((50. - durability) / 10., 0., 1.) if cliff else gradual


class WearEnv(race.GuidelineEnv):
    def __init__(self, *args, cliff=False, wear_signal="durability", wear_aware_map=False, **kwargs):
        self.cliff = cliff
        self.wear_signal = wear_signal
        super().__init__(*args, **kwargs)
        if wear_aware_map and self.mode == 100:
            raise ValueError("An adaptive map profile requires a map component.")
        self.wear_aware_map = wear_aware_map

    def map_control(self, steer, throttle, *, record=True):
        grip = self.grip_fraction() if self.wear and self.wear_aware_map else 1.
        return super().map_control(steer, throttle, record=record, grip=grip)

    def grip_fraction(self):
        return 1. - float(grip_loss(self.durability, self.cliff))

    def durability_feature(self):
        if self.wear_signal == "grip-loss":
            return 1. - self.grip_fraction()
        return super().durability_feature()


def fit_delay(rows, cliff=False):
    predictors, observed = [], []
    at_risk, collided = [], []
    for row in rows:
        all_laps = row["lap_records"]
        for lap in all_laps:
            at_risk.append(lap["start_durability"])
            collided.append(0.)
        if row["result"] == "collision":
            at_risk.append(all_laps[-1]["end_durability"] if all_laps else 100.)
            collided.append(1.)
        laps = all_laps[1:]  # Standing start has its own time cost.
        fresh = [lap["seconds"] for lap in laps if lap["end_durability"] >= 70.]
        if not fresh:
            continue
        reference = np.median(fresh)
        for lap in laps:
            d = (lap["start_durability"] + lap["end_durability"]) / 2
            predictors.append(float(grip_loss(d, cliff)))
            observed.append(lap["seconds"] / reference - 1.)
    x, y = np.asarray(predictors), np.asarray(observed)
    information = float(x @ x)
    delay = max(0., float(x @ y) / information) if information else 0.
    at_risk, collided = np.asarray(at_risk), np.asarray(collided)
    weights = np.exp(-.5 * ((RISK_GRID[:, None] - at_risk) / 8.)**2)
    risk = (weights @ collided) / (weights.sum(1) + 2.)
    risk = np.maximum(0., risk - risk[70])
    risk[70:] = 0.
    risk = np.maximum.accumulate(risk[::-1])[::-1]
    return dict(grip_delay_coefficient=delay, samples=len(x), reduced_grip_samples=int(np.count_nonzero(x)),
                min_observed_grip_fraction=1. - float(x.max()) if len(x) else 1.,
                observed_collisions=int(collided.sum()), extra_collision_risk=risk.tolist())


def pit_advantage(remaining, durability, wear_per_lap, base_lap_seconds, coefficient, risk=None,
                  stop_cost=PIT_SECONDS, cliff=False):
    """Compare the cost of changing now with keeping the tires, allowing later stops."""
    grid = np.linspace(0., 100., 201)
    after = np.maximum(0., grid - wear_per_lap)
    softened = (grid + after) * .5
    cost = base_lap_seconds * (1. + coefficient * grip_loss(softened, cliff))
    if risk is not None:
        cost += COLLISION_COST * np.interp(grid, RISK_GRID, risk)
    value = np.zeros_like(grid)
    for _ in range(remaining):
        stay = cost + np.interp(after, grid, value)
        stop = stop_cost + stay[-1]
        value = np.minimum(stay, stop)
    return float(np.interp(durability, grid, stay) - stop)


class PitEnv(WearEnv):
    def __init__(self, *args, coefficient=0., risk=None, threshold=None, pit_every_step=False, **kwargs):
        self.pit_every_step = pit_every_step
        super().__init__(*args, **kwargs)
        self.coefficient = coefficient
        self.risk = risk
        self.threshold = threshold

    def reset(self, **kwargs):
        self.pit_stops = []
        self.pending_stop = None
        self.pit_streak = 0
        self.tire_start_progress = 0.
        return super().reset(**kwargs)

    def command(self, action):
        steering, target = super().command(action)
        if self.pending_stop is not None:
            self.commands["final"][1] = 0.
            return steering, 0.
        return steering, target

    def finish_stop(self):
        stop = self.pending_stop
        stop["braking_s"] = self.simulated_seconds - stop.pop("braking_started_at")
        stop["swap_durability"] = self.durability
        stop["stop_speed_mps"] = 0.
        car = self.sim.agents[0]
        car.state[3] = 0.
        car.state[5:7] = 0.
        # The stop does not count as driving steps or a lack of forward progress.
        self.previous_control = (0., 0.)
        for _ in range(round(PIT_SECONDS / race.race.DT)):
            self.raw = self.sim.step(np.zeros((1, 2)))
        self.simulated_seconds += PIT_SECONDS
        self.durability = 100.
        if not self.pit_every_step:
            self.lap_start_durability = 100.
        self.tire_start_progress = self.progress
        self.pit_streak = 0
        self.update_grip()
        self.pit_stops.append(stop)
        self.pending_stop = None
        self.frames.clear()
        return self.observation()

    def request_stop(self, **prediction):
        self.pending_stop = dict(before_lap=len(self.lap_records)+1, durability=self.durability,
                                 seconds=PIT_SECONDS, entry_speed_mps=float(self.raw["linear_vels_x"][0]),
                                 braking_started_at=self.simulated_seconds, **prediction)

    def step(self, action):
        previous_laps = len(self.lap_records)
        obs, reward, terminated, truncated, info = super().step(action[:2])
        if terminated or truncated:
            return obs, reward, terminated, truncated, info
        if self.pending_stop is not None:
            if abs(self.raw["linear_vels_x"][0]) <= STOP_SPEED_MPS:
                obs = self.finish_stop()
                reward -= self.weights["time"] * PIT_SECONDS
            return obs, reward, terminated, truncated, info
        if self.pit_every_step:
            if getattr(self, "pit_requested_at", None) is not None:
                return obs, reward, terminated, truncated, info
            if self.pit_stops and self.simulated_seconds - self.pit_stops[-1]["service_finished_at_s"] < 2.:
                return obs, reward, terminated, truncated, info
        elif len(self.lap_records) == previous_laps:
            return obs, reward, terminated, truncated, info
        self.decide_stop(action)
        return obs, reward, terminated, truncated, info

    def decide_stop(self, action):
        if self.threshold is not None:
            if self.durability <= self.threshold:
                self.request_stop()
            return
        if len(self.lap_records) < 2:
            return
        fresh_laps = [lap["seconds"] for lap in self.lap_records[1:] if lap["end_durability"] >= 70.
                      and all(st["before_lap"] != lap["lap"] for st in self.pit_stops)]
        if not fresh_laps:
            return
        wear = float(np.median([lap["start_durability"] - lap["end_durability"] for lap in self.lap_records]))
        state = (self.race_laps - len(self.lap_records), self.durability, wear,
                 float(np.median(fresh_laps)), self.coefficient)
        entry_speed = max(0., float(self.raw["linear_vels_x"][0]))
        # Estimate extra braking and acceleration time relative to staying at entry speed.
        stop_cost = PIT_SECONDS + entry_speed / TRANSITION_ACCEL_MPS2
        decision = pit_advantage(*state, risk=self.risk, stop_cost=stop_cost, cliff=self.cliff)
        if decision > 1.e-8:
            self.request_stop(estimated_stop_cost_s=stop_cost, predicted_cost_reduction=decision,
                              predicted_time_saving_s=pit_advantage(*state, stop_cost=stop_cost, cliff=self.cliff))


class JointPitEnv(PitEnv):
    action_space = spaces.Box(-1, 1, shape=(3,), dtype=np.float32)

    def __init__(self, *args, mixed_horizons=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixed_horizons = mixed_horizons
        sensors = self.observation_space["sensors"]
        self.observation_space["sensors"] = spaces.Box(0, 1, (sensors.shape[0] + 3,), np.float32)
        self.weights.update(collision=120., timeout=120.)
        self.training_stops = 0
        self.training_min_durability = 100.

    def reset(self, *, seed=None, options=None):
        if self.mixed_horizons:
            rng = np.random.default_rng(seed) if seed is not None else self.np_random
            self.race_laps = int(rng.choice((10, 20)))
        return super().reset(seed=seed, options=options)

    def observation(self):
        obs = super().observation()
        lap = max(0., self.progress / self.length)
        context = np.float32([lap % 1., np.clip((self.race_laps - lap) / 20., 0., 1.),
                              self.pending_stop is not None])
        obs["sensors"] = np.concatenate((obs["sensors"], context))
        return obs

    def finish_stop(self):
        self.training_stops += 1
        return super().finish_stop()

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self.training_min_durability = min(self.training_min_durability, self.durability)
        obs["sensors"][-1] = self.pending_stop is not None
        return obs, reward, terminated, truncated, info

    def decide_stop(self, action):
        self.lap_records[-1]["pit_score"] = float(action[2])
        if action[2] > 0.:
            self.request_stop()


class LapStrategy(PitEnv):
    def __init__(self, *args, trial_at=None, profile=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trial_at = trial_at
        self.lap_strategy = profile

    def decide_stop(self, action):
        if self.lap_strategy is None:
            if self.trial_at is not None and not self.pit_stops and self.durability <= self.trial_at:
                self.request_stop()
            return
        pit_laps = {stop["before_lap"] for stop in self.pit_stops}
        rolling = [lap for lap in self.lap_records[1:] if lap["lap"] not in pit_laps]
        if not rolling:
            return
        wear = float(np.median([lap["start_durability"] - lap["end_durability"] for lap in rolling]))
        fresh = [lap["seconds"] for lap in rolling if lap["end_durability"] >= 70.]
        speed = max(0., float(self.raw["linear_vels_x"][0]))
        lap_seconds = float(np.median(fresh or [lap["seconds"] for lap in rolling]))
        stop_cost = max(self.lap_strategy["pit_delay_s"], PIT_SECONDS + speed / TRANSITION_ACCEL_MPS2)
        score = lap_strategy_advantage(self.race_laps - len(self.lap_records), self.durability,
                                       wear, lap_seconds, stop_cost, self.lap_strategy)
        self.lap_records[-1]["pit_score"] = score
        if score > 1.e-8:
            self.request_stop(estimated_stop_cost_s=stop_cost, predicted_cost_reduction=score)


class LapStrategyEnv(LapStrategy, JointPitEnv):
    pass


def lap_strategy_advantage(remaining, durability, wear, lap_seconds, stop_cost, profile):
    """Evaluate future time and failure once per lap, with a separate restart hazard."""
    after = np.maximum(0., RISK_GRID - wear)
    hazard = np.interp(after, RISK_GRID, profile["extra_collision_risk"])
    duration = lap_seconds * (1. + profile["grip_delay_coefficient"] * grip_loss((RISK_GRID + after) / 2, True))
    restart_hazard = profile["pit_restart_risk"]
    value = np.zeros_like(RISK_GRID)
    for laps_left in range(1, remaining + 1):
        # A failure incurs the cost of the missed laps plus a reliability penalty.
        failure_cost = (laps_left + 5) * lap_seconds
        stay = duration + hazard * failure_cost + (1. - hazard) * np.interp(after, RISK_GRID, value)
        swap = stop_cost + restart_hazard * failure_cost + (1. - restart_hazard) * stay[-1]
        value = np.minimum(stay, swap)
    return float(np.interp(durability, RISK_GRID, stay) - swap)


class PitManeuver(LapStrategy):
    """Execute a requested stop using LiDAR during approach, braking and restart."""

    RESTART_STEERING = np.linspace(-.38, .38, 11)
    RESTART_DISTANCES = np.arange(.15, 6.01, .15)

    def reset(self, **kwargs):
        self.queued_stop = None
        self.restart = None
        return super().reset(**kwargs)

    def request_stop(self, **prediction):
        if self.queued_stop is None and self.restart is None:
            self.queued_stop = dict(request_time=self.simulated_seconds,
                                    request_durability=self.durability, **prediction)

    def corridor(self):
        angles = np.deg2rad(race.race.ANGLES)
        ranges = self.raw["scans"][0][race.race.BEAMS]
        x, y = ranges * np.cos(angles), ranges * np.sin(angles)
        side_wall = (abs(angles) >= math.radians(30)) & (abs(angles) <= math.radians(105)) & (x < 3.5)
        lines = []
        for sign in (-1, 1):
            side = side_wall & (angles * sign > 0)
            if np.count_nonzero(side) < 5 or np.ptp(x[side]) < .5:
                break
            lines.append(np.polyfit(x[side], y[side], 1))
        if len(lines) == 2:
            right, left = lines
            width = left[1] - right[1]
            if right[1] < 0. < left[1] and .55 < width < 7. and abs(left[0] - right[0]) < .30:
                return math.atan(float((left[0] + right[0]) / 2)), float((left[1] + right[1]) / 2)
        return None

    def forward_room(self):
        return float(np.min(self.raw["scans"][0][race.race.BEAMS[race.race.STRAIGHT_BEAMS]]))

    def restart_routes(self, steering):
        """Measure free distance along low-speed swept vehicle footprints."""
        options = np.append(self.RESTART_STEERING, steering)
        return options, self.swept_clearance(options, self.RESTART_DISTANCES)

    def swept_clearance(self, options, distance):
        car = self.sim.agents[0]
        ranges = self.raw["scans"][0][::4]
        angles = car.scan_angles[::4]
        nearby = ranges <= distance[-1] + 1.
        x = ranges[nearby] * np.cos(angles[nearby]) + car.lidar_dist
        y = ranges[nearby] * np.sin(angles[nearby])
        params = race.race.PARAMS
        wheelbase = params["lf"] + params["lr"]
        tangent = np.tan(options[:, None])
        slip = np.arctan(params["lr"] / wheelbase * tangent)
        heading = np.cos(slip) * tangent / wheelbase * distance
        chord = distance * np.sinc(heading / (2. * np.pi))
        along_x = x - (chord * np.cos(slip + heading / 2.))[..., None]
        along_y = y - (chord * np.sin(slip + heading / 2.))[..., None]
        cosine, sine = np.cos(heading)[..., None], np.sin(heading)[..., None]
        longitudinal = along_x * cosine + along_y * sine
        lateral = -along_x * sine + along_y * cosine
        blocked = np.any((np.abs(longitudinal) <= params["length"] / 2. + .08)
                         & (np.abs(lateral) <= params["width"] / 2. + .09), axis=-1)
        room = np.min(np.where(blocked, distance, distance[-1]), axis=-1)
        return room

    def command(self, action):
        steering, target = super().command(action)
        if self.pending_stop is None and self.restart is None:
            if self.queued_stop is not None:
                speed = max(0., float(self.raw["linear_vels_x"][0]))
                corridor = self.corridor()
                if (corridor is not None and abs(corridor[0]) <= .18 and abs(steering) <= .09
                        and abs(self.raw["ang_vels_z"][0]) <= .50 and self.forward_room() >= 5.):
                    # Keep the ordinary steering during the approach while reducing speed gradually.
                    target = min(target, max(4., speed - .55))
                    self.commands["final"][1] = target
            return steering, target
        corridor = self.corridor()
        if self.pending_stop is not None:
            steering = self.pending_stop["entry_steering_rad"]
            if corridor is not None:
                steering = float(np.clip(.9 * corridor[0] + .20 * corridor[1], -.18, .18))
        else:
            elapsed = self.simulated_seconds - self.restart["time"]
            progress = max(0., self.progress - self.restart["progress"])
            blend = np.clip(progress / 3., 0., 1.)
            guidance = self.restart["steering"]
            if corridor is not None:
                guidance = float(np.clip(1.2 * corridor[0] + .25 * corridor[1], -.24, .24))
            reference = (1. - blend) * guidance + blend * steering
            options, rooms = self.restart_routes(steering)
            choice = int(np.argmax(np.minimum(rooms, 2.8) - 2. * np.abs(options - reference)))
            speed = max(0., float(self.raw["linear_vels_x"][0]))
            aligned = (progress >= 6. and rooms[-1] >= max(3.5, .8 + speed ** 2 / 6.)
                       and abs(options[choice] - steering) <= .10)
            self.restart["aligned_steps"] = self.restart["aligned_steps"] + 1 if aligned else 0
            steering = options[choice]
            safe_speed = math.sqrt(6. * max(0., rooms[choice] - .35))
            target = min(max(.8, target), 1. + 2. * elapsed, 2.8 + .45 * progress, safe_speed)
        self.commands["final"] = [float(steering), float(target)]
        return float(steering), float(target)

    def finish_stop(self):
        steering = self.commands["final"][0]
        obs = super().finish_stop()
        self.pit_stops[-1]["service_finished_at_s"] = self.simulated_seconds
        self.restart = dict(time=self.simulated_seconds, progress=self.progress, steering=steering, aligned_steps=0)
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            return obs, reward, terminated, truncated, info
        if self.restart is not None and self.restart["aligned_steps"] >= 5:
            self.pit_stops[-1]["restart_s"] = self.simulated_seconds - self.restart["time"]
            self.restart = None
        if self.queued_stop is not None:
            corridor = self.corridor()
            speed = max(0., float(self.raw["linear_vels_x"][0]))
            steering = self.commands["final"][0]
            braking_distance = speed ** 2 / (2. * .85 * race.race.PARAMS["a_max"] * self.grip_fraction())
            aligned = corridor is not None and abs(corridor[0]) <= .15 and abs(corridor[1]) <= .5
            if (aligned and speed <= 7. and abs(steering) <= .09 and abs(self.raw["ang_vels_z"][0]) <= .40
                    and self.forward_room() >= braking_distance + 3.5):
                braking_steering = float(np.clip(.9 * corridor[0] + .20 * corridor[1], -.18, .18))
                _, routes = self.restart_routes(braking_steering)
                if routes[-1] >= braking_distance + 2.:
                    request = self.queued_stop
                    self.queued_stop = None
                    request["approach_s"] = self.simulated_seconds - request.pop("request_time")
                    super().request_stop(entry_steering_rad=braking_steering, **request)
        return obs, reward, terminated, truncated, info


def lap_collect(args):
    model, config = race.read_model(args.model)
    if args.pit_maneuver and config.get("joint_pit"):
        raise ValueError("The separate pit maneuver expects a two-action driving checkpoint.")
    environment = (PitManeuver if args.pit_maneuver else LapStrategyEnv if config.get("joint_pit") else LapStrategy)
    tracks = tuple(race.TRAIN[args.part::4])
    for track in tracks:
        for trial, threshold in (("hold", None), ("swap", 68.)):
            output = args.output / "collection" / track / trial
            if (output / "metrics.json").exists():
                continue
            rows = race.evaluate(model, (track,), **joint_settings(config), laps=20, cases=1,
                                 env_factory=partial(environment, cliff=True, trial_at=threshold))
            race.save_results(output, rows)


def lap_fit(args):
    hold = [read_json(args.output / "collection" / track / "hold" / "episodes.json")[0] for track in race.TRAIN]
    swaps = [read_json(args.output / "collection" / track / "swap" / "episodes.json")[0] for track in race.TRAIN]
    profile = fit_delay(hold, cliff=True)
    end_durabilities, failures = [], []
    delays, pit_count, pit_collisions, pit_failures = [], 0, 0, 0
    for baseline, trial in zip(hold, swaps):
        rolling = baseline["lap_records"][1:]
        end_durabilities.extend(lap["end_durability"] for lap in rolling)
        failures.extend([0.] * len(rolling))
        if baseline["result"] == "collision" and rolling:
            wear = np.median([lap["start_durability"] - lap["end_durability"] for lap in rolling])
            end_durabilities.append(max(0., rolling[-1]["end_durability"] - wear))
            failures.append(1.)
        if "pit_attempts" in trial:
            pit_lap = next((stop["before_lap"] for stop in trial["pit_attempts"]), None)
        else:
            pit_lap = next((lap["lap"] + 1 for lap in trial["lap_records"] if lap["end_durability"] <= 68.), None)
        if pit_lap is None or pit_lap > trial["requested_laps"]:
            continue
        pit_count += 1
        failed_on_lap = trial["result"] != "finish" and trial["completed_laps"] + 1 == pit_lap
        pit_collisions += int(failed_on_lap and trial["result"] == "collision")
        pit_failures += int(failed_on_lap or any(s.get("handoff_safe") is False for s in trial["pit_stops"]))
        fresh = [lap["seconds"] for lap in rolling if lap["end_durability"] >= 70.]
        if fresh and trial["completed_laps"] >= pit_lap:
            delays.append(trial["lap_records"][pit_lap - 1]["seconds"] - np.median(fresh))
    weights = np.exp(-.5 * ((RISK_GRID[:, None] - np.asarray(end_durabilities)) / 7.)**2)
    hazards = (weights @ np.asarray(failures)) / (weights.sum(1) + 2.)
    excess = np.maximum(0., hazards - np.mean(hazards[70:]))
    excess[70:] = 0.
    profile.update(extra_collision_risk=np.maximum.accumulate(excess[::-1])[::-1].tolist(),
                   pit_restart_risk=pit_failures / (pit_count + 2),
                   pit_delay_s=max(PIT_SECONDS, float(np.median(delays))) if delays else PIT_SECONDS,
                   pit_trials=pit_count, pit_trial_collisions=pit_collisions, pit_trial_failures=pit_failures,
                   observed_laps_below_cliff=int(sum(d <= 50 for d in end_durabilities)),
                   rolling_observations=len(end_durabilities), training_tracks=race.TRAIN,
                   checkpoint=race.digest(args.model / "best.zip"))
    if args.motion:
        profile["motion_checkpoint"] = race.digest(args.motion / "best.zip")
        profile["coordinated"] = all("pit_attempts" in row for row in swaps)
        site_checks = {row.get("pit_site_check", "corridor") for row in swaps}
        pit_mixes = {row.get("pit_mix", 100) for row in swaps}
        if len(site_checks) != 1 or len(pit_mixes) != 1:
            raise ValueError("Pit training runs must share the same stop check and PPO mix.")
        profile["pit_site_check"] = site_checks.pop()
        profile["pit_mix"] = pit_mixes.pop()
        if profile["coordinated"]:
            practice = read_json(args.motion / "training.json")
            if practice["services"]:
                practice_risk = 1. - practice["safe_handoffs"] / practice["services"]
                profile["pit_restart_risk"] = (pit_failures + 4. * practice_risk) / (pit_count + 4.)
                profile["practice_restart_risk"] = practice_risk
    race.race.write_json(args.output / "lap_strategy.json", profile)
    print({k: v for k, v in profile.items() if k not in ("extra_collision_risk", "training_tracks")}, flush=True)


def lap_evaluate(args):
    model, config = race.read_model(args.model)
    settings = joint_settings(config)
    profile = read_json(args.output / "lap_strategy.json")
    if profile["checkpoint"] != race.digest(args.model / "best.zip"):
        raise ValueError("Strategy and driving checkpoint must match.")
    factory = partial(LapStrategyEnv, cliff=True, profile=profile)
    tracks = (args.track,) if args.track else race.VALID
    rows = race.evaluate(model, tracks, **settings, laps=args.laps, cases=args.cases, env_factory=factory)
    output = args.output / f"validation_{args.laps}_joint_{args.cases}"
    race.save_results(output / args.track if args.track else output, rows)


def joint_settings(config):
    return dict(mode=config["mode"], pace=config["pace"], frames=config.get("sensor_frames", 4),
                stall_penalty=config.get("stall_penalty", 20.), time_cost=config["weights"]["time"],
                wear=True, observe_durability=True, wear_rate=config["wear_rate"])


def study_settings(config, condition, mode=None):
    return dict(mode=config["mode"] if mode is None else mode, pace=config["pace"],
                frames=config.get("sensor_frames", 4), stall_penalty=config.get("stall_penalty", 20.),
                time_cost=config["weights"]["time"], wear_rate=race.CLIFF_WEAR_RATE,
                wear=condition != "dry", observe_durability=condition in ("finetuned", "learned"))


class StudyTrainingEnv(PitEnv):
    def __init__(self, *args, revisit_first=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.revisit_first = list(reversed(revisit_first))

    def next_track(self):
        return self.revisit_first.pop() if self.revisit_first else super().next_track()


def study_train(args):
    parent, source = race.read_model(args.model)
    if source["wear"] or source["mode"] not in (50, 100) or parent.action_space.shape != (2,):
        raise ValueError("Start from a frozen first-experiment driving checkpoint.")
    if args.steps <= 0 or args.steps % parent.n_steps:
        raise ValueError(f"Steps must be a positive multiple of {parent.n_steps}.")
    previous = read_json(args.output / "config.json") if args.extend else None
    prior_exposure = read_json(args.output / "training_exposure.json") if args.extend else {}
    checkpoint = race.digest(args.model / "best.zip")
    if previous and previous["source_checkpoint"] != checkpoint:
        raise ValueError("Continue from the same first-experiment source checkpoint.")
    config = dict(source, wear=True, wear_rate=race.CLIFF_WEAR_RATE, cliff=True, laps=20,
                  pit_threshold=60., observe_durability=True, finetune_steps=args.steps,
                  resume_from=str(args.model), source_checkpoint=checkpoint,
                  learning_rate=5e-5)
    seed = source["seed"] + int(args.extend)
    unseen = tuple(track for track, stats in prior_exposure.items() if not stats["steps"])
    env = StudyTrainingEnv(race.TRAIN, seed=seed, laps=20, cliff=True, threshold=60., revisit_first=unseen,
                           **study_settings(config, "finetuned"))
    if previous:
        model = race.race.PPO.load(args.output / "best.zip", env=env, device="cpu", seed=seed)
        config["finetune_steps"] += previous["finetune_steps"]
    else:
        model = race.rebuild_sensor_history(parent, env, seed, config["learning_rate"])
        with race.torch.no_grad():
            model.policy.log_std.copy_(race.torch.tensor([.035, .08]).log())
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        model.learn(args.steps, reset_num_timesteps=False)
        exposure = {track: {key: counts[key] + prior_exposure.get(track, {}).get(key, 0)
                            for key in ("starts", "steps", "collisions", "stalls", "finishes", "timeouts")}
                    for track, counts in env.exposure.items()}
        model.save(args.output / "best.zip")
        race.race.write_json(args.output / "config.json", config)
        race.race.write_json(args.output / "training_exposure.json", exposure)
        race.race.write_json(args.output / "selected.json", {"step": model.num_timesteps})
    finally:
        env.close()


def study_evaluate(args):
    if args.map_controller:
        model, config = None, read_json(args.model / "config.json")
        if args.condition in ("finetuned", "learned"):
            raise ValueError("The map controller uses the fixed rule as a reference.")
    else:
        model, config = race.read_model(args.model)
        if bool(config.get("observe_durability")) != (args.condition in ("finetuned", "learned")) or config.get("joint_pit"):
            raise ValueError("Use the checkpoint corresponding to the evaluation condition.")
    settings = study_settings(config, args.condition, mode=0 if args.map_controller else None)
    tracks = (args.track,) if args.track else race.VALID
    factory = partial(PitEnv, cliff=True, threshold=60.)
    if args.condition == "learned":
        profile = read_json(args.output / "pit_learning" / str(settings["mode"]) / "lap_strategy.json")
        if profile["checkpoint"] != race.digest(args.model / "best.zip"):
            raise ValueError("The pit strategy must be fitted to this driving checkpoint.")
        factory = partial(PitManeuver if args.pit_maneuver else LapStrategy, cliff=True, profile=profile)
    elif args.pit_maneuver:
        raise ValueError("Compare the separate pit maneuver under the learned strategy.")
    rows = race.evaluate(model, tracks, **settings, laps=20, cases=args.cases,
                         env_factory=factory)
    output = args.output / ("learned_safe_restart" if args.pit_maneuver else args.condition) / str(settings["mode"])
    race.save_results(output / args.track if args.track else output, rows)


def study_prefix(row, laps):
    """Score the first laps of the recorded race."""
    records = row["lap_records"][:laps]
    finished = len(records) == laps
    return dict(row, requested_laps=laps, completed_laps=len(records), lap_records=records,
                result="finish" if finished else row["result"],
                seconds=sum(lap["seconds"] for lap in records) if finished else row["seconds"],
                progress=1. if finished else row["progress"] * row["requested_laps"] / laps,
                final_durability=records[-1]["end_durability"] if finished else row["final_durability"],
                pit_stops=[s for s in row["pit_stops"] if s["before_lap"] <= laps])


def restart_failures(rows):
    window = 5.
    stats = dict(window_s=window, collisions_after_service=0, stalls_after_service=0,
                 collisions_during_restart=0, stalls_during_restart=0)
    for row in rows:
        if row["result"] not in ("collision", "stalled") or not row["pit_stops"]:
            continue
        stop = row["pit_stops"][-1]
        service_time = stop.get("service_finished_at_s")
        if service_time is None:
            # Earlier runs recorded the request durability and approach duration.
            elapsed = 0.
            for lap in row["lap_records"][:stop["before_lap"] - 1]:
                elapsed += lap["seconds"]
                if math.isclose(lap["end_durability"], stop["request_durability"], abs_tol=1.e-8):
                    service_time = elapsed + stop["approach_s"] + stop["braking_s"] + stop["seconds"]
        if service_time is None:
            continue
        after = row["seconds"] - service_time
        failure = "collisions" if row["result"] == "collision" else "stalls"
        if 0. <= after <= window:
            stats[f"{failure}_after_service"] += 1
        if 0. <= after < stop.get("restart_s", math.inf):
            stats[f"{failure}_during_restart"] += 1
    return stats


def study_report(args):
    methods = [(condition, mode) for condition in ("dry", "frozen", "finetuned", "learned")
               for mode in (0, 50, 100) if mode != 0 or condition in ("dry", "frozen")]
    if args.pit_maneuver:
        methods.extend((condition, mode) for condition in ("learned_maneuver", "learned_safe_restart")
                       for mode in (50, 100))
    conditions = ("track", "case", "start_index", "yaw_rad", "initial_speed_mps", "seed", "initial_durability")
    reference = None
    collected = {}
    for condition, mode in methods:
        folder = args.output / condition / str(mode)
        if (folder / "episodes.json").exists():
            rows = read_json(folder / "episodes.json")
        else:
            rows = [row for track in race.VALID for row in read_json(folder / track / "episodes.json")]
        keys = [tuple(r[k] for k in conditions) for r in rows]
        if reference is None:
            reference = keys
        if keys != reference or [(r["track"], r["case"]) for r in rows] != [
                (track, case) for track in race.VALID for case in range(args.cases)]:
            raise ValueError("The study requires matching validation starts for every condition.")
        wear_rate = 0. if condition == "dry" else race.CLIFF_WEAR_RATE
        if any(r["requested_laps"] != 20 or r["wear_rate_per_m"] != wear_rate
               or r["initial_durability"] != 100. for r in rows):
            raise ValueError("Recorded race length and wear must match the study protocol.")
        if any(s["seconds"] != PIT_SECONDS or (not condition.startswith("learned") and s["durability"] > 60.)
               for r in rows for s in r["pit_stops"]):
            raise ValueError("Recorded stops must match the assigned rule and service time.")
        collected[condition, mode] = rows
    results = {}
    for laps in (10, 20):
        records = {key: [study_prefix(row, laps) if laps == 10 else row for row in rows]
                   for key, rows in collected.items()}
        result = {}
        for (condition, mode), rows in records.items():
            comparison = {"finetuned": "frozen", "learned": "finetuned",
                          "learned_maneuver": "learned", "learned_safe_restart": "learned_maneuver"}.get(condition, "dry")
            match = records[comparison, mode]
            deltas = race.paired(rows, match)
            result[f"{condition}_{mode}"] = dict(
                **race.summary(rows), recorded_horizon_laps=20, prefix_only=laps < 20,
                pit_stops=sum(len(r["pit_stops"]) for r in rows),
                paired_finishes=len(deltas), mean_paired_race_delta_s=float(np.mean(deltas)) if deltas else None,
                durability_bands=durability_report(rows),
                tracks={track: dict(track_type=race.TRACK_TYPES[track],
                                    **race.summary([r for r in rows if r["track"] == track]))
                        for track in race.VALID})
            if condition in ("learned_maneuver", "learned_safe_restart"):
                result[f"{condition}_{mode}"]["restart_failures"] = restart_failures(rows)
        results[laps] = result
    report_file = "comparison_with_safe_restart.json" if args.pit_maneuver else "comparison.json"
    race.race.write_json(args.output / report_file, results)


def joint_train(args):
    parent, source = race.read_model(args.model)
    if source["mode"] not in (50, 100) or parent.action_space.shape != (2,):
        raise ValueError("Start with a two-action driving PPO checkpoint.")
    if args.steps <= 0 or args.steps % parent.n_steps:
        raise ValueError(f"Steps must be a positive multiple of {parent.n_steps}.")
    config = dict(source, wear=True, wear_rate=race.CLIFF_WEAR_RATE, cliff=True, joint_pit=True,
                  training_laps=[10, 20], finetune_steps=args.steps, resume_from=str(args.model),
                  learning_rate=args.learning_rate, source_checkpoint=race.digest(args.model / "best.zip"))
    env = JointPitEnv(race.TRAIN, seed=source["seed"], cliff=True, mixed_horizons=True, **joint_settings(config))
    model = race.rebuild_sensor_history(parent, env, source["seed"], args.learning_rate,
                                        gamma=.9995, gae_lambda=.995)
    exploration_std = (.035, .08, .20)
    with race.torch.no_grad():
        model.policy.log_std.copy_(race.torch.tensor(exploration_std).log())
        model.policy.action_net.bias[-1] = -.22
    config.update(weights=env.weights, gamma=model.gamma, gae_lambda=model.gae_lambda,
                  initial_exploration_std=exploration_std, initial_pit_bias=-.22)
    args.output.mkdir(parents=True, exist_ok=False)
    race.race.write_json(args.output / "config.json", config)
    try:
        model.learn(args.steps, reset_num_timesteps=False)
        model.save(args.output / "best.zip")
        race.race.write_json(args.output / "selected.json", {"step": model.num_timesteps})
        race.race.write_json(args.output / "training_exposure.json", dict(tracks=env.exposure,
                             min_durability=env.training_min_durability, pit_stops=env.training_stops))
    finally:
        env.close()


def joint_train_fresh(args):
    rollout_steps = 2048
    if any(steps <= 0 or steps % rollout_steps for steps in args.stage_steps):
        raise ValueError(f"Each stage must use a positive multiple of {rollout_steps} steps.")
    stages = tuple(zip((1, 3, 20), args.stage_steps))
    config = dict(mode=args.mode, seed=args.seed, pace=8., sensor_frames=8, stall_penalty=60.,
                  wear=True, wear_rate=race.CLIFF_WEAR_RATE, cliff=True, joint_pit=True,
                  tracks=race.TRAIN, speed_cap=race.SPEED_CAP, learning_rate=1.5e-4,
                  weights=dict(race.WEIGHTS, time=3.), resume_from=None,
                  curriculum=[dict(laps=[lap] if lap != 20 else [10, 20], steps=steps)
                              for lap, steps in stages])
    env = JointPitEnv(race.TRAIN, seed=args.seed, cliff=True, **joint_settings(config))
    model = race.race.PPO(
        "MultiInputPolicy", env, seed=args.seed, device="cpu", learning_rate=config["learning_rate"],
        n_steps=rollout_steps, batch_size=256, gamma=.9995, gae_lambda=.995,
        policy_kwargs=dict(features_extractor_class=race.WholeMapAndVisibility,
                           net_arch=dict(pi=[64, 64], vf=[64, 64])),
    )
    with race.torch.no_grad():
        model.policy.action_net.bias[1:] = race.torch.tensor([-.55, -.22])
        model.policy.log_std.copy_(race.torch.tensor([-1.8, -1.3, -1.6]))
    config.update(weights=env.weights, gamma=model.gamma, gae_lambda=model.gae_lambda)
    args.output.mkdir(parents=True, exist_ok=False)
    race.race.write_json(args.output / "config.json", config)
    exposure = []
    try:
        for laps, steps in stages:
            env.race_laps = laps
            env.mixed_horizons = laps == 20
            env.training_min_durability = 100.
            env.training_stops = 0
            model.set_env(model.get_env(), force_reset=True)
            if laps == 20:
                with race.torch.no_grad():
                    model.policy.log_std[:2] = race.torch.tensor([.035, .08]).log()
            model.learn(steps, reset_num_timesteps=False)
            model.save(args.output / f"checkpoint_{model.num_timesteps}.zip")
            exposure.append(dict(step=model.num_timesteps, laps=[10, 20] if env.mixed_horizons else [laps],
                                 min_durability=env.training_min_durability, pit_stops=env.training_stops,
                                 tracks={track: dict(counts) for track, counts in env.exposure.items()}))
            race.race.write_json(args.output / "training_exposure.json", exposure)
            print({key: value for key, value in exposure[-1].items() if key != "tracks"}, flush=True)
        model.save(args.output / "best.zip")
        race.race.write_json(args.output / "selected.json", {"step": model.num_timesteps})
    finally:
        env.close()


def joint_evaluate(args):
    model, config = race.read_model(args.model)
    if not config.get("joint_pit") or model.action_space.shape != (3,):
        raise ValueError("Use a joint driving and pit PPO checkpoint.")
    tracks = (args.track,) if args.track else race.VALID
    folder = args.output / f"validation_{args.laps}_joint_{args.cases}"
    rows = race.evaluate(model, tracks, **joint_settings(config), laps=args.laps, cases=args.cases,
                         env_factory=partial(JointPitEnv, cliff=True))
    race.save_results(folder / args.track if args.track else folder, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("model", type=Path)
    collect.add_argument("output", type=Path)
    collect.add_argument("--part", type=int, choices=range(4), required=True)
    collect.add_argument("--laps", type=int, default=DEFAULT_LAPS)
    collect.add_argument("--wear-rate", type=float, default=race.CLIFF_WEAR_RATE)
    collect.add_argument("--cliff", action="store_true")
    fit = sub.add_parser("fit")
    fit.add_argument("model", type=Path)
    fit.add_argument("output", type=Path)
    validate = sub.add_parser("validate")
    validate.add_argument("model", type=Path)
    validate.add_argument("output", type=Path)
    validate.add_argument("--laps", type=int, default=DEFAULT_LAPS)
    validate.add_argument("--wear-rate", type=float, default=race.CLIFF_WEAR_RATE)
    validate.add_argument("--cliff", action="store_true")
    validate.add_argument("--cases", type=int, default=race.CASES)
    validate.add_argument("--track", choices=race.VALID, help="Evaluate just this validation track")
    validate.add_argument("--strategy", choices=("never", "learned", "threshold60"), required=True)
    report = sub.add_parser("report")
    report.add_argument("root", type=Path)
    report.add_argument("--cases", type=int, default=race.CASES)
    report.add_argument("--joint", nargs="?", const="joint_w006", metavar="RUN_PREFIX")
    fresh = sub.add_parser("joint-train")
    fresh.add_argument("output", type=Path)
    fresh.add_argument("--mode", type=int, choices=(50, 100), required=True)
    fresh.add_argument("--seed", type=int, default=19)
    fresh.add_argument("--stage-steps", type=int, nargs=3, default=(65536, 65536, 131072),
                       metavar=("ONE_LAP", "THREE_LAPS", "LONG_RACE"))
    joint = sub.add_parser("joint-finetune")
    joint.add_argument("model", type=Path)
    joint.add_argument("output", type=Path)
    joint.add_argument("--steps", type=int, default=65536)
    joint.add_argument("--learning-rate", type=float, default=5e-5)
    joint_eval = sub.add_parser("joint-evaluate")
    joint_eval.add_argument("model", type=Path)
    joint_eval.add_argument("output", type=Path)
    joint_eval.add_argument("--laps", type=int, choices=(10, 20), required=True)
    joint_eval.add_argument("--cases", type=int, default=race.CASES)
    joint_eval.add_argument("--track", choices=race.VALID)
    collect_laps = sub.add_parser("lap-collect")
    collect_laps.add_argument("model", type=Path)
    collect_laps.add_argument("output", type=Path)
    collect_laps.add_argument("--part", type=int, choices=range(4), required=True)
    collect_laps.add_argument("--pit-maneuver", action="store_true")
    fit_laps = sub.add_parser("lap-fit")
    fit_laps.add_argument("model", type=Path)
    fit_laps.add_argument("output", type=Path)
    fit_laps.add_argument("--motion", type=Path)
    evaluate_laps = sub.add_parser("lap-evaluate")
    evaluate_laps.add_argument("model", type=Path)
    evaluate_laps.add_argument("output", type=Path)
    evaluate_laps.add_argument("--laps", type=int, choices=(10, 20), required=True)
    evaluate_laps.add_argument("--cases", type=int, default=race.CASES)
    evaluate_laps.add_argument("--track", choices=race.VALID)
    study_training = sub.add_parser("study-train")
    study_training.add_argument("model", type=Path)
    study_training.add_argument("output", type=Path)
    study_training.add_argument("--steps", type=int, default=65536)
    study_training.add_argument("--extend", action="store_true")
    study_eval = sub.add_parser("study-evaluate")
    study_eval.add_argument("model", type=Path)
    study_eval.add_argument("output", type=Path)
    study_eval.add_argument("--condition", choices=("dry", "frozen", "finetuned", "learned"), required=True)
    study_eval.add_argument("--map-controller", action="store_true")
    study_eval.add_argument("--track", choices=race.VALID)
    study_eval.add_argument("--cases", type=int, default=race.CASES)
    study_eval.add_argument("--pit-maneuver", action="store_true")
    study_summary = sub.add_parser("study-report")
    study_summary.add_argument("output", type=Path)
    study_summary.add_argument("--cases", type=int, default=race.CASES)
    study_summary.add_argument("--pit-maneuver", action="store_true")
    args = parser.parse_args()
    race.torch.set_num_threads(1)
    if args.stage == "joint-train":
        joint_train_fresh(args)
        return
    if args.stage == "joint-finetune":
        joint_train(args)
        return
    if args.stage == "joint-evaluate":
        if args.cases < 1:
            parser.error("Pit evaluation requires at least 1 start per track")
        joint_evaluate(args)
        return
    if args.stage == "lap-collect":
        lap_collect(args)
        return
    if args.stage == "lap-fit":
        lap_fit(args)
        return
    if args.stage == "lap-evaluate":
        lap_evaluate(args)
        return
    if args.stage == "study-train":
        study_train(args)
        return
    if args.stage == "study-evaluate":
        study_evaluate(args)
        return
    if args.stage == "study-report":
        study_report(args)
        return
    if args.stage == "report":
        summarize_comparison(args.root, args.cases, args.joint)
        return
    if args.stage != "fit" and (args.laps < 2 or not math.isfinite(args.wear_rate) or args.wear_rate <= 0.):
        parser.error("Pit experiments require at least 2 laps and a positive finite wear rate")
    if args.stage == "fit":
        rows = [row for i in range(4) for row in read_json(args.output / f"train_{i}" / "episodes.json")]
        if len(rows) != len(race.TRAIN) or {row["track"] for row in rows} != set(race.TRAIN):
            raise ValueError("A complete training-track collection is required.")
        conditions = {(row["requested_laps"], row["wear_rate_per_m"], row["initial_durability"]) for row in rows}
        if len(conditions) != 1:
            raise ValueError("Training stints must share lap count, wear rate and fresh tires.")
        laps, wear_rate, durability = conditions.pop()
        if durability != 100.:
            raise ValueError("Training stints must start with fresh tires.")
        checkpoint = race.digest(args.model / "best.zip")
        metadata = [read_json(args.output / f"train_{i}" / "collection.json") for i in range(4)]
        if any(item != metadata[0] or item["checkpoint"] != checkpoint for item in metadata):
            raise ValueError("Training stints must share the checkpoint and grip curve.")
        cliff = metadata[0]["cliff"]
        config = dict(**fit_delay(rows, cliff), pit_seconds=PIT_SECONDS, collision_cost=COLLISION_COST,
                      training_laps=laps, wear_rate_per_m=wear_rate,
                      training_tracks=race.TRAIN, cliff=cliff, checkpoint=checkpoint)
        race.race.write_json(args.output / "strategy.json", config)
        print(config, flush=True)
        return
    threshold = args.stage == "validate" and args.strategy == "threshold60"
    if threshold:
        model, config = None, read_json(args.model / "config.json")
    else:
        model, config = race.read_model(args.model)
    settings = policy_settings(config, args.wear_rate)
    factory = partial(WearEnv, cliff=args.cliff)
    if args.stage == "collect":
        start = args.part * 3
        rows = race.evaluate(model, race.TRAIN[start:start+3], **settings, laps=args.laps, cases=1, env_factory=factory)
        output = args.output / f"train_{args.part}"
        race.save_results(output, rows)
        race.race.write_json(output / "collection.json", dict(cliff=args.cliff,
                             checkpoint=race.digest(args.model / "best.zip")))
        return
    if args.cases < 1:
        parser.error("Pit evaluation requires at least 1 start per track")
    if threshold:
        settings["mode"] = 0
        factory = partial(PitEnv, cliff=args.cliff, threshold=60.)
    elif args.strategy == "learned":
        fitted = read_json(args.output / "strategy.json")
        if fitted["checkpoint"] != race.digest(args.model / "best.zip"):
            raise ValueError("Use the driving checkpoint used to collect the strategy data.")
        if fitted.get("wear_rate_per_m", race.WEAR_RATE) != args.wear_rate or fitted.get("cliff", False) != args.cliff:
            raise ValueError("Evaluation tire settings must match the strategy's training data.")
        factory = partial(PitEnv, coefficient=fitted["grip_delay_coefficient"],
                          risk=fitted["extra_collision_risk"], cliff=args.cliff)
    tracks = (args.track,) if args.track else race.VALID
    rows = race.evaluate(model, tracks, **settings, laps=args.laps, cases=args.cases, env_factory=factory)
    output = args.output / f"validation_{args.laps}_{args.strategy}_{args.cases}"
    race.save_results(output / args.track if args.track else output, rows)


if __name__ == "__main__":
    main()
