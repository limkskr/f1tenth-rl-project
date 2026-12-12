"""Evaluate the 60% wear rule with stopping and restarting on the driving line."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import guideline_experiment as race
from pit_strategy import PitEnv, durability_report, read_json, study_prefix


MAP_CONFIG = Path("runs/guideline_history8_50/config.json")


class InLinePitEnv(PitEnv):
    def __init__(self, *args, threshold=60., **kwargs):
        super().__init__(*args, **kwargs, cliff=True, wear_aware_map=True, threshold=threshold)

    def reset(self, **kwargs):
        self.pit_requested_at = None
        return super().reset(**kwargs)

    def request_stop(self, **prediction):
        if self.pit_requested_at is None:
            self.pit_requested_at = self.simulated_seconds

    def line_clearance(self):
        speed = max(0., self.pose_row()[4])
        _, x, y, yaw, _ = self.pose_row()
        segment = self.segment
        direction = self.vec[segment] / self.lens[segment]
        to_car = np.array([x, y]) - self.points[segment]
        lateral = direction[0] * to_car[1] - direction[1] * to_car[0]
        forward = direction @ np.array([np.cos(yaw), np.sin(yaw)])
        room = np.min(self.raw["scans"][0][race.race.BEAMS[race.race.STRAIGHT_BEAMS]])
        return speed, float(room), forward >= np.cos(np.deg2rad(10.)) and abs(lateral) <= .35

    def command(self, action):
        steering, target = super().command(action)
        if self.pit_requested_at is not None and self.pending_stop is None:
            speed, room, aligned = self.line_clearance()
            if aligned and room >= max(4., .75 * speed) and self.curvature[self.segment] <= .045:
                target = min(target, max(5.5, speed - .6))
        elif self.pending_stop is None and self.pit_stops:
            stop = self.pit_stops[-1]
            elapsed = self.simulated_seconds - stop["service_finished_at_s"]
            if elapsed < 1.25:
                target = min(target, 1.5 + 4. * elapsed)
        self.commands["final"][1] = float(target)
        return steering, float(target)

    def finish_stop(self):
        obs = super().finish_stop()
        self.pit_stops[-1]["service_finished_at_s"] = self.simulated_seconds
        return obs

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        if not (done or truncated) and self.pit_requested_at is not None and self.pending_stop is None:
            speed, room, aligned = self.line_clearance()
            distance = .2 * speed + speed ** 2 / (12. * self.grip_fraction())
            if aligned and speed <= 7. and room >= distance + 2.5:
                preview = (self.ahead_segment(meters)[0] for meters in np.arange(0., distance + 4., .5))
                if all(self.curvature[index] <= .07 for index in preview):
                    super().request_stop(approach_s=self.simulated_seconds - self.pit_requested_at,
                                         braking_distance_m=distance, forward_room_m=room)
                    self.pit_requested_at = None
        return obs, reward, done, truncated, info


def evaluate_track(output, split, track, threshold):
    race.torch.set_num_threads(1)
    config = read_json(MAP_CONFIG)
    full = output / split / "20_laps" / track
    if (full / "metrics.json").is_file():
        rows = read_json(full / "episodes.json")
    else:
        rows = race.evaluate(None, (track,), 0, config["pace"], "combined", wear=True, wear_rate=race.CLIFF_WEAR_RATE,
                             phase=race.Phase.FINAL if split == "final" else race.Phase.DEVELOPMENT, laps=20,
                             frames=config["sensor_frames"], stall_penalty=config["stall_penalty"],
                             time_cost=config["weights"]["time"], env_factory=partial(InLinePitEnv, threshold=threshold),
                             replay_dir=full / "replays" if split == "final" else None)
        race.save_results(full, rows)
    race.save_results(output / split / "10_laps" / track, [study_prefix(row, 10) for row in rows])


def report(output, reference):
    result = {}
    for split, tracks in (("validation", race.VALID), ("final", race.FINAL)):
        result[split] = {}
        for laps in (10, 20):
            subdir = f"{laps:02d}_laps"
            new = [row for track in tracks for row in read_json(output / split / subdir / track / "episodes.json")]
            combined = {"in_line": new}
            for name, key in (("original_pit", "aware_pit_0"), ("no_pit", "aware_no_pit_0")):
                base = reference / split / "experiment_2_wear" / subdir / key
                if all((base / track / "episodes.json").is_file() for track in tracks):
                    combined[name] = [row for track in tracks for row in read_json(base / track / "episodes.json")]
            stats = {}
            for name, rows in combined.items():
                paired = race.paired(rows, combined.get("no_pit", []))
                stats[name] = dict(**race.summary(rows), pit_stops=sum(len(row["pit_stops"]) for row in rows),
                                   common_no_pit_finishes=len(paired),
                                   mean_delta_vs_no_pit_s=float(np.mean(paired)) if paired else None,
                                   durability_bands=durability_report(rows),
                                   tracks={track: race.summary([row for row in rows if row["track"] == track])
                                           for track in tracks})
            result[split][laps] = stats
    race.race.write_json(output / "comparison.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--replace-at", type=float, default=60.)
    args = parser.parse_args()
    if not 0. < args.replace_at <= 100.:
        parser.error("--replace-at must be in (0, 100].")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = args.output / "configuration.json"
    config = {"replace_at": args.replace_at}
    if lock.is_file() and read_json(lock) != config:
        raise ValueError("Use a separate output directory for a different replacement threshold.")
    if not lock.exists() and any(args.output.glob("*/20_laps/*/metrics.json")) and args.replace_at != 60.:
        raise ValueError("The archived evaluation used a 60% replacement threshold.")
    race.race.write_json(lock, config)
    tasks = [(split, track) for split, tracks in (("validation", race.VALID), ("final", race.FINAL)) for track in tracks]
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(evaluate_track, args.output, split, track, args.replace_at) for split, track in tasks]
        for future in futures:
            future.result()
    report(args.output, args.reference)


if __name__ == "__main__":
    main()
