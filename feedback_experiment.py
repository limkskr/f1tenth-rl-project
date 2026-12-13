"""Evaluate the frozen dry and tire-wear study on paired starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import itertools
import json
from pathlib import Path

import guideline_experiment as race
from pit_strategy import JointPitEnv, PitEnv, WearEnv, durability_report, read_json, study_prefix
from pit_motion_ppo import LearnedPitEnv
from in_line_pit import InLinePitEnv


ROOT = Path("runs")
DRY_MODELS = {mode: ROOT / f"guideline_history8_{mode}" for mode in (50, 100)}
COORDINATED = ROOT / "ppo_pit_generalization"
MODELS = {
    "dry": DRY_MODELS,
    "frozen": DRY_MODELS,
    "fresh": {mode: ROOT / f"joint_w006_fresh_{mode}" for mode in (50, 100)},
    "finetuned": {mode: ROOT / f"joint_w006_{mode}" for mode in (50, 100)},
    "coordinated": {mode: COORDINATED / f"driver{mode}" for mode in (50, 100)},
}
DRY = (("dry", 0), ("dry", 50), ("dry", 100))
WEAR = (("inline_pit", 0), ("fresh", 50), ("fresh", 100), ("finetuned", 50), ("finetuned", 100),
        ("coordinated", 50), ("coordinated", 100))
HISTORICAL_WEAR = (("frozen", 0), ("frozen", 50), ("frozen", 100), ("aware_no_pit", 0), ("aware_pit", 0),
                   *WEAR[1:])
START_KEYS = ("track", "case", "seed", "start_index", "yaw_rad", "initial_speed_mps", "initial_durability")


def strategy_path(mode):
    return ROOT / "ppo_pit_swept" / f"strategy{mode}" / "lap_strategy.json"


def motion_path(mode):
    return ROOT / "ppo_pit_coordinated" / f"motion{mode}" / "best.zip"


def evaluate_track(output, split, condition, mode, laps, track, replace_at=60.):
    race.torch.set_num_threads(1)
    round_name = "experiment_1_dry" if condition == "dry" else "experiment_2_wear"
    folder = output / split / round_name / f"{laps:02d}_laps" / f"{condition}_{mode}" / track
    prefix = None
    if condition in ("frozen", "aware_no_pit") and laps == 20:
        prefix = output / split / round_name / "10_laps" / f"{condition}_{mode}" / track
    if (folder / "metrics.json").is_file():
        if prefix is not None and not (prefix / "metrics.json").is_file():
            race.save_results(prefix, [study_prefix(row, 10) for row in read_json(folder / "episodes.json")])
        return
    model, config = (race.read_model(MODELS[condition][mode]) if mode else
                     (None, read_json(DRY_MODELS[50] / "config.json")))
    worn = condition != "dry"
    joint = condition in ("fresh", "finetuned")
    env = race.GuidelineEnv
    if worn:
        env = partial(JointPitEnv if joint else PitEnv if condition == "aware_pit" else WearEnv, cliff=True)
        if condition == "inline_pit":
            env = partial(InLinePitEnv, threshold=replace_at)
        elif condition in ("aware_pit", "aware_no_pit"):
            env = partial(env, wear_aware_map=True, **({"threshold": 60.} if condition == "aware_pit" else {}))
        elif condition == "coordinated":
            profile = read_json(strategy_path(mode))
            motion = motion_path(mode)
            if (profile["checkpoint"] != race.digest(MODELS[condition][mode] / "best.zip")
                    or profile["motion_checkpoint"] != race.digest(motion)):
                raise ValueError("The coordinated strategy must match its driving and motion checkpoints.")
            env = partial(LearnedPitEnv, cliff=True, profile=profile, coordinate=True, site_check="swept",
                          motion_policy=race.race.PPO.load(motion, device="cpu"), pit_mix=mode,
                          wear_signal=config.get("wear_signal", "durability"))
    replay_dir = (folder.parent / "replays"
                  if split == "final" and condition in ("dry", "fresh", "finetuned", "aware_pit", "inline_pit",
                                                        "coordinated") else None)
    rows = race.evaluate(model, (track,), mode, config["pace"], scenario="combined", wear=worn,
                         phase=race.Phase.FINAL if split == "final" else race.Phase.DEVELOPMENT,
                         stall_penalty=config.get("stall_penalty", 20.), time_cost=config["weights"]["time"],
                         frames=config.get("sensor_frames", 4), wear_rate=race.CLIFF_WEAR_RATE,
                         observe_durability=joint or condition == "coordinated", env_factory=env, laps=laps,
                         replay_dir=replay_dir)
    race.save_results(folder, rows)
    if prefix is not None:
        race.save_results(prefix, [study_prefix(row, 10) for row in rows])


def report(output, split, rounds):
    tracks = race.FINAL if split == "final" else race.VALID
    for round_name, horizons in rounds.items():
        parent = output / split / round_name
        all_results = {}
        lines = [f"# {'1차 정상 접지' if round_name.endswith('dry') else '2차 타이어 마모'}", "",
                 f"{split} 트랙별 {race.CASES}회. 표의 시간은 무충돌 완주 사례 기준입니다."]
        for laps, methods in horizons.items():
            rows = {f"{condition}_{mode}": [row for track in tracks for row in read_json(
                parent / f"{laps:02d}_laps" / f"{condition}_{mode}" / track / "episodes.json")]
                    for condition, mode in methods}
            starts = {tuple(tuple(row[key] for key in START_KEYS) for row in records) for records in rows.values()}
            if len(starts) != 1 or len(next(iter(starts))) != len(tracks) * race.CASES:
                raise ValueError("Expected paired starts for every controller.")
            lines.extend(["", f"## {laps}랩", "",
                          "| 조건 | 트랙 | 완주 | 평균 완주 시간(s) | 완주당 평균 랩(s) | 교체 횟수 |",
                          "|---|---|---:|---:|---:|---:|"])
            result = {}
            for name, records in rows.items():
                groups = {"all": records, **{track: [r for r in records if r["track"] == track] for track in tracks}}
                result[name] = {}
                for track, group in groups.items():
                    metrics = race.summary(group)
                    time = metrics["mean_race_s"]
                    stops = sum(len(r["pit_stops"]) for r in group)
                    result[name][track] = dict(**metrics, track_type=race.TRACK_TYPES.get(track), pit_stops=stops,
                                               mean_lap_s_on_finished=time / laps if time is not None else None)
                    if round_name.endswith("wear"):
                        result[name][track]["durability_bands"] = durability_report(group)
                    total_time = f"{time:.2f}" if time is not None else "—"
                    lap_time = f"{time / laps:.2f}" if time is not None else "—"
                    lines.append(f"| {name} | {track} | {metrics['finishes']}/{metrics['cases']} | "
                                 f"{total_time} | {lap_time} | {stops} |")
            comparisons = {}
            for left, right in itertools.combinations(rows, 2):
                by_track = {}
                for track in ("all", *tracks):
                    delta = race.paired(*[[r for r in rows[name] if track == "all" or r["track"] == track]
                                          for name in (left, right)])
                    by_track[track] = dict(common_finishes=len(delta), mean_delta_s=sum(delta) / len(delta) if delta else None)
                comparisons[f"{left}_minus_{right}"] = by_track
            all_results[laps] = dict(conditions=result, paired=comparisons)
        race.race.write_json(parent / "comparison.json", all_results)
        (parent / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("validation", "final"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run one validation track across both experiments")
    parser.add_argument("--gifs", action="store_true")
    parser.add_argument("--replace-at", type=float, default=60., help="Durability threshold for the map controller")
    parser.add_argument("--historical-wear", action="store_true", help="Reproduce archived wear conditions")
    args = parser.parse_args()
    if args.smoke and args.split != "validation":
        parser.error("Smoke tests use validation tracks.")
    if not 0. < args.replace_at <= 100.:
        parser.error("--replace-at must be in (0, 100].")
    wear = HISTORICAL_WEAR if args.historical_wear else WEAR
    rounds = {"experiment_1_dry": {1: DRY}, "experiment_2_wear": {10: wear, 20: wear}}
    tracks = race.FINAL if args.split == "final" else race.VALID
    if args.smoke:
        tracks = tracks[:1]
        rounds["experiment_2_wear"] = {2: wear}
    else:
        parent = args.output / args.split
        parent.mkdir(parents=True, exist_ok=True)
        manifest = dict(tracks=tracks, cases=race.CASES, scenario="combined", rounds=rounds, replace_at=args.replace_at,
                        code={name: race.digest(Path(name)) for name in (
                            "feedback_experiment.py", "guideline_experiment.py", "run_ppo.py", "pit_strategy.py",
                            "pit_motion_ppo.py", "in_line_pit.py")},
                        models={str(path): {name: race.digest(path / name) for name in ("best.zip", "config.json")}
                                for models in MODELS.values() for path in models.values()},
                        pit_files={str(path): race.digest(path) for mode in (50, 100)
                                   for path in (strategy_path(mode), motion_path(mode))})
        target = parent / "manifest.json"
        if target.exists() and read_json(target) != json.loads(json.dumps(manifest)):
            raise ValueError("The experiment is locked to different code or models.")
        if not target.exists():
            race.race.write_json(target, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(evaluate_track, args.output, args.split, condition, mode, laps, track, args.replace_at)
                 for horizons in rounds.values() for laps, methods in horizons.items()
                 for condition, mode in methods if laps != 10 or condition not in ("frozen", "aware_no_pit")
                 for track in tracks]
        for task in tasks:
            task.result()
    if args.smoke:
        return
    report(args.output, args.split, rounds)
    if args.gifs:
        from replay import render

        paths = sorted((args.output / args.split).glob("**/replays/*.npz"))
        with ProcessPoolExecutor(max_workers=min(args.workers, 2)) as pool:
            list(pool.map(partial(render, max_frames=120), paths))


if __name__ == "__main__":
    main()
