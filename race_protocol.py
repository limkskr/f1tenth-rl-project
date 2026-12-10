"""Paired development validation and a locked, one-time held-out track protocol."""

import argparse
import hashlib
import json
from pathlib import Path

import run_ppo as race


CASES = 10
LOCK = race.HERE / "runs" / "heldout_10" / "manifest.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(folder):
    return dict(folder=str(folder.resolve()), checkpoint=digest(folder / "best.zip"),
                config=digest(folder / "config.json"))


def evaluate_suite(folder, tracks, output, final=False):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = race.PPO.load(folder / "best.zip", device="cpu")
    rows = race.evaluate(model, tracks, config["weights"], CASES, varied_starts=True,
                         final_test=final, **race.run_settings(config))
    output.mkdir(parents=True, exist_ok=True)
    race.save_evaluation(output, "robust", rows)


def replay_comparison(folder):
    from replay import render
    import numpy as np

    output = folder / "comparison_10"
    rows = json.loads((output / "robust_episodes.json").read_text(encoding="utf-8"))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = race.PPO.load(folder / "best.zip", device="cpu")
    finishes = [r for r in rows if r["result"] == "finish"]
    selected = {}
    for row in finishes:
        selected.setdefault(row["track"], row)
    traces = list(selected.values())
    if finishes:
        peak = max(finishes, key=lambda r: r["peak_speed_mps"])
        if peak not in traces:
            traces.append(peak)
    for row in traces:
        actual, = race.evaluate(model, [row["track"]], config["weights"], CASES, folder=output,
                                trace_all=True, case_indices=[row["case"]], varied_starts=True,
                                **race.run_settings(config))
        if actual["result"] != "finish" or not np.allclose(
            [actual["seconds"], actual["peak_speed_mps"]], [row["seconds"], row["peak_speed_mps"]], atol=1e-6, rtol=0
        ):
            raise RuntimeError("Replay differs from the saved evaluation.")
        render(output / f"{row['track']}_{row['case']}.npz", max_frames=240)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate").add_argument("run", type=Path)
    commands.add_parser("compare").add_argument("run", type=Path)
    commands.add_parser("replay").add_argument("run", type=Path)
    commands.add_parser("freeze").add_argument("runs", nargs="+", type=Path)
    commands.add_parser("test")
    args = parser.parse_args()
    race.torch.set_num_threads(1)
    if args.command == "validate":
        evaluate_suite(args.run, race.VALID, args.run / "validation_robust_10")
        return
    if args.command == "compare":
        evaluate_suite(args.run, race.TRAIN + race.VALID + race.TEST, args.run / "comparison_10")
        return
    if args.command == "replay":
        replay_comparison(args.run)
        return
    code = {name: digest(race.HERE / name) for name in ("race_protocol.py", "run_ppo.py", "photo_policy.py")}
    if args.command == "freeze":
        entrants = [snapshot(folder) for folder in args.runs]
        for item in entrants:
            config = json.loads((Path(item["folder"]) / "config.json").read_text(encoding="utf-8"))
            development = set(config["training"] + config["validation"] + config.get("calibration_tracks", []))
            if development.intersection(race.FINAL_TRACKS):
                raise ValueError("Training or tuning includes a final track.")
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("x", encoding="utf-8") as f:
            json.dump(dict(models=entrants, code=code, tracks=race.FINAL_TRACKS, cases=CASES),
                      f, indent=2, ensure_ascii=False)
        print(f"Frozen models and protocol: {LOCK}")
        return
    manifest = json.loads(LOCK.read_text(encoding="utf-8"))
    if manifest["code"] != code or manifest["tracks"] != list(race.FINAL_TRACKS) or manifest["cases"] != CASES:
        raise ValueError("Evaluation protocol changed after freeze.")
    for item in manifest["models"]:
        if snapshot(Path(item["folder"])) != item:
            raise ValueError("Model or settings changed after freeze.")
    for i, item in enumerate(manifest["models"]):
        output = LOCK.parent / f"model_{i}"
        if not (output / "robust_metrics.json").exists():
            evaluate_suite(Path(item["folder"]), race.FINAL_TRACKS, output, final=True)


if __name__ == "__main__":
    main()
