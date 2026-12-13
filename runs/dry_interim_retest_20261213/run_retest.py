from pathlib import Path
import shutil

import sequential_training as training


def block_path(root, mode, block):
    return root / f"ppo{mode}" / "phase_1" / f"block_{block:02}"


def main():
    source = Path("runs/dry_png_road_geometry_20261213")
    output = Path(__file__).resolve().parent
    protocol = training.read_json(source / "completion_protocol.json")
    tracks, _ = training.completion_test_tracks(protocol)
    scenarios = tuple(protocol["test_scenarios"])
    if training.race.CASES != 10 or scenarios != training.race.FINAL_SCENARIOS:
        raise ValueError("The retest requires the existing ten-start basic final protocol.")
    status = source / "completion_progress.json"
    write = training.race.race.write_json

    history = training.read_json(status)
    passed = history[-1]

    checkpoint_blocks = passed["selected_blocks"]
    hashes = {}
    for mode, block in checkpoint_blocks.items():
        original = block_path(source, mode, block)
        record = history[block - 1]["models"][mode]
        dest = block_path(output, mode, block)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original / "checkpoint.zip", dest / "checkpoint.zip")
        shutil.copy2(original / "checkpoint.json", dest / "checkpoint.json")
        hashes[mode] = training.race.digest(dest / "checkpoint.zip")
        if hashes[mode] != record["checkpoint_sha256"]:
            raise ValueError(f"The selected PPO {mode} checkpoint did not match the validation record.")

    scope = "interim retest on previously evaluated test tracks"
    lock = dict(snapshot_block=passed["block"], checkpoint_blocks=checkpoint_blocks, checkpoint_sha256=hashes,
                tracks=tracks, cases_per_track=training.race.CASES, scenarios=scenarios, scope=scope,
                stress_validation=passed.get("stress_validation"))
    write(output / "selection.json", lock)
    print(dict(test_started=lock), flush=True)
    rows = training.dry_test_rows(
        output, passed["block"], 2, bool(protocol["dynamics_observation"]),
        tracks=tracks, scenarios=scenarios, checkpoint_blocks=checkpoint_blocks,
    )
    comparison = training.compare_dry_test_rows(rows)
    write(output / "comparison.json", comparison)
    write(output / "acceptance.json", training.dry_test_acceptance(passed["block"], comparison, scope))
    print("Retest finished.", flush=True)


if __name__ == "__main__":
    main()