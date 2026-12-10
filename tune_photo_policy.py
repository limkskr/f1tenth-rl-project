"""Reward-based search on the action head of a direct-control photo PPO checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

import run_ppo as race
from photo_policy import ScanPhotoPolicy, transfer_photo_weights


def expand(source, env, seed):
    parent = PPO.load(source / "best.zip", device="cpu")
    model = PPO(ScanPhotoPolicy, env, seed=seed, n_steps=2048, batch_size=128, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
    transfer_photo_weights(parent, model)
    return model


def tune_speed(args, cfg, settings, weights):
    model = PPO.load(args.source / "best.zip", device="cpu")
    if not isinstance(model.policy, ScanPhotoPolicy):
        raise ValueError("Speed search requires a trained ScanPhotoPolicy.")
    head = model.policy.action_net
    w, b = head.weight.detach().clone(), head.bias.detach().clone()

    @torch.no_grad()
    def apply(gain, clearance, damping):
        head.weight.copy_(w)
        head.bias.copy_(b)
        head.weight[0, 68] += damping
        head.weight[1] *= gain
        # Scale the learned speed output about 3 m/s rather than zero.
        head.bias[1] = (b[1] + .7) * gain - .7
        head.weight[1, 71] += clearance

    trials = []
    for gain in (1., 1.4, 1.8, 2.2):
        for clearance, damping in ((0., 0.), (.45, -.08), (.85, -.16)):
            params = (gain, clearance, damping)
            apply(*params)
            rows = race.evaluate(model, race.TRAIN, weights, 10, case_indices=[0, 3], varied_starts=True, **settings)
            result = race.metrics(rows)
            trials.append(dict(params=params, train=result))
            race.write_json(args.output / "speed_search.json", trials)
            print(params, result["completion_rate"], result["mean_lap_s"], flush=True)
    best = None
    for trial in sorted(trials, key=lambda t: race.validation_rank(t["train"]), reverse=True)[:4]:
        apply(*trial["params"])
        valid = race.metrics(race.evaluate(model, race.VALID, weights, 10, varied_starts=True, **settings))
        trial["validation"] = valid
        rank = race.validation_rank(valid)
        if best is None or rank > best:
            best = rank
            model.save(args.output / "best.zip")
            race.write_json(args.output / "config.json", dict(cfg, cases=10, pace_search_source=str(args.source),
                                                              pace_search_params=trial["params"]))
    race.write_json(args.output / "speed_search.json", trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--pace-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    settings = race.run_settings(cfg)
    if settings["residual_mode"] != "direct" or cfg["training"] != list(race.TRAIN):
        parser.error("A four-training-track direct photo PPO checkpoint is required.")
    weights, seed = cfg["weights"], cfg["seed"]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    if args.pace_only:
        tune_speed(args, cfg, settings, weights)
        return
    rng = np.random.default_rng(seed)
    env = race.TrackEnv(seed, race.TRAIN, weights, **settings)
    model = expand(args.source, env, seed)
    head = model.policy.action_net
    w, b = head.weight.detach().clone(), head.bias.detach().clone()

    @torch.no_grad()
    def set_head(p):
        head.weight.copy_(w)
        head.bias.copy_(b)
        head.weight[0, :64] *= p[0]
        head.weight[0, 64:69] = torch.from_numpy(p[1:6])
        head.weight[1, :64] *= p[6]
        head.bias[1] *= p[6]
        head.weight[1, 69:] = torch.from_numpy(p[7:])

    # The search changes policy weights, with the same weights at every location.
    mean = np.array([0.8, .3, .45, .25, .1, -.2, 1., 0., 0., .25, 0., 0.])
    deviation = np.array([.3, .5, .45, .24, .15, .22, .15, .25, .25, .17, .10, .07])
    floor = deviation * .15
    history, best_valid = [], None
    for generation in range(args.generations):
        population = rng.normal(mean, deviation, (args.population, len(mean)))
        population[0] = mean
        scores = []
        for p in population:
            set_head(p)
            rows = race.evaluate(model, race.TRAIN, weights, 10, case_indices=[generation % 10], **settings)
            progress = [min(1., max(0., r["progress"])) for r in rows]
            # Worst-track performance counts before small lap-time improvements.
            scores.append((sum(r["result"] == "finish" for r in rows), min(progress),
                           np.mean(progress), -sum(r["seconds"] for r in rows)))
        elite_indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:max(2, args.population//3)]
        elite = population[elite_indices]
        mean, deviation = elite.mean(axis=0), np.maximum(floor, 0.3 * deviation + 0.7 * elite.std(axis=0))
        set_head(elite[0])
        valid = race.metrics(race.evaluate(model, race.VALID, weights, 10, **settings))
        rank = race.validation_rank(valid)
        if best_valid is None or rank > best_valid:
            model.save(args.output / "best.zip")
            best_valid = rank
            race.write_json(args.output / "config.json", dict(cfg, cases=10, policy_search_source=str(args.source),
                                                              search_generation=generation + 1))
        history.append(dict(generation=generation+1, train_score=list(scores[elite_indices[0]]),
                            head_weights=elite[0].tolist(), **valid))
        race.write_json(args.output / "head_search.json", history)
        print(history[-1], flush=True)


if __name__ == "__main__":
    main()
