"""
[3/4] PPO 학습 스크립트 (Stable-Baselines3)

사용 예:
    # 1단계: 단일 트랙 기준 학습
    python train.py --mode single --single_track Austin --seed 0

    # 2단계: 다중 트랙 학습 (속도 커리큘럼 + 병렬 환경 + VecNormalize)
    python train.py --mode multi --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from f1_env import MAP_COMMIT, SIM_COMMIT
from multitrack import (
    DEFAULT_WEIGHTS,
    TEST_TRACKS,
    TRAIN_TRACKS,
    VAL_TRACKS,
    MultiTrackEnv,
    check_split,
)


def linear_schedule(initial: float):
    def f(progress_remaining: float) -> float:
        return progress_remaining * initial

    return f


class VmaxMonitor(Monitor):
    """VecEnv.env_method로 set_v_max를 호출할 수 있도록 Monitor에 메서드를 노출."""

    def set_v_max(self, v_max: float):
        self.env.unwrapped.set_v_max(v_max)


def make_train_env_fn(tracks, rank, seed, weights, v_max):
    def _init():
        env = MultiTrackEnv(
            tracks=tracks,
            weights=weights,
            v_max=v_max,
            seed=seed + rank,
            first_track_idx=rank,
        )
        return VmaxMonitor(
            env, info_keywords=("collision", "backward", "finished", "expired", "track")
        )

    return _init


# ---------------------------------------------------------------- 속도 커리큘럼
class CurriculumCallback(BaseCallback):
    """최근 학습 에피소드의 완주율이 threshold 이상이면 v_max를 다음 단계로 올림."""

    def __init__(self, levels, threshold=0.8, window=100, min_gap_steps=50_000):
        super().__init__()
        self.levels = list(levels)
        self.threshold = threshold
        self.window = deque(maxlen=window)
        self.min_gap = min_gap_steps
        self.level = 0
        self.v_max = self.levels[0]
        self._last_raise = 0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.window.append(1.0 if info.get("finished") else 0.0)

        full = len(self.window) == self.window.maxlen
        if (
            full
            and self.level < len(self.levels) - 1
            and np.mean(self.window) >= self.threshold
            and self.num_timesteps - self._last_raise >= self.min_gap
        ):
            self.level += 1
            self.v_max = self.levels[self.level]
            self.training_env.env_method("set_v_max", self.v_max)
            self.window.clear()
            self._last_raise = self.num_timesteps
            print(f"[curriculum] step={self.num_timesteps}  v_max -> {self.v_max} m/s", flush=True)

        self.logger.record("curriculum/v_max", self.v_max)
        if len(self.window) > 0:
            self.logger.record("curriculum/train_completion", float(np.mean(self.window)))
        return True


# ---------------------------------------------------------------- 검증 트랙 평가 + 베스트 저장
class ValEvalCallback(BaseCallback):
    """검증 트랙에서 결정적 정책으로 평가하고, 가장 좋은 모델을 저장."""

    def __init__(self, val_tracks, weights, curriculum, out_dir: Path, eval_freq_steps, n_starts=8, seed=110):
        super().__init__()
        self.val_tracks = list(val_tracks)
        self.weights = weights
        self.cur = curriculum
        self.out_dir = out_dir
        self.eval_freq_steps = eval_freq_steps
        self.n_starts = n_starts
        self.seed = seed
        self.best = (-1, -1.0, -np.inf, -1.0)
        self.history = []
        self.eval_env = None

    def _on_training_start(self):
        self.eval_env = MultiTrackEnv(
            self.val_tracks, weights=self.weights, v_max=self.cur.v_max, seed=self.seed
        )

    def _on_step(self) -> bool:
        n_envs = self.training_env.num_envs
        if self.n_calls % max(1, self.eval_freq_steps // n_envs) != 0:
            return True
        self._evaluate()
        return True

    def _evaluate(self):
        env, vn = self.eval_env, self.training_env
        env.set_v_max(self.cur.v_max)

        done_n = crash_n = timeout_n = total = 0
        lap_times = []
        progresses = []

        for track in self.val_tracks:
            t_done = 0
            obs, _ = env.reset(options={"track": track})
            n_pts = len(env.points)
            for case in range(self.n_starts):
                start_idx = case * n_pts // self.n_starts
                obs, _ = env.reset(
                    seed=self.seed + case,
                    options={
                        "track": track,
                        "index": start_idx,
                        "yaw_offset": (-1) ** case * 0.025,
                    },
                )
                finished = False
                while not finished:
                    o = vn.normalize_obs(obs[None, :])
                    act, _ = self.model.predict(o, deterministic=True)
                    obs, _, term, trunc, info = env.step(act[0])
                    finished = term or trunc

                total += 1
                progresses.append(np.clip(env.progress / env.length, 0.0, 1.0))
                if info["finished"]:
                    done_n += 1
                    t_done += 1
                    lap_times.append(env.simulated_seconds)
                elif info["collision"] or info.get("backward"):
                    crash_n += 1
                elif info["expired"]:
                    timeout_n += 1
            self.logger.record(f"val/{track}_completion", t_done / self.n_starts)

        rate = done_n / total
        mean_lap = float(np.mean(lap_times)) if lap_times else None
        mean_prog = float(np.mean(progresses))

        self.logger.record("val/completion", rate)
        self.logger.record("val/crash", crash_n / total)
        self.logger.record("val/timeout", timeout_n / total)
        if mean_lap is not None:
            self.logger.record("val/mean_lap_time", mean_lap)

        record = dict(
            step=self.num_timesteps,
            v_max=self.cur.v_max,
            completion_rate=rate,
            mean_lap_s=mean_lap,
            collisions=crash_n,
            timeouts=timeout_n,
            mean_progress=mean_prog,
        )
        self.history.append(record)
        (self.out_dir / "validation.json").write_text(
            json.dumps(self.history, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        score = (self.cur.level, rate, -(mean_lap or math.inf), mean_prog)
        print(
            f"[val] step={self.num_timesteps} v_max={self.cur.v_max} "
            f"completion={rate:.2f} progress={mean_prog:.2f} crash={crash_n}/{total} timeout={timeout_n}/{total}",
            flush=True,
        )
        if score > self.best:
            self.best = score
            self.model.save(self.out_dir / "best.zip")
            vn.save(str(self.out_dir / "best_vecnormalize.pkl"))
            self._save_config()
            print(f"[val] ** new best saved (level={self.cur.level}, completion={rate:.2f})", flush=True)

    def _save_config(self):
        cfg_path = self.out_dir / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["v_max"] = self.cur.v_max
            cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    def _on_training_end(self):
        if self.eval_env is not None:
            self.eval_env.close()


# ---------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], default="multi")
    ap.add_argument("--single_track", default=TRAIN_TRACKS[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="기본: single 200k, multi 500k")
    ap.add_argument("--n_envs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--v_levels", type=float, nargs="+", default=[4.0, 5.5, 7.0, 8.5])
    ap.add_argument("--curr_threshold", type=float, default=0.75)
    ap.add_argument("--eval_freq", type=int, default=20_480, help="검증 평가 주기 (총 스텝 기준)")
    ap.add_argument("--eval_starts", type=int, default=8, help="검증 트랙당 출발 위치 수")
    ap.add_argument("--note", default="")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    # 병렬 워커 실행 전 메인 프로세스에서 모든 트랙 에셋 선행 다운로드
    check_split(download=True)

    tracks = [args.single_track] if args.mode == "single" else list(TRAIN_TRACKS)
    assert not (set(tracks) & set(TEST_TRACKS)), "학습 트랙에 TEST 트랙이 포함되어 있습니다."
    total_steps = args.steps or (200_000 if args.mode == "single" else 500_000)

    tag = f"{args.mode}_s{args.seed}" if args.mode == "multi" else f"single_{args.single_track}_s{args.seed}"
    out_dir = args.out / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = DEFAULT_WEIGHTS.copy()
    config = dict(
        training=tracks,
        validation=list(VAL_TRACKS),
        test=list(TEST_TRACKS),
        weights=weights,
        v_max=args.v_levels[0],
        v_levels=args.v_levels,
        note=args.note,
        seed=args.seed,
        steps=total_steps,
        cases=args.eval_starts,
        simulator=SIM_COMMIT,
        maps=MAP_COMMIT,
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[train] mode={args.mode} tracks={tracks} steps={total_steps} n_envs={args.n_envs} out={out_dir}", flush=True)

    env_fns = [make_train_env_fn(tracks, i, args.seed, weights, args.v_levels[0]) for i in range(args.n_envs)]
    venv = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=linear_schedule(3e-4),
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), activation_fn=nn.Tanh),
        tensorboard_log=str(out_dir / "tb"),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )

    curriculum = CurriculumCallback(args.v_levels, threshold=args.curr_threshold)
    val_cb = ValEvalCallback(
        VAL_TRACKS, weights, curriculum, out_dir, eval_freq_steps=args.eval_freq, n_starts=args.eval_starts
    )
    ckpt = CheckpointCallback(
        save_freq=max(1, 100_000 // args.n_envs),
        save_path=str(out_dir / "ckpt"),
        name_prefix="ppo",
        save_vecnormalize=True,
    )

    try:
        model.learn(total_timesteps=total_steps, callback=CallbackList([curriculum, val_cb, ckpt]), progress_bar=False)
    finally:
        model.save(out_dir / "final_model.zip")
        venv.save(str(out_dir / "final_vecnormalize.pkl"))
        venv.close()
    print("[train] done. best score:", val_cb.best, flush=True)


if __name__ == "__main__":
    main()