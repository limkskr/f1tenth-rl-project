"""
[2/4] 트랙 분할 + 멀티트랙 래퍼 + 환경 팩토리

- TRAIN / VAL / TEST 트랙 분리 (겹침 검사 + .assets 자동 다운로드/검증 포함)
- MultiTrackEnv: reset마다 학습 트랙을 재추첨 (속도 커리큘럼 및 특정 트랙 고정 평가 지원)
- make_env_fn: SB3 VecEnv용 팩토리 (환경마다 서로 다른 트랙에서 시작하도록 순서를 어긋나게 함)
"""
from __future__ import annotations

from typing import Callable, Sequence

import gymnasium as gym
import numpy as np

from f1_env import ASSETS, F1TenthEnv, prepare_assets

# ---------------------------------------------------------------- 트랙 분할 (기존 실험 기준)
TRAIN_TRACKS = ["Spielberg", "Monza", "Budapest", "Austin"]
VAL_TRACKS = ["Catalunya"]
TEST_TRACKS = ["Melbourne", "Sakhir"]

DEFAULT_WEIGHTS = {
    "progress": 1.0,
    "finish": 50.0,
    "collision": 20.0,
    "time": 0.1,
    "steer": 0.05,
}


def check_split(
    train: Sequence[str] = TRAIN_TRACKS,
    val: Sequence[str] = VAL_TRACKS,
    test: Sequence[str] = TEST_TRACKS,
    download: bool = True,
) -> None:
    """분할이 겹치지 않는지 확인하고, 필요한 트랙 파일이 .assets에 모두 있는지 검증."""
    sets = {"train": set(train), "val": set(val), "test": set(test)}
    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise ValueError(f"{a}/{b} 트랙이 겹칩니다: {sets[a] & sets[b]}")

    missing = []
    for name in sorted(set(train) | set(val) | set(test)):
        if download:
            prepare_assets(name)
        for suffix in ("_map.png", "_map.yaml", "_centerline.csv"):
            path = ASSETS / f"{name}{suffix}"
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError("누락된 트랙 파일:\n  " + "\n  ".join(missing))
    print(f"[check_split] OK  train={len(train)}, val={len(val)}, test={len(test)}")


# ---------------------------------------------------------------- 멀티트랙 환경
class MultiTrackEnv(gym.Env):
    """에피소드(reset)마다 트랙 목록에서 하나를 뽑아 주행시키는 환경.

    tracks:  사용할 트랙 이름 목록 (1개면 단일 트랙 기준선 실험이 됨)
    weights: 보상 가중치 딕셔너리 (None이면 DEFAULT_WEIGHTS 사용)
    probs:   트랙 샘플링 확률 (None이면 균등 확률)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        tracks: Sequence[str],
        weights: dict | None = None,
        probs: Sequence[float] | None = None,
        v_max: float = 8.0,
        seed: int | None = None,
        first_track_idx: int | None = None,
    ):
        super().__init__()
        assert len(tracks) >= 1, "트랙이 최소 1개 필요합니다."
        self.tracks = list(tracks)
        self.weights = dict(weights) if weights is not None else DEFAULT_WEIGHTS.copy()
        self.rng = np.random.default_rng(seed)
        self._seed = seed if seed is not None else 19

        if probs is None:
            self.p = np.full(len(self.tracks), 1.0 / len(self.tracks))
        else:
            w = np.asarray(probs, dtype=np.float64)
            assert len(w) == len(self.tracks) and (w > 0).all()
            self.p = w / w.sum()

        self._first_idx = first_track_idx
        self._env = F1TenthEnv(self._seed, self.tracks, self.weights, v_max=v_max)
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def _pick_track(self) -> str:
        if self._first_idx is not None:
            name = self.tracks[self._first_idx % len(self.tracks)]
            self._first_idx = None
            return name
        return self.tracks[int(self.rng.choice(len(self.tracks), p=self.p))]

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = dict(options or {})

        # 평가용: options={"track": "이름"}으로 트랙 고정 가능
        name = options.pop("track", None) or self._pick_track()
        if name not in self._env.groups[0] and (len(self._env.groups) < 2 or name not in self._env.groups[1]):
            prepare_assets(name)

        # 선택된 트랙만 단일 그룹으로 임시 설정하여 F1TenthEnv가 해당 트랙을 로드하도록 유도
        saved_groups = self._env.groups
        self._env.groups = [[name]]
        try:
            obs, info = self._env.reset(seed=seed, options=options)
        finally:
            self._env.groups = saved_groups
        return obs, info

    def step(self, action):
        return self._env.step(action)

    def set_v_max(self, v_max: float):
        """속도 커리큘럼: 최대 목표 속도 상한을 동적으로 변경."""
        self._env.v_max = float(v_max)

    # diagnostics.py 시각화 호환용 속성 위임
    @property
    def points(self):
        return self._env.points

    @property
    def curvature(self):
        return self._env.curvature

    @property
    def segment(self):
        return self._env.segment

    @property
    def length(self):
        return self._env.length

    @property
    def progress(self):
        return self._env.progress

    @property
    def simulated_seconds(self):
        return self._env.simulated_seconds

    def pose_row(self):
        return self._env.pose_row()

    def close(self):
        pass


# ---------------------------------------------------------------- 팩토리 (SB3 VecEnv용)
def make_env_fn(
    tracks: Sequence[str],
    rank: int,
    seed: int,
    weights: dict | None = None,
    v_max: float = 8.0,
    monitor: bool = True,
) -> Callable[[], gym.Env]:
    """SubprocVecEnv/DummyVecEnv에 넣을 thunk 생성.

    rank마다 첫 트랙을 어긋나게 지정해, 학습 초반부터 환경들이 서로 다른 트랙을 달리게 함.
    """

    def _init() -> gym.Env:
        env: gym.Env = MultiTrackEnv(
            tracks=tracks,
            weights=weights,
            v_max=v_max,
            seed=seed + rank,
            first_track_idx=rank,
        )
        if monitor:
            from stable_baselines3.common.monitor import Monitor

            env = Monitor(env, info_keywords=("collision", "backward", "finished", "expired", "track"))
        return env

    return _init


# ---------------------------------------------------------------- 동작 확인
if __name__ == "__main__":
    check_split()

    env = MultiTrackEnv(TRAIN_TRACKS, seed=0)
    seen = []
    for ep in range(6):
        obs, info = env.reset()
        done, n = False, 0
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            done = term or trunc
            n += 1
        seen.append(info["track"])
        print(f"ep{ep}: track={info['track']:<12} steps={n:<5} collision={info['collision']}")
    print("서로 다른 트랙 수:", len(set(seen)))

    # 특정 트랙 고정 (평가용)
    obs, info = env.reset(options={"track": VAL_TRACKS[0]})
    print("고정 reset:", info["track"])
    env.close()