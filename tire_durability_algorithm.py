"""Optional tire-wear experiment; the original F1TenthEnv is untouched.

This is a simplified F1-inspired experiment, not a calibrated F1 tire model.
Observation stays at 63 values so existing LiDAR PPO checkpoints can be tested.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from f1_env import F1TenthEnv, PARAMS


@dataclass(frozen=True)
class TireWearConfig:
    wear_per_meter: float = 0.04
    speed_wear_gain: float = 0.5
    corner_wear_gain: float = 1.0
    wear_start_grip_drop: float = 70.0
    minimum_grip_ratio: float = 0.65
    fixed_grip_ratio: float = 1.0
    enable_wear: bool = True

    def __post_init__(self):
        if self.wear_per_meter < 0 or self.speed_wear_gain < 0 or self.corner_wear_gain < 0:
            raise ValueError("wear coefficients must be nonnegative")
        if not 0 < self.wear_start_grip_drop < 100:
            raise ValueError("wear_start_grip_drop must be between 0 and 100")
        if not 0 < self.minimum_grip_ratio <= 1 or not 0 < self.fixed_grip_ratio <= 1:
            raise ValueError("grip ratios must be in (0, 1]")


class TireWearEnv(F1TenthEnv):
    """Decrease simulator friction as tire durability falls during an episode.

    The fixed-grip multiplier permits a no-wear stress test. Friction is
    restored on every reset. No extra reward or observation is introduced.
    """

    def __init__(self, seed, tracks, weights, v_max=4.0, tire: TireWearConfig | None = None):
        self.tire = tire or TireWearConfig()
        super().__init__(seed, tracks, weights, v_max=v_max)
        self.durability = 100.0
        self.grip_ratio = self.tire.fixed_grip_ratio
        self.wear_loss = 0.0
        self._set_grip()

    def _set_grip(self):
        params = PARAMS.copy()
        params["mu"] = PARAMS["mu"] * self.grip_ratio
        self.sim.update_params(params, agent_idx=0)

    def _wear_grip_ratio(self):
        if self.durability >= self.tire.wear_start_grip_drop:
            return 1.0
        fraction = self.durability / self.tire.wear_start_grip_drop
        return self.tire.minimum_grip_ratio + (1 - self.tire.minimum_grip_ratio) * fraction

    def reset(self, *, seed=None, options=None):
        self.durability = 100.0
        self.wear_loss = 0.0
        self.grip_ratio = self.tire.fixed_grip_ratio
        self._set_grip()  # also restore before the simulator's initial step
        obs, info = super().reset(seed=seed, options=options)
        return obs, {**info, "tire_durability": self.durability, "grip_ratio": self.grip_ratio}

    def step(self, action):
        old_time = self.simulated_seconds
        obs, reward, terminated, truncated, info = super().step(action)
        elapsed = self.simulated_seconds - old_time
        speed = max(0.0, float(self.raw["linear_vels_x"][0]))
        steer = float(np.clip(np.asarray(action)[0], -1.0, 1.0)) * PARAMS["s_max"]
        wheelbase = PARAMS["lf"] + PARAMS["lr"]
        lateral_g = min(2.0, speed * speed * abs(math.tan(steer)) / (wheelbase * 9.81))
        distance = speed * elapsed

        self.wear_loss = 0.0
        if self.tire.enable_wear:
            speed_ratio = min(speed / self.v_max, 1.0)
            self.wear_loss = min(
                self.durability,
                distance * self.tire.wear_per_meter
                * (1 + self.tire.speed_wear_gain * speed_ratio**2
                   + self.tire.corner_wear_gain * lateral_g),
            )
            self.durability -= self.wear_loss

        self.grip_ratio = self.tire.fixed_grip_ratio * self._wear_grip_ratio()
        self._set_grip()  # new friction affects the next physics step
        info.update(
            tire_durability=self.durability,
            grip_ratio=self.grip_ratio,
            mu=PARAMS["mu"] * self.grip_ratio,
            wear_loss=self.wear_loss,
            lateral_g_proxy=lateral_g,
        )
        # A subclass may expose durability in its observation. Return the
        # post-wear value rather than the observation made inside base step().
        obs = self.observation()
        return obs, reward, terminated, truncated, info
