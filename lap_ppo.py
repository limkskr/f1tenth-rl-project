"""Lap-level clipped PPO. One transition runs from a lap decision to the next boundary."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


class LapPPO:
    def __init__(self, config, seed, training=True):
        self.cfg = config
        self.training = training
        self.rng = np.random.default_rng(seed)
        self.std = config["initial_std"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            def network():
                return nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 1))
            self.actor, self.critic = network(), network()
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.constant_(self.actor[-1].bias, config["bias"])
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=config["lr"])
        self.samples = []
        self.pending = None
        self.decisions = 0

    @torch.no_grad()
    def decide(self, env):
        lap = env.lap_records[-1]
        base = env.lap_records[0]["seconds"]
        remaining = env.race_laps - len(env.lap_records)
        wear = max(0., lap["start_durability"] - env.durability)
        features = torch.tensor([env.durability / 100., remaining / 20., wear / 10.,
                                 lap["seconds"] / base - 1., base / 100.,
                                 abs(env.pose_row()[4]) / env.speed_cap], dtype=torch.float32)
        mean = self.actor(features).item()
        value = self.critic(features).item()
        self._settle(env, value, terminal=False, finished=False)
        lap["pit_policy_mean"] = mean
        self.decisions += 1
        if not self.training:
            return float(np.clip(mean, -1., 1.))
        raw = float(self.rng.normal(mean, self.std))
        self.pending = (features, raw, mean, self.std, value, env.simulated_seconds,
                        base, env.grip_cost_total)
        return float(np.clip(raw, -1., 1.))

    def _settle(self, env, next_value, terminal, finished):
        if self.pending is None:
            return
        features, raw, mean, std, value, start, base, old_cost = self.pending
        elapsed = env.simulated_seconds - start  # Includes actual service and motion time.
        # Center lap time on the first lap (before the first decision). No double pit charge.
        reward = (base - elapsed) / self.cfg["seconds_scale"]
        reward -= (env.grip_cost_total - old_cost) / self.cfg["grip_scale"]
        if terminal:
            reward = reward + self.cfg["finish"] if finished else -self.cfg["failure"]
        self.samples.append((features, raw, mean, std, value, float(reward), next_value, terminal))
        self.pending = None

    def finish(self, env, finished):
        self._settle(env, 0., terminal=True, finished=finished)

    def update(self, lr_factor):
        # Incomplete final lap at a block boundary has no observed return. Its predecessor
        # already bootstraps from the value of that decision, without crossing a reset.
        stats = dict(decisions=self.decisions, transitions=len(self.samples),
                     incomplete=int(self.pending is not None), lr=self.cfg["lr"] * lr_factor)
        if not self.samples:
            return stats
        obs, raw, mean, std, values, rewards, next_values, terminals = zip(*self.samples)
        x = torch.stack(obs)
        actions, means, widths, old_v = [torch.tensor(v, dtype=torch.float32)
                                         for v in (raw, mean, std, values)]
        old_lp = Normal(means, widths).log_prob(actions)
        gae = 0.
        adv = torch.empty_like(old_v)
        for i in reversed(range(len(self.samples))):
            delta = rewards[i] + self.cfg["gamma"] * next_values[i] - values[i]
            gae = delta + self.cfg["gamma"] * self.cfg["gae"] * (not terminals[i]) * gae
            adv[i] = gae
        returns = old_v + adv
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1.e-8)
        for group in self.optimizer.param_groups:
            group["lr"] = stats["lr"]
        initial = self.actor[-1].weight.detach().clone()
        for _ in range(self.cfg["epochs"]):
            lp = Normal(self.actor(x).flatten(), widths).log_prob(actions)
            ratio = (lp - old_lp).exp()
            clip = self.cfg["clip"]
            surrogate = torch.minimum(ratio * adv, ratio.clamp(1.-clip, 1.+clip) * adv)
            loss = -surrogate.mean() + .5 * (self.critic(x).flatten() - returns).square().mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, .5, error_if_nonfinite=True)
            self.optimizer.step()
        stats.update(mean_reward=float(np.mean(rewards)),
                     actor_change=float((self.actor[-1].weight.detach() - initial).norm()),
                     decisions_below_70=int((x[:, 0] < .7).sum()),
                     decisions_below_50=int((x[:, 0] < .5).sum()))
        self.samples.clear()
        return stats

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                        optimizer=self.optimizer.state_dict(), std=self.std), path)

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.std = state["std"]
        if self.training:
            self.optimizer.load_state_dict(state["optimizer"])
        return self
