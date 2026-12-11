"""
Worker module for handling the rollout of episodes in parallel.
"""

import random
import numpy as np
import torch
import ray

from godot_rl.core.godot_env import GodotEnv

@ray.remote
class RolloutWorker:
    def __init__(
        self,
        policy: torch.nn.Module,
        obs_fn: callable,
        device: str = "cpu",
        worker_index: int = 0,
        env_path: str = "tag.app",
        show_window: bool = True,
        seed: int | None = None,
        action_repeat: int = 10,
        speedup: int = 10,
        base_port: int = 11000,
    ):
        self.obs_fn = obs_fn
        self.role_fn = lambda obs: int(obs["agents_state"][0][-2])
        self.device = torch.device(device)
        self.policy = policy.to(self.device).eval()
        
        rng = np.random.default_rng(seed)
        env_seed = int(rng.integers(0, 1e6))

        self.env = GodotEnv(
            env_path=env_path,
            show_window=show_window,
            seed=env_seed,
            action_repeat=action_repeat,
            speedup=speedup,
            port=base_port + worker_index,
        )

        self.obs, _ = self.env.reset()
        self.num_agents = len(self.obs)
        self.episode_return = torch.zeros(self.num_agents)
        self.episode_roles = [self.role_fn(o) for o in self.obs]
        self.episode_steps = 0

    def set_weights(self, state_dict: dict) -> None:
        self.policy.load_state_dict(state_dict)

    def close(self) -> None:
        self.env.close()

    def _act(self, obs):
        """
        One forward pass for all agents. Every returned tensor has a leading dimension N.
        """
        per_agent = [self.obs_fn(o) for o in obs]
        inputs = [torch.stack(ts).to(self.device) for ts in zip(*per_agent)]
        logits, values, *_ = self.policy(*inputs)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        return inputs, actions, dist.log_prob(actions), values.squeeze(-1)

    @torch.no_grad()
    def collect_rollout(self, num_steps: int):
        """
        Collects a rollout of num_steps steps from the environment.
        """
        keys = ("states", "maps", "lidars", "role", "masks", "actions", "log_probs", "values", "rewards", "dones")
        buf = {k: [] for k in keys}
        finished, episodes = {}, 0
        lengths, caught = [], []

        for _ in range(num_steps):
            inputs, actions, log_probs, values = self._act(self.obs)

            env_action = [[a.item() for a in actions]]  # [[action_agent_0, action_agent_1]]
            next_obs, rewards, terminated, truncated, _ = self.env.step(env_action)

            rewards = torch.tensor(rewards, dtype=torch.float32)
            done = torch.as_tensor(np.logical_or(terminated, truncated), dtype=torch.float32)

            self.episode_return += rewards
            self.episode_steps += 1

            if done.any():
                done.fill_(1.0)

                lengths.append(self.episode_steps)
                caught.append(bool(np.any(terminated)))
                self.episode_steps = 0

                for i in range(self.num_agents):
                    finished.setdefault(self.episode_roles[i], []).append(self.episode_return[i].item())
                episodes += 1
                self.episode_return.zero_()
                next_obs, _ = self.env.reset()
                self.episode_roles = [self.role_fn(o) for o in next_obs]  # roles for the NEW episode

            step = (*inputs, actions, log_probs, values, rewards, done)
            for k, v in zip(keys, step):
                buf[k].append(v.cpu())
            self.obs = next_obs

        *_, last_values = self._act(self.obs)  # bootstrap values for the final step
        rollout = {k: torch.stack(v) for k, v in buf.items()}  # (T, N, ...)
        rollout["last_value"] = last_values.cpu()              # (N,)

        info = {
            "episodes": episodes,
            "episode_returns_by_role": finished,
            "episode_lengths": lengths,
            "episode_caught": caught,
        }

        return rollout, info