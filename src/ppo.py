"""
Standard PPO implementation with GAE and clipped surrogate objective.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


@torch.no_grad()
def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """
    Generalized Advantage Estimation.

    rewards, values, dones: (T, N)  T steps, N parallel rollouts
    last_value:             (N,)    V(s_T), bootstraps the final step
    dones[t] = 1 if the episode ended AFTER step t.

    Returns (advantages, returns), both (T, N).
    """
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)

    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    
    return advantages, advantages + values


class PPOClip:
    def __init__(
        self,
        policy_model: nn.Module,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        normalize_advantages: bool = True,
    ):
        self.policy_model = policy_model
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.normalize_advantages = normalize_advantages
        self.last_stats: dict = {}

    @staticmethod
    def _to_dist(out):
        return Categorical(logits=out)

    def __call__(self, batch: dict) -> torch.Tensor:
        states = batch["states"]
        maps = batch["maps"]
        lidars = batch["lidars"]
        role = batch["role"]
        masks = batch["masks"]
        actions = batch["actions"]
        old_log_probs = batch["old_log_probs"].detach()
        advantages = batch["advantages"].detach()
        
        out, values, *_ = self.policy_model(states, maps, lidars, role, masks)
        
        dist = self._to_dist(out)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        if self.normalize_advantages and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        entropy_loss = self.entropy_coef * entropy.mean()
        
        loss = policy_loss - entropy_loss

        value_loss = torch.zeros((), device=loss.device)
        if self.value_coef > 0:
            if values is None or "returns" not in batch:
                raise ValueError("value_coef > 0 requires (dist, value) output and 'returns' in batch")
            value_loss = F.mse_loss(values.squeeze(-1), batch["returns"])
            loss = loss + self.value_coef * value_loss

        with torch.no_grad():
            self.last_stats = {
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "entropy": entropy.mean().item(),
                # "approx_kl": (old_log_probs - log_probs).mean().item(),
                "approx_kl": ((ratio - 1) - (log_probs - old_log_probs)).mean().item(), # k3 estimator
                "clip_frac": ((ratio - 1).abs() > self.clip_eps).float().mean().item(),
                "entropy_coef": self.entropy_coef,
            }
        return loss


class PPOTrainer:
    """
    Runs PPO updates on a rollout it is given. It does NOT collect data.

    Example:
        ppo = PPOClip(actor_critic, clip_eps=0.2, value_coef=0.5)
        ppo_trainer = PPOTrainer(actor_critic, optimizer, ppo, device)
        metrics = ppo_trainer.update(rollout)
    """
    def __init__(
        self,
        policy_model: nn.Module,
        optimizer: torch.optim.Optimizer,
        update_fn,  # e.g. PPOClip(...)
        device: torch.device,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        ppo_epochs: int = 100,
        minibatch_size: int = 64,
        max_grad_norm: float = 0.5,
        target_kl: float | None = 0.03,
    ):
        """
        policy_model: the actor-critic model to train
        optimizer: the optimizer to use for training
        update_fn: a callable that takes a batch and returns a loss tensor
        device: the device to run training on
        gamma: discount factor for rewards
        gae_lambda: lambda for GAE
        ppo_epochs: number of epochs to run PPO updates per rollout
        minibatch_size: size of minibatches for PPO updates
        max_grad_norm: maximum gradient norm for clipping
        target_kl: if set, stops PPO updates early if KL divergence exceeds this value
        """
        self.policy_model = policy_model.to(device)
        self.optimizer = optimizer
        self.update_fn = update_fn
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.ppo_epochs = ppo_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl

    @torch.no_grad()
    def prepare(self, rollout: dict) -> dict:
        """
        GAE + flatten (T, N, ...) -> (T*N, ...).
        PPO loss doesn't need time dimension, so flatten the rollout.
        """
        r = {k: v.to(self.device) for k, v in rollout.items()}
        adv, ret = compute_gae(r["rewards"], r["values"], r["dones"], r["last_value"], self.gamma, self.gae_lambda)
        flat = lambda x: x.reshape(-1, *x.shape[2:])
        return {
            "states": flat(r["states"]),
            "maps": flat(r["maps"]),
            "lidars": flat(r["lidars"]),
            "role": flat(r["role"]),
            "masks": flat(r["masks"]),
            "actions": flat(r["actions"]),
            "old_log_probs": flat(r["log_probs"]),
            "advantages": flat(adv),
            "returns": flat(ret),
        }

    def update(self, rollout: dict) -> dict:
        data = self.prepare(rollout)
        self.policy_model.train()

        total_samples = data["states"].shape[0]
        totals: dict = {"loss": 0.0}
        steps, stop = 0, False

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(total_samples, device=self.device)
            for idx in perm.split(self.minibatch_size):
                batch = {k: v[idx] for k, v in data.items()}

                self.optimizer.zero_grad()
                loss = self.update_fn(batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy_model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                stats = {"loss": loss.item(), **getattr(self.update_fn, "last_stats", {})}
                for k, v in stats.items():
                    totals[k] = totals.get(k, 0.0) + v
                steps += 1

                if self.target_kl is not None and stats.get("approx_kl", 0.0) > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break

        metrics = {k: v / steps for k, v in totals.items()}
        metrics["mean_return"] = data["returns"].mean().item()
        return metrics