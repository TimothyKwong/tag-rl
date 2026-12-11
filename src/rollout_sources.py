from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn as nn
import ray

from src.buffer import BaseBuffer
from src.worker import RolloutWorker
from src.utils.rollout import merge_rollouts


class RolloutSource(ABC):
    """ Abstract base class for gathering rollouts from any environment source. """

    @abstractmethod
    def get_rollout(self) -> tuple[dict, dict]:
        """ Collects trajectories and returns rollouts and metrics. """
        pass


class RealRolloutSource(RolloutSource):
    """ Godot rollouts. """
    def __init__(
        self, 
        workers: list[RolloutWorker],
        policy: torch.nn.Module,
        num_steps: int
    ):
        self.workers = workers
        self.policy = policy
        self.num_steps = num_steps
 
    def get_rollout(self) -> tuple[dict, dict]:
        weights = {k: v.cpu() for k, v in self.policy.state_dict().items()}
        ray.get([w.set_weights.remote(weights) for w in self.workers])
        results = ray.get([w.collect_rollout.remote(self.num_steps) for w in self.workers])

        rollout = merge_rollouts([r for r, _ in results])

        by_role: dict[int, list[float]] = {}
        for _, info in results:
            for role, returns in info["episode_returns_by_role"].items():
                by_role.setdefault(role, []).extend(returns)

        metrics = {"episodes": sum(info["episodes"] for _, info in results)}
        for role, returns in sorted(by_role.items()):
            metrics[f"mean_episode_return_role_{role}"] = float(np.mean(returns))
        metrics["ep_lengths"] = [int(l) for _, i in results for l in i["episode_lengths"]]
        metrics["ep_caught"] = [bool(c) for _, i in results for c in i["episode_caught"]]
        
        return rollout, metrics


class WorldModelRolloutSource(RolloutSource):
    def __init__(
        self,
        world_model: nn.Module,
        world_optimizer: torch.optim.Optimizer,
        policy_model: nn.Module,
        buffer: BaseBuffer,
        collect_fn,
        device: torch.device,
        wm_steps: int = 100,
        wm_batch_size: int = 16,
        imagine_batch_size: int = 128,
        horizon: int = 15,
        wm_grad_clip: float = 100.0,
        prefill: int = 1,
    ):
        """
        Args:
            world_model: the world model to train (shared backbone, reward head, continue head)
            world_optimizer: optimizer for the world model
            ppo_trainer: PPOTrainer instance for training the policy on imagined rollouts
            buffer: replay buffer for real data
            collect_fn: function to collect real data using the current policy and world model
            device: torch device (cpu or cuda)
            wm_steps: number of gradient steps for the world model per iteration
            wm_batch_size: batch size for training the world model
            imagine_batch_size: number of imagined rollouts to generate for PPO training
            horizon: length of imagined rollouts
            wm_grad_clip: gradient clipping value for the world model
            prefill: number of initial collections before training starts
        """
        self.world_model = world_model.to(device)
        self.world_optimizer = world_optimizer
        self.policy_model = policy_model
        self.buffer = buffer
        self.collect_fn = collect_fn
        self.device = device
        self.wm_steps = wm_steps
        self.wm_batch_size = wm_batch_size
        self.imagine_batch_size = imagine_batch_size
        self.horizon = horizon
        self.wm_grad_clip = wm_grad_clip
        self.prefill = prefill
        self._prefilled = False

    def _to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) for k, v in batch.items()}

    # 1. real data collection
    @torch.no_grad()
    def _collect(self) -> None:
        self.world_model.eval()
        self.buffer.add(self.collect_fn(self.world_model, self.policy_model))

    # 2. world model training
    def _train_world_model(self) -> float:
        self.world_model.train()
        total = 0.0
        for _ in range(self.wm_steps):
            batch = self._to_device(self.buffer.sample(self.wm_batch_size))
            self.world_optimizer.zero_grad()
            loss = self.world_model.loss(batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.world_model.parameters(), self.wm_grad_clip)
            self.world_optimizer.step()
            total += loss.item()
        return total / self.wm_steps

    # 3. imagination (world model frozen: no grad, eval mode)
    @torch.no_grad()
    def _imagine(self) -> dict:
        self.world_model.eval()
        batch = self._to_device(self.buffer.sample(self.imagine_batch_size))
        return self.world_model.imagine(self.policy_model, batch, self.horizon)

    # 4. PPO on imagined data
    # (Moved to separate Trainer class)

    def get_rollout(self) -> tuple[dict, dict]:
        if not self._prefilled:
            for _ in range(self.prefill):
                self._collect()
            self._prefilled = True
        self._collect()
        metrics = {"world_loss": self._train_world_model()}
        metrics.update({f"wm_{k}": v for k, v in getattr(self.world_model, "last_stats", {}).items()})
        return self._imagine(), metrics