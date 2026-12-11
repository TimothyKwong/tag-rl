"""
Trainer module for handling the training loop of the world model and policy.
"""
from pathlib import Path
import json

import torch
from tqdm import tqdm

from src.ppo import PPOTrainer
from src.rollout_sources import RolloutSource


class Trainer:
    def __init__(
        self,
        ppo_trainer: PPOTrainer,
        rollout_source: RolloutSource,
        logging_dir: Path | str,
        checkpoint_dir: Path | str,
        checkpoint_every: int,
        stamp: str,
    ):
        """
        Initialize the Trainer.

        Args:
            ppo_trainer: The PPO trainer.
            rollout_source: The rollout source.
            logging_dir: The directory to save the training logs.
            checkpoint_dir: The directory to save the checkpoints.
            checkpoint_every: The number of iterations between checkpoints.
            stamp: A unique identifier for the training run (ie. datetime stamp).
        """
        self.ppo_trainer = ppo_trainer
        self.model_name = ppo_trainer.policy_model.__class__.__name__
        self.rollout_source = rollout_source
        self.history_path = Path(logging_dir) / f"training_history_{stamp}.jsonl"
        self.ckpt_dir = Path(checkpoint_dir)
        assert self.ckpt_dir.is_dir(), f"Checkpoint directory {self.ckpt_dir} does not exist."
        if not isinstance(checkpoint_every, int) or checkpoint_every <= 0:
            raise ValueError("checkpoint_every must be a positive integer.")
        self.save_every = checkpoint_every
        self.stamp = stamp

    def _save(self, name, it):
        path = self.ckpt_dir / name
        torch.save({"iteration": it,
                    "policy": self.ppo_trainer.policy_model.state_dict(),
                    "optimizer": self.ppo_trainer.optimizer.state_dict()}, path)

    def train(self, iterations: int, verbose: bool = True) -> list[dict]:
        history = []

        with open(self.history_path, "a") as log:
            for it in tqdm(range(iterations), desc="Iteration", disable=not verbose):

                rollout, metrics = self.rollout_source.get_rollout()
                
                # Prefix kept as "ppo0_" so plot_training works unchanged.
                metrics.update({f"ppo0_{k}": v for k, v in self.ppo_trainer.update(rollout).items()})
                history.append(metrics)

                # Logging
                log.write(json.dumps({"iteration": it, **metrics}) + "\n")
                log.flush()  # a crash or Ctrl+C keeps everything logged so far

                # Checkpointing
                n = it + 1
                if n == iterations:
                    self._save(f"final_{self.stamp}.pt", n)
                elif n % self.save_every == 0:
                    self._save(f"ckpt{n}_{self.stamp}.pt", n)
        
        return history