"""
Replay buffer for the world model.
"""

from abc import ABC, abstractmethod

import torch


class BaseBuffer(ABC):
    """
    Contract the Trainer and world model rely on. Subclass this to change how data is stored or
    sampled (e.g. recency-weighted sampling, per-env streams, episode-based storage).
    """
 
    @abstractmethod
    def add(self, data: dict) -> None:
        """Store one time-ordered stream: dict of tensors shaped (T, ...)."""
 
    @abstractmethod
    def sample(self, batch_size: int) -> dict:
        """Return a dict of tensors shaped (batch_size, seq_len, ...) on CPU."""
 
    @abstractmethod
    def __len__(self) -> int:
        """Number of stored steps."""


class ReplayBuffer(BaseBuffer):
    """
    Circular replay buffer for a sequence world model.

    add(data):  data is a dict of tensors shaped (T, ...), one time-ordered stream from one env,
                e.g. {"obs": (T, ...), "action": (T, ...), "reward": (T,), "done": (T,),
                      "is_first": (T,)}.
                `is_first[t] = 1` on the first step of each episode. The world model uses it to
                reset its recurrent state, because sampled sequences can span episode boundaries.
                Store whatever your world model needs; every key is stored and returned as-is.

    sample(batch_size): returns a dict of tensors shaped (batch_size, seq_len, ...) on CPU.
                Trainer moves them to the device.

    Real data only: do not store imagined rollouts here.
    """

    def __init__(self, capacity: int, seq_len: int):
        super().__init__()
        self.capacity = capacity
        self.seq_len = seq_len
        self.storage: dict[str, torch.Tensor] | None = None
        self.ptr = 0   # next write position
        self.size = 0  # number of valid steps stored

    def __len__(self) -> int:
        return self.size

    def _allocate(self, data: dict) -> None:
        # Allocate lazily so shapes/dtypes are taken from the data itself.
        self.storage = {
            k: torch.zeros((self.capacity, *v.shape[1:]), dtype=v.dtype) for k, v in data.items()
        }

    def add(self, data: dict) -> None:
        data = {k: v.detach().cpu() for k, v in data.items()}
        if self.storage is None:
            self._allocate(data)

        T = next(iter(data.values())).shape[0]
        if T > self.capacity:  # keep only the most recent `capacity` steps
            data = {k: v[-self.capacity:] for k, v in data.items()}
            T = self.capacity

        idx = (self.ptr + torch.arange(T)) % self.capacity  # handles wrap-around
        for k, v in data.items():
            self.storage[k][idx] = v

        self.ptr = (self.ptr + T) % self.capacity
        self.size = min(self.size + T, self.capacity)

    def sample(self, batch_size: int) -> dict:
        if self.size < self.seq_len:
            raise RuntimeError(f"Need at least {self.seq_len} steps, have {self.size}")

        # Index in "logical" time (oldest -> newest) so a window never straddles the write pointer.
        oldest = self.ptr if self.size == self.capacity else 0
        starts = torch.randint(0, self.size - self.seq_len + 1, (batch_size,))
        logical = starts[:, None] + torch.arange(self.seq_len)[None, :]  # (B, L)
        idx = (oldest + logical) % self.capacity

        return {k: v[idx] for k, v in self.storage.items()}