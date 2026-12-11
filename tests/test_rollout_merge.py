import torch

from src.utils.rollout import merge_rollouts


def test_merge_rollouts():
    # Simulate rollout from Worker 0: T=5, N_0=2
    r0 = {
        "actions": torch.zeros(5, 2, 1),
        "last_value": torch.zeros(2, 1)
    }
    # Simulate rollout from Worker 1: T=5, N_1=3
    r1 = {
        "actions": torch.ones(5, 3, 1),
        "last_value": torch.ones(3, 1)
    }
    
    merged = merge_rollouts([r0, r1])
    
    assert merged["actions"].shape == (5, 5, 1) # T=5, total N=5
    assert merged["last_value"].shape == (5, 1) # total N=5
    assert torch.all(merged["actions"][:, :2, :] == 0)
    assert torch.all(merged["actions"][:, 2:, :] == 1)

