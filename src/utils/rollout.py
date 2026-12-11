import torch

def merge_rollouts(rollouts: list[dict]) -> dict:
    """Combine rollouts from several workers: (T, N_i, ...) -> (T, sum N_i, ...)."""
    merged = {k: torch.cat( [r[k] for r in rollouts], dim=1 ) for k in rollouts[0] if k != "last_value"}
    merged["last_value"] = torch.cat( [r["last_value"] for r in rollouts], dim=0 )
    return merged