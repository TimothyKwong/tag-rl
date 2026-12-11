import torch


def _t(x):
    """float32 tensor from a list or a tensor (a tensor passes through, which keeps ONNX tracing clean)."""
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float32)


def preprocess_obs(agents_state, obstacles_state, map, lidar, config: dict, max_entities: int):
    """
    One agent's observation, as separate arrays -> padded tensors with a mask for a variable number of entities.
    Pure tensor ops, so the same code runs in training, evaluation and inside the exported ONNX model.

    agents_state: (A, F) [ego, other visible agents], obstacles_state: (O, F), map: C*H*W values, lidar: R*K values.
    Returns state (max_entities, F), map (C, H, W), lidar (R, K), role (1,), mask (max_entities,) bool.
    """
    obs_cfg = config["observations"]
    agents = _t(agents_state)
    obstacles = _t(obstacles_state)
    state = torch.cat((agents, obstacles), dim=0)                          # [A + O, F]
    role = agents[0, -2:-1]                                                # (1,)

    if obs_cfg["egocentric"]:
        pass
    if obs_cfg["standardize"]:
        pass

    E, F = state.shape
    padded_state = torch.zeros(max_entities, F)
    padded_state[:E, :F] = state
    mask = torch.zeros(max_entities, dtype=torch.bool)
    mask[:E] = True

    C, H, W = config["camera"]["channels"], config["camera"]["height"], config["camera"]["width"]
    map_2d = _t(map).reshape(C, H, W)
    R, K = config["lidar"]["n_rings"], config["lidar"]["n_rays"]
    lidar_t = _t(lidar).reshape(R, K)

    return padded_state, map_2d, lidar_t, role, mask


def obs_to_tensors_with_mask(obs: dict, config: dict, max_entities: int):
    """
    Use this function during training, evaluation and demo: Godot dict -> padded tensors + mask.
    """
    return preprocess_obs(obs["agents_state"], obs["obstacles_state"], obs["map"], obs["lidar"], config, max_entities)
