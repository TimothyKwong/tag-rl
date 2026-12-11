"""
Evaluation: the policy (always argmax) plays N matches against each opponent in the pool.

Usage:
    python evaluate.py
    python evaluate.py \
    --config config.yaml \
    --players baseline:runs/baseline/checkpoints/*.pt wm:runs/wm/checkpoints/*.pt \
    --log runs/*/logs/evaluation_history_*.jsonl

"""

import os
import argparse
import json
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from godot_rl.core.godot_env import GodotEnv

from src.utils.seed import set_seed, set_computations
from src.utils.preprocessing import obs_to_tensors_with_mask
from src.model.baselinePolicy import baselinePolicy
from src.utils.rating import summarize, payoff


SCRIPTED = ("stationary", "random")


def verify_device(device_str: str):
    if device_str not in ("cpu", "cuda", "mps"):
        raise RuntimeError("Config Error: Use 'cpu', 'cuda', or 'mps'.")
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config Error: CUDA is not available on this machine.")
    if device_str == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Config Error: MPS is not available on this machine.")


def build_policy(kind):
    if kind == "baseline":
        return baselinePolicy()
    if kind == "wm":
        # wmPolicy.forward must accept the same call as baselinePolicy,
        # forward(state, map, lidar, role, mask) -> (logits, value, ...), to be usable here.
        from src.model.wmPolicy import wmPolicy
        return wmPolicy()
    raise ValueError(f"Unknown policy type '{kind}' (use 'baseline' or 'wm').")


def parse_spec(s):
    """'stationary' | 'random' -> (name, None);  'type:path.pt' -> (type, path)"""
    if s in SCRIPTED:
        return s, None
    kind, _, path = s.partition(":")
    if not path:
        raise ValueError(f"Cannot read '{s}': use stationary, random or type:path.pt")
    return kind, path


def load_policy(key, device, cache):
    """key = (type, path). Each checkpoint is loaded once, even if it appears several times."""
    if key not in cache:
        kind, path = key
        policy = build_policy(kind)
        ckpt = torch.load(path, map_location=device, weights_only=True)
        policy.load_state_dict(ckpt["policy"])
        cache[key] = (policy.to(device).eval(), int(ckpt.get("iteration", 0)))
    return cache[key]


def make_names(keys, cache):
    """'baseline', 'wm'. If one type has several different checkpoints: 'baseline_it500', ..."""
    paths = {}
    for kind, path in keys:
        paths.setdefault(kind, set()).add(path)
    names = {k: (k[0] if len(paths[k[0]]) == 1 else f"{k[0]}_it{cache[k][1]}") for k in keys}
    if len(set(names.values())) != len(set(keys)):
        raise ValueError(f"Two different checkpoints got the same name: {sorted(names.values())}")
    return names


def save_summary(log_path):
    log_path = Path(log_path)
    recs = [json.loads(l) for l in open(log_path) if l.strip()]
    m, names = payoff(recs)
    out = {"matches": len(recs), "table": summarize(recs), "payoff_players": names,
           "payoff": [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in m]}
    tmp = log_path.with_name(f"{log_path.stem}_summary.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(log_path.with_name(f"{log_path.stem}_summary.json"))


@torch.no_grad()
def evaluate(policy, obs_fn, env, device, name, opp_name, opponent, opp_policy=None,
             episodes=500, noop=0, iteration=0, log=None, trace=None):
    """
    The evaluated policy controls slot 0 (its role is whatever Godot assigns that episode),
    the opponent controls slot 1: a scripted one ("stationary" / "random") or opp_policy.
    Returns the list of match records.
    """
    role_fn = lambda o: int(o["agents_state"][0][-2])
    ego_xz = lambda o: np.array(o["agents_state"][0], dtype=float)[[0, 2]]

    def init_dist(obs):  # XZ distance between the two agents at episode start
        a, b = (ego_xz(o) for o in obs[:2])
        return float(np.linalg.norm(a - b))

    def forward(pol, obs_list):
        inputs = [torch.stack(ts).to(device) for ts in zip(*[obs_fn(o) for o in obs_list])]
        logits, values = pol(*inputs)[:2]
        return logits, values.squeeze(-1)

    # One env.reset() per episode, so there is no extra reset between opponents.
    obs, _ = env.reset()
    role, d0, ret, steps = role_fn(obs[0]), init_dist(obs), 0.0, 0
    recs = []
    tr = {k: [] for k in ("pos0", "pos1", "val0", "val1", "rew0", "rew1")}   # one entry per decision

    while len(recs) < episodes:
        tr["pos0"].append(ego_xz(obs[0]))
        tr["pos1"].append(ego_xz(obs[1]))

        logits0, v0 = forward(policy, obs[:1])
        a0, v1 = logits0[0].argmax(-1), None
        if opponent == "stationary":
            a1 = noop
        elif opponent == "random":
            a1 = torch.randint(0, logits0.shape[-1], ())
        else:
            logits1, v1 = forward(opp_policy, obs[1:])
            a1 = logits1[0].argmax(-1)
        tr["val0"].append(float(v0[0]))
        tr["val1"].append(None if v1 is None else float(v1[0]))

        obs, rewards, terminated, truncated, _ = env.step([[int(a0), int(a1)]])
        ret += float(rewards[0])
        steps += 1
        tr["rew0"].append(float(rewards[0]))
        tr["rew1"].append(float(rewards[1]))

        if np.any(terminated) or np.any(truncated):
            caught = bool(np.any(terminated))
            rec = {"iteration": iteration, "player": name, "opponent": opp_name, "role": role,
                   "len": steps, "caught": caught, "ret": ret, "init_dist": d0}
            recs.append(rec)
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if trace:
                trace.write(json.dumps({
                    "player": name, "opponent": opp_name, "role": role, "caught": caught, "len": steps,
                    "pos0": np.round(tr["pos0"], 2).tolist(), "pos1": np.round(tr["pos1"], 2).tolist(),
                    "val0": np.round(tr["val0"], 3).tolist(),
                    "val1": None if opponent else np.round(tr["val1"], 3).tolist(),   # scripted opponents have no critic
                    "rew0": np.round(tr["rew0"], 4).tolist(), "rew1": np.round(tr["rew1"], 4).tolist(),
                }) + "\n")
                trace.flush()
            for v in tr.values():
                v.clear()
            if len(recs) < episodes:  # the next evaluate() call starts with its own reset
                obs, _ = env.reset()
                role, d0, ret, steps = role_fn(obs[0]), init_dist(obs), 0.0, 0

    for row in summarize(recs):
        print(f"  {row['player']} vs {row['opponent']:>12} | {row['role']}: n={row['n']} "
              f"success={row['success']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}] "
              f"len mean={row['mean_len']:.0f} median={row['median_len']:.0f}")
    return recs


def run(config, players, opponents, log_path):
    env_cfg, ev = config["env"], config["evaluation"]
    device = config["evaluation"]["device"]
    verify_device(device)
    set_seed(ev["seed"])
    set_computations()

    # Load every checkpoint first, so a bad path fails before Godot is launched.
    p_specs = [parse_spec(s) for s in players]
    o_specs = [parse_spec(s) for s in opponents]
    if any(path is None for _, path in p_specs):
        raise ValueError("Players must be checkpoints (type:path.pt).")
    cache = {}
    keys = list(dict.fromkeys(k for k in p_specs + o_specs if k[1] is not None))
    for k in keys:
        load_policy(k, device, cache)
    names = make_names(keys, cache)

    max_entities = env_cfg["num_agents"] + env_cfg["num_obstacles"]
    obs_fn = partial(obs_to_tensors_with_mask, config=config, max_entities=max_entities)

    env = GodotEnv(
        env_path=env_cfg["path"],
        port=ev["port"],
        show_window=ev["show_window"],
        seed=ev["seed"],
        action_repeat=env_cfg["action_repeat"],
        speedup=ev["speedup"],
    )

    try:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path = log_path.with_name("evaluation_trace_" + log_path.name.removeprefix("evaluation_history_"))
        with open(log_path, "a") as log, open(trace_path, "a") as trace:
            for pk in p_specs:
                policy, iteration = cache[pk]
                for ok in o_specs:
                    if ok[1] is None:   # scripted
                        scripted, opp_policy, opp_name = ok[0], None, ok[0]
                    else:
                        scripted, opp_policy, opp_name = None, cache[ok][0], names[ok]
                    n = ev.get("scripted_episodes", ev["episodes"]) if scripted else ev["episodes"]
                    evaluate(policy, obs_fn, env, device, names[pk], opp_name, scripted, opp_policy,
                             episodes=n, noop=ev["noop_action"], iteration=iteration, log=log, trace=trace)
        save_summary(log_path)
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--players", nargs="+", default=None)
    ap.add_argument("--opponents", nargs="+", default=None)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    with open(a.config) as f:
        config = yaml.safe_load(f)

    rn = config["run"]
    ev = config["evaluation"]
    players = a.players or ev["players"]
    opponents = a.opponents or ev["opponents"]
    log_dir = Path(rn["output_dir"]) / ev["mode"] / ev["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = a.log or f"{log_dir}/evaluation_history_{datetime.now().strftime('%Y%m%d%H%M')}.jsonl"
    
    run(config, players, opponents, log_path)