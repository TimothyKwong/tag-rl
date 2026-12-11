import os
import yaml
from pathlib import Path
from functools import partial
from datetime import datetime
from traceback import print_exc

import torch
import ray

from godot_rl.core.godot_env import GodotEnv

from src.utils.seed import set_seed, set_computations
from src.utils.preprocessing import obs_to_tensors_with_mask
from src.worker import RolloutWorker
from src.trainer import Trainer
from src.rollout_sources import RealRolloutSource, WorldModelRolloutSource
from src.ppo import PPOClip, PPOTrainer
from src.model.baselinePolicy import baselinePolicy
from src.buffer import ReplayBuffer
from src.model.wmPolicy import WorldModel, wmPolicy
from src.plot import plot_training, plot_episodes


def verify_device(device_str: str):
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Config Error: CUDA is not available on this machine.")
    if device_str == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"Config Error: MPS is not available on this machine.")
    if device_str != "cpu" and device_str not in ["cuda", "mps"]:
        raise RuntimeError(f"Config Error: Use 'cpu', 'cuda', or 'mps'.")


if __name__ == "__main__":
    stamp = datetime.now().strftime('%Y%m%d%H%M')
    
    # Unpack configuration
    config_path = "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    run = config["run"]
    mode = run["mode"]
    seed = run["seed"]
    iterations = run["iterations"]
    
    devices = config["devices"]
    env = config["env"]
    ray_cfg = config["ray"]
    rollout = config["rollout"]
    opt_cfg = config["optimizer"]
    ppo_cfg = config["ppo"]
    wm_cfg = config["world_model"]
    buffer_cfg = config["buffer"]
    ckpt_cfg = config["checkpoint"]
    plotting_cfg = config["plotting"]
    logging_cfg = config["logging"]

    opt_class = getattr(torch.optim, opt_cfg["name"])

    # Set up directories for checkpoints and plots
    base_output_dir = Path(run["output_dir"]) / mode
    ckpt_dir = base_output_dir / ckpt_cfg["output_dir"]
    plot_dir = base_output_dir / plotting_cfg["output_dir"]
    log_dir = base_output_dir / logging_cfg["output_dir"]
    
    for d in (ckpt_dir, plot_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    
    # Set random seed, reproducibility, and verify hardware
    set_seed(seed)
    set_computations()
    verify_device(devices["learner"])
    verify_device(devices["workers"])

    # Initialize Ray for parallel rollouts
    os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"
    os.environ["RAY_AUTH_MODE"] = "disabled"
    ray.init(num_cpus=ray_cfg["num_cpus"])

    workers = []
    
    try:
        if mode == "baseline":
            policy = baselinePolicy()
        elif mode == "wm":
            world_model = WorldModel()
            policy = wmPolicy(...)
            wm_opt = opt_class(
                ...,
                lr=wm_cfg["lr"],
                eps=wm_cfg["eps"],
                weight_decay=wm_cfg["weight_decay"],
            )
            buffer = ReplayBuffer(
                size=buffer_cfg["size"],
                max_seq_len=buffer_cfg["max_seq_len"]
            )
        else:
            raise ValueError(f"Unknown run mode: {mode}")

        device = torch.device(devices["learner"])
        policy = policy.to(device)

        # Initialize workers
        max_entities = env["num_agents"] + env["num_obstacles"]
        obs_fn = partial(obs_to_tensors_with_mask, config=config, max_entities=max_entities)
        workers = [
            RolloutWorker.options(num_cpus=rollout["num_cpus_per_worker"]).remote(
                policy,
                obs_fn=obs_fn,
                device=devices["workers"],
                worker_index=i,
                env_path=env["path"],
                show_window=env["show_window"],
                action_repeat=env["action_repeat"],
                speedup=env["speedup"],
                seed=seed + i,
                base_port=env["base_port"],
            )
            for i in range(rollout["num_workers"])
        ]

        # Initialize training
        optimizer = opt_class(
            policy.parameters(),
            lr=opt_cfg["lr"], 
            eps=opt_cfg["eps"], 
            weight_decay=opt_cfg["weight_decay"],
        )
        ppo_clip = PPOClip(
            policy,
            clip_eps=ppo_cfg["clip_eps"], 
            value_coef=ppo_cfg["value_coef"],
            entropy_coef=ppo_cfg["entropy_coef"], 
            normalize_advantages=ppo_cfg["normalize_advantages"],
        )
        ppo_trainer = PPOTrainer(
            policy, 
            optimizer, 
            ppo_clip, 
            device,
            gamma=ppo_cfg["gamma"], 
            gae_lambda=ppo_cfg["gae_lambda"], 
            ppo_epochs=ppo_cfg["ppo_epochs"],
            minibatch_size=ppo_cfg["minibatch_size"], 
            max_grad_norm=ppo_cfg["max_grad_norm"],
            target_kl=ppo_cfg["target_kl"],
        )

        if mode == "baseline":
            source = RealRolloutSource(workers, policy, rollout["num_steps"])
        elif mode == "wm":
            source = WorldModelRolloutSource(
                world_model, 
                wm_opt, 
                policy, 
                buffer, 
                collect_fn, 
                device,
                wm_cfg["wm_steps"],
                wm_cfg["wm_batch_size"],
                wm_cfg["imagine_batch_size"],
                wm_cfg["horizon"],
                wm_cfg["wm_grad_clip"],
                wm_cfg["prefill"],
            )
        else:
            raise ValueError(f"Unknown run mode: {config['run']['mode']}")

        # Load checkpoint
        ckpt_path = ckpt_cfg["resume_from"]
        if ckpt_path:
            if not Path(ckpt_path).exists():
                raise FileNotFoundError(f"Checkpoint file {ckpt_path} does not exist.")
            policy.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["policy"])

        # Start training
        trainer = Trainer(ppo_trainer, source, log_dir, ckpt_dir, ckpt_cfg["every"], stamp)
        results = trainer.train(iterations=run["iterations"])

        # Plot results
        plot_training(results, plot_dir, stamp)
        plot_episodes(results, plot_dir, stamp)

    except Exception as e:
        print_exc()

    finally:
        try:
            ray.get([w.close.remote() for w in workers if workers], timeout=30)
        except Exception as e:
            print(f"Env cleanup failed: {e}")
        ray.shutdown()