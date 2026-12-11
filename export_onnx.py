"""
Export the checkpoint as an ONNX model plus its web config, named after the model:

    python export_onnx.py --checkpoint runs/baseline/checkpoints/final_*.pt --output-dir game/models

The .json holds each input's dims (-1 = dynamic axis) and the memory size. The web build reads it
to shape the tensors, the same way PolicyRunner.cs reads them from the model's InputMetadata.
"""
import argparse
import json
import yaml
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx

from src.utils.preprocessing import preprocess_obs
from src.model.baselinePolicy import baselinePolicy
from src.model.wmPolicy import WorldModel, wmPolicy


# File name (without extension) for each mode
MODEL_NAMES = {"baseline": "baselinePolicy", "wm": "wmPolicy"}


class BaselineOnnx(nn.Module):
    stateful = False
    input_names = ["agents_state", "obstacles_state", "map", "lidar"]
    output_names = ["logits", "action"]

    def __init__(self, policy: nn.Module, cfg: dict, max_entities: int):
        super().__init__()
        self.policy, self.cfg, self.max_entities = policy, cfg, max_entities

    def forward(self, agents_state, obstacles_state, map, lidar):
        inputs = preprocess_obs(agents_state, obstacles_state, map, lidar, self.cfg, self.max_entities)
        logits, *_ = self.policy(*(t[None] for t in inputs))
        return logits[0], logits[0].argmax(dim=-1)


class WmOnnx(nn.Module):
    stateful = True
    input_names = ["agents_state", "obstacles_state", "map", "lidar", "memory"]
    output_names = ["logits", "action", "next_memory"]

    def __init__(self, policy: nn.Module, cfg: dict, max_entities: int):
        super().__init__()
        self.policy, self.cfg, self.max_entities = policy, cfg, max_entities
        self.d_memory = policy.encoder.d_memory

    def forward(self, agents_state, obstacles_state, map, lidar, memory):
        inputs = preprocess_obs(agents_state, obstacles_state, map, lidar, self.cfg, self.max_entities)
        prev_action = memory[:1].round().long()
        mem_h, mem_c = memory[None, 1:1 + self.d_memory], memory[None, 1 + self.d_memory:]
        logits, _, mem_h, mem_c = self.policy(*(t[None] for t in inputs), prev_action, mem_h, mem_c)
        action = logits[0].argmax(dim=-1)
        next_memory = torch.cat([action[None].to(mem_h.dtype), mem_h[0], mem_c[0]])
        return logits[0], action, next_memory


def build_policy(mode: str, cfg: dict) -> nn.Module:
    env, lidar = cfg["env"], cfg["lidar"]
    max_entities = env["num_agents"] + env["num_obstacles"]
    if mode == "baseline":
        return baselinePolicy(
            max_entities=max_entities, 
            feature_dim=cfg["agents"]["feature_dim"], 
            num_actions=env["num_actions"]
        )
    if mode == "wm":
        world_model = WorldModel(
            max_entities=max_entities,
            d_feature=cfg["agents"]["feature_dim"],
            d_actions=env["num_actions"],
            lidar_shape=(lidar["n_rings"], lidar["n_rays"]),
        )
        return wmPolicy(d_actions=env["num_actions"], world_model=world_model)
    raise ValueError(f"Unknown mode: {mode!r} (expected 'baseline' or 'wm')")


def make_inputs(n_agents: int, wrapper: nn.Module, cfg: dict, n_obstacles: int = None):
    env, cam, lidar = cfg["env"], cfg["camera"], cfg["lidar"]
    feature_dim = cfg["agents"]["feature_dim"]
    if n_obstacles is None:
        n_obstacles = env["num_obstacles"]

    def rows(n):
        r = torch.randn(n, feature_dim)
        theta = torch.rand(n) * (2 * torch.pi)
        r[:, 9], r[:, 10] = theta.sin(), theta.cos()
        r[:, feature_dim - 2] = torch.randint(0, 2, (1,)).float()
        return r

    inputs = (rows(n_agents), rows(n_obstacles),
              torch.rand(cam["channels"], cam["height"], cam["width"]),
              torch.rand(lidar["n_rings"], lidar["n_rays"]))

    if wrapper.stateful:
        inputs += (torch.cat([torch.randint(0, env["num_actions"], (1,)).float(),
                              0.5 * torch.randn(2 * wrapper.d_memory)]),)

    return inputs


def verify(path: str, wrapper: nn.Module, cfg: dict):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    full = cfg["env"]["num_obstacles"]
    # opponent visible / not visible, and all / fewer obstacles placed:
    # checks that the agent and obstacle axes are really dynamic
    for n_agents, n_obstacles in ((2, full), (1, full), (2, max(1, full - 2))):
        inputs = make_inputs(n_agents, wrapper, cfg, n_obstacles)
        for _ in range(2 if wrapper.stateful else 1):    # second step runs on the memory the first one returned
            with torch.no_grad():
                ref = wrapper(*inputs)
            out = sess.run(None, {n: t.numpy() for n, t in zip(wrapper.input_names, inputs)})
            np.testing.assert_allclose(ref[0].numpy(), out[0], rtol=1e-4, atol=1e-5)
            assert int(ref[1]) == int(out[1]), "greedy actions differ"
            if wrapper.stateful:
                np.testing.assert_allclose(ref[2].numpy(), out[2], rtol=1e-4, atol=1e-5)
                inputs = (*inputs[:4], ref[2])

    print(f"Verified against onnxruntime: {path}")


def write_config(onnx_path: Path) -> Path:
    """Writes <name>.json next to the model: input dims (-1 = dynamic) and memory size."""
    model = onnx.load(str(onnx_path))
    dims = {i.name: [d.dim_value if d.dim_value > 0 else -1 for d in i.type.tensor_type.shape.dim]
            for i in model.graph.input}
    cfg = {
        "dims": {k: v for k, v in dims.items() if k != "memory"},
        "memory_dim": dims["memory"][0] if "memory" in dims else 0,
    }
    json_path = onnx_path.with_suffix(".json")
    json_path.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote config: {json_path} -> {cfg}")
    return json_path


def export_onnx(policy: nn.Module, mode: str, cfg: dict, path: str, opset=None, check: bool = True):
    env = cfg["env"]
    wrapper = (WmOnnx if mode == "wm" else BaselineOnnx)(
        policy.cpu().eval(), cfg, env["num_agents"] + env["num_obstacles"]).eval()
    kwargs = {}
    if opset is not None:
        kwargs["opset_version"] = opset
    torch.onnx.export(
        wrapper,
        make_inputs(2, wrapper, cfg),    # 2 agents: a size-1 example gets specialised by the exporter
        path,
        input_names=wrapper.input_names,
        output_names=wrapper.output_names,
        dynamic_axes={
            "agents_state": {0: "n_agents"},
            "obstacles_state": {0: "n_obstacles"},    # fewer obstacles can be placed than num_obstacles
        },
        **kwargs,
    )
    onnx.save_model(onnx.load(path), path, save_as_external_data=False)
    Path(path + ".data").unlink(missing_ok=True)
    if check:
        verify(path, wrapper, cfg)
    write_config(Path(path))


def main():
    parser = argparse.ArgumentParser(description="Export a trained policy checkpoint to ONNX (+ web config).")
    parser.add_argument("--checkpoint", type=str, help="path to the trained checkpoint (.pt)")
    parser.add_argument("--mode", type=str, choices=["baseline", "wm"], default=None,
                        help="model type; defaults to run.mode in the config")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="folder for <name>.onnx and <name>.json, e.g. the Godot project's models/ folder")
    parser.add_argument("--opset", type=int, default=None, help="default: the exporter's own default")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    mode = args.mode or cfg["run"]["mode"]

    policy = build_policy(mode, cfg)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["policy"]
    policy.load_state_dict(state)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = str(out_dir / f"{MODEL_NAMES[mode]}.onnx")
    
    export_onnx(policy, mode, cfg, path, opset=args.opset, check=not args.no_verify)


if __name__ == "__main__":
    main()