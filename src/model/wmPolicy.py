"""
World model + policy.

One observation per agent:
    states  (B, E, 13)    entities, ego at index 0
    maps    (B, 3, H, W)
    lidars  (B, 16, 48)
    role    (B, 1)        0 = chaser, 1 = runner
    masks   (B, E)        1 = real state, 0 = padding

Flow:
    masked state MLP + map CNN + lidar CNN + role -> fusion MLP          = embed e_t  (as baselinePolicy)
    core(e_t, own previous action)                                        = latent h_t  (the memory)
    policy and critic read h_t (role FiLM)
    transition(h_t, own action, opponent action) -> reward, terminal, predicted e_{t+1}
    state / lidar / map heads decode h_t                                  (training only)
Imagination feeds the predicted e_{t+1} back into the same core.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.cnn import simpleCNN, simpleDecoder
from src.model.film import FiLM
from src.model.memory import simpleLSTM
from src.model.heads import DiscretePolicyHead, CriticHead


def _zero_where(flag, s):
    """Zero the rows of a memory tensor where flag (B,) is True."""
    return s.masked_fill(flag.view([-1] + [1] * (s.dim() - 1)), 0.0)


class WorldModel(nn.Module):
    def __init__(
        self,
        max_entities: int = 8,
        d_feature: int = 13,
        d_actions: int = 16,
        lidar_shape: tuple = (16, 48),          # (rings, rays)
        map_target_size: int = 12,              # the map head predicts a downsampled map
        d_state: int = 32,
        d_cnn: int = 32,
        d_lidar: int = 32,
        d_memory: int = 32,
        memory_type: str = "lstm",              # "lstm"
        d_transition: int = 32,
        burn_in: int = 8,                       # steps skipped before imagination may start
        overshoot: int = 8,                     # open-loop steps trained in loss()
        act_layer: type = nn.GELU,
        loss_scales: Optional[dict] = None,
    ):
        super().__init__()
        self.max_entities = max_entities
        self.d_feature = d_feature
        self.lidar_shape = lidar_shape
        self.map_target_size = map_target_size
        self.d_memory = d_memory
        self.burn_in = burn_in
        self.overshoot = overshoot
        self.scales = {"reward": 10.0, "terminal": 1.0, "state": 1.0, "lidar": 1.0,
                       "map": 1.0, "dyn": 0.5, "rep": 0.1, **(loss_scales or {})}
        self.last_losses = {}

        # Action embeddings (Ref docs/action_spaces.md)
        table = torch.tensor([[(a >> s) & 1 for s in (3, 2, 1, 0)] for a in range(d_actions)], dtype=torch.float32)
        self.register_buffer("action_table", table)        # (16, 4), columns L, R, U, D
        d_action = 4
        self.no_action = 0

        # ---- Encoders
        gn_layer = lambda c: nn.GroupNorm(4, c)
        self.map_cnn = simpleCNN(
            d_cnn,
            norm_layer=gn_layer,
            act_layer=act_layer,
            pool=4
        )
        self.lidar_cnn = simpleCNN(
            d_lidar,
            in_channels=lidar_shape[0],
            conv_layer=nn.Conv1d,
            norm_layer=gn_layer,
            act_layer=act_layer,
            pool=8,
            padding_mode='circular'
        )
        d_state_in = max_entities * (d_feature + 1) # +1 for mask
        self.state_mlp = nn.Sequential(
            nn.Linear(d_state_in, d_state), 
            nn.LayerNorm(d_state),
            act_layer(),
        )
        role_dim = 1
        self.fusion_mlp = nn.Sequential(
            nn.Linear(d_state + d_cnn + d_lidar + role_dim, d_memory),
            nn.LayerNorm(d_memory),
            act_layer(),
        )

        # ---- Memory
        self.core_in_norm = nn.LayerNorm(d_memory + d_action)
        if memory_type == "lstm":
            self.core = simpleLSTM(d_memory + d_action, d_memory)
        else:
            raise ValueError(f"Unknown memory type: {memory_type}")

        # ---- Transition heads: next embed, reward, terminal
        self.transition = nn.Sequential(
            nn.Linear(d_memory + 2 * d_action, d_transition),
            nn.LayerNorm(d_transition),
            act_layer(),
        )
        self.prior_head = nn.Linear(d_transition, d_memory)
        self.reward_head = nn.Linear(d_transition, 1)
        self.terminal_head = nn.Linear(d_transition, 1)

        # ---- Observation heads (not used for acting or imagination)
        self.state_head = nn.Linear(d_memory, max_entities * d_feature)    # no mask channel to predict
        self.lidar_head = simpleDecoder(
            lidar_shape[0], d_memory, out_size=lidar_shape[1], conv_layer=nn.Conv1d,
            norm_layer=gn_layer, act_layer=act_layer, n_up=3, padding_mode='circular',
            channel_stages=[12, 24, 32],
        ) # 48 = 6 * 2^3
        self.map_head = simpleDecoder(
            3, d_memory, out_size=map_target_size, norm_layer=gn_layer, act_layer=act_layer, 
            n_up=2, channel_stages=[12, 24, 32],
        )

        self._init_weights()

    def _init_weights(self):
        # as baselinePolicy: orthogonal (sqrt 2) on every Linear, zero bias
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)

        # memory: orthogonal weights, zero biases
        for name, p in self.core.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
            elif p.dim() >= 2:
                nn.init.orthogonal_(p, gain=1.0)

        # output layers: no activation after them, so gain 1 instead of sqrt 2
        for layer in (self.prior_head, self.state_head):
            nn.init.orthogonal_(layer.weight, gain=1.0)

        nn.init.zeros_(self.reward_head.weight)
        nn.init.zeros_(self.reward_head.bias)
        nn.init.zeros_(self.terminal_head.weight)
        nn.init.constant_(self.terminal_head.bias, -5.0)  

    # ---- single-step pieces -------------------------------------------------
    def encode(self, states, maps, lidars, role, masks):
        if masks is None:
            masks = states.new_ones(states.shape[:2])
        mask = masks.float().unsqueeze(-1)                                    # (B, E, 1)
        state_flat = torch.cat([states * mask, mask], dim=-1).flatten(1)       # (B, E * (13 + 1))
        features = [self.state_mlp(state_flat), self.map_cnn(maps), self.lidar_cnn(lidars),
                    role.reshape(-1, 1).float()]
        return self.fusion_mlp(torch.cat(features, dim=-1))                    # (B, d_memory)

    def core_step(self, embed, prev_action, mem_h, mem_c):
        x = self.core_in_norm(torch.cat([embed, self.action_table[prev_action]], dim=-1))
        h, mem_h, mem_c = self.core(x, mem_h, mem_c)
        return h, mem_h, mem_c

    def forward(self, states, maps, lidars, role, masks, prev_action, mem_h, mem_c):
        """One real step: observation + memory -> latent, new memory."""
        return self.core_step(self.encode(states, maps, lidars, role, masks), prev_action, mem_h, mem_c)

    def transition_features(self, latent, action, opp_action):
        return self.transition(
            torch.cat([latent, self.action_table[action], self.action_table[opp_action]], dim=-1)
        )

    def reward_terminal(self, trans):
        return self.reward_head(trans).squeeze(-1), self.terminal_head(trans).squeeze(-1)

    def decode(self, latent):
        N = latent.shape[0]
        return (
            self.state_head(latent).view(N, self.max_entities, self.d_feature),
            self.lidar_head(latent),        # (N, rings, rays)
            self.map_head(latent),          # (N, 3, map_target_size, map_target_size)
        )

    # ---- sequences ------------------------------------------------------------
    def _prepare(self, batch):
        device = self.reward_head.weight.device
        b = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        T, B = b["states"].shape[:2]
        if B % 2 != 0:
            raise ValueError("Batch size must be even (two agents per env).")

        d = {
            "states": b["states"].float(),
            "maps": b["maps"].float(),
            "lidars": b["lidars"].float(),
            "role": b["role" if "role" in b else "roles"].reshape(T, B, 1).float(),
            "masks": b["masks"].reshape(T, B, -1).float(),
            "actions": b["actions"].reshape(T, B).long(),
            "is_first": b["is_first"].reshape(T, B).bool(),
        }
        if (d["role"][:, 0::2] == d["role"][:, 1::2]).any() or \
           (d["is_first"][:, 0::2] != d["is_first"][:, 1::2]).any():
            raise ValueError("Columns 2k and 2k+1 must be the two agents of the same env.")
        d["opp_actions"] = d["actions"][:, torch.arange(B, device=device) ^ 1]
        return d, b

    def _unroll(self, d):
        T, B = d["actions"].shape
        device = d["actions"].device
        embeds = self.encode(
            d["states"].flatten(0, 1), d["maps"].flatten(0, 1), d["lidars"].flatten(0, 1),
            d["role"].flatten(0, 1), d["masks"].flatten(0, 1),
        ).view(T, B, -1)

        mem_h, mem_c = self.core.initial_state(B, device)
        no_action = torch.full((B,), self.no_action, device=device, dtype=torch.long)
        keys = ("h", "mem_h", "mem_c", "reward", "terminal", "prior_embed", "prior_h")
        out = {k: [] for k in keys}

        for t in range(T):
            first = d["is_first"][t]
            mem_h, mem_c = _zero_where(first, mem_h), _zero_where(first, mem_c)
            prev = torch.where(first, no_action, d["actions"][t - 1]) if t > 0 else no_action

            if t > 0:   # one-step prior: same memory, predicted embed instead of the real one
                out["prior_embed"].append(next_embed)
                out["prior_h"].append(self.core_step(next_embed, prev, mem_h, mem_c)[0])

            h, mem_h, mem_c = self.core_step(embeds[t], prev, mem_h, mem_c)
            trans = self.transition_features(h, d["actions"][t], d["opp_actions"][t])
            next_embed = self.prior_head(trans)
            reward, terminal = self.reward_terminal(trans)

            for k, v in zip(keys[:5], (h, mem_h, mem_c, reward, terminal)):
                out[k].append(v)

        out = {k: torch.stack(v) for k, v in out.items()}
        out["embed"] = embeds
        return out

    def _obs_error(self, latent, state, mask, lidar, small_map):
        """Per-sample error (N,) of decoding `latent` against one observation."""
        p_state, p_lidar, p_map = self.decode(latent)
        m = mask.unsqueeze(-1)
        state_err = ((p_state - state) ** 2 * m).sum((1, 2)) / (m.sum((1, 2)) * state.shape[-1]).clamp(min=1.0)
        lidar_err = ((p_lidar - lidar) ** 2).mean((1, 2))
        map_err = ((p_map - small_map) ** 2).mean((1, 2, 3))
        s = self.scales
        return s["state"] * state_err + s["lidar"] * lidar_err + s["map"] * map_err

    def loss(self, batch: dict) -> torch.Tensor:
        d, b = self._prepare(batch)
        out = self._unroll(d)
        T, B = d["actions"].shape
        rewards = b["rewards"].reshape(T, B).float()
        terminated = b["terminated" if "terminated" in b else "dones"].reshape(T, B).float()
        small_maps = F.adaptive_avg_pool2d(d["maps"].flatten(0, 1), self.map_target_size)
        small_maps = small_maps.view(T, B, *small_maps.shape[1:])
        obs = (d["states"], d["masks"], d["lidars"], small_maps)
        s = self.scales

        reward_loss = F.mse_loss(out["reward"], rewards)
        terminal_loss = F.binary_cross_entropy_with_logits(out["terminal"], terminated)

        # reconstruction from the latent that has seen the observation
        recon_loss = self._obs_error(out["h"].flatten(0, 1), *(x.flatten(0, 1) for x in obs)).mean()

        # one-step prediction, not across episode boundaries
        valid = (~d["is_first"][1:]).float()
        n_valid = valid.sum().clamp(min=1.0)
        pred_err = self._obs_error(out["prior_h"].flatten(0, 1), *(x[1:].flatten(0, 1) for x in obs))
        pred_loss = (pred_err * valid.flatten()).sum() / n_valid
        target = out["embed"][1:]
        dyn_loss = (((out["prior_embed"] - target.detach()) ** 2).mean(-1) * valid).sum() / n_valid
        rep_loss = (((out["prior_embed"].detach() - target) ** 2).mean(-1) * valid).sum() / n_valid

        # multi-step open loop from the middle of the sequence, as imagination runs it
        t0 = T // 2
        h, mem_h, mem_c = out["h"][t0], out["mem_h"][t0], out["mem_c"][t0]
        alive = torch.ones(B, device=h.device)
        open_sum, open_count = h.new_zeros(()), h.new_zeros(())
        for t in range(t0 + 1, min(t0 + 1 + self.overshoot, T)):
            alive = alive * (~d["is_first"][t]).float()
            a_prev = d["actions"][t - 1]
            trans = self.transition_features(h, a_prev, d["opp_actions"][t - 1])
            h, mem_h, mem_c = self.core_step(self.prior_head(trans), a_prev, mem_h, mem_c)
            reward, terminal = self.reward_terminal(
                self.transition_features(h, d["actions"][t], d["opp_actions"][t])
            )
            err = (
                self._obs_error(h, *(x[t] for x in obs))
                + s["reward"] * (reward - rewards[t]) ** 2
                + s["terminal"] * F.binary_cross_entropy_with_logits(terminal, terminated[t], reduction="none")
            )
            open_sum = open_sum + (err * alive).sum()
            open_count = open_count + alive.sum()
        open_loss = open_sum / open_count.clamp(min=1.0)

        total = (
            s["reward"] * reward_loss + s["terminal"] * terminal_loss
            + recon_loss + pred_loss + open_loss
            + s["dyn"] * dyn_loss + s["rep"] * rep_loss
        )
        self.last_losses = {
            "wm_total": total.item(), "wm_reward": reward_loss.item(), "wm_terminal": terminal_loss.item(),
            "wm_recon": recon_loss.item(), "wm_pred": pred_loss.item(), "wm_open": open_loss.item(),
            "wm_dyn": dyn_loss.item(),
        }
        return total

    @torch.no_grad()
    def imagine(self, policy_model, batch: dict, horizon: int) -> dict:
        """
        Start from every real latent after burn_in and roll `horizon` decisions with no observations.
        Both agents of a pair act with the same policy, each from its own latent.

        Returns (horizon, N, ...) with N = (T - burn_in) * B, plus last_value (N,).
        "states" holds the LATENTS; "maps", "lidars" and "masks" are placeholders so that the PPO
        code can index them. wmPolicy.forward recognises the 2D latent.
        """
        d, _ = self._prepare(batch)
        out = self._unroll(d)
        start = min(self.burn_in, d["actions"].shape[0] - 1)

        # row-major flatten keeps the two agents of a pair next to each other
        h0, mem_h0, mem_c0 = (out[k][start:].flatten(0, 1) for k in ("h", "mem_h", "mem_c"))
        role = d["role"][start:].flatten(0, 1)
        N = h0.shape[0]
        partner = torch.arange(N, device=h0.device) ^ 1

        h, mem_h, mem_c = h0, mem_h0, mem_c0
        steps = {k: [] for k in ("states", "actions", "log_probs", "values", "rewards", "dones")}
        for _ in range(horizon):
            logits, value = policy_model.heads(h, role)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()

            trans = self.transition_features(h, action, action[partner])
            reward, terminal = self.reward_terminal(trans)
            p_end = torch.sigmoid(terminal)
            p_end = 0.5 * (p_end + p_end[partner])
            done = torch.bernoulli(p_end[0::2]).repeat_interleave(2)    # the pair ends together

            for k, v in zip(steps, (h, action, dist.log_prob(action), value.squeeze(-1), reward, done)):
                steps[k].append(v)

            h, mem_h, mem_c = self.core_step(self.prior_head(trans), action, mem_h, mem_c)

            # a finished pair restarts from its real starting latent, like an auto-reset env
            end = done.bool()
            h = torch.where(end[:, None], h0, h)
            mem_h = torch.where(end.view([-1] + [1] * (mem_h.dim() - 1)), mem_h0, mem_h)
            mem_c = torch.where(end.view([-1] + [1] * (mem_c.dim() - 1)), mem_c0, mem_c)

        rollout = {k: torch.stack(v) for k, v in steps.items()}
        rollout["last_value"] = policy_model.heads(h, role)[1].squeeze(-1)
        rollout["role"] = role.unsqueeze(0).repeat(horizon, 1, 1)
        for k in ("maps", "lidars", "masks"):
            rollout[k] = h.new_zeros(horizon, N, 1)
        return rollout


class wmPolicy(nn.Module):
    def __init__(
        self,
        d_actions: int = 16,
        memory_type: str = "lstm",
        d_memory: int = 32,
        film_dim: int = 16,
        with_film: bool = True,
        act_layer: type = nn.GELU,
        world_model: Optional[WorldModel] = None,
    ):
        super().__init__()
        if world_model is None:
            world_model = WorldModel(
                d_memory=d_memory,
                d_actions=d_actions,
                memory_type=memory_type,
                act_layer=act_layer,
            )
        self.encoder = world_model
        d_memory = world_model.d_memory

        self.film = FiLM(1, d_memory, film_dim, act_layer) if with_film else None
        
        self.policy_head = DiscretePolicyHead(d_memory, d_actions)
        self.critic_head = CriticHead(d_memory)

        self._memory = None
        self._pending = None

        # Weight initialization
        nn.init.orthogonal_(self.policy_head.fc_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.fc_head.bias)
        nn.init.orthogonal_(self.critic_head.fc_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.fc_head.bias)
        if self.film is not None:
            self.film.zero_init()    

    def policy_parameters(self):
        """For the PPO optimizer. The world model has its own optimizer (self.encoder.parameters())."""
        modules = [self.policy_head, self.critic_head] + ([self.film] if self.film is not None else [])
        return [p for m in modules for p in m.parameters()]

    def heads(self, latent, role):
        role = role.reshape(-1, 1).float()
        if self.film is not None:
            latent = self.film(latent, role)
        return self.policy_head(latent), self.critic_head(latent)

    # ---- acting memory --------------------------------------------------------
    def initial_memory(self, batch_size: int, device):
        prev_action = torch.full((batch_size,), self.encoder.no_action, device=device, dtype=torch.long)
        return (prev_action, *self.encoder.core.initial_state(batch_size, device))

    def reset(self):
        self._memory = None
        self._pending = None

    def advance(self, actions):
        mem_h, mem_c = self._pending
        self._memory = (actions.reshape(-1).long().to(mem_h.device), mem_h, mem_c)

    def forward(self, states, maps, lidars, role, masks, prev_action=None, mem_h=None, mem_c=None):
        """
        (states, maps, lidars, role, masks)                      -> logits, value          PPO / worker / eval
        (states, maps, lidars, role, masks, prev_action, mem_h, mem_c) -> logits, value, mem_h, mem_c  ONNX
        A 2D `states` is an imagined latent (PPO update); only the heads run.
        """
        if states.dim() == 2:
            return self.heads(states, role)

        if masks is None:
            masks = states.new_ones(states.shape[:2])
        explicit = mem_h is not None
        if not explicit:
            if self._memory is None:
                self._memory = self.initial_memory(states.shape[0], states.device)
            prev_action, mem_h, mem_c = self._memory

        role = role.reshape(-1, 1).float()
        latent, mem_h, mem_c = self.encoder(states, maps, lidars, role, masks.float(), prev_action, mem_h, mem_c)
        logits, value = self.heads(latent, role)

        if explicit:
            return logits, value, mem_h, mem_c
        self._pending = (mem_h.detach(), mem_c.detach())
        return logits, value


if __name__ == "__main__":
    # python3 -m src.model.wmPolicy

    B, T, E = 2, 64, 8
    policy = wmPolicy()

    states = torch.randn(B, E, 13)
    maps = torch.rand(B, 3, 96, 96)
    lidars = torch.rand(B, 16, 48)
    role = torch.tensor([[0.0], [1.0]])
    masks = torch.ones(B, E)

    # acting
    logits, value = policy(states, maps, lidars, role, masks)
    policy.advance(logits.argmax(-1))
    print("  Policy Logits shape:", logits.shape)
    print("  State Values shape:", value.shape)

    # world model loss and imagination
    is_first = torch.zeros(T, B, dtype=torch.bool)
    is_first[0] = True
    batch = {
        "states": torch.randn(T, B, E, 13),
        "maps": torch.rand(T, B, 3, 96, 96),
        "lidars": torch.rand(T, B, 16, 48),
        "role": role.expand(T, B, 1),
        "masks": torch.ones(T, B, E),
        "actions": torch.randint(0, 16, (T, B)),
        "rewards": 0.01 * torch.randn(T, B),
        "dones": torch.zeros(T, B),
        "is_first": is_first,
    }
    loss = policy.encoder.loss(batch)
    loss.backward()
    print("  World model loss:", loss.item())

    rollout = policy.encoder.imagine(policy, batch, horizon=128)
    keys = ("states", "maps", "lidars", "role", "masks")
    logits, value = policy(*(rollout[k].flatten(0, 1) for k in keys))
    print("  Imagined rollout:", {k: tuple(v.shape) for k, v in rollout.items()})

    def count(*modules):
        return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)

    wm = policy.encoder
    n_encoder = count(wm.map_cnn, wm.lidar_cnn, wm.state_mlp, wm.fusion_mlp)
    n_memory = count(wm.core_in_norm, wm.core)
    n_heads = count(
        wm.transition, wm.prior_head, wm.reward_head, wm.terminal_head,
        wm.state_head, wm.lidar_head, wm.map_head,
        policy.policy_head, policy.critic_head,
    ) + (count(policy.film) if policy.film is not None else 0)
    per_head = {
        "transition (shared)": count(wm.transition),
        "prior_head":          count(wm.prior_head),
        "reward_head":         count(wm.reward_head),
        "terminal_head":       count(wm.terminal_head),
        "state_head":          count(wm.state_head),
        "lidar_head":          count(wm.lidar_head),
        "map_head":            count(wm.map_head),
        "policy_head":         count(policy.policy_head),
        "critic_head":         count(policy.critic_head),
        "film (policy)":       count(policy.film) if policy.film is not None else 0,
    }
    n_total = count(policy)

    print(f"  Encoder:  {n_encoder:,} parameters")
    print(f"  Memory:   {n_memory:,} parameters")
    print(f"  Heads:    {n_heads:,} parameters")
    print(f"  Total:    {n_total:,} parameters")

    for name, n in per_head.items():
        print(f"  {name:22s} {n:>9,}  ({100 * n / n_heads:4.1f}% of heads)")
    print(f"  {'sum':22s} {sum(per_head.values()):>9,}")