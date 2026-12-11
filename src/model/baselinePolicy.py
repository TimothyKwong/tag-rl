import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.cnn import simpleCNN
from src.model.film import FiLM
from src.model.heads import DiscretePolicyHead, CriticHead


class baselinePolicy(nn.Module):
    def __init__(
        self,
        max_entities: int = 8,
        feature_dim: int = 13,
        num_actions: int = 16,
        cnn_feature_dim: int = 32,
        lidar_feature_dim: int = 32,
        mlp_feature_dim: int = 32,
        fmlp_feature_dim: int = 32,
        film_feature_dim: int = 16,
        act_layer: type[nn.Module] = nn.GELU,
        with_film: bool = True,
    ):
        super().__init__()

        gn_layer = lambda c: nn.GroupNorm(4, c)
        self.map_cnn = simpleCNN(
            cnn_feature_dim, 
            norm_layer=gn_layer,
            act_layer=act_layer,
            pool=4
        )
        self.lidar_cnn = simpleCNN(
            lidar_feature_dim, 
            in_channels=16,
            conv_layer=nn.Conv1d,
            norm_layer=gn_layer,
            act_layer=act_layer,
            pool=8,
            padding_mode='circular'
        )
        input_dim = max_entities * (feature_dim + 1) # +1 for mask
        self.state_mlp = nn.Sequential(
            nn.Linear(input_dim, mlp_feature_dim), 
            nn.LayerNorm(mlp_feature_dim),
            act_layer(),
        )
        role_dim = 1
        self.fusion_mlp = nn.Sequential(
            nn.Linear(mlp_feature_dim + cnn_feature_dim + lidar_feature_dim + role_dim, fmlp_feature_dim),
            nn.LayerNorm(fmlp_feature_dim),
            act_layer(),
        )

        self.actor_head = nn.Linear(fmlp_feature_dim, num_actions)
        self.critic_head = nn.Linear(fmlp_feature_dim, 1)

        self._init_weights()

        if with_film:
            self.film = FiLM(role_dim, fmlp_feature_dim, film_feature_dim, act_layer)
            self.film.zero_init()
        else:
            self.film = None

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=2 ** 0.5)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, state, map, lidar, role, mask):
        batch_size = state.shape[0]
        max_entities = state.shape[1]

        if mask is None:
            mask = torch.ones((batch_size, max_entities), device=state.device, dtype=state.dtype)
        mask = mask.float().unsqueeze(-1)
        masked_state = state * mask
        state_with_mask = torch.cat([masked_state, mask], dim=-1)
        state_flat = state_with_mask.view(batch_size, -1)

        features = [self.state_mlp(state_flat), self.map_cnn(map), self.lidar_cnn(lidar), role]
        fused = self.fusion_mlp(torch.cat(features, dim=-1))
        
        if self.film is not None:
            fused = self.film(fused, role)
        
        return self.actor_head(fused), self.critic_head(fused)


if __name__ == "__main__":
    # python3 -m src.model.baselinePolicy
    
    # Single step forward pass test
    model = baselinePolicy()

    state = torch.randn(1, 8, 13)
    map = torch.randn(1, 3, 128, 128)
    lidar = torch.randn(1, 16, 48)
    role = torch.randint(0, 2, (1, 1), dtype=torch.float32)
    logits, values = model(state, map, lidar, role, None)

    print("  Policy Logits shape:", logits.shape)
    print("  State Values shape:", values.shape)
    print("  Total Trainable Parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))