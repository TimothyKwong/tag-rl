import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    def __init__(
        self, 
        cond_features: int, 
        out_features: int, 
        hidden_dim: int = 16,
        act_layer: type[nn.Module] = nn.GELU
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_features, hidden_dim),
            act_layer(),
            nn.Linear(hidden_dim, 2 * out_features),
        )

    def zero_init(self):
        for m in self.modules():
            if not isinstance(m, nn.Linear): 
                continue
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mlp(cond).chunk(2, -1)
        return (1 + gamma) * x + beta
