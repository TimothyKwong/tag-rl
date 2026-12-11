import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscretePolicyHead(nn.Module):
    def __init__(self,d_in: int, d_actions: int):
        super().__init__()
        self.fc_head = nn.Linear(d_in, d_actions)

    def forward(self, x):
        return self.fc_head(x)


class CriticHead(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.fc_head = nn.Linear(d_in, 1)

    def forward(self, x):
        return self.fc_head(x)