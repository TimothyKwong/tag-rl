import torch
import torch.nn as nn
import torch.nn.functional as F

class simpleLSTM(nn.Module):
    def __init__(self, d_model: int, d_hidden: int,num_layers: int = 1):
        super().__init__()
        self.d_hidden = d_hidden
        self.lstm = nn.LSTM(d_model, d_hidden, num_layers, batch_first=True)

    def initial_state(self, batch_size, device):
        z = torch.zeros(batch_size, self.d_hidden, device=device)   # d_hidden, not d_in
        return z, z.clone()

    def forward(self, x, h, c):
        y, (h, c) = self.lstm(x.unsqueeze(1), (h.unsqueeze(0), c.unsqueeze(0)))
        return y.squeeze(1), h.squeeze(0), c.squeeze(0)