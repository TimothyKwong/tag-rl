import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(
    in_channels: int, 
    out_channels: int, 
    conv_layer: type[nn.Module],
    norm_layer: type[nn.Module],
    act_layer: type[nn.Module],
    kernel_size: int,
    stride: int,
    padding: int,
    bias: bool,
    padding_mode: str,
) -> nn.Sequential:
    return nn.Sequential(
        conv_layer(in_channels, out_channels, kernel_size=kernel_size, 
                  stride=stride, padding=padding, bias=bias, 
                  padding_mode=padding_mode),
        norm_layer(out_channels),
        act_layer()
    )


class simpleCNN(nn.Module):
    def __init__(
        self, 
        feature_dim: int = 64,
        in_channels: int = 3,
        conv_layer: type[nn.Module] = nn.Conv2d,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
        act_layer: type[nn.Module] = nn.GELU,
        channel_stages: list[int] = [16, 32, 64],
        pool: int = 1,
        kernel_size: int = 3,
        stride: int = 2,
        padding: int = 1,
        bias: bool = False,
        padding_mode: str = 'zeros',
    ):
        super().__init__()
        final_conv_out = channel_stages[-1]

        blocks = []
        for out_channels in channel_stages:
            blocks.append( conv_block(in_channels, out_channels, conv_layer, norm_layer, 
                                     act_layer, kernel_size, stride, padding, bias, padding_mode) )
            in_channels = out_channels
        
        if conv_layer == nn.Conv1d:
            blocks.append(nn.AdaptiveAvgPool1d(pool))
            flat = final_conv_out * pool
        else:
            blocks.append(nn.AdaptiveAvgPool2d((pool, pool)))
            flat = final_conv_out * pool * pool
        
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, feature_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.head(x)


class simpleDecoder(nn.Module):
    """
    Reverse of simpleCNN.
    """
    def __init__(
        self,
        out_channels: int,
        feature_dim: int = 64,
        out_size: int = 16,
        conv_layer: type[nn.Module] = nn.Conv2d,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
        act_layer: type[nn.Module] = nn.GELU,
        channel_stages: list[int] = [16, 32, 64],
        n_up: int = 3,                          # doublings; base grid = out_size / 2 ** n_up
        kernel_size: int = 3,
        padding: int = 1,
        bias: bool = False,
        padding_mode: str = 'zeros',
    ):
        super().__init__()
        assert out_size % 2 ** n_up == 0, "out_size must be divisible by 2 ** n_up"
        base = out_size // 2 ** n_up
        grid = (base,) if conv_layer == nn.Conv1d else (base, base)
        chans = channel_stages[::-1]            # 64, 32, 16
        self.shape = (chans[0], *grid)

        self.head = nn.Sequential(
            nn.Linear(feature_dim, chans[0] * base ** len(grid)),
            act_layer(),
        )

        blocks, in_ch = [], chans[0]
        for i in range(n_up):
            out_ch = chans[i + 1] if i + 1 < len(chans) else chans[-1]
            blocks.append(nn.Upsample(scale_factor=2, mode="nearest"))
            blocks.append(conv_block(in_ch, out_ch, conv_layer, norm_layer, act_layer,
                                     kernel_size, 1, padding, bias, padding_mode))
            in_ch = out_ch
        blocks.append(conv_layer(in_ch, out_channels, kernel_size=kernel_size, padding=padding,
                                 padding_mode=padding_mode))
        self.features = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.head(x).view(-1, *self.shape)
        return self.features(x)


if __name__ == "__main__":
    model = simpleCNN()

    x = torch.randn(8, 3, 96, 96)
    y = model(x)

    print("Output shape:", y.shape)
    print("Number of parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))