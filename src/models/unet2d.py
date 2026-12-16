import torch
from torch import nn


class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) x 2. Keeps H and W unchanged."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet2D(nn.Module):
    """x: (N, in_channels, H, W) -> logits: (N, num_classes, H, W).
    H and W must be divisible by 2**depth."""

    def __init__(self, in_channels=4, num_classes=4, base=16, depth=4):
        super().__init__()
        self.depth = depth
        chans = [base * 2 ** i for i in range(depth + 1)]        # e.g. [16, 32, 64, 128, 256]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chans[:-1]:
            self.encoders.append(DoubleConv(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(chans[-2], chans[-1])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c_in, c_out in zip(chans[:0:-1], chans[-2::-1]):     # (256->128), (128->64), ...
            self.ups.append(nn.ConvTranspose2d(c_in, c_out, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(2 * c_out, c_out))   # 2x: skip + upsampled
        self.head = nn.Conv2d(chans[0], num_classes, kernel_size=1)

    def forward(self, x):
        m = 2 ** self.depth
        if x.shape[-2] % m or x.shape[-1] % m:
            raise ValueError(f"H and W must be divisible by {m}, got {tuple(x.shape[-2:])}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)              # keep the full-resolution features for later
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.head(x)
