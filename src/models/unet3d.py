import torch
from torch import nn


def _norm(kind, ch):
    if kind == "instance":
        return nn.InstanceNorm3d(ch, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(ch)
    raise ValueError(f"norm must be 'instance' or 'batch', got {kind!r}")


class DoubleConv3d(nn.Module):
    """(3x3x3 conv -> norm -> ReLU) x 2. Keeps D, H and W unchanged."""

    def __init__(self, in_ch, out_ch, norm="instance"):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _norm(norm, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    """x: (N, in_channels, D, H, W) -> logits (N, num_classes, D, H, W).
    D, H and W must each be divisible by 2**depth."""

    def __init__(self, in_channels=4, num_classes=4, base=16, depth=4, norm="instance", dropout=0.0):
        super().__init__()
        self.depth = depth
        self.drop = nn.Dropout3d(dropout)   # no weights, so old checkpoints still load
        chans = [base * 2 ** i for i in range(depth + 1)]

        self.encoders = nn.ModuleList()
        prev = in_channels
        for c in chans[:-1]:
            self.encoders.append(DoubleConv3d(prev, c, norm))
            prev = c
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = DoubleConv3d(chans[-2], chans[-1], norm)

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for c_in, c_out in zip(chans[:0:-1], chans[-2::-1]):
            self.ups.append(nn.ConvTranspose3d(c_in, c_out, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv3d(2 * c_out, c_out, norm))
        self.head = nn.Conv3d(chans[0], num_classes, kernel_size=1)

    def forward(self, x):
        m = 2 ** self.depth
        if any(s % m for s in x.shape[-3:]):
            raise ValueError(f"D, H and W must each be divisible by {m}, got {tuple(x.shape[-3:])}")
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.drop(self.bottleneck(x))
        for i, (up, dec, skip) in enumerate(zip(self.ups, self.decoders, reversed(skips))):
            x = up(x)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
            if i < 2:                       # deepest two decoder stages only
                x = self.drop(x)
        return self.head(x)
