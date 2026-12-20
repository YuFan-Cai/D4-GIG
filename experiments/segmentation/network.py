"""The two Attention U-Net variants used in Tables V and VI."""
import torch
from torch import nn
from torch.nn import functional as F


def _norm(width, urban):
    return nn.GroupNorm(8, width) if urban else nn.BatchNorm2d(width)


def _conv(ci, co, urban):
    return nn.Conv2d(ci, co, 3, padding=1, bias=False), _norm(co, urban), nn.ReLU()


def _block(ci, co, urban):
    return nn.Sequential(*_conv(ci, co, urban), *_conv(co, co, urban))


class ChangeStem(nn.Module):
    def __init__(self, augmented):
        super().__init__()
        self.post = nn.Sequential(*_conv(2, 32, True))
        self.delta = nn.Sequential(*_conv(2, 32, True))
        self.refine = nn.Sequential(*_conv(32, 32, True))
        self.kl = nn.Sequential(*_conv(2, 32, True)) if augmented else None

    def forward(self, x):
        y = self.post(x[:, :2]) + self.delta(x[:, 2:4])
        if self.kl is not None:
            y = y + self.kl(x[:, 4:])
        return self.refine(y)


class Gate(nn.Module):
    def __init__(self, width, urban):
        super().__init__()
        h = width // 2
        self.g = nn.Sequential(nn.Conv2d(width, h, 1, bias=False), _norm(h, urban))
        self.s = nn.Sequential(nn.Conv2d(width, h, 1, bias=False), _norm(h, urban))
        ops = [nn.ReLU(), nn.Conv2d(h, 1, 1, bias=False)]
        if not urban:
            ops.append(nn.BatchNorm2d(1))
        self.psi = nn.Sequential(*ops, nn.Sigmoid())

    def forward(self, decoded, skip):
        return skip * self.psi(self.g(decoded) + self.s(skip))


class AttentionUNet(nn.Module):
    def __init__(self, urban, augmented):
        super().__init__()
        self.inc = ChangeStem(augmented) if urban else _block(17 if augmented else 4, 32, False)
        sizes = [32, 64, 128, 256] if urban else [32, 64, 128, 256, 512]
        self.down = nn.ModuleList(_block(c, 2*c, urban) for c in sizes[:-1])
        widths = sizes[-2::-1]
        self.reduce = nn.ModuleList(nn.Conv2d(2*c, c, 1) for c in widths)
        self.gates = nn.ModuleList(Gate(c, urban) for c in widths)
        self.up = nn.ModuleList(_block(2*c, c, urban) for c in widths)
        self.head = nn.Conv2d(32, 1 if urban else 6, 1)

    def forward(self, x):
        y = self.inc(x)
        skips = []
        for block in self.down:
            skips.append(y)
            y = block(F.max_pool2d(y, 2))
        for skip, reduce, gate, up in zip(reversed(skips), self.reduce, self.gates, self.up):
            y = reduce(F.interpolate(y, size=skip.shape[2:], mode="bilinear", align_corners=False))
            y = up(torch.cat([gate(y, skip), y], 1))
        return self.head(y)


def initialize(urban, augmented):
    """Use the baseline weights for every shared tensor in the predictive KL arm."""
    torch.manual_seed(42)
    if urban and augmented:
        with torch.random.fork_rng(devices=[]):
            model = AttentionUNet(True, True)
        baseline = AttentionUNet(True, False)
        model.load_state_dict({**model.state_dict(), **baseline.state_dict()})
        return model
    return AttentionUNet(urban, augmented)
