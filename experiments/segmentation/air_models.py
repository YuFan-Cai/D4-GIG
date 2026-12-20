"""AIR alternatives. Parameter names and stage order follow the trained classifiers."""
import torch
from torch import nn
from torch.nn import functional as F


class SegFormer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        self.network = SegformerForSemanticSegmentation(SegformerConfig(num_channels=channels, num_labels=6))

    def forward(self, x):
        logits = self.network(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[2:], mode="bilinear", align_corners=False)


def unit(src, dst, size=3, stride=1, dilation=1):
    conv = nn.Conv2d(src, dst, size, stride=stride, padding=(size//2)*dilation,
                     dilation=dilation, bias=False)
    return nn.Sequential(conv, nn.BatchNorm2d(dst), nn.ReLU(inplace=True))


class Residual(nn.Module):
    def __init__(self, src, width, stride, dilation):
        super().__init__()
        dst = 4*width
        self.conv1 = unit(src, width, 1)
        self.conv2 = unit(width, width, stride=stride, dilation=dilation)
        self.conv3 = nn.Conv2d(width, dst, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(dst)
        self.shortcut = nn.Identity()
        if (src, stride) != (dst, 1):
            self.shortcut = nn.Sequential(nn.Conv2d(src, dst, 1, stride, bias=False), nn.BatchNorm2d(dst))

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return F.relu(self.bn3(self.conv3(y)) + self.shortcut(x))


class Attention(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        if spatial:
            self.query = nn.Conv2d(512, 64, 1)
            self.key = nn.Conv2d(512, 64, 1)
            self.value = nn.Conv2d(512, 512, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        if self.spatial:
            scores = self.query(x).flatten(2).transpose(1, 2) @ self.key(x).flatten(2)
            out = self.value(x).flatten(2) @ scores.softmax(-1).transpose(1, 2)
        else:
            y = x.flatten(2)
            out = (-(y @ y.transpose(1, 2))).softmax(-1) @ y
        return x + self.gamma * out.reshape_as(x)


class DANet(nn.Module):
    """Dilated ResNet-50, output stride 8, fused spatial and channel attention."""
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(unit(channels, 32, stride=2), unit(32, 32), unit(32, 64),
                                  nn.MaxPool2d(3, 2, padding=1))
        src = 64
        for level, (blocks, stride, dilation) in enumerate([(3, 1, 1), (4, 2, 1), (6, 1, 2), (3, 1, 4)]):
            width = 64 << level
            stage = [Residual(src, width, stride, max(1, dilation//2))]
            src = 4*width
            stage.extend(Residual(src, width, 1, dilation) for _ in range(blocks - 1))
            setattr(self, f"stage{level+1}", nn.Sequential(*stage))
        for name in ("pam", "cam"):
            setattr(self, name, nn.Sequential(unit(2048, 512), Attention(name == "pam"), unit(512, 512)))
        self.dropout = nn.Dropout2d(.1)
        self.classifier = nn.Conv2d(512, 6, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m.bias is None:
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, Residual):
                nn.init.zeros_(m.bn3.weight)
        nn.init.normal_(self.classifier.weight, std=.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        y = self.stem(x)
        for layer in (self.stage1, self.stage2, self.stage3, self.stage4):
            y = layer(y)
        scores = self.classifier(self.dropout(self.pam(y) + self.cam(y)))
        return F.interpolate(scores, size=x.shape[2:], mode="bilinear", align_corners=False)
