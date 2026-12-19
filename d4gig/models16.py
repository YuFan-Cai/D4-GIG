"""GR2R-G: one source-A-only conditional GIG estimator.

The complementary target B, original Z and Beta draw U are never inputs.
No spatial blind spot is imposed; the Gamma/Beta split supplies target-noise
separation under the independent multiplicative Gamma observation model.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

LOG_SCALE = 4.0
SCALE_POLICY = 'valid-A-mean-then-restore-physical-GIG-v1'
D4_CONVOLUTION = '3x3-center-axial-diagonal-orbits-v1'
EDGE_GATE = 'A-log-side-contrast-coarse-decoder-d4-v1'
EDGE_RADIUS = 3
EDGE_MIN_SIDE_ANCHORS = 6
EDGE_GAIN_LIMIT = 0.1
LOG_SPECKLE_VAR_L2 = math.pi ** 2 / 6.0 - 1.0
LOG_SPECKLE_VAR_HALF_LOOK = math.pi ** 2 / 2.0

def _inputs(a, valid, scale_a):
    if a.ndim != 4 or a.shape[1] != 1 or not a.is_floating_point():
        raise ValueError('Expected floating A of shape B1HW')
    if min(a.shape[-2:]) < 4:
        raise ValueError('Image dimensions must be at least4')
    if valid is None:
        valid = torch.isfinite(a) & (a > 0)
    if valid.shape != a.shape:
        raise ValueError('Validity mask shape differs from A')
    valid = valid.to(device=a.device, dtype=torch.bool)
    if bool((valid & (~torch.isfinite(a) | (a <= 0))).any()):
        raise ValueError('A has a nonpositive/nonfinite unmasked intensity')
    count = valid.sum(dim=(2, 3), keepdim=True)
    if bool((count == 0).any()):
        raise ValueError('Every image/crop needs at least one valid intensity')
    scale = None
    if scale_a:
        valid_a = torch.where(valid, a, torch.zeros_like(a))
        scale = (valid_a.sum(dim=(2, 3), keepdim=True, dtype=torch.float64) / count).to(a.dtype)
        if not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise FloatingPointError('A normalization requires positive finite scales')
        clean = torch.where(valid, a, scale) / scale
        if not bool((torch.isfinite(clean) & (clean > 0)).all()):
            raise FloatingPointError('A normalization produced nonpositive or nonfinite intensities')
    else:
        clean = torch.where(valid, a, torch.ones_like(a))
    log_a = torch.where(valid, clean.log() / LOG_SCALE, torch.zeros_like(a))
    return log_a, valid, scale


def _group_norm(channels):
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class D4Conv3x3(nn.Module):
    """Share coefficients across the center, axial neighbors and corners."""

    def __init__(self, inputs, outputs):
        super().__init__()
        initial = nn.Conv2d(inputs, outputs, 3, padding=1)
        # Retain B2's initialization distribution and random draw sequence.
        self.coeff = nn.Parameter(initial.weight.detach().flatten(2)[..., [4, 1, 0]])
        self.bias = initial.bias
        self.register_buffer('orbit', torch.tensor([[2, 1, 2],
                                                     [1, 0, 1],
                                                     [2, 1, 2]]), persistent=False)

    def forward(self, x):
        return F.conv2d(x, self.coeff[..., self.orbit], self.bias, padding=1)


def _d4_average_pool(x):
    height, width = x.shape[-2:]
    if height % 2 == 0 and width % 2 == 0:
        return F.avg_pool2d(x, 2)
    # Symmetric bins keep flips and axis swaps aligned when an axis is odd.
    return F.adaptive_avg_pool2d(x, (height // 2, width // 2))


def _side_contrast(values_and_counts, log_speckle_variance):
    """Compare the two 7x3 side windows outside each center column."""
    radius = EDGE_RADIUS
    width = values_and_counts.shape[-1]
    padded = F.pad(values_and_counts, (radius,) * 4)
    windows = F.avg_pool2d(padded, (2 * radius + 1, radius), stride=1, divisor_override=1)
    left_sum, left_count = windows[..., :width].split(1, dim=1)
    right_sum, right_count = windows[..., radius + 1:radius + 1 + width].split(1, dim=1)
    supported = (left_count >= EDGE_MIN_SIDE_ANCHORS) & (right_count >= EDGE_MIN_SIDE_ANCHORS)
    left_count = left_count.clamp_min(1)
    right_count = right_count.clamp_min(1)
    difference = (left_sum / left_count - right_sum / right_count).abs()
    standard_error = (log_speckle_variance * (left_count.reciprocal() + right_count.reciprocal())).sqrt()
    score = difference / standard_error
    return torch.where(supported, score, torch.zeros_like(score))


@torch.no_grad()
def _source_edge_weight(condition, valid, log_speckle_variance):
    """Map horizontal/vertical contrast of valid source A values to [0,1]."""
    log_a = condition.float() * LOG_SCALE
    log_a = torch.where(valid, log_a, torch.zeros_like(log_a))
    values_and_counts = torch.cat((log_a, valid.to(log_a.dtype)), dim=1)
    horizontal = _side_contrast(values_and_counts, log_speckle_variance)
    vertical = _side_contrast(values_and_counts.transpose(-2, -1), log_speckle_variance).transpose(-2, -1)
    score = torch.max(horizontal, vertical)
    weight = ((score - 2.5) / 2.5).clamp(0., 1.)
    weight = weight.square() * (3. - 2. * weight)
    return torch.where(valid, weight, torch.zeros_like(weight))


class _Block(nn.Module):
    def __init__(self, inputs, outputs, spatial_conv):
        super().__init__()
        self.layers = nn.Sequential(
            spatial_conv(inputs, outputs), _group_norm(outputs), nn.SiLU(),
            spatial_conv(outputs, outputs), _group_norm(outputs), nn.SiLU())

    def forward(self, x):
        return self.layers(x)


class GReadout(nn.Module):
    """An A-only conditional GIG estimator trained by complementary-B G NLL."""
    def __init__(self, features=32, *, scale_policy=None, convolution=None, edge_gate=None,
                 edge_gate_source_looks=None):
        super().__init__()
        if int(features) != features or features < 4:
            raise ValueError('G readout features must be an integer >=4')
        self.features = int(features)
        if scale_policy not in (None, SCALE_POLICY):
            raise ValueError('Unrecognized A scale policy: ' + str(scale_policy))
        if convolution not in (None, D4_CONVOLUTION):
            raise ValueError('Unrecognized spatial convolution: ' + str(convolution))
        if edge_gate not in (None, EDGE_GATE):
            raise ValueError('Unrecognized decoder edge gate: ' + str(edge_gate))
        if edge_gate is not None and (scale_policy != SCALE_POLICY or convolution != D4_CONVOLUTION):
            raise ValueError('The A edge gate requires ScaleA and D4 convolution')
        self.scale_policy = scale_policy
        self.convolution = convolution
        self.edge_gate = edge_gate
        if edge_gate_source_looks not in (None, .5):
            raise ValueError('The EdgeGate calibration supports the original two-look and half-look inputs')
        self.edge_gate_source_looks = edge_gate_source_looks
        self.log_speckle_variance = (
            LOG_SPECKLE_VAR_HALF_LOOK if edge_gate_source_looks == .5 else LOG_SPECKLE_VAR_L2
        )
        spatial_conv = D4Conv3x3 if convolution is not None else self._ordinary_conv
        self.pool = _d4_average_pool if convolution is not None else self._ordinary_pool
        f = self.features
        self.encoder0 = _Block(2, f, spatial_conv)
        self.encoder1 = _Block(f, 2 * f, spatial_conv)
        self.encoder2 = _Block(2 * f, 4 * f, spatial_conv)
        self.decoder1 = _Block(6 * f, 2 * f, spatial_conv)
        self.decoder0 = _Block(3 * f, f, spatial_conv)
        self.output_head = nn.Conv2d(f, 3, 1)
        self.positive_floor = 1e-8
        nn.init.normal_(self.output_head.weight, 0.0, 1e-3)
        inverse_softplus = lambda x: x + math.log(-math.expm1(-x))
        with torch.no_grad():
            self.output_head.bias.copy_(self.output_head.bias.new_tensor(
                [-0.5, inverse_softplus(10.0 - self.positive_floor),
                 inverse_softplus(10.0 - self.positive_floor)]))
        if self.edge_gate is not None:
            self.edge_strength = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _ordinary_conv(inputs, outputs):
        return nn.Conv2d(inputs, outputs, 3, padding=1)

    @staticmethod
    def _ordinary_pool(x):
        return F.avg_pool2d(x, 2)

    def get_config(self):
        config = dict(architecture='A-only-3level-GN-bilinear-GIG-v1',
            features=self.features, input_channels=['log(A)/4', 'valid'],
            normalization='GroupNorm-up-to8', downsample='average-pool2',
            upsample='bilinear-align_corners_false', kernel_size=3,
            parameterization='alpha-direct-gamma-lambda-softplus-plus-floor',
            positive_floor=self.positive_floor, initial_parameters=[-0.5, 10., 10.],
            head_weight_std=1e-3, log_scale=LOG_SCALE,
            conditioning='A only; never target B, original Z, or split U',
            learned_density='q(X|A), inducing general-G p(B|A) at target looks')
        if self.scale_policy is not None:
            config.update(input_channels=['log(A/mean_valid(A))/4', 'valid'],
                          scale_policy=self.scale_policy)
        if self.convolution is not None:
            config.update(architecture='A-only-3level-D4-GN-bilinear-GIG-v1',
                          convolution=self.convolution,
                          downsample='average-pool2-even-adaptive-floor-half-odd')
        if self.edge_gate is not None:
            config.update(architecture='A-only-3level-D4-GN-EdgeGate-bilinear-GIG-v1',
                          edge_gate=self.edge_gate,
                          edge_gate_radius=EDGE_RADIUS,
                          edge_gate_min_side_anchors=EDGE_MIN_SIDE_ANCHORS,
                          edge_gate_gain_limit=EDGE_GAIN_LIMIT)
            if self.edge_gate_source_looks is not None:
                config.update(edge_gate_source_looks=self.edge_gate_source_looks,
                              edge_gate_log_speckle_variance=self.log_speckle_variance)
        return config

    def forward(self, a, valid=None):
        condition, valid, scale = _inputs(a, valid, self.scale_policy is not None)
        e0 = self.encoder0(torch.cat((condition, valid.to(a.dtype)), dim=1))
        e1 = self.encoder1(self.pool(e0))
        e2 = self.encoder2(self.pool(e1))
        d1 = self.decoder1(torch.cat((F.interpolate(e2, size=e1.shape[-2:],
            mode='bilinear', align_corners=False), e1), dim=1))
        coarse = F.interpolate(d1, size=e0.shape[-2:], mode='bilinear', align_corners=False)
        if self.edge_gate is not None:
            edge = _source_edge_weight(condition, valid, self.log_speckle_variance).to(coarse.dtype)
            coarse = coarse * (1. - EDGE_GAIN_LIMIT * self.edge_strength.tanh() * edge)
        d0 = self.decoder0(torch.cat((coarse, e0), dim=1))
        raw = self.output_head(d0)
        alpha = raw[:, :1]
        gamma = F.softplus(raw[:, 1:2]) + self.positive_floor
        lam = F.softplus(raw[:, 2:3]) + self.positive_floor
        if scale is not None:
            gamma = gamma * scale
            lam = lam / scale
        result = torch.cat((alpha, gamma, lam), dim=1)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError('Nonfinite A-only GIG readout')
        return result
