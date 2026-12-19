"""Scale-only correction of a pooled GIG posterior."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F


FEATURE_CHANNELS = 6


def _masked_local_mean(values, valid, size):
    values = torch.where(valid, values, torch.zeros_like(values))
    counts = F.avg_pool2d(valid.to(values.dtype), size, stride=1, padding=size // 2)
    sums = F.avg_pool2d(values, size, stride=1, padding=size // 2)
    return sums / counts.clamp_min(1.0 / (size * size))


def _log_positive(values, valid):
    values = torch.where(valid, values, torch.ones_like(values))
    return values.clamp_min(torch.finfo(values.dtype).tiny).log()


def make_features(parameters_avg, mixture_mean, geo_mean, log_mean_variance, valid):
    """Construct dimensionless features from the visible split candidates.

    Means and validity are B1HW, GIG parameters are B3HW in alpha/gamma/lambda
    order, and log_mean_variance is the population variance of log MMSE over
    the split candidates.
    """
    valid = valid.bool()
    alpha, gamma, lam = (parameters_avg[:, i:i + 1] for i in range(3))
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))
    mixture_mean = mixture_mean.to(parameters_avg.dtype)
    geo_mean = geo_mean.to(parameters_avg.dtype)
    log_mean_variance = log_mean_variance.to(parameters_avg.dtype)
    log_mixture = _log_positive(mixture_mean, valid)
    log_geo = _log_positive(geo_mean, valid)
    log_kappa = (_log_positive(gamma, valid) + _log_positive(lam, valid)) * 0.5
    relative_contrast = log_mixture - _masked_local_mean(log_mixture, valid, 3)
    variance = torch.where(valid, log_mean_variance, torch.zeros_like(log_mean_variance))
    features = torch.cat((
        (log_mixture - log_geo).clamp(-2.0, 2.0),
        variance.clamp(0.0, 4.0).sqrt(),
        (alpha / 4.0).tanh(),
        log_kappa.clamp(-8.0, 8.0) / 4.0,
        relative_contrast.clamp(-2.0, 2.0),
        valid.to(log_mixture.dtype),
    ), dim=1)
    return torch.where(valid, features, torch.zeros_like(features))


class _IsotropicConv3x3(nn.Module):
    """Parameterize one weight for each D4 orbit of offsets."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, inputs, 3))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.register_buffer('offset_orbits', torch.tensor([2, 1, 2, 1, 0, 1, 2, 1, 2]))
        bound = 1.0 / sqrt(inputs * 9)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, features):
        kernel = self.weight.index_select(2, self.offset_orbits)
        kernel = kernel.reshape(self.weight.shape[0], self.weight.shape[1], 3, 3)
        return F.conv2d(features, kernel, self.bias, padding=1)


class ResidualHead(nn.Module):
    """Predict a bounded, D4-equivariant residual in log intensity scale."""

    def __init__(self, hidden=8, max_delta=0.20):
        super().__init__()
        self.max_delta = float(max_delta)
        self.context = _IsotropicConv3x3(FEATURE_CHANNELS, hidden)
        self.readout = nn.Conv2d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, features):
        context = self.context(features)
        residual = self.readout(context * context.sigmoid())
        return self.max_delta * residual.tanh() * features[:, -1:]


def scale_gig(params, delta):
    """Scale a GIG intensity by exp(delta), keeping alpha and gamma*lambda."""
    alpha, gamma, lam = (params[:, i:i + 1] for i in range(3))
    factor = delta.exp()
    return torch.cat((alpha, gamma * factor, lam / factor), dim=1)


def lowfreq_distill(log_student, log_teacher, valid):
    """Distill the teacher's masked 5x5 average in log intensity."""
    valid = valid.bool()
    error = log_student - log_teacher.detach()
    pooled = _masked_local_mean(error, valid, 5)
    pooled = torch.where(valid, pooled, torch.zeros_like(pooled))
    return pooled.square().sum() / valid.sum().clamp_min(1)


def checker_log_energy(log_r, valid, sizes=(16, 32)):
    """Average squared signed parity projections on complete valid blocks.

    Blocks use half-size stride. When the size does not divide the support
    symmetrically, the two alignments per axis retain reflection symmetry.
    Every represented scale receives equal weight.
    """
    valid = valid.bool()
    height, width = log_r.shape[-2:]
    rows = torch.arange(height, device=log_r.device).view(height, 1)
    cols = torch.arange(width, device=log_r.device).view(1, width)
    parity = (1 - 2 * ((rows + cols) % 2)).to(log_r.dtype)
    signed = torch.where(valid, log_r, torch.zeros_like(log_r)) * parity
    support = valid.to(log_r.dtype)
    zero = signed.sum() * 0.0
    energy = zero
    active_scales = zero.detach()
    for size in sizes:
        if size < 2 or size % 2:
            raise ValueError(f'Checker block size must be positive and even, got {size}')
        if min(height, width) < size:
            continue
        stride = size // 2
        y_remainder = (height - size) % stride
        x_remainder = (width - size) % stride
        y_offsets = (0, y_remainder) if y_remainder else (0,)
        x_offsets = (0, x_remainder) if x_remainder else (0,)
        scale_energy = zero
        full_blocks = torch.zeros((), device=log_r.device, dtype=torch.int64)
        for y in y_offsets:
            for x in x_offsets:
                projection = F.avg_pool2d(signed[..., y:, x:], size, stride)
                complete = F.avg_pool2d(support[..., y:, x:], size, stride) == 1.0
                scale_energy = scale_energy + (projection.square() * complete).sum()
                full_blocks = full_blocks + complete.sum()
        energy = energy + scale_energy / full_blocks.clamp_min(1)
        active_scales = active_scales + (full_blocks > 0).to(active_scales.dtype)
    return energy / active_scales.clamp_min(1)
