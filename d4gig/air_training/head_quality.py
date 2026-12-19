"""Speckle CDF and texture losses on the final restored intensity."""

from math import exp, expm1, log, log1p

import torch


_LOG_CDF_BANDWIDTH = 0.05
_CDF_SMOOTH_MAX = 0.005
_CV_WINDOW = 60
_CV_MIN_VALIDITY = .98


def _gamma1_cdf(value):
    return -expm1(-value)


def _gamma1_log_quantile(probability):
    return log(-log1p(-probability))


# Exact Gamma(1, rate=1) CDF integrated against the same logistic smoothing as the
# sample CDF. Midpoint quadrature in the logistic probability coordinate.
_CDF_THRESHOLDS = tuple(_gamma1_log_quantile(i / 40.0) for i in range(1, 40))
_LOGISTIC_SHIFT = tuple(
    _LOG_CDF_BANDWIDTH * (log(p) - log1p(-p))
    for p in ((i + 0.5) / 512.0 for i in range(512))
)
_SMOOTH_GAMMA1 = tuple(
    sum(_gamma1_cdf(exp(threshold - shift)) for shift in _LOGISTIC_SHIFT) / len(_LOGISTIC_SHIFT)
    for threshold in _CDF_THRESHOLDS
)


def _smooth_ks(observed, restored, valid):
    log_ratio = (observed.log() - restored.log()).flatten(1)
    support = valid.flatten(1)
    thresholds = restored.new_tensor(_CDF_THRESHOLDS).view(1, -1, 1)
    reference = restored.new_tensor(_SMOOTH_GAMMA1).view(1, -1)
    indicators = ((thresholds - log_ratio[:, None, :]) / _LOG_CDF_BANDWIDTH).sigmoid()
    count = support.sum(1)
    cdf = (indicators * support[:, None, :]).sum(-1) / count[:, None].clamp_min(1)
    deviation = (cdf - reference).abs()
    maximum = _CDF_SMOOTH_MAX * (
        torch.logsumexp(deviation / _CDF_SMOOTH_MAX, dim=1) - log(len(_CDF_THRESHOLDS)))
    active = count > 0
    return torch.where(active, maximum, torch.zeros_like(maximum)).sum() / active.sum().clamp_min(1)


def _windows(data):
    height, width = data.shape[-2:]
    size = _CV_WINDOW
    rows, cols = height // size, width // size
    top = (height - rows * size) // 2
    left = (width - cols * size) // 2
    core = data[..., top:top + rows * size, left:left + cols * size]
    return core.reshape(*data.shape[:-2], rows, size, cols, size).transpose(-3, -2)


def _masked_mean(values, support, dims, keepdim=False):
    count = support.sum(dims, keepdim=keepdim).clamp_min(1)
    return torch.where(support, values, torch.zeros_like(values)).sum(dims, keepdim=keepdim) / count


def _relative_variance(values, mean, dims, support):
    values = torch.where(support, values, torch.zeros_like(values))
    residual = values / mean.clamp_min(torch.finfo(values.dtype).tiny) - 1.0
    return _masked_mean(residual.square(), support, dims)


@torch.no_grad()
def texture_reference(observed, valid):
    """Match the Section 3.1 texture-window rules using observed intensity alone."""
    size = _CV_WINDOW
    patch = _windows(observed)
    support = _windows(valid)
    patch_mean = _masked_mean(patch, support, (-2, -1), keepdim=True)
    relative_variance = _relative_variance(patch, patch_mean, (-2, -1), support)
    reference_sq = (relative_variance - 1.0) / 2.0

    half = size // 2
    quadrants = patch.reshape(*patch.shape[:-2], 2, half, 2, half)
    quadrant_support = support.reshape_as(quadrants)
    coverage = quadrant_support.float().mean((-3, -1)).flatten(-2)
    quadrant_mean = _masked_mean(quadrants, quadrant_support, (-3, -1), keepdim=True)
    quadrant_cv = _relative_variance(quadrants, quadrant_mean, (-3, -1), quadrant_support).sqrt().flatten(-2)
    quadrant_mean = quadrant_mean.squeeze(-1).squeeze(-2).flatten(-2)
    mean_spread = quadrant_mean.max(-1).values - quadrant_mean.min(-1).values
    cv_spread = quadrant_cv.max(-1).values - quadrant_cv.min(-1).values
    eligible = ((coverage >= _CV_MIN_VALIDITY).all(-1) & (reference_sq >= 0.15**2) & (reference_sq <= 0.8**2)
                & (mean_spread <= 0.20 * patch_mean[..., 0, 0])
                & (cv_spread <= 0.30 * quadrant_cv.mean(-1)))
    return reference_sq.clamp_min(0.15**2).sqrt(), eligible


def quality_loss(y, r, valid):
    """Return Gamma(1, rate=1) smooth KS, window-equal CV error, and window count.

    Inputs are matching Bx1xHxW tensors. Use linear intensity after the final
    posterior update and any training-time overlap correction for the readout r.
    """
    if y.shape != r.shape or y.shape != valid.shape or y.ndim != 4 or y.shape[1] != 1:
        raise ValueError('Expected matching Bx1xHxW observed, restored, and validity tensors')
    if r.dtype in (torch.float16, torch.bfloat16):
        r = r.float()
    y = y.detach().to(r)
    support = valid.bool() & torch.isfinite(y) & (y > 0)
    tiny = torch.finfo(r.dtype).tiny
    observed = torch.where(support, y, torch.ones_like(y)).clamp_min(tiny)
    restored = torch.where(support, r, torch.ones_like(r)).clamp_min(tiny)
    ks = _smooth_ks(observed, restored, support)
    if min(y.shape[-2:]) < _CV_WINDOW:
        return ks, restored.sum() * 0.0, support.new_zeros((), dtype=torch.int64)
    reference, eligible = texture_reference(observed, support)
    patch = _windows(restored)
    patch_support = _windows(support)
    patch_mean = _masked_mean(patch, patch_support, (-2, -1), keepdim=True)
    cv = _relative_variance(patch, patch_mean, (-2, -1), patch_support).clamp_min(1.e-12).sqrt()
    error = (cv - reference).abs() / reference
    window_count = eligible.sum()
    cv_loss = torch.where(eligible, error, torch.zeros_like(error)).sum() / window_count.clamp_min(1)
    return ks, cv_loss, window_count
