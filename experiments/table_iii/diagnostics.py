"""Reconstruction diagnostics on the six central 480 × 480 crops."""

from functools import lru_cache

import numpy as np
from scipy.special import gammaincinv, rel_entr

from .density import scaled_log_k


@lru_cache(maxsize=1)
def _noise_rule():
    """Six-node Gauss–Legendre on log speckle, split at Gamma quantiles."""
    quantiles = gammaincinv(4, np.arange(1, 256) / 256.) / 4.
    boundaries = np.r_[-16., np.log(quantiles), 4.]
    nodes, weights = np.polynomial.legendre.leggauss(6)
    grid, factors, bins = [], [], []
    for i, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        count = int(np.ceil((right - left) / .2))
        edges = np.linspace(left, right, count + 1)
        radius = np.diff(edges)[:, None] / 2
        grid.append((edges[:-1, None] + radius * (1 + nodes)).ravel())
        factors.append((radius * weights).ravel())
        bins.append(np.full(count * len(nodes), i // 2))
    return tuple(np.concatenate(parts) for parts in (grid, factors, bins))


def speckle_js(y, post):
    """JS in nats for the mixture of N=Y/X posteriors vs. Gamma(4, rate=4)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    a, g, c = np.asarray(post, dtype=np.float64).reshape(3, -1)
    if not y.size or a.shape != y.shape or np.any(y <= 0) or np.any(g <= 0) or np.any(c <= 0):
        raise ValueError("Expected matched positive intensities and valid posterior parameters.")
    # If X|Y is GIG(a, g, c), Y/X|Y is GIG(-a, cY, g/Y).
    a, g, c = -a, c * y, g / y
    k = np.sqrt(g * c)
    intercept = k - .5 * a * (np.log(g) - np.log(c)) - np.log(2.) - scaled_log_k(a, k)
    grid, weights, bins = _noise_rule()
    positive, negative = np.exp(grid), np.exp(-grid)
    density = np.zeros_like(grid)
    for start in range(0, len(y), 32):
        part = slice(start, start + 32)
        # Log-coordinate density includes the Jacobian.
        value = a[part, None] * grid
        value += intercept[part, None]
        value -= .5 * g[part, None] * negative
        value -= .5 * c[part, None] * positive
        density += np.exp(value, out=value).sum(axis=0)
    p = np.bincount(bins, weights=weights * density / len(y), minlength=128)
    if not np.isfinite(p).all() or abs(p.sum() - 1.) > 1e-6:
        raise ArithmeticError("Integrated speckle posterior mass is outside tolerance.")
    p /= p.sum()
    q = np.full(128, 1. / 128)
    midpoint = .5 * (p + q)
    return float(.5 * (rel_entr(p, midpoint) + rel_entr(q, midpoint)).sum())


def checker_percent(estimate):
    log_image = np.log(estimate)
    h, w = log_image.shape
    blocks = log_image.reshape(h // 32, 32, w // 32, 32).transpose(0, 2, 1, 3)
    centered = blocks - blocks.mean(axis=(2, 3), keepdims=True)
    parity = 1 - 2 * (np.indices((32, 32)).sum(axis=0) % 2)
    total = np.square(centered).mean(axis=(2, 3)).sum()
    projection = (centered * parity).mean(axis=(2, 3))
    return float(100. * np.square(projection).sum() / total) if total else 0.


def texture_errors(image, estimate):
    """Select 60 × 60 patches using the observed image alone."""
    errors = []
    for top in range(0, image.shape[0], 60):
        for left in range(0, image.shape[1], 60):
            region = np.s_[top:top+60, left:left+60]
            patch = image[region]
            mu = patch.mean()
            quadrants = patch.reshape(2, 30, 2, 30).transpose(0, 2, 1, 3).reshape(4, 30, 30)
            qm = quadrants.mean(axis=(1, 2))
            qcv = quadrants.std(axis=(1, 2)) / qm
            cv2 = (patch.var() / mu**2 - .25) / 1.25
            if .15**2 <= cv2 <= .8**2 and np.ptp(qm) <= .2 * mu and np.ptp(qcv) <= .3 * qcv.mean():
                target = np.sqrt(cv2)
                output = estimate[region]
                errors.append(float(abs(output.std() / output.mean() - target) / target))
    return errors


def diagnostics(image, valid, result):
    core = np.s_[16:496, 16:496]
    if not valid[core].all():
        raise ValueError("Expected a complete central 480 × 480 region.")
    y, r = (x[core].astype(np.float64) for x in (image, result["mmse"]))
    post = result["post"][(slice(None),) + core]
    log_ratio = np.log(y / r)
    pairs = ((log_ratio[:, :-1], log_ratio[:, 1:]), (log_ratio[:-1], log_ratio[1:]),
             (log_ratio[:-1, :-1], log_ratio[1:, 1:]))
    rho = np.mean([abs(np.corrcoef(a.ravel(), b.ravel())[0, 1]) for a, b in pairs])
    if not np.isfinite(rho):
        raise ArithmeticError("Undefined residual correlation.")
    return speckle_js(y, post), float(rho), checker_percent(r), texture_errors(y, r)
