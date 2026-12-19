"""Ordered KL of held-out SAR intensity predicted by two latent GIG fields."""

from functools import lru_cache
import math

import numpy as np
import torch


@lru_cache(maxsize=16)
def _legendre(points):
    return np.polynomial.legendre.leggauss(points)


@lru_cache(maxsize=8)
def _noise_bounds(looks):
    from scipy.special import gammaincinv

    low, high = gammaincinv(looks, [1.e-13, 1. - 1.e-13]) / looks
    return math.log(low), math.log(high)


def _log_texture_bounds(params):
    """Enclose both tails of the log-X density using its concavity at the mode."""
    a, b, c = params
    log_b, log_c = b.log(), c.log()
    product = b * c
    radius = (a.square() + product).sqrt()
    large = radius + a.abs()
    small = product / large
    left = torch.where(a >= 0., small, large)
    right = torch.where(a >= 0., large, small)
    mode = .5 * (log_b - log_c) + torch.asinh(a / product.sqrt())

    def width(rising, falling):
        # At the mode, the log-density drop at displacement t contains
        # rising * (exp(t)-1-t)/2 and falling * (exp(-t)-1+t)/2.
        # Each term gives an independent bound on the same 42-log-unit drop.
        upper = 84. / rising
        lower = 84. / falling
        exponential = torch.log1p(2. * upper + 2. * upper.sqrt())
        linear = torch.minimum(lower + 1., lower + (lower.square() + 2. * lower).sqrt())
        combined = 168. / (rising + falling)
        combined = combined + (combined.square() + 2. * combined).sqrt()
        return torch.minimum(torch.minimum(exponential, linear), combined)

    return mode - width(left, right), mode + width(right, left), mode


def _precise_log_kv(order, argument):
    """Accurate on-device fallback when the fast Bessel density fails its mass check."""
    nodes, weights = _legendre(96)
    nodes = torch.as_tensor(nodes, device=order.device, dtype=torch.float64)[:, None]
    weights = torch.as_tensor(weights, device=order.device, dtype=torch.float64)[:, None]
    output = torch.empty_like(order)
    # 2K_a(k) is the integral of exp(a*t-k*cosh(t)) over log intensity t.
    # Center at the mode to integrate only bounded log-kernel values.
    for start in range(0, order.numel(), 8192):
        end = start + 8192
        a, k = order[start:end].abs(), argument[start:end]
        lower, upper, mode = _log_texture_bounds(torch.stack((a, k, k)))
        radius = .5 * (upper - lower)
        offset = lower - mode + radius * (1. + nodes)
        r = (a.square() + k.square()).sqrt()
        right = r + a
        left = k.square() / right
        kernel = -.5 * (left * (torch.expm1(-offset) + offset)
                        + right * (torch.expm1(offset) - offset))
        integral = torch.logsumexp(kernel + weights.log(), dim=0) + radius.log()
        output[start:end] = a * mode - r + integral - math.log(2.)
    return output


def _predictive_log_density(params, grid, shift, looks, bessel, bessel_dtype):
    """Evaluate density of log(Y*) including the Jacobian, relative to shift."""
    a, b, c = params
    log_b, log_c = b.log() - shift, c.log() + shift
    order = (a - looks).to(bessel_dtype)[None].expand_as(grid)
    log_factor = torch.logaddexp(torch.zeros_like(grid), grid + math.log(2. * looks) - log_b)
    base_argument = (.5 * (log_b + log_c)).exp().to(bessel_dtype)
    shifted_argument = (.5 * (log_b + log_c + log_factor)).exp().to(bessel_dtype)
    reference = bessel(a.to(bessel_dtype).contiguous(), base_argument.contiguous()).double()
    posterior = bessel(order.reshape(-1).contiguous(), shifted_argument.reshape(-1).contiguous())
    log_k_ratio = posterior.reshape_as(grid).double() - reference
    return (looks * math.log(looks) - math.lgamma(looks)
            + looks * (grid + .5 * (log_c - log_b))
            + .5 * (a - looks) * log_factor + log_k_ratio)


def _integral(p, q, lower, upper, shift, looks, points, bessel, dtype):
    nodes, weights = _legendre(points)
    nodes = torch.as_tensor(nodes, device=p.device, dtype=torch.float64)[:, None]
    weights = torch.as_tensor(weights, device=p.device, dtype=torch.float64)[:, None]
    radius = .5 * (upper - lower)
    grid = lower + radius * (1. + nodes)
    log_weights = weights.log() + radius.log()[None]
    log_p = _predictive_log_density(p, grid, shift, looks, bessel, dtype) + log_weights
    log_q = _predictive_log_density(q, grid, shift, looks, bessel, dtype) + log_weights
    mass_p = torch.logsumexp(log_p, dim=0)
    mass_q = torch.logsumexp(log_q, dim=0)
    log_p, log_q = log_p - mass_p, log_q - mass_q

    # Normalize both distributions on the same checked grid. This algebra is
    # sum(P log(P/Q)-P+Q) with a nonnegative contribution at each node.
    ratio = log_p - log_q
    positive = ratio.clamp_min(0.)
    negative = ratio.clamp_max(0.)
    forward = (positive + torch.expm1(-positive)).clamp_min(0.)
    reverse = (-torch.expm1(negative) + negative * negative.exp()).clamp_min(0.)
    terms = torch.where(ratio >= 0., log_p.exp() * forward, log_q.exp() * reverse)
    value = terms.sum(0)
    error = torch.maximum(mass_p.abs(), mass_q.abs())
    return value, error


@torch.no_grad()
def predictive_kl(p, q, looks=4., *, points=24, max_points=192, chunk=2048,
                  relative_tolerance=2.e-4, absolute_tolerance=2.e-6):
    """Approximate KL(Predictive(P) || Predictive(Q)) for GIG columns [3,N].

    Both predictive distributions use a new independent Gamma(L, rate=L)
    speckle draw and the same intensity support. The input order is post, pre
    for flood change detection. Return a float32 vector on the input device.
    The value is numerically integrated on a shared log-intensity grid, with
    per-column refinement and checks of both integrated probability masses.
    """
    from .backend16.Loss_torch import opt_log_kv

    looks = float(looks)
    if p.ndim != 2 or p.shape[0] != 3 or p.shape != q.shape or p.device != q.device:
        raise ValueError("Expected matching GIG fields with shape [3,N] on the same device")
    if not math.isfinite(looks) or looks <= 0.:
        raise ValueError("The predictive number of looks must be finite and positive")
    if min(points, chunk) < 1 or max_points < 2 * points:
        raise ValueError("Use a positive chunk size and allow at least one quadrature refinement")
    if relative_tolerance <= 0. or absolute_tolerance <= 0.:
        raise ValueError("Quadrature tolerances must be positive")
    for params in (p, q):
        if (not params.is_floating_point() or not bool(torch.isfinite(params).all())
                or bool((params[1:] <= 0.).any())):
            raise ValueError("Predictive GIG parameters must be finite with gamma, lambda > 0")
    result = p.new_zeros(p.shape[1], dtype=torch.float32)
    if not result.numel():
        return result
    noise_low, noise_high = _noise_bounds(looks)

    for start in range(0, p.shape[1], chunk):
        pp, qq = p[:, start:start + chunk], q[:, start:start + chunk]
        pending = (pp != qq).any(dim=0).nonzero(as_tuple=False).flatten()
        if not pending.numel():
            continue
        pp, qq = pp[:, pending].double(), qq[:, pending].double()
        lo_p, hi_p, shift = _log_texture_bounds(pp)
        lo_q, hi_q, _ = _log_texture_bounds(qq)
        lo = torch.minimum(lo_p, lo_q) - shift + noise_low
        hi = torch.maximum(hi_p, hi_q) - shift + noise_high
        dtype = torch.float32 if p.is_cuda else torch.float64
        before, _ = _integral(pp, qq, lo, hi, shift, looks, points, opt_log_kv, dtype)
        used = points
        while pending.numel():
            used = min(used * 2, max_points)
            value, mass_error = _integral(pp, qq, lo, hi, shift, looks, used, opt_log_kv, dtype)
            converged = (torch.isfinite(value) & (mass_error <= 5.e-4)
                         & ((value - before).abs() <= absolute_tolerance + relative_tolerance * value))
            result[start + pending[converged]] = value[converged].float()
            if bool(converged.all()):
                break
            keep = ~converged
            pending, before = pending[keep], value[keep]
            pp, qq, lo, hi, shift = pp[:, keep], qq[:, keep], lo[keep], hi[keep], shift[keep]
            if used == max_points:
                args = (pp, qq, lo, hi, shift, looks)
                coarse, _ = _integral(*args, used, _precise_log_kv, torch.float64)
                fine, mass_error = _integral(*args, 2 * used, _precise_log_kv, torch.float64)
                stable = (torch.isfinite(fine) & (mass_error <= 5.e-6)
                          & ((fine - coarse).abs() <= absolute_tolerance + relative_tolerance * fine))
                if not bool(stable.all()):
                    raise FloatingPointError("Predictive KL quadrature did not converge for "
                                             f"{int((~stable).sum())} columns at {2 * used} points")
                result[start + pending] = fine.float()
                break
    return result
