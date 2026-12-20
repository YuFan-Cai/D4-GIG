"""Log-intensity quadrature and normalizer from the paper evaluation."""
from scipy import special
from functools import lru_cache
import math
import numpy as np


class MMDQuadratureError(FloatingPointError):
    """The requested numerical accuracy could not be validated."""


@lru_cache(maxsize=32)
def _rule(order):
    return np.polynomial.legendre.leggauss(order)


def _validate(value, label):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != 3 or a.shape[1] < 1:
        raise ValueError(label + " must have shape [3,N], N >= 1")
    if (not np.isfinite(a).all() or np.any(a[1] <= 0) or np.any(a[2] < 0)
            or np.any((a[2] == 0) & (a[0] >= 0))):
        raise ValueError(label + " needs finite parameters, gamma>0, lambda>=0; lambda=0 requires alpha<0")
    return a


def _geometry(g):
    alpha, gamma, lam = g
    with np.errstate(divide="ignore"):
        lg, ll = np.log(gamma), np.log(lam)
    b = np.exp(.5 * (lg + ll))
    d = np.hypot(alpha, b)
    with np.errstate(divide="ignore"):
        la = np.log(np.abs(alpha))
    log_sum = np.logaddexp(np.log(d), la)
    mode = np.where(alpha >= 0, log_sum - ll, lg - log_sum)
    left = np.exp(lg - mode)
    right = np.exp(ll + mode)
    if not (np.isfinite(mode).all() and np.isfinite(d).all()
            and np.all(d > 0) and np.isfinite(left).all() and np.isfinite(right).all()):
        raise MMDQuadratureError("GIG log-X mode/curvature is not representable in float64")
    return dict(alpha=alpha, mode=mode, curvature=d, left=left, right=right,
                slope=alpha + .5 * left - .5 * right)


def _expm1_minus_x(x):
    """Accurate nonnegative exp(x)-1-x, including the concentrated-prior limit."""
    with np.errstate(over="ignore", invalid="ignore"):
        direct = np.expm1(x) - x
        series = x*x * (.5 + x*(1/6 + x*(1/24 + x*(1/120 + x/720))))
    return np.where(np.abs(x) < 1e-3, series, direct)


def _log_shape(geom, delta):
    # Shape relative to its log-mode value; no large normalizer cancellation.
    # Explicitly omit zero-coefficient terms at the inverse-Gamma boundary;
    # multiplying 0 by exp(large delta) would otherwise produce a false NaN.
    def multiply(weight, value):
        result = np.zeros_like(value)
        np.multiply(weight, value, out=result, where=(weight != 0))
        return result
    with np.errstate(over="ignore", invalid="ignore"):
        value = (geom["slope"] * delta
                 - .5 * (multiply(geom["left"], _expm1_minus_x(-delta))
                         + multiply(geom["right"], _expm1_minus_x(delta))))
    if np.isnan(value).any() or np.isposinf(value).any():
        raise MMDQuadratureError("Nonfinite log-X shape evaluation")
    return value


def _logsumexp(a, axis=0):
    peak = np.max(a, axis=axis, keepdims=True)
    if not np.isfinite(peak).all():
        raise MMDQuadratureError("Quadrature could not resolve positive probability mass")
    return np.squeeze(peak, axis=axis) + np.log(np.exp(a - peak).sum(axis=axis))


def _edges(geoms, widths_left, widths_right):
    modes = np.stack([g["mode"] for g in geoms])
    centre = modes.mean(axis=0)
    relative_modes = modes - centre
    edges = np.concatenate((relative_modes - widths_left, relative_modes,
                            relative_modes + widths_right), axis=0)
    edges.sort(axis=0)
    if not np.isfinite(edges).all():
        raise MMDQuadratureError("Log-X integration boundaries overflowed")
    return edges, relative_modes


def _integrate(geoms, edges, modes, budget, cap):
    segments = edges.shape[0] - 1
    order = min(max(8, int(math.ceil(budget / segments))), cap // segments)
    if order < 8:
        raise ValueError("max_points is too small for the shared segmented grid")
    nodes, weights = _rule(order)
    half = .5 * (edges[1:] - edges[:-1])
    centre = .5 * (edges[1:] + edges[:-1])
    grid = (centre[:, None, :] + half[:, None, :] * nodes[None, :, None]).reshape(-1, edges.shape[1])
    weights = (half[:, None, :] * weights[None, :, None]).reshape(grid.shape)
    with np.errstate(divide="ignore"):
        logw = np.log(weights)
    masses, log_integrals = [], []
    for index, geom in enumerate(geoms):
        logmass = _log_shape(geom, grid - modes[index]) + logw
        logi = _logsumexp(logmass)
        masses.append(np.exp(logmass - logi))
        log_integrals.append(logi)
    return grid, masses, np.stack(log_integrals), order * segments


def _tail_logs(geom, boundary_delta, log_integral, left):
    log_shape = _log_shape(geom, boundary_delta)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        derivative = (geom["alpha"] + .5 * np.exp(np.log(geom["left"])-boundary_delta)
                      - .5 * np.exp(np.log(geom["right"])+boundary_delta))
        outward = derivative if left else -derivative
        bound = log_shape - np.log(outward) - log_integral
    return np.where(outward > 0, bound, np.inf)


def _tails(geoms, edges, modes, log_integrals):
    left, right = [], []
    for i, geom in enumerate(geoms):
        left.append(_tail_logs(geom, edges[0] - modes[i], log_integrals[i], True))
        right.append(_tail_logs(geom, edges[-1] - modes[i], log_integrals[i], False))
    return np.stack(left), np.stack(right)


def log_bessel_k(order, argument):
    """log(K_order(argument)), with a positive recurrence if kve overflows.

    K is even in its order. Recurrence from orders in [0,2) avoids the
    overflow of kve at high orders without clipping a density or parameter.
    Inputs outside the mathematical domain produce NaN explicitly.
    """
    v, x = np.broadcast_arrays(np.abs(np.asarray(order, float)),
                               np.asarray(argument, float))
    with np.errstate(all="ignore"):
        ans = np.log(special.kve(v, x)) - x
    bad = (~np.isfinite(ans)) & np.isfinite(v) & np.isfinite(x) & (x > 0)
    if np.any(bad):
        vv, xx = v[bad], x[bad]
        n = np.floor(vv).astype(np.int64)
        frac = vv - n
        with np.errstate(all="ignore"):
            a = np.log(special.kve(frac, xx))
            b = np.log(special.kve(frac + 1, xx))
        result = np.where(n == 0, a, b)
        # Explicit computational limit; no fabricated finite fallback.
        for j in range(1, min(int(n.max(initial=0)), 4096)):
            c = np.logaddexp(a, np.log(2 * (frac + j) / xx) + b)
            a, b = b, c
            result = np.where(n == j + 1, c, result)
        result = np.where(n > 4096, np.nan, result) - xx
        # Large-x asymptotic, used only where the base kve itself failed.
        asym = (xx > 1e7) & (xx > 1e4 * (vv * vv + 1))
        t = (4 * vv * vv - 1) / (8 * xx)
        approx = .5 * (np.log(np.pi / 2) - np.log(xx)) - xx + np.log1p(t)
        result = np.where(~np.isfinite(result) & asym, approx, result)
        ans = np.array(ans, copy=True)
        ans[bad] = result
    return np.where((x > 0) & np.isfinite(x) & np.isfinite(v), ans, np.nan)
