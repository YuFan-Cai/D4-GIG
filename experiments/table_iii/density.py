"""Conditional histogram fit in the original intensity coordinate."""

import numpy as np
from scipy.special import kve

from .data import centers


def scaled_log_k(order, argument):
    """Evaluate log(exp(x) K_v(x)), with a recurrence for overflowed orders."""
    v, x = np.broadcast_arrays(np.abs(order), argument)
    out = np.log(kve(v, x))
    bad = ~np.isfinite(out)
    if bad.any():
        a, b = v[bad], x[bad]
        n = np.floor(a).astype(np.int64)
        if n.max() > 4096:
            raise ArithmeticError("Order outside the supported recurrence range.")
        frac = a - n
        lower = np.log(kve(frac, b))
        upper = np.log(kve(frac + 1, b))
        values = np.where(n == 0, lower, upper)
        for j in range(1, int(n.max())):
            lower, upper = upper, np.logaddexp(lower, upper + np.log(2 * (frac + j) / b))
            values[n == j + 1] = upper[n == j + 1]
        out[bad] = values
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite Bessel normalization.")
    return out


def conditional_cdf(params, condition, edges, looks):
    """Average P(Y <= edge | visible) for the 2+2 or 3+1 split."""
    params, condition, edges = (np.asarray(x, dtype=np.float64) for x in (params, condition, edges))
    if (looks not in (1, 2) or condition.ndim != 1 or not condition.size
            or params.shape != (3, condition.size) or np.any(params[1:] <= 0)
            or np.any(condition <= 0) or edges.ndim != 1 or len(edges) < 2
            or np.any(np.diff(edges) <= 0)
            or not all(np.isfinite(x).all() for x in (params, condition, edges))):
        raise ValueError("Expected valid GIG parameters, positive conditions and ordered bin edges.")
    total = np.zeros_like(edges)
    for start in range(0, len(condition), 256):
        part = slice(start, start + 256)
        a, g, c = params[:, part, None]
        # Conditional target threshold times its Gamma rate (in units of 1/X).
        t = np.maximum(4 * edges[None] - (4 - looks) * condition[part, None], 0.)
        shifted = g + 2 * t
        x0, x = np.sqrt(g * c), np.sqrt(shifted * c)
        norm = scaled_log_k(a, x)
        log_sf = .5 * a * np.log1p(2 * t / g) + norm - scaled_log_k(a, x0) - 2 * t * c / (x + x0)
        if looks == 2:
            # Integrate the second term in exp(-t/X) (1 + t/X) against the GIG.
            with np.errstate(divide="ignore"):
                term = np.log(t) + .5 * np.log(c / shifted) + scaled_log_k(a - 1, x) - norm
            log_sf += np.logaddexp(0., term)
        if not np.isfinite(log_sf).all() or log_sf.max() > 1e-9:
            raise ArithmeticError("Invalid predictive survival probabilities.")
        cdf = np.where(t > 0, -np.expm1(np.minimum(log_sf, 0.)), 0.)
        if np.diff(cdf, axis=1).min() < -1e-9:
            raise ArithmeticError("Predictive CDF is not monotone.")
        total += cdf.sum(axis=0)
    return total / len(condition)


def density_rmse(image, valid, result):
    """Density RMSE in the units reported in Table III (10^-3)."""
    pixels = centers(valid)
    edges = np.linspace(np.nanmin(image), np.nanmax(image), 201, dtype=np.float64)
    core = image[5:507, 5:507]
    empirical = np.histogram(core, bins=edges)[0] / core.size
    params = result["prior"].reshape(3, -1)[:, pixels]
    visible = result["condition"].ravel()[pixels]
    cdf = conditional_cdf(params, visible, edges, result["target_looks"])
    # [0, 1000] / 200 bins gives width 5. Keep the predictive tails outside the range.
    return float(1000 * np.sqrt(np.mean(((np.diff(cdf) - empirical) / 5.) ** 2)))
