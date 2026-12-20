"""Table II synthetic experiments."""
from statistics import mean

import numpy as np

from ._prior_js import gig_js

CORE = np.s_[40:104, 40:104]
STEP_CORE = np.s_[64:256, 64:256]


def posterior(prior, y, looks=4.):
    alpha, gamma, lam = prior
    return np.stack((alpha - looks, gamma + 2. * looks * y, lam))


def rmse(error):
    return float(np.sqrt(np.mean(error**2)))


def true_posterior(family, y):
    if family == "GIG":
        return np.stack((np.full_like(y, -4.5), 25. / 36. + 8. * y, np.full_like(y, 100. / 9.)))
    if family == "Gamma":
        return np.stack((np.full_like(y, 25. / 9. - 4.), 8. * y, np.full_like(y, 200. / 9.)))
    return np.stack((np.full_like(y, -79. / 9.), 2. * (17. / 18. + 4. * y), np.zeros_like(y)))


def divergence(post, oracle):
    # Both densities undergo the same physical change of units (mean = 0.25).
    factors = np.array([[1.0], [0.25], [4.0]])
    p, q = (field.reshape(3, -1) / factors for field in (post, oracle))
    return float(gig_js(p, q, chunk_size=64)[0].mean())


def jump_error(truth, estimate, direction):
    axis = 1 if direction == "vertical" else 0
    dx = np.diff(truth[STEP_CORE].astype(np.float64), axis=axis)
    dz = np.diff(estimate[STEP_CORE], axis=axis)
    # Preserve the sign of the true jump. Reversing a transition incurs a penalty.
    return float(np.abs(np.sign(dx[dx != 0]) * dz[dx != 0] / .9 - 1.).mean())


def score(section, sample, pred):
    """One score per fixture, with equal weights for the three CV regions."""
    if section == "1.1":
        return rmse(pred["mmse"][CORE] / sample["level"] - 1.)
    if section == "1.2":
        return jump_error(sample["truth"], pred["mmse"], sample["direction"])
    if section == "1.3":
        oracle = true_posterior(sample["family"], sample["observed"][CORE].astype(np.float64))
        return divergence(pred["post"][(slice(None),) + CORE], oracle)
    if section != "1.4":
        raise ValueError(section)
    idx = sample["indices"]
    prior = sample["prior"].reshape(3, -1)[:, idx]
    oracle = posterior(prior, sample["observed"].ravel()[idx])
    post = pred["post"].reshape(3, -1)[:, idx]
    region = sample["region"].ravel()[idx]
    return mean(divergence(post[:, region == k], oracle[:, region == k]) for k in range(3))
