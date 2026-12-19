"""Pixelwise G-mixture likelihood, posterior MMSE and normalized GIG density.

Flattened interfaces use g=[K,3,N], log_weights=[K,N], z=[N].  The optimized
50-point Bessel routine uses p=3.12 and offset=1e-6.  These helpers do not clip an
observation, parameter or posterior mean; the caller owns numerical protection.
"""
import math

import torch
from torch.nn import functional as F

if __package__:
    from . import Loss_torch as Loss
else:
    import Loss_torch as Loss


def _parameters(g):
    if g.ndim != 3 or g.shape[1] != 3 or min(g.shape[0], g.shape[2]) < 1:
        raise ValueError("Expected G component parameters [K,3,N]")
    if not g.is_floating_point() or not bool(torch.isfinite(g).all()):
        raise ValueError("G parameters must be finite floating-point values")
    alpha, gamma, lam = g.unbind(dim=1)
    if bool((gamma <= 0).any()) or bool((lam <= 0).any()):
        raise ValueError("G gamma and lambda must be strictly positive")
    return alpha, gamma, lam


def _bessel(order, argument):
    shape = argument.shape
    return Loss.opt_log_kv(order.reshape(-1), argument.reshape(-1)).reshape(shape)


def _prior_normalizer(alpha, gamma, lam, cache=None):
    """Already-validated internal path; avoid repeated device readbacks."""
    if cache is not None and "prior_log_normalizer" in cache:
        if cache["prior_log_normalizer"].shape != alpha.shape:
            raise ValueError("Cached GIG normalizer shape does not match component parameters")
        return cache
    output = {} if cache is None else dict(cache)
    prior_log_k = _bessel(alpha, torch.sqrt(gamma * lam))
    output.update(prior_log_k=prior_log_k,
                  prior_log_normalizer=(0.5 * alpha * (lam.log() - gamma.log())
                                        - math.log(2.0) - prior_log_k))
    return output


def prior_normalizer(g, cache=None):
    """Cache the GIG log-normalizer once per component and pixel.

    A supplied cache must correspond to exactly the same parameter tensor.
    Cached values retain their graph; teacher detachment belongs to the caller.
    """
    return _prior_normalizer(*_parameters(g), cache=cache)


def _observation_terms(g, observed, looks, include_mean):
    alpha, gamma, lam = _parameters(g)
    if (observed.ndim != 1 or observed.numel() != g.shape[2]
            or not observed.is_floating_point()
            or not bool(torch.isfinite(observed).all()) or bool((observed <= 0).any())):
        raise ValueError("observed must contain finite positive intensities [N]")
    if observed.device != g.device or observed.dtype != g.dtype:
        raise ValueError("Observations and G parameters must share dtype and device")
    if not math.isfinite(float(looks)) or looks <= 0:
        raise ValueError("looks must be finite and positive")
    l = observed.new_tensor(float(looks))
    posterior_b = gamma + 2.0 * l * observed[None]
    argument = torch.sqrt(lam * posterior_b)
    # Preserve the three original sequential calls: packing their 50-point
    # workspaces together did not consistently improve full-image CPU timing.
    cache = _prior_normalizer(alpha, gamma, lam)
    posterior_log_k = _bessel(alpha - l, argument)
    log_prob = (l * l.log() - torch.lgamma(l) + (l - 1.0) * observed.log()[None]
                + 0.5 * l * lam.log() - 0.5 * alpha * gamma.log()
                + 0.5 * (alpha - l) * posterior_b.log()
                + posterior_log_k - cache["prior_log_k"])
    cache.update(posterior_b=posterior_b, posterior_argument=argument,
                  posterior_log_k=posterior_log_k)
    component_log_mean = None
    if include_mean:
        component_log_mean = (0.5 * (posterior_b.log() - lam.log())
                              + _bessel(alpha - float(looks) + 1.0, argument)
                              - posterior_log_k)
    return log_prob, cache, component_log_mean


def component_log_prob(g, observed, looks=4.0, return_cache=False):
    """Return each G intensity log-density [K,N], without averaging pixels."""
    log_prob, cache, _ = _observation_terms(g, observed, looks, include_mean=False)
    return (log_prob, cache) if return_cache else log_prob


def mixture_observation(g, log_weights, observed, looks=4.0):
    """Evaluate marginal likelihood and exact model posterior mixture mean.

    Responsibilities are observation-dependent posterior component weights,
    rather than the prior mixture probabilities.  K=1 reduces to the original
    single-G likelihood and GIG posterior-mean formula.
    """
    if log_weights.shape != (g.shape[0], g.shape[2]):
        raise ValueError("Expected log_weights [K,N]")
    if (log_weights.device != g.device or log_weights.dtype != g.dtype
            or not bool(torch.isfinite(log_weights).all())):
        raise ValueError("Finite log weights must share parameter dtype and device")
    normalized_weights = F.log_softmax(log_weights, dim=0)
    component_logp, cache, component_log_mean = _observation_terms(
        g, observed, looks, include_mean=True)
    log_joint = normalized_weights + component_logp
    # A singleton mixture has no reduction to perform.  The log-softmax paths
    # below still retain the original zero gradients to the mixture logits.
    log_prob = log_joint[0] if g.shape[0] == 1 else torch.logsumexp(log_joint, dim=0)
    log_responsibilities = F.log_softmax(log_joint, dim=0)
    posterior_means = log_responsibilities + component_log_mean
    log_mean = (posterior_means[0] if g.shape[0] == 1
                else torch.logsumexp(posterior_means, dim=0))
    return dict(log_prob=log_prob, log_weights=normalized_weights,
                component_log_prob=component_logp,
                responsibilities=log_responsibilities.exp(),
                log_responsibilities=log_responsibilities,
                component_log_mean=component_log_mean, log_mean=log_mean,
                prior_log_normalizer=cache["prior_log_normalizer"], cache=cache)


def gig_log_prob(g, xgrid, cache=None, return_cache=False):
    """Return normalized physical-X GIG densities [K,G,N] in log space.

    xgrid is [G,N] and must be shared across compared distributions.  Its log-X
    Jacobian is deliberately absent here; a JS log-grid integrator adds log(x).
    The expensive Bessel normalizer is computed once per [K,N], not per grid
    point.  A supplied matching cache avoids even that repeated computation.
    """
    alpha, gamma, lam = _parameters(g)
    if (xgrid.ndim != 2 or xgrid.shape[1] != g.shape[2] or xgrid.shape[0] < 1
            or xgrid.device != g.device or xgrid.dtype != g.dtype
            or not bool(torch.isfinite(xgrid).all()) or bool((xgrid <= 0).any())):
        raise ValueError("Expected finite positive xgrid [G,N] matching parameter dtype/device")
    cache = _prior_normalizer(alpha, gamma, lam, cache=cache)
    log_density = (cache["prior_log_normalizer"][:, None, :]
                   + (alpha[:, None, :] - 1.0) * xgrid.log()[None, :, :]
                   - 0.5 * (gamma[:, None, :] / xgrid[None, :, :]
                            + lam[:, None, :] * xgrid[None, :, :]))
    return (log_density, cache) if return_cache else log_density
