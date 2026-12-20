"""Four-look prediction retaining the visible condition for predictive scoring."""

import numpy as np
import torch

from d4gig import D4GIG
from d4gig.aggregation.model import scale_gig
from d4gig.aggregation.runtime import add_look, build_inputs, correct_gig, load_base, mean_gig
from d4gig.physics16 import MMSE_MAX, MMSE_MIN, evaluate_g, prepare_observation, split_observation


def load_predictor(checkpoint, device, head_checkpoint=None):
    if device in (None, "auto"):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if head_checkpoint is None:
        return load_base(checkpoint, device, expected_epoch=30), None
    model = D4GIG("urbansar", device=device, checkpoint=checkpoint, head=head_checkpoint)
    if model.backbone.training_budget_epoch != 30:
        raise ValueError("The paper uses a 30-epoch training budget.")
    return model.backbone, model.head


def _ratio_splitter(ratios, count, image_shape):
    if (not isinstance(ratios, np.ndarray) or ratios.shape != (count, *image_shape) or ratios.dtype != np.float64
            or not np.isfinite(ratios).all() or ratios.min() <= 0 or ratios.max() >= 1):
        raise ValueError("Expected one FP64 Beta ratio field per split, with values in (0, 1).")
    draws = iter(ratios)

    def split(y, valid, looks, fraction, generator):
        u = torch.as_tensor(next(draws), device=y.device)[None, None]
        a = (y.double() * u / fraction).to(y.dtype)
        b = (y.double() * (1. - u) / (1. - fraction)).to(y.dtype)
        return a.masked_fill(~valid, 1.e-6), b.masked_fill(~valid, 1.e-6)

    return split


@torch.no_grad()
def predict(predictor, intensity, valid=None, seed=16042, *, split_ratios=None):
    """Return the prior, visible A or D, held-out target, posterior and reconstruction."""
    base, head = predictor
    observed = np.asarray(intensity, dtype=np.float32)
    if observed.ndim != 2:
        raise ValueError("Expected a 2-D linear intensity image.")
    y = torch.as_tensor(np.ascontiguousarray(observed), device=base.device)[None, None]
    invalid = None
    if valid is not None:
        invalid = ~torch.as_tensor(np.ascontiguousarray(valid, dtype=bool), device=base.device)[None, None]
    y, mask = prepare_observation(y, invalid)
    split = split_observation if split_ratios is None else _ratio_splitter(
        split_ratios, 1 if head is None else 11, observed.shape)
    if head is None:
        generator = torch.Generator(device=y.device).manual_seed(seed)
        condition, target = split(y, mask, 4., .5, generator)
        result = evaluate_g(base.model(condition, mask), target, mask, looks=2.)
        prior, post, restored = result["g"], result["posterior_g"], result["mmse"]
        looks = 2
    else:
        groups, target, condition = build_inputs(
            base, y, mask, seed, (10,), split_fn=split, return_condition=True)
        prior = scale_gig(groups[10].baseline, head(groups[10].features))
        post = correct_gig(add_look(prior, target), y, mask)
        restored = mean_gig(post).clamp(MMSE_MIN, MMSE_MAX)
        looks = 1
    return {
        "observed": observed,
        "valid": mask[0, 0].cpu().numpy(),
        "condition": condition[0, 0].cpu().numpy(),
        "target": target[0, 0].cpu().numpy(),
        "target_looks": looks,
        "prior": prior.masked_fill(~mask, torch.nan)[0].cpu().numpy(),
        "post": post.masked_fill(~mask, torch.nan)[0].cpu().numpy(),
        "mmse": restored.masked_fill(~mask, torch.nan)[0, 0].cpu().numpy(),
    }
