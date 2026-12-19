"""Public inference and distribution queries for D4-GIG."""

from pathlib import Path

import numpy as np
import torch

from .aggregation.model import ResidualHead, scale_gig
from .aggregation.runtime import add_look, build_inputs, correct_gig, mean_gig
from .air_inference import load_air, predict_air
from .physics16 import MMSE_MAX, MMSE_MIN
from .predictive_kl import predictive_kl as _integrate_kl


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
DRAWS = 10


def _device(device):
    if device is None or device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def _support(values, valid):
    if valid is None:
        return np.ones(values.shape, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != values.shape:
        raise ValueError("The valid mask must have the same shape as the image.")
    return valid


class D4GIG:
    """Load the UrbanSAR or AIR backbone together with its learned head."""

    def __init__(self, preset="urbansar", *, device="auto", checkpoint=None, head=None):
        if preset not in ("urbansar", "air"):
            raise ValueError("Choose the 'urbansar' or 'air' preset.")
        if (checkpoint is None) != (head is None):
            raise ValueError("Supply both the backbone and its paired head.")
        checkpoint = checkpoint if checkpoint is not None else WEIGHTS / preset / "backbone.pth"
        head = head if head is not None else WEIGHTS / preset / "head.pth"
        self.preset = preset
        self.device = _device(device)
        if preset == "air":
            self.backbone, self.head = load_air(checkpoint, head, self.device)
        else:
            from .aggregation.runtime import load_base
            from .support16.checkpoint_io import load_weights

            self.backbone = load_base(checkpoint, self.device, expected_epoch=None)
            state = load_weights(head)
            if (state.get("base_sha256") != self.backbone.base_sha256
                    or state.get("checkpoint_epoch") != self.backbone.training_budget_epoch
                    or state.get("train_draws") != [DRAWS]):
                raise ValueError("Expected a ten-draw UrbanSAR head paired with this backbone.")
            self.head = ResidualHead().to(self.device)
            self.head.load_state_dict(state["head_state_dict"], strict=True)
            self.head.eval().requires_grad_(False)
        self.looks = self.backbone.looks

    @torch.no_grad()
    def predict(self, intensity, valid=None, *, seed=16042):
        """Return pre-C GIG, posterior GIG, clipped posterior mean and valid mask."""
        if np.iscomplexobj(intensity):
            raise ValueError("Expected linear intensity. Convert complex SLC samples to squared magnitude first.")
        intensity = np.asarray(intensity, dtype=np.float32)
        if intensity.ndim != 2 or min(intensity.shape) < 4:
            raise ValueError("Supply a 2-D linear intensity image at least 4 × 4 pixels in size.")
        valid = _support(intensity, valid)
        if self.preset == "air":
            return predict_air((self.backbone, self.head), intensity, valid, seed)

        observed = torch.from_numpy(np.ascontiguousarray(intensity))[None, None].to(self.device)
        support = torch.from_numpy(np.ascontiguousarray(valid))[None, None].to(self.device)
        support = support & observed.isfinite() & (observed > 0)
        groups, c = build_inputs(self.backbone, observed, support, int(seed), (DRAWS,))
        item = groups[DRAWS]
        prior = scale_gig(item.baseline, self.head(item.features))
        post = correct_gig(add_look(prior, c, self.looks / 4), observed, support)
        center = mean_gig(post).clamp(MMSE_MIN, MMSE_MAX)
        if not torch.isfinite(center[support]).all():
            raise FloatingPointError("The GIG posterior mean is nonfinite on a valid pixel.")
        return {
            "prior": prior.masked_fill(~support, float("nan"))[0].cpu().numpy(),
            "post": post.masked_fill(~support, float("nan"))[0].cpu().numpy(),
            "mmse": center.masked_fill(~support, float("nan"))[0, 0].cpu().numpy(),
            "valid": support[0, 0].cpu().numpy(),
        }


def _field(params):
    field = np.asarray(params, dtype=np.float64)
    if field.ndim != 3 or field.shape[0] != 3:
        raise ValueError("A GIG field must have shape (3, H, W) in alpha, gamma, lambda order.")
    return field


def _field_support(field):
    return np.isfinite(field).all(axis=0) & (field[1:] > 0).all(axis=0)


@torch.no_grad()
def mmse(params, valid=None, *, device="cpu", chunk=8192):
    """Return the GIG mean map in input intensity units without display clipping."""
    params = _field(params)
    keep = _support(params[0], valid) & _field_support(params)
    result = np.full(keep.shape, np.nan, dtype=np.float64)
    values = params[:, keep]
    if chunk < 1:
        raise ValueError("Chunk size must be positive.")
    device = _device(device)
    means = np.empty(values.shape[1], dtype=result.dtype)
    for start in range(0, means.size, chunk):
        end = min(start + chunk, means.size)
        batch = torch.from_numpy(values[:, start:end]).to(device)
        estimate = mean_gig(batch[None, :, None]).flatten()
        means[start:end] = estimate.cpu().numpy()
    if not np.isfinite(means).all() or (means <= 0).any():
        raise FloatingPointError("The GIG mean is outside the representable range.")
    result[keep] = means
    return result


@torch.no_grad()
def predictive_kl(post, pre, *, looks=4.0, valid=None, device="auto", **quadrature):
    """Return directed KL for the new-observation models, post relative to pre."""
    post, pre = _field(post), _field(pre)
    if post.shape != pre.shape:
        raise ValueError("Coregister both input fields on the same grid before computing KL.")
    keep = _support(post[0], valid) & _field_support(post) & _field_support(pre)
    result = np.full(keep.shape, np.nan, dtype=np.float32)
    device = _device(device)
    p = torch.from_numpy(post[:, keep]).to(device)
    q = torch.from_numpy(pre[:, keep]).to(device)
    result[keep] = _integrate_kl(p, q, looks=looks, **quadrature).cpu().numpy()
    return result
