"""Explicit Gaussian MAP prior that preserves LayerNorm's identity gain.

Ordinary trainable parameters have prior mean zero.  A LayerNorm affine
weight has prior mean one, matching its identity initialization.  Affine
biases still have prior mean zero.  No parameter is exempt from the prior.
The module-type check also works through AveragedModel.module wrappers.
"""
import math

import torch
from torch import nn


PRIOR_POLICY = "gaussian-layernorm-gain-mean-one-other-parameters-mean-zero-v1"


def _layernorm_weights(model):
    return {id(module.weight) for module in model.modules()
            if isinstance(module, nn.LayerNorm) and module.weight is not None}


def gaussian_prior(model, l2_weight):
    """Return lambda/2 times squared deviations from fixed prior means.

    This scalar remains in the autograd graph during training.  The caller
    adds it exactly once to the data loss, then clips their combined gradient.
    The paired Adam optimizer must have weight_decay=0.
    """
    if not math.isfinite(float(l2_weight)) or l2_weight < 0:
        raise ValueError("l2_weight must be finite and nonnegative")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("Gaussian prior requires trainable model parameters")
    zero = parameters[0].new_zeros(())
    if l2_weight == 0:
        return zero
    identity_weights = _layernorm_weights(model)
    squared = sum(((parameter - 1.0).square().sum()
                   if id(parameter) in identity_weights else parameter.square().sum()
                   for parameter in parameters), zero)
    return 0.5 * float(l2_weight) * squared


def validate_optimizer_prior(optimizer):
    """Reject optimizer decay so the explicit Gaussian prior cannot double up."""
    if optimizer is None:
        return
    for index, group in enumerate(optimizer.param_groups):
        if float(group.get("weight_decay", 0.0)) != 0.0:
            raise ValueError("Explicit Gaussian MAP requires Adam weight_decay=0; "
                             "parameter group %d would apply the prior twice" % index)


@torch.no_grad()
def parameter_diagnostics(model):
    """Report gain and first-convolution magnitudes once at epoch completion.

    Scalar tensors transfer to the host together, avoiding a per-parameter or
    per-batch sequence of CUDA .item() synchronizations.
    """
    layernorms = [(name, module) for name, module in model.named_modules()
                  if isinstance(module, nn.LayerNorm) and module.weight is not None]
    first_conv = next(((name, module) for name, module in model.named_modules()
                       if isinstance(module, nn.Conv2d)), None)
    tensors, labels = [], []
    if layernorms:
        gains = torch.cat([module.weight.detach().reshape(-1) for _, module in layernorms])
        tensors.extend((gains.abs().mean(), gains.abs().min(),
                        (gains - 1.0).square().mean().sqrt()))
        labels.extend(("ln_gain_abs_mean", "ln_gain_abs_min", "ln_gain_deviation_rms"))
    if first_conv is not None:
        tensors.append(first_conv[1].weight.detach().square().sum().sqrt())
        labels.append("first_conv_weight_l2")
    # Epoch-end monitoring only: this does not alter the prior or optimizer.
    contract = model
    while not hasattr(contract, "backbone") and hasattr(contract, "module"):
        contract = contract.module
    unet = getattr(getattr(contract, "backbone", None), "causal_unet", None)
    if unet is not None:
        for index, downsample in enumerate(unet.downsample):
            if getattr(downsample, "mode", None) == "haar":
                tensors.extend((downsample.gamma.detach().double(),
                                downsample.proj.weight.detach().double().norm()))
                labels.extend(("haar_stage%d_gain" % (index + 1),
                               "haar_stage%d_projection_norm" % (index + 1)))
        tensors.extend((unet.bottleneck.qkv.weight.detach().double().norm(),
                        unet.bottleneck.out[0].weight.detach().double().norm(),
                        unet.encoder[-1].layers[0].weight.detach().double().norm()))
        labels.extend(("bottleneck_qkv_norm", "bottleneck_output_projection_norm",
                       "deepest_encoder_first_conv_norm"))
    values = torch.stack(tensors).cpu().tolist() if tensors else []
    result = dict(zip(labels, values))
    result.update(layernorm_modules=len(layernorms),
                  first_conv_name=first_conv[0] if first_conv else None)
    if unet is not None:
        result["highest_resolution_skip"] = bool(getattr(unet, "highest_skip", True))
    return result
