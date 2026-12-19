"""Native single-look AIR inference on linear intensity arrays."""

from hashlib import sha256
import math

import numpy as np
import torch

from .aggregation.model import ResidualHead, scale_gig
from .aggregation.runtime import add_look, build_inputs, correct_gig, mean_gig
from .physics16 import prepare_observation
from .predictor16 import Predictor16
from .support16.checkpoint_io import load_weights


LOOKS = 1.0
HELDOUT_LOOKS = 0.25
DRAWS = 10


def load_air(checkpoint, head_checkpoint, device='cpu'):
    """Load a matched AIR backbone and learned aggregation head."""
    estimator = Predictor16(checkpoint, device=device)
    multiplier = float(estimator.run_config.get('air_intensity_multiplier', 0.))
    if ((estimator.looks, estimator.input_looks, estimator.target_looks) != (LOOKS, 0.5, 0.5)
            or estimator.model_config.get('edge_gate_source_looks') != 0.5
            or not math.isfinite(multiplier) or multiplier <= 0.):
        raise ValueError('Expected a calibrated AIR backbone trained at L=1.')

    payload = load_weights(head_checkpoint)
    settings = payload.get('config', {})
    if (settings.get('backbone_sha256') != sha256(estimator.checkpoint.read_bytes()).hexdigest()
            or settings.get('backbone_epochs') != estimator.epoch
            or settings.get('split_sha256') != estimator.run_config.get('air_split_sha256')
            or settings.get('looks') != LOOKS or settings.get('draws') != DRAWS
            or settings.get('intensity_multiplier') != multiplier
            or not 1 <= payload.get('step', 0) <= settings.get('steps', 0)):
        raise ValueError('Expected the ten-draw AIR aggregation head paired with this backbone.')

    head = ResidualHead().to(estimator.device)
    head.load_state_dict(payload['head_state_dict'], strict=True)
    head.eval().requires_grad_(False)
    estimator.model.requires_grad_(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return estimator, head


def air_tile_seed(tile_id, polarization_index=0, seed=16042):
    """Derive the seed used for one polarization in the archived AIR evaluation."""
    prefix = sha256(f'{seed}/{tile_id}'.encode()).digest()[:8]
    return int.from_bytes(prefix, 'little') % (2 ** 63) + polarization_index * 7919


@torch.no_grad()
def predict_air(engine, intensity, valid=None, seed=16042):
    """Return the pre-C GIG, final posterior GIG, MMSE and valid mask.

    Input is one two-dimensional native linear intensity array, such as I²+Q².
    Each GIG field has channels (alpha, gamma, lambda) in the original input
    units. Invalid pixels have NaN parameters and MMSE.
    """
    estimator, head = engine
    intensity = np.asarray(intensity, dtype=np.float32)
    if intensity.ndim != 2:
        raise ValueError('Expected a two-dimensional linear intensity array.')

    multiplier = float(estimator.run_config['air_intensity_multiplier'])
    observed = torch.as_tensor(np.ascontiguousarray(intensity), device=estimator.device)[None, None]
    invalid = None
    if valid is not None:
        valid = np.ascontiguousarray(valid, dtype=bool)
        if valid.shape != intensity.shape:
            raise ValueError('The valid mask must have the same shape as the input.')
        invalid = ~torch.as_tensor(valid, device=estimator.device)[None, None]
    observed, support = prepare_observation(observed * multiplier, invalid)

    aggregates, heldout = build_inputs(estimator, observed, support, int(seed), (DRAWS,))
    aggregate = aggregates[DRAWS]
    prior = scale_gig(aggregate.baseline, head(aggregate.features))
    post = correct_gig(add_look(prior, heldout, HELDOUT_LOOKS), observed, support)

    support = support[0, 0]
    prior_values = prior[0, :, support]
    post_values = post[0, :, support]
    for values in (prior_values, post_values):
        if not bool(torch.isfinite(values).all() & (values[1:] > 0).all()):
            raise FloatingPointError('Invalid AIR GIG parameters on a supported pixel.')

    center = mean_gig(post_values[None, :, None, :]).reshape(-1)
    if not bool((torch.isfinite(center) & (center > 0.)).all()):
        center = mean_gig(post_values[None, :, None, :].double()).reshape(-1)
        if not bool((torch.isfinite(center) & (center > 0.)).all()):
            raise FloatingPointError('Invalid AIR posterior mean on a supported pixel.')

    mmse = observed.new_full(support.shape, float('nan'))
    mmse[support] = (center.clamp(4.e-5, 1.e3) / multiplier).to(mmse.dtype)
    result = {'valid': support.cpu().numpy(), 'mmse': mmse.cpu().numpy()}
    for name, values in (('prior', prior_values), ('post', post_values)):
        factor = values.new_tensor((1., 1. / multiplier, multiplier))[:, None]
        native = values * factor
        if not bool(torch.isfinite(native).all() & (native[1:] > 0).all()):
            raise FloatingPointError('AIR GIG parameters exceed the representable native intensity range.')
        field = observed.new_full((3, *support.shape), float('nan'))
        field[:, support] = native
        result[name] = field.cpu().numpy()
    return result
