"""Frozen backbone inference and shared 3+1 aggregation for training and evaluation."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import torch

from .model import make_features, scale_gig

from ..backend16.Loss_torch import opt_log_kv
from ..backend16.map_numerical_guard import protect_g_output
from ..overlap_checker import correct_prior as correct_gig
from ..physics16 import evaluate_g, prepare_observation, split_observation
from ..predictor16 import Predictor16
from ..support16.checkpoint_io import load_weights


@dataclass
class Aggregate:
    geometric: torch.Tensor
    baseline: torch.Tensor
    features: torch.Tensor
    log_baseline_mean: torch.Tensor


def load_base(checkpoint, device='cuda:0', *, expected_epoch=30):
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    fingerprint = sha256(checkpoint.read_bytes()).hexdigest()
    payload = load_weights(checkpoint)
    if payload.get('experiment') != '16_GR2R_G_D4_EdgeGate':
        raise ValueError('Expected a D4-GIG EdgeGate checkpoint.')
    predictor = Predictor16(checkpoint, device=device)
    budget = predictor.epoch
    if payload.get('checkpoint_kind') == 'best-through-budget':
        budget = payload.get('training_budget_epoch')
        if not isinstance(budget, int) or not 1 <= predictor.epoch <= budget:
            raise ValueError('Invalid selected epoch for the best-through-budget backbone.')
    if ((expected_epoch is not None and budget != expected_epoch)
            or (predictor.looks, predictor.input_looks, predictor.target_looks) != (4., 2., 2.)):
        raise ValueError('Expected the requested budget, four looks and the original two-look source.')
    predictor.training_budget_epoch = budget
    predictor.base_sha256 = fingerprint
    predictor.model.eval().requires_grad_(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return predictor


def add_look(params, observed, looks=1.):
    result = params.clone()
    result[:,0] -= looks
    result[:,1] += 2.*looks*observed[:,0]
    return result


def mean_gig(params):
    alpha, gamma, lam = params.unbind(dim=1)
    arg = (gamma*lam).sqrt().flatten()
    ratio = (opt_log_kv((alpha+1.).flatten(),arg)-opt_log_kv(alpha.flatten(),arg)).reshape_as(alpha)
    return (.5*(gamma.log()-lam.log())+ratio).exp()[:,None]


def heldout_nll(params, c, valid):
    return evaluate_g(params, c, valid, looks=1.)['losses'].mean()


@torch.no_grad()
def build_inputs(predictor, y, valid, seed, counts, draw_chunk=2, *,
                 split_fn=split_observation, return_condition=False):
    """Build prefix aggregates from visible D; C never enters them."""
    counts = sorted(set(counts))
    if not counts or counts[0] < 1 or draw_chunk < 1:
        raise ValueError('At least one positive split count and chunk size are required.')
    y, valid = prepare_observation(y, ~valid.bool())

    def generator(value):
        return torch.Generator(device=y.device).manual_seed(value)

    looks = predictor.looks
    d, c = split_fn(y, valid, looks, .75, generator(seed))
    batch = y.shape[0]
    gh = (batch, 3, *y.shape[-2:])
    total_g = y.new_zeros(gh, dtype=torch.float64)
    total_m = torch.zeros_like(y, dtype=torch.float64)
    total_log = torch.zeros_like(total_m)
    total_log2 = torch.zeros_like(total_m)
    start = 0
    results = {}

    for count in counts:
        while start < count:
            end = min(count, start + draw_chunk)
            pairs = [split_fn(d, valid, .75*looks, 2./3., generator(seed + (j+1)*1_000_003))
                     for j in range(start, end)]
            source = torch.cat([a for a, _ in pairs])
            update = torch.cat([b for _, b in pairs])
            support = valid.repeat(end-start,1,1,1)
            components = add_look(protect_g_output(predictor.model(source, support)), update, .25*looks)
            m = mean_gig(components)
            if not bool((torch.isfinite(m) & (m > 0.)).all()):
                raise FloatingPointError('Nonfinite frozen GIG mean')
            m = m.reshape(end-start, batch, 1, *y.shape[-2:]).double()
            log_m = m.log()
            total_g += components.reshape(end-start,*gh).sum(0,dtype=torch.float64)
            total_m += m.sum(0)
            total_log += log_m.sum(0)
            total_log2 += log_m.square().sum(0)
            start = end

        geometric = (total_g/count).float()
        mixture_mean = (total_m/count).float()
        geometric_mean = mean_gig(geometric)
        log_var = (total_log2/count - (total_log/count).square()).clamp_min(0.).float()
        log_ratio = mixture_mean.log()-geometric_mean.log()
        baseline = scale_gig(geometric, log_ratio)
        features = make_features(geometric, mixture_mean, geometric_mean, log_var, valid)
        results[count] = Aggregate(geometric, baseline, features, mixture_mean.log())
    return (results, c, d) if return_condition else (results, c)
