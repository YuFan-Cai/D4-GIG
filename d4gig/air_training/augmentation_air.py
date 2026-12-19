"""Train on six native AIR views and two single-look synthetic views per step."""

from hashlib import sha256
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from d4gig.synthetic import (
    CV_MAX, CV_MIN, HOMOGENEOUS_FRACTION, IID_FAMILIES, MEAN_MAX, MEAN_MIN,
    STRUCTURED_FRACTION, _latent_field, _structured_field, family_probabilities,
)
from d4gig.physics16 import (distribution_loss, evaluate_g, normalizers, prepare_observation,
                       spatial_tv, split_observation)
from d4gig.support16.gaussian_prior import gaussian_prior
from d4gig.support16.progress import progress_options

PATCH = 256
OPTICAL_FLOOR, CLEAN_MAX = 4e-5, 10.
LOOK_PAIR = (.5, .5)


def optical_power(image, rng, maximum=CLEAN_MAX):
    width, height = image.size
    if min(width, height) < PATCH:
        return None
    x = int(rng.integers(width - PATCH + 1))
    y = int(rng.integers(height - PATCH + 1))
    crop = image.crop((x, y, x + PATCH, y + PATCH))
    encoded = np.asarray(crop.convert('L'), dtype=np.float32)
    return (encoded * np.float32(maximum / 255.)).clip(OPTICAL_FLOOR, maximum)


def usable(x):
    return x is not None and np.isfinite(x).all() and (x > 0).mean() >= .98


class VirtualPool:
    def __init__(self, root, seed, maximum=CLEAN_MAX):
        root = Path(root).resolve(strict=True)
        self.maximum = maximum
        self.paths = sorted(path for path in root.rglob('*') if path.is_file()
                            and path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
                            and not any('noisy' in part.lower() for part in path.relative_to(root).parts))
        if len(self.paths) < 4:
            raise ValueError('At least four clean Virtual-SAR-compatible images are required')
        digest = sha256()
        for path in self.paths:
            digest.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
            digest.update(sha256(path.read_bytes()).digest())
        self.digest = digest.hexdigest()
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7201]))
        means = []
        for index in rng.permutation(len(self.paths))[:128]:
            with Image.open(self.paths[index]) as image:
                field = optical_power(image, rng, self.maximum)
            if usable(field):
                means.append(float(field[field > 0].mean()))
        if len(means) < 4:
            raise ValueError('Need four 256 × 256 clean images with at least 98% positive support')
        self.median_reference_mean = float(np.median(means))

    def sample(self, rng, augment):
        for index in rng.permutation(len(self.paths)):
            with Image.open(self.paths[index]) as image:
                field = optical_power(image, rng, self.maximum)
            if not usable(field):
                continue
            if augment:
                field = np.rot90(field, int(rng.integers(4)))
                field = field[::1 - 2 * int(rng.integers(2)), ::1 - 2 * int(rng.integers(2))]
            return field
        raise ValueError('No clean Virtual-SAR crop passed the positive support check')

    def policy(self):
        return dict(real_per_batch=6, virtual_per_batch=1, procedural_per_batch=1,
                    optical_patch=PATCH, procedural_patch=PATCH, clean_files=len(self.paths),
                    clean_pool_sha256=self.digest, optical_gain=self.maximum / 255.,
                    optical_reference_bounds=[OPTICAL_FLOOR, self.maximum],
                    optical_mapping='Encoded 8-bit grayscale times optical maximum/255 with positive floor',
                    optical_median_reference_mean=self.median_reference_mean,
                    procedural_reference_max=CLEAN_MAX,
                    synthetic_observed_upper_clip=None,
                    real_looks=dict(A=LOOK_PAIR[0], B=LOOK_PAIR[1]),
                    virtual_looks=dict(A=LOOK_PAIR[0], B=LOOK_PAIR[1]),
                    procedural_looks=dict(A=LOOK_PAIR[0], B=LOOK_PAIR[1]),
                    procedural_probabilities=family_probabilities())


def procedural(rng):
    mean = math.exp(rng.uniform(math.log(MEAN_MIN), math.log(MEAN_MAX)))
    cv = rng.uniform(CV_MIN, CV_MAX)
    size = PATCH, PATCH
    if rng.random() < HOMOGENEOUS_FRACTION:
        family = 'homogeneous'
        field = _latent_field(rng, family, mean, cv, size)
    elif rng.random() < STRUCTURED_FRACTION:
        family, field = _structured_field(rng, mean, size)
    else:
        family = str(rng.choice(IID_FAMILIES))
        field = _latent_field(rng, family, mean, cv, size)
    return family, np.minimum(field, CLEAN_MAX)


def synthesize(field, pair, rng, device):
    looks = sum(pair)
    noise = rng.gamma(looks, 1. / looks, size=field.shape)
    observed = torch.from_numpy((field * noise).astype(np.float32))[None, None].to(device)
    target = torch.from_numpy(field.astype(np.float32))[None, None].to(device)
    return prepare_observation(observed), target


def synthetic_distribution_loss(model, a, b, z, valid, config):
    """Use the native AIR likelihood and TV while exposing the differentiable restoration."""
    target_looks = float(config['looks']) * (1. - float(config['split_fraction']))
    norm = config['_normalizers']
    output = evaluate_g(model(a, valid), b, valid, target_looks)
    nll = output['losses'].sum() / max(1, norm['valid_pixels'])
    mmse = output['mmse']
    tv = spatial_tv(mmse, valid, config['tv_weight'], norm)
    with torch.no_grad():
        ratios = [z[i][valid[i]] / mmse[i][valid[i]] for i in range(len(z))]
        ratio_mean = float(torch.stack([value.mean() for value in ratios]).mean())
        ratio_var = float(torch.stack([value.var(unbiased=False) for value in ratios]).mean())
    stats = dict(NLL=float(output['losses'].detach().mean()), TV=float(tv.detach()),
                 images=len(z), valid_pixels=int(valid.sum()), clip_pixels=output['clip_pixels'],
                 fp64_pixels=output['fp64_pixels'], ratio_mean=ratio_mean, ratio_var=ratio_var,
                 mmse=mmse)
    return nll + tv, stats


def mixed_epoch_pass(model, loader, config, device, epoch, optimizer, ema, generators,
                     virtual_pool, callbacks):
    """Preserve each source's resolution and the designated 6/8, 1/8, 1/8 weights."""
    model.train()
    device = torch.device(device)
    if config['looks'] != 1. or config['split_fraction'] != .5:
        raise ValueError('AIR augmentation requires native L=1 and a symmetric complementary split')
    shapes = LOOK_PAIR
    sums = {}
    per_look = {}
    families = {}
    batches = valid_pixels = clips = promotions = 0
    max_gradient = 0.
    synth_peaks = {}
    started = time.perf_counter()
    bar = tqdm(loader, desc=f'Train{epoch:02d}', **progress_options())
    for step, batch in enumerate(bar):
        if config['max_batches'] is not None and step >= config['max_batches']:
            break
        if len(batch[0]) != 6:
            raise ValueError('The mixed AIR sampler requires exactly six real views per training batch')
        real = prepare_observation(batch[0].to(device, dtype=torch.float32),
                                   batch[1].to(device, dtype=torch.bool))
        rng = np.random.default_rng(np.random.SeedSequence([config['seed'], epoch, step, 7307]))
        synth_rng = torch.Generator(device=device)
        synth_rng.manual_seed(int(rng.integers(0, 2 ** 62)))
        virtual_pair = shapes
        procedural_pair = shapes
        field = virtual_pool.sample(rng, config['augment'])
        family, latent = procedural(rng)
        families[family] = families.get(family, 0) + 1
        groups = [((real, None), shapes, generators['split'], 'real'),
                  (synthesize(field, virtual_pair, rng, device), virtual_pair, synth_rng, 'virtual'),
                  (synthesize(latent, procedural_pair, rng, device), procedural_pair, synth_rng, 'procedural')]
        optimizer.zero_grad(set_to_none=True)
        metrics = dict(total=0., NLL=0., TV=0., L2=0., ratio_mean=0., ratio_var=0.,
                       real_NLL=0., virtual_NLL=0., procedural_NLL=0.,
                       virtual_supervision=0., procedural_supervision=0.,
                       virtual_supervision_weighted=0., procedural_supervision_weighted=0.,
                       virtual_reference_mean=0.)
        for ((z, valid), target), pair, split_rng, source in groups:
            looks = sum(pair)
            fraction = pair[0] / looks
            norm = normalizers(valid)
            weight = len(z) / 8.
            a, b = split_observation(z, valid, looks, fraction, split_rng)
            if target is not None:
                for name, value in (('reference_max', target), ('observed_max', z)):
                    key = f'{source}_{name}'
                    synth_peaks[key] = max(synth_peaks.get(key, 0.), float(value[valid].max()))
            if source == 'virtual':
                metrics['virtual_reference_mean'] = float(target[valid].mean())
            group_cfg = dict(config, looks=looks, split_fraction=fraction, _normalizers=norm)
            objective = distribution_loss if target is None else synthetic_distribution_loss
            for first in range(0, len(z), config['micro_batch_size']):
                indices = slice(first, first + config['micro_batch_size'])
                aa, bb, zz, vv = (tensor[indices] for tensor in (a, b, z, valid))
                contribution, part = objective(model, aa, bb, zz, vv, group_cfg)
                weighted = weight * contribution
                if target is not None:
                    clean = target[indices][vv]
                    predicted = part.pop('mmse')[vv]
                    mse = ((predicted - clean) / clean.mean().clamp_min(1e-12)).square().mean()
                    weighted_mse = config['supervision_weight'] * weight * mse
                    weighted = weighted + weighted_mse
                    metrics[source + '_supervision'] += float(mse.detach())
                    metrics[source + '_supervision_weighted'] += float(weighted_mse.detach())
                if not bool(torch.isfinite(weighted)):
                    raise FloatingPointError(f'Nonfinite G objective for {source} at L={looks:g}')
                weighted.backward()
                metrics['total'] += float(weighted.detach())
                nll = part['NLL'] * part['valid_pixels'] / norm['valid_pixels']
                metrics['NLL'] += weight * nll
                metrics[source + '_NLL'] += nll
                metrics['TV'] += weight * part['TV']
                metrics['ratio_mean'] += part['ratio_mean'] * part['images'] / 8.
                metrics['ratio_var'] += part['ratio_var'] * part['images'] / 8.
                valid_pixels += part['valid_pixels']
                clips += part['clip_pixels']
                promotions += part['fp64_pixels']
                del weighted, contribution
            key = (source, looks)
            nll_sum, count = per_look.get(key, (0., 0))
            per_look[key] = nll_sum + metrics[source + '_NLL'], count + 1
        prior = gaussian_prior(model, config['l2_weight'])
        if not bool(torch.isfinite(prior)):
            raise FloatingPointError('Nonfinite Gaussian weight prior')
        if prior.requires_grad:
            prior.backward()
        metrics['L2'] = float(prior.detach())
        metrics['total'] += metrics['L2']
        clip_gradients, sync_buffers = callbacks
        max_gradient = max(max_gradient, clip_gradients(model, config['grad_clip']))
        optimizer.step()
        ema.update_parameters(model)
        sync_buffers(ema, model)
        for name, value in metrics.items():
            sums[name] = sums.get(name, 0.) + value
        batches += 1
        bar.set_postfix_str(f'L={sums["total"] / batches:.3g} G-real={sums["real_NLL"] / batches:.3g}'
                            f' X-V={sums["virtual_supervision"] / batches:.3g}'
                            f' X-P={sums["procedural_supervision"] / batches:.3g}'
                            f' Virtual L={sum(virtual_pair):g} Proc L={sum(procedural_pair):g}',
                            refresh=False)
    if not batches:
        raise ValueError('No eligible 6+2 training batches')
    result = {name: value / batches for name, value in sums.items()}
    result.update(images=batches * 8, real_images=batches * 6, virtual_images=batches,
                  procedural_images=batches, batches=batches, grad_enabled=True,
                  backward_batches=batches, valid_pixels=valid_pixels, clip_pixels=clips,
                  clip_fraction=clips / max(1, valid_pixels), fp64_pixels=promotions,
                  max_grad_norm=max_gradient, elapsed_seconds=time.perf_counter() - started,
                  procedural_families=families, synthetic_peaks=synth_peaks,
                  group_nll_by_look={
                      f'{source}_L{looks:g}': dict(NLL=total / count, batches=count)
                      for (source, looks), (total, count) in per_look.items()
                  })
    return result
