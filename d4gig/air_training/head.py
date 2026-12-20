"""Train the residual aggregation head for a frozen AIR D4-GIG backbone."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from rasterio.windows import Window
import torch
from tqdm import tqdm

from d4gig.aggregation.model import ResidualHead, checker_log_energy, lowfreq_distill, scale_gig
from d4gig.aggregation.runtime import add_look, build_inputs, correct_gig, mean_gig
from d4gig.physics16 import evaluate_g
from d4gig.predictor16 import load_predictor
from d4gig.support16.checkpoint_atomic import atomic_torch_save
from d4gig.support16.training_state import add_resume_flag, training_state
from d4gig.support16.progress import progress_options

from .backbone import atomic_json
from .data import CHANNELS, _open_radar
from .head_quality import quality_loss
from .sampling import ADAPTATION_SCENES, adaptation_rows, fixed_monitor_views, resolve_split


PATCH = 160
MIN_CROP_VALIDITY = .98
SEED = 39157
BATCH_SIZE = 2
CHECK_EVERY = 100
DRAWS = 10
HELDOUT_LOOKS = .25
LR = .002
CHECKER_REFERENCE = .01
MMSE_BOUNDS = (4e-5, 1000.)
HEAD_PROTOCOL = 'AIR33-3p1-2p1-relative-KS-CV-v1'
LOSS_WEIGHTS = dict(nll=1., l2=.0001, lowfreq=.5, checker=.01, ks=.01, cv=.03)


def _valid_crop(valid, size, rng):
    if min(valid.shape) < size:
        return None
    integral = np.pad((~valid).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    best = sums.min()
    if best > (1 - MIN_CROP_VALIDITY) * size * size:
        return None
    offsets = np.flatnonzero(sums == best)
    return divmod(int(rng.choice(offsets)), sums.shape[1])


def _crop_view(power, valid, row, channel, multiplier, rng):
    offset = _valid_crop(valid, PATCH, rng)
    if offset is None:
        return None
    y, x = offset
    image = np.ascontiguousarray(power[y:y+PATCH, x:x+PATCH] * np.float32(multiplier))
    mask = np.ascontiguousarray(valid[y:y+PATCH, x:x+PATCH])
    if not np.isfinite(image[mask]).all() or np.any(image[mask] <= 0):
        raise FloatingPointError('A valid AIR crop produced nonpositive or nonfinite intensity')
    image[~mask] = np.float32(1e-6)
    entry = dict(id=row['id'], scene=row['tile'], polarization=CHANNELS[channel],
                 row=int(row['row'] + y), col=int(row['col'] + x),
                 size=PATCH, valid_count=int(mask.sum()),
                 mask_sha256=sha256(mask.tobytes()).hexdigest(),
                 sha256=sha256(image.tobytes()).hexdigest())
    return image, mask, entry


def _sample_views(root, views, multiplier, rng):
    shape = (len(views), 1, PATCH, PATCH)
    images = np.empty(shape, dtype=np.float32)
    masks = np.empty(shape, dtype=np.bool_)
    receipt = []
    with ExitStack() as stack:
        readers = {}
        for index, (row, channel) in enumerate(views):
            path = root / row[CHANNELS[channel].lower()]
            if path not in readers:
                readers[path] = _open_radar(stack, path)
            window = Window(row['col'], row['row'], row['size'], row['size'])
            power, valid = readers[path].read(window)
            view = _crop_view(power, valid, row, channel, multiplier, rng)
            if view is None:
                raise ValueError(f"Missing valid {PATCH}px crop for {row['id']} {CHANNELS[channel]}")
            images[index, 0], masks[index, 0], entry = view
            receipt.append(entry)
    return (images, masks), receipt


def select_views(pool, monitor):
    train_seed, monitor_seed = np.random.SeedSequence(SEED).spawn(2)
    train_rng = np.random.default_rng(train_seed)
    order = [train_rng.permutation(len(pool)) for _ in CHANNELS]
    train = [(pool[index], channel) for indices in zip(*order)
             for channel, index in enumerate(indices)]
    quotas = {(scene, channel): count
              for scene, count in zip(ADAPTATION_SCENES, (4, 2, 2))
              for channel in range(len(CHANNELS))}
    validation = []
    for row, channel in fixed_monitor_views(monitor):
        key = row['tile'], channel
        if quotas[key]:
            validation.append((row, channel))
            quotas[key] -= 1
    if any(quotas.values()):
        raise ValueError('The fixed AIR monitor does not supply the required 32 crops.')
    return (train, train_rng), (validation, np.random.default_rng(monitor_seed))


@torch.no_grad()
def prepare(predictor, images, masks, seed):
    observed = torch.from_numpy(images).to(predictor.device)
    valid = torch.from_numpy(masks).to(predictor.device)
    aggregates, heldout = build_inputs(predictor, observed, valid, seed, (DRAWS,))
    return observed, valid, aggregates[DRAWS], heldout


def objective(head, batch):
    observed, valid, aggregate, heldout = batch
    delta = head(aggregate.features)
    visible = scale_gig(aggregate.baseline, delta)
    posterior = correct_gig(add_look(visible, heldout, HELDOUT_LOOKS), observed, valid)
    restored = mean_gig(posterior).clamp(*MMSE_BOUNDS)
    nll = evaluate_g(visible, heldout, valid, looks=HELDOUT_LOOKS)['losses'].mean()
    l2 = torch.cat([parameter.flatten() for parameter in head.parameters()]).square().mean()
    log_student = aggregate.log_baseline_mean + delta
    lowfreq = lowfreq_distill(log_student, aggregate.log_baseline_mean, valid)
    checker = checker_log_energy(log_student, valid) / CHECKER_REFERENCE**2
    interior = (..., slice(16, -16), slice(16, -16))
    ks, cv, count = quality_loss(observed[interior], restored[interior], valid[interior])
    return dict(nll=nll, l2=l2, lowfreq=lowfreq, checker=checker, ks=ks, cv=cv), int(count)


def combined(losses):
    return sum(losses[key] * weight for key, weight in LOSS_WEIGHTS.items())


@torch.no_grad()
def validate(head, monitor):
    totals = dict.fromkeys(LOSS_WEIGHTS, 0.)
    images = windows = 0
    for batch in monitor:
        losses, count = objective(head, batch)
        batch_size = len(batch[0])
        images += batch_size
        windows += count
        for key, value in losses.items():
            totals[key] += float(value) * (count if key == 'cv' else batch_size)
    metrics = {key: total / max(1, windows if key == 'cv' else images)
               for key, total in totals.items()}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError('The AIR head validation metric is nonfinite.')
    return dict(selection=combined(metrics), cv_windows=windows, **metrics)


def run(args):
    output = args.output.expanduser().resolve()
    state = training_state(output, 'air_head', args.resume)
    if state is not None and not (output / 'samples.json').is_file():
        raise FileNotFoundError('--resume requires the AIR head samples.json from the same training run.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = load_predictor(args.backbone, args.device)
    if predictor.looks != 1. or predictor.input_looks != .5:
        raise ValueError('Expected the single-look AIR backbone with a symmetric Gamma split.')
    predictor.model.requires_grad_(False)
    multiplier = float(predictor.run_config['air_intensity_multiplier'])
    data = args.data_root.resolve(strict=True)
    split = resolve_split(data, output, args.split, args.scene_config, read_only=args.resume)
    raw = split if isinstance(split, bytes) else split.read_bytes()
    split_digest = sha256(raw).hexdigest()
    if split_digest != predictor.run_config.get('air_split_sha256'):
        raise ValueError('Pass --split with the original air_split.json used to train this backbone.')
    manifest = json.loads(raw)
    if not math.isclose(multiplier, manifest['d4gig_adaptation']['intensity_multiplier'], rel_tol=1e-6):
        raise ValueError('The AIR data intensity calibration differs from the backbone checkpoint.')
    pool, monitor = adaptation_rows(manifest)
    train_views, validation_views = select_views(pool, monitor)
    info = dict(protocol=HEAD_PROTOCOL, looks=1., steps=args.steps, seed=SEED, draws=DRAWS,
                batch_size=BATCH_SIZE, patch_size=PATCH, crop_min_validity=MIN_CROP_VALIDITY,
                validation_tiles=len(validation_views[0]), lr=LR, loss_weights=LOSS_WEIGHTS,
                split_sha256=split_digest, backbone_epochs=predictor.epoch,
                backbone_sha256=sha256(args.backbone.read_bytes()).hexdigest(),
                intensity_multiplier=multiplier)
    print(f'Preparing {len(train_views[0])} AIR training crops and {len(validation_views[0])} monitor crops',
          flush=True)
    (train, train_mask), train_receipt = _sample_views(data, train_views[0], multiplier, train_views[1])
    (validation, validation_mask), validation_receipt = _sample_views(
        data, validation_views[0], multiplier, validation_views[1])
    receipt = dict(train=train_receipt, validation=validation_receipt)
    output.mkdir(parents=True, exist_ok=True)
    head = ResidualHead().to(predictor.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.)
    state_path = output / 'state.pth'
    samples_path = output / 'samples.json'
    history_path = output / 'history.json'
    history, best, completed = [], None, 0
    if state is not None:
        if (state['config'] != info or state['step'] > args.steps
                or json.loads(samples_path.read_text(encoding='utf-8')) != receipt):
            raise ValueError('The AIR head configuration or training crops changed. Use a new output directory.')
        head.load_state_dict(state['head'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        history, best, completed = state['history'], state['best'], state['step']
        atomic_torch_save(best, output / 'head_best.pth')
        atomic_json(history_path, history)
        if completed == args.steps:
            print(f'AIR head training complete at step {completed}. Best step {best["step"]}.')
            return
    else:
        atomic_json(output / 'config.json', info)
        atomic_json(samples_path, receipt)

    fixed_batches = [
        prepare(predictor, validation[i:i+BATCH_SIZE], validation_mask[i:i+BATCH_SIZE], SEED + 100_000 + i)
        for i in range(0, len(validation), BATCH_SIZE)
    ]
    if not history:
        history.append(dict(step=0, **validate(head, fixed_batches)))
    pool_steps = len(train) // BATCH_SIZE
    sweep_index = 0
    order = np.arange(len(train))
    bar = tqdm(range(completed + 1, args.steps + 1), desc='Train AIR head', **progress_options())
    for step in bar:
        sweep, position = divmod(step - 1, pool_steps)
        if sweep != sweep_index:
            order = np.random.default_rng(SEED + 500_000 + sweep).permutation(len(train))
            sweep_index = sweep
        indices = order[position*BATCH_SIZE:(position+1)*BATCH_SIZE]
        batch = prepare(predictor, train[indices], train_mask[indices], SEED + step)
        losses, _ = objective(head, batch)
        loss = combined(losses)
        optimizer.zero_grad()
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        if not bool(torch.isfinite(loss) & torch.isfinite(gradient)):
            raise FloatingPointError(f'Nonfinite AIR head loss or gradient at step {step}.')
        optimizer.step()
        if step % CHECK_EVERY == 0 or step == args.steps:
            scores = dict(step=step, **validate(head, fixed_batches))
            history.append(scores)
            snapshot = dict(config=info, step=step, selection=scores['selection'],
                            head_state_dict={name: value.detach().cpu().clone()
                                             for name, value in head.state_dict().items()})
            if best is None or scores['selection'] < best['selection']:
                best = snapshot
            if step == args.steps:
                atomic_torch_save(snapshot, output / f'head_step_{step:05d}.pth')
            atomic_torch_save(dict(config=info, step=step, history=history, best=best,
                                   head=head.state_dict(), optimizer=optimizer.state_dict()), state_path)
            atomic_torch_save(best, output / 'head_best.pth')
            atomic_json(history_path, history)
            tqdm.write(f"AIR head step {step}/{args.steps}, validation {scores['selection']:.6f}, best step {best['step']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_resume_flag(parser)
    parser.add_argument('--data-root', type=Path, required=True, help='Extracted AIR-PolSAR-Seg-2.0 native data')
    parser.add_argument('--backbone', type=Path, required=True, help='Trained AIR backbone checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='Directory for the trained head and logs')
    parser.add_argument('--split', type=Path, help='Reuse the file air_split.json created by backbone training')
    parser.add_argument('--scene-config', type=Path, help='Optional JSON giving explicit source raster paths')
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    if min(args.steps, args.threads) < 1:
        parser.error('--steps and --threads must be positive')
    run(args)
