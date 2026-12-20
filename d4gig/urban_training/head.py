"""Train only the D4-GIG residual head with KS and window-equal texture loss."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter

import torch

from .head_data import make_batches
from d4gig.aggregation.model import ResidualHead, checker_log_energy, lowfreq_distill, scale_gig
from d4gig.aggregation.quality_losses import quality_loss
from d4gig.aggregation.runtime import (
    add_look, build_inputs, correct_gig,
    heldout_nll, load_base, mean_gig, opt_log_kv,
)
from d4gig.support16.training_state import add_resume_flag, training_state


CHECKER_RMS_REFERENCE = .01
DRAWS = 10
QUALITY_BORDER = 16
LOSS_KEYS = ('nll', 'l2', 'lowfreq', 'checker', 'ks', 'cv')
PROTOCOL = 'L4, D/C = 3/1; ten A2/B1 draws from D; no C or Y in head features'


def write_json(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    pending.replace(path)


def scores(log_intensity, block=32):
    """The formal diagonal checker energy and its absolute log-amplitude RMS."""
    height, width = log_intensity.shape[-2:]
    h = ((height-32)//block)*block
    w = ((width-32)//block)*block
    y, x = (height-h)//2, (width-w)//2
    core = log_intensity[...,y:y+h,x:x+w]
    blocks = core.unfold(-2, block, block).unfold(-2, block, block)
    centered = blocks - blocks.mean((-2,-1),keepdim=True)
    axis = torch.arange(block,device=centered.device)
    parity = (1-2*((axis[:,None]+axis[None,:])%2)).to(centered.dtype)
    energy = (centered*parity).mean((-2,-1)).square().flatten(1)
    variance = centered.square().mean((-2,-1)).flatten(1)
    return ((100.*energy.sum(1)/variance.sum(1).clamp_min(1.e-20)).mean(),
            energy.mean(1).sqrt().mean())


def crop_quality(value):
    return value[..., QUALITY_BORDER:-QUALITY_BORDER, QUALITY_BORDER:-QUALITY_BORDER]


def restored_mean(parameters):
    """Differentiable posterior mean using the estimator's first-order log-K backend."""
    alpha, gamma, lam = parameters.unbind(dim=1)
    argument = (gamma * lam).sqrt().flatten()
    order = alpha.flatten()
    log_ratio = (opt_log_kv(order + 1., argument) - opt_log_kv(order, argument)).reshape_as(alpha)
    result = (.5 * (gamma.log() - lam.log()) + log_ratio).exp()[:, None]
    return result.clamp(4.e-5, 1.e3)


def objective(head, prepared, with_checker_diagnostics=False):
    y, valid, aggregate, c = prepared
    delta = head(aggregate.features)
    visible = scale_gig(aggregate.baseline, delta)
    log_mean = aggregate.log_baseline_mean + delta

    # C appears here as the held-out likelihood target. Only the readout
    # auxiliaries below use C as evidence for the final restoration.
    nll = heldout_nll(visible, c, valid)
    l2 = torch.cat([param.flatten() for param in head.parameters()]).square().mean()
    lowfreq = lowfreq_distill(log_mean, aggregate.log_baseline_mean, valid)
    checker = checker_log_energy(log_mean, valid) / (CHECKER_RMS_REFERENCE ** 2)

    raw_posterior = add_look(visible, c)
    corrected = correct_gig(raw_posterior, y, valid)
    restoration = restored_mean(corrected)
    ks, cv, count = quality_loss(*(crop_quality(value) for value in (y, restoration, valid)))
    losses = dict(nll=nll, l2=l2, lowfreq=lowfreq, checker=checker, ks=ks, cv=cv)
    diagnostics = {'mean_abs_scale_delta': delta.abs().mean()}
    if with_checker_diagnostics:
        baseline_raw = add_look(aggregate.baseline, c)
        baseline_post = correct_gig(baseline_raw, y, valid)
        for name, estimate in (
            ('baseline_raw', mean_gig(baseline_raw)),
            ('baseline_post', mean_gig(baseline_post)),
            ('learned_raw', mean_gig(raw_posterior)),
            ('learned_post', restoration),
        ):
            energy, rms = scores(estimate.clamp(4.e-5, 1.e3).log())
            diagnostics[f'{name}_checker_pct'] = energy
            diagnostics[f'{name}_checker_log_rms'] = rms
    return losses, count, diagnostics


def combined(losses, weights):
    return sum(losses[name] * weights[name] for name in LOSS_KEYS if weights[name])


def save_weights(path, payload):
    pending = path.with_suffix('.tmp')
    torch.save(payload, pending)
    pending.replace(path)


def head_payload(model, step, selection, weights, *, base_sha256, base_epoch,
                 selected_epoch):
    return dict(
            head_state_dict={name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            base_sha256=base_sha256,
            checkpoint_epoch=base_epoch,
            selected_backbone_epoch=selected_epoch,
            train_draws=[DRAWS],
            teacher_draws=DRAWS,
            step=step,
            validation_score=selection,
            nll_weight=weights['nll'],
            l2_weight=weights['l2'],
            distill_weight=weights['lowfreq'],
            checker_weight=weights['checker'],
            ks_weight=weights['ks'],
            cv_weight=weights['cv'],
            supervision_weight=0.,
            augmentation=None,
            checker_rms_reference=CHECKER_RMS_REFERENCE,
            normalization=PROTOCOL,
    )


def publish_heads(output, state):
    if state['best'] is None:
        return
    save_weights(output / 'head_last.pth', state['last'])
    save_weights(output / 'head_best.pth', state['best'])
    for budget, payload in state['milestones'].items():
        save_weights(output / f'head_best_through_step{budget:05d}.pth', payload)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_resume_flag(parser)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--epoch', type=int, choices=(30, 80), default=30)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--validation-tiles', type=int, default=32)
    parser.add_argument('--patch-size', type=int, default=160)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--draw-chunk', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=.002)
    parser.add_argument('--l2-weight', type=float, default=.0001)
    parser.add_argument('--distill-weight', type=float, default=.5)
    parser.add_argument('--checker-weight', type=float, default=.01)
    parser.add_argument('--ks-weight', type=float, default=.01)
    parser.add_argument('--cv-weight', type=float, default=.03)
    parser.add_argument('--seed', type=int, default=39157)
    args = parser.parse_args(argv)
    if min(args.steps, args.batch_size, args.eval_every, args.draw_chunk) < 1 or args.validation_tiles < 2:
        parser.error('Positive counts and at least two validation tiles are required.')
    if args.patch_size < 160 or args.patch_size % 16:
        parser.error('Patch size must be a multiple of 16 and at least 160.')
    if not isfinite(args.learning_rate) or args.learning_rate <= 0.:
        parser.error('The learning rate must be finite and positive.')
    weights = dict(nll=1., l2=args.l2_weight, lowfreq=args.distill_weight,
                   checker=args.checker_weight, ks=args.ks_weight, cv=args.cv_weight)
    if any(not isfinite(value) or value < 0. for value in weights.values()):
        parser.error('Auxiliary weights must be finite and nonnegative.')
    args.output = args.output.expanduser().resolve()
    return args, weights


def write_loss_log(path, rows):
    pending = path.with_suffix('.tmp')
    with pending.open('w', encoding='utf-8', newline='') as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    pending.replace(path)


def validate(head, monitor, weights):
    totals = {name: 0. for name in LOSS_KEYS}
    diagnostics_total = {}
    images = windows = 0
    with torch.no_grad():
        for prepared in monitor:
            y = prepared[0]
            losses, cv_count, diagnostics = objective(head, prepared, with_checker_diagnostics=True)
            count = int(cv_count)
            batch_size = y.shape[0]
            for name, value in losses.items():
                totals[name] += float(value) * (count if name == 'cv' else batch_size)
            for name, value in diagnostics.items():
                diagnostics_total[name] = diagnostics_total.get(name, 0.) + float(value) * batch_size
            images += batch_size
            windows += count
    losses = {name: value / (max(windows, 1) if name == 'cv' else images) for name, value in totals.items()}
    diagnostics = {name: value / images for name, value in diagnostics_total.items()}
    metrics = dict(**losses, cv_windows=windows, **diagnostics)
    if not all(isfinite(value) for value in metrics.values()):
        raise FloatingPointError('Nonfinite validation metrics.')
    return combined(losses, weights), metrics


def main(argv=None):
    args, weights = parse_args(argv)
    budgets = {1000, 5000, 10000, args.steps}
    state = training_state(args.output, 'urban_head', args.resume)
    config_path = args.output / 'config.json'
    resume_path = args.output / 'head_resume.pth'
    samples_path = args.output / 'samples.json'
    history_path = args.output / 'history.json'
    loss_path = args.output / 'train_losses.csv'
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                if key != 'resume'}
    identity = {
        'settings': settings,
        'weights': weights,
        'checkpoint_sha256': sha256(args.checkpoint.read_bytes()).hexdigest(),
        'protocol': 'urban-lin10-real-head-v1',
    }
    if state is not None:
        if not config_path.is_file():
            raise FileNotFoundError('--resume requires the original UrbanSAR head config.json.')
        previous = json.loads(config_path.read_text(encoding='utf-8'))
        if (previous.get('resume_identity') != identity or state['identity'] != identity
                or state['step'] > args.steps or state['last'].get('base_sha256') != identity['checkpoint_sha256']
                or state['best'].get('base_sha256') != identity['checkpoint_sha256']
                or set(state['milestones']) != {b for b in budgets if b <= state['step']}):
            raise ValueError('The saved head training state does not match the requested run.')
    os.environ.setdefault('PCNET_NVRTC_CACHE_DIR', str(args.output / 'cuda_cache'))
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    predictor = load_base(args.checkpoint, device, expected_epoch=args.epoch)
    head = ResidualHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=0.)
    training_count = args.steps * args.batch_size
    print(f'Preparing {training_count} real training windows and the fixed validation windows.', flush=True)
    training, validation, receipt = make_batches(
        args.data_root, args.steps, args.batch_size, args.validation_tiles, args.seed, args.patch_size,
        training_count=training_count)
    manifest_hash = sha256(json.dumps(receipt, sort_keys=True).encode('utf-8')).hexdigest()
    if state is not None and state['manifest_hash'] != manifest_hash:
        raise ValueError('The sampled training or validation data changed since the saved head step.')
    if state is not None:
        head.load_state_dict(state['last']['head_state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        publish_heads(args.output, state)
        if state['step'] == args.steps:
            write_loss_log(loss_path, state['losses_log'])
            write_json(history_path, state['history'])
            print(f'E{args.epoch} head already completed {args.steps} steps.', flush=True)
            return
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(config_path, dict(
        **settings, train_draws=[DRAWS], teacher_draws=DRAWS, base_sha256=predictor.base_sha256,
        checkpoint_epoch=predictor.training_budget_epoch, selected_backbone_epoch=predictor.epoch,
        loss_weights=weights, aggregation=PROTOCOL, resume_identity=identity,
        training_augmentation=None,
        l2='Mean squared trainable head parameters; frozen backbone excluded.',
        lowfreq='Same ten mean-matched draws, fixed no-head teacher; 5x5 average in log intensity.',
        checker='Pre-C pooled log mean, 16x16 and 32x32; energy divided by reference RMS squared.',
        checker_rms_reference=CHECKER_RMS_REFERENCE,
        ks_cv_readout='C-updated GIG, exact differentiable overlap correction, posterior mean.',
        ks_cv_score_crop_border=QUALITY_BORDER,
        selection='Minimum validation objective among trained validation checkpoints.',
    ))
    write_json(samples_path, receipt)

    def prepare(image, seed):
        y = torch.from_numpy(image).to(device)
        valid = torch.ones_like(y, dtype=torch.bool)
        aggregates, c = build_inputs(predictor, y, valid, seed, (DRAWS,), args.draw_chunk)
        return y, valid, aggregates[DRAWS], c

    start = perf_counter()
    monitor = [prepare(validation[i:i+args.batch_size], args.seed+100_000+i)
               for i in range(0, len(validation), args.batch_size)]
    completed = 0 if state is None else state['step']
    losses_log, history = ([], []) if state is None else (state['losses_log'], state['history'])
    best = None if state is None else state['best']
    milestones = {} if state is None else state['milestones']

    def checkpoint(step):
        nonlocal best
        selection, metrics = validate(head, monitor, weights)
        row = dict(step=step, selection=selection, validation=metrics, elapsed_seconds=perf_counter()-start)
        history.append(row)
        if step:
            last = head_payload(
                head, step, selection, weights, base_sha256=predictor.base_sha256,
                base_epoch=predictor.training_budget_epoch, selected_epoch=predictor.epoch)
            if best is None or selection < best['validation_score']:
                best = last
            if step in budgets:
                milestones[step] = dict(best, training_budget_step=step, checkpoint_kind='best-through-step')
                row['budget_best_step'] = best['step']
            saved = dict(step=step, identity=identity, manifest_hash=manifest_hash,
                         last=last, best=best, milestones=milestones,
                         optimizer=optimizer.state_dict(), history=history, losses_log=losses_log)
            save_weights(resume_path, saved)
            publish_heads(args.output, saved)
            write_loss_log(loss_path, losses_log)
        write_json(history_path, history)
        print('Validation', json.dumps(row), flush=True)

    print(f'Frozen best through E{predictor.training_budget_epoch} at E{predictor.epoch} '
          f'| K={DRAWS} | {len(training)} train tiles | {len(validation)} validation tiles | '
          f'{sum(p.numel() for p in head.parameters())} trained head parameters', flush=True)
    print('Loss weights', json.dumps(weights), flush=True)
    if not completed:
        checkpoint(0)
    for step in range(completed + 1, args.steps + 1):
        start_index = (step - 1) * args.batch_size
        batch = training[start_index:start_index + args.batch_size]
        losses, cv_count, _ = objective(head, prepare(batch, args.seed + step))
        total = combined(losses, weights)
        row = {'step': step, 'total': float(total.detach()), 'cv_windows': int(cv_count)}
        row.update({name: float(losses[name].detach()) for name in LOSS_KEYS})
        row.update({f'{name}_weighted': row[name] * weights[name] for name in LOSS_KEYS})
        if not all(isfinite(value) for value in row.values()):
            raise FloatingPointError(f'Nonfinite loss at step {step}.')
        optimizer.zero_grad()
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f'Nonfinite head gradient at step {step}.')
        optimizer.step()
        losses_log.append(row)
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            print(f'Step {step}/{args.steps} | CV windows={row["cv_windows"]} | '
                  + ' '.join(f'{name}={row[name]:.6g} ({row[f"{name}_weighted"]:.6g})'
                             for name in LOSS_KEYS), flush=True)
        if step % args.eval_every == 0 or step == args.steps or step in budgets:
            checkpoint(step)


if __name__ == '__main__':
    main()
