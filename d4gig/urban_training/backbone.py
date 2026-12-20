"""GR2R-G: A-only GIG parameters, complementary-B G likelihood, 30 epochs.

Gamma/Beta splitting supplies the noisy input/target pair. This adaptation
uses a G predictive density rather than the original GR2R point estimator.
"""
import argparse
import hashlib
import json
import math
import os
from pickle import UnpicklingError
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import RandomSampler, Subset
from tqdm import tqdm

from d4gig.support16.checkpoint_atomic import atomic_torch_save, replace_completed
from d4gig.support16.checkpoint_io import load_weights
from d4gig.support16.training_state import add_resume_flag, training_state
from d4gig.support16.gaussian_prior import gaussian_prior
from d4gig.support16.progress import progress_options
from d4gig.models16 import D4_CONVOLUTION, EDGE_GATE, GReadout, SCALE_POLICY
from d4gig.physics16 import (prepare_observation, split_observation, distribution_loss,
                       prepare_backend, normalizers)

HERE = Path(__file__).resolve().parent
FORMAT = 'sar-gr2r-g-conditional-v1'
EXPERIMENT = '16_GR2R_G_D4_EdgeGate'
METHOD_NAME = 'GR2R-G D4 ScaleA EdgeGate'
CHECKPOINT_BUDGETS = (30, 80)


class _LegacyRandomSubset:
    """Uniform sampling without replacement on older versions of PyTorch."""

    def __init__(self, dataset, count, generator):
        self.population = len(dataset)
        self.count = count
        self.generator = generator

    def __len__(self):
        return self.count

    def __iter__(self):
        indices = torch.randperm(self.population, generator=self.generator)
        return iter(indices[:self.count].tolist())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def model_fingerprint(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def capture_rng_state(generators):
    state = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                 generators={name: gen.get_state() for name, gen in generators.items()})
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state, generators):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if 'cuda' in state and torch.cuda.is_available():
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Resume needs the saved CUDA device count')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])
    for name, generator in generators.items():
        if name not in state['generators']:
            raise ValueError('Resume is missing RNG stream '+name)
        generator.set_state(state['generators'][name].cpu())


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.e16-', suffix='.tmp', dir=str(path.parent))
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    replace_completed(Path(name), path)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def base(model):
    return model.module if isinstance(model, AveragedModel) else model


def sync_buffers(ema, model):
    source = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in ema.module.named_buffers():
            value.copy_(source[name])


def clip_gradients(model, maximum):
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        raise FloatingPointError('No parameter gradients in experiment16')
    norm = torch.nn.utils.clip_grad_norm_(parameters, maximum)
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError('Nonfinite gradient norm; no optimizer step applied')
    return float(norm)


def fixed_validation_split(z, valid, config, first_view, device):
    """A view's split does not depend on epoch or batch grouping."""
    aa, bb = [], []
    for offset in range(z.shape[0]):
        gen = torch.Generator(device=device).manual_seed(config['seed']+100000+first_view+offset)
        a, b = split_observation(z[offset:offset+1], valid[offset:offset+1],
                                config['looks'], config['split_fraction'], gen)
        aa.append(a)
        bb.append(b)
    return torch.cat(aa), torch.cat(bb)


def epoch_pass(model, loader, config, device, epoch, optimizer=None, ema=None, generators=None):
    training = optimizer is not None
    model.train(training)
    contract = base(model)
    sums = {}
    images = batches = valid_pixels = clips = promotions = 0
    max_gradient = 0.
    split_rng = generators['split'] if training else None
    title = ('Train' if training else 'Val')+'%02d' % epoch
    start_time = time.perf_counter()
    with torch.set_grad_enabled(training):
        bar = tqdm(loader, desc=title, **progress_options())
        for step, batch in enumerate(bar):
            if config['max_batches'] is not None and step >= config['max_batches']:
                break
            z = batch[0].to(device, dtype=torch.float32)
            invalid = batch[1].to(device, dtype=torch.bool)
            z, valid = prepare_observation(z, invalid)
            a, b = (split_observation(z, valid, config['looks'], config['split_fraction'], split_rng)
                    if training else fixed_validation_split(z, valid, config, images, device))
            logical_images = int(z.shape[0])
            micro_config = dict(config, _normalizers=normalizers(valid))
            if training:
                optimizer.zero_grad(set_to_none=True)
            data_sum = nll_numerator = tv_sum = mean_sum = var_sum = 0.
            count = pixels = batch_clips = batch_promotions = 0
            for first in range(0, logical_images, config['micro_batch_size']):
                last = min(logical_images, first+config['micro_batch_size'])
                aa, bb, zz, vv = (value[first:last] for value in (a,b,z,valid))
                contribution, part = distribution_loss(contract, aa, bb, zz, vv, micro_config)
                if not bool(torch.isfinite(contribution)):
                    raise FloatingPointError('Nonfinite GR2R-G data objective')
                count += int(part['images'])
                pixels += int(part['valid_pixels'])
                nll_numerator += float(part['NLL'])*int(part['valid_pixels'])
                tv_sum += float(part['TV'])
                mean_sum += float(part['ratio_mean'])*int(part['images'])
                var_sum += float(part['ratio_var'])*int(part['images'])
                batch_clips += int(part.get('clip_pixels',0))
                batch_promotions += int(part.get('fp64_pixels',0))
                data_sum += float(contribution.detach())
                if training:
                    contribution.backward()
                del contribution
            prior = gaussian_prior(model, config['l2_weight'])
            if not bool(torch.isfinite(prior)):
                raise FloatingPointError('Nonfinite Gaussian weight prior')
            if training:
                if prior.requires_grad:
                    prior.backward()
                max_gradient = max(max_gradient,clip_gradients(model,config['grad_clip']))
                optimizer.step()
                ema.update_parameters(model)
                sync_buffers(ema,model)
            metrics = dict(total=data_sum+float(prior.detach()),L2=float(prior.detach()),
                           NLL=nll_numerator/pixels,TV=tv_sum,
                           ratio_mean=mean_sum/count,ratio_var=var_sum/count)
            for name,value in metrics.items():
                sums[name] = sums.get(name,0.)+value*count
            images += count
            valid_pixels += pixels
            batches += 1
            clips += batch_clips
            promotions += batch_promotions
            bar.set_postfix_str('L=%.3g G=%.3g m=%.3f v=%.3f' % (
                sums['total']/images,sums['NLL']/images,sums['ratio_mean']/images,sums['ratio_var']/images),refresh=False)
    if images == 0:
        raise ValueError('No eligible GR2R-G samples')
    result = {k:value/images for k,value in sums.items()}
    result.update(images=images,batches=batches,valid_pixels=valid_pixels,clip_pixels=clips,
                  fp64_pixels=promotions,clip_fraction=clips/max(1,valid_pixels),
                  max_grad_norm=max_gradient,grad_enabled=training,
                  backward_batches=batches if training else 0,
                  elapsed_seconds=time.perf_counter()-start_time)
    return result


def statistical_identity(config):
    excluded = {'project','output_root','data_root','quality_cache','num_workers'}
    return json.dumps({k:v for k,v in config.items() if k not in excluded},
                      sort_keys=True,ensure_ascii=False,separators=(',',':'))


def prediction_payload(model,config,epoch,metric):
    return dict(format=FORMAT,experiment=config['experiment'],phase='g',completed_epoch=int(epoch),
                model_config=model.get_config(),model_state_dict=cpu_state(model),
                run_config=config,validation_loss=float(metric),
                posterior_contract='q(X|A), update only B at L_B; never original Z at L=4')


def repair_history(output,state):
    path = output/'history.jsonl'
    rows = []
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                break
    completed = int(state['completed_epoch'])
    rows = [row for row in rows if int(row['epoch']) <= completed]
    if len(rows) == completed-1 and state.get('last_epoch_record') is not None:
        rows.append(state['last_epoch_record'])
    if [int(row['epoch']) for row in rows] != list(range(1,completed+1)):
        raise ValueError('History cannot be recovered from the last checkpoint')
    atomic_text(path,''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in rows))


def repair_prediction(path,expected):
    if expected is None:
        return
    actual = None
    if path.is_file():
        try:
            actual = load_weights(path)
        except (ValueError,OSError,RuntimeError,EOFError,UnpicklingError):
            pass
    same = (isinstance(actual,dict) and actual.get('format') == FORMAT
        and actual.get('phase') == 'g'
        and actual.get('experiment') == expected['experiment']
        and actual.get('model_config') == expected['model_config']
        and actual.get('run_config') == expected['run_config']
            and actual.get('completed_epoch') == expected['completed_epoch']
        and actual.get('validation_loss') == expected['validation_loss']
        and actual.get('checkpoint_kind') == expected.get('checkpoint_kind')
        and actual.get('training_budget_epoch') == expected.get('training_budget_epoch'))
    if same:
        same = model_fingerprint(actual.get('model_state_dict',{})) == model_fingerprint(expected['model_state_dict'])
    if not same:
        atomic_torch_save(expected,path)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_resume_flag(p)
    p.add_argument('--output', '--output-root', dest='output_root', type=Path, required=True)
    p.add_argument('--data-root', type=Path, required=True, help='UrbanSARFloods Raw directory')
    p.add_argument('--quality-cache',type=Path)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--stop-after',type=int,help='Stop after this epoch, retaining the total budget for resume')
    p.add_argument('--train-regions-per-epoch',type=int,default=3000)
    p.add_argument('--valid-regions',type=int,default=1000)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--eval-batch-size',type=int,default=4)
    p.add_argument('--micro-batch-size',type=int,default=4)
    p.add_argument('--features',type=int,default=32)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--l2-weight',type=float,default=1e-5)
    p.add_argument('--tv-weight',type=float,default=5e-5)
    p.add_argument('--ema-decay',type=float,default=.9)
    p.add_argument('--grad-clip',type=float,default=1.)
    p.add_argument('--looks',type=float,default=4.)
    p.add_argument('--split-fraction',type=float,default=.5)
    p.add_argument('--min-valid-fraction',type=float,default=.05)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--num-workers',type=int,default=4)
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--no-augment',action='store_true')
    p.add_argument('--virtual-clean', type=Path, required=True, help='Directory of clean NWPU-RESISC45 images')
    p.add_argument('--optical-max',type=float,default=10.,
                   help='Linear optical reference endpoint for encoded grayscale 255.')
    p.add_argument('--supervision-weight',type=float,default=1.,
                   help='Relative intensity MSE weight on each synthetic slot.')
    p.add_argument('--max-regions',type=int)
    p.add_argument('--max-batches',type=int)
    p.add_argument('--check-config',action='store_true')
    return p


def validate_args(args):
    for key in ('epochs','train_regions_per_epoch','valid_regions','batch_size','eval_batch_size',
                'micro_batch_size','threads'):
        if getattr(args,key) < 1:
            raise ValueError(key+' must be positive')
    if args.features < 4 or args.num_workers < 0:
        raise ValueError('features must be >=4 and num-workers nonnegative')
    if not 0 <= args.ema_decay < 1 or not 0 < args.split_fraction < 1:
        raise ValueError('Invalid EMA or split fraction')
    if not 0 < args.min_valid_fraction <= 1:
        raise ValueError('min-valid-fraction must lie in (0,1]')
    for key in ('lr','l2_weight','tv_weight','grad_clip','looks'):
        if not math.isfinite(getattr(args,key)) or getattr(args,key) < 0:
            raise ValueError('Invalid '+key)
    if args.lr == 0 or args.grad_clip == 0 or args.looks == 0:
        raise ValueError('lr, grad-clip and looks must be positive')
    if args.batch_size != 8 or args.train_regions_per_epoch % 8:
        raise ValueError('The 6+2 mix requires batch size 8 and a sample count divisible by 8')
    if args.looks != 4. or args.split_fraction != .5:
        raise ValueError('Real UrbanSAR observations for the 6+2 mix require the original A2/B2 split')
    if not math.isfinite(args.supervision_weight) or args.supervision_weight <= 0:
        raise ValueError('supervision_weight must be finite and positive')
    if not 4e-5 < args.optical_max <= 10.:
        raise ValueError('optical_max must be finite, above 4e-5, and at most 10')
    for key in ('max_regions','max_batches','stop_after'):
        if getattr(args,key) is not None and getattr(args,key) < 1:
            raise ValueError('Invalid '+key)


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    experiment = EXPERIMENT
    output = args.output_root.expanduser().resolve()
    saved = None if args.check_config else training_state(output, 'backbone', args.resume, experiment=experiment)
    from .augmentation import VirtualPool, mixed_epoch_pass

    method_name = f'{METHOD_NAME} Virtual+Procedural 6+2 optical linear {args.optical_max:g}'
    virtual_pool = VirtualPool(args.virtual_clean, args.seed, args.optical_max)
    cache = (args.quality_cache or output/'quality_index.json').expanduser().resolve()
    torch.set_num_threads(args.threads)
    seed_everything(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GReadout(features=args.features,convolution=D4_CONVOLUTION,
                     scale_policy=SCALE_POLICY,edge_gate=EDGE_GATE)
    config = dict(experiment=experiment,method_name=method_name,revision='gr2r-g-conditional-d4-scale-a-edge-gate-v1',
        total_epochs=args.epochs,model_config=model.get_config(),seed=args.seed,features=args.features,
        looks=args.looks,split_fraction=args.split_fraction,
        input_looks=args.looks*args.split_fraction,target_looks=args.looks*(1-args.split_fraction),
        lr=args.lr,l2_weight=args.l2_weight,tv_weight=args.tv_weight,
        tv_kind='physical-square-adjacent-HW-factor2',ema_decay=args.ema_decay,
        grad_clip=args.grad_clip,optimizer='Adam',optimizer_weight_decay=0.,
        train_regions_per_epoch=args.train_regions_per_epoch,valid_regions=args.valid_regions,
        batch_size=args.batch_size,eval_batch_size=args.eval_batch_size,micro_batch_size=args.micro_batch_size,
        num_workers=args.num_workers,min_valid_fraction=args.min_valid_fraction,augment=not args.no_augment,
        max_regions=args.max_regions,max_batches=args.max_batches,
        output_root=str(output),quality_cache=str(cache),
        data_root=str(args.data_root) if args.data_root else None,
        validation_split='per-view fixed seed independent of epoch and batch grouping',
        parameter_condition='A only; B and original Z do not enter the parameter network',
        posterior_update='q(X|A) updated once using B,L_B; no Z,L4 re-update',
        selection='best EMA validation G NLL+adjacent L2-TV+Gaussian weight prior',
        model_fit_starts_from_random=True,initial_model_fingerprint=model_fingerprint(model.state_dict()),
        best_through_budgets=[budget for budget in CHECKPOINT_BUDGETS if budget <= args.epochs],
        physical_mmse_bounds=[4e-5,1000.],mmd_weight=0.,synthetic_augmentation=False)
    sources = (HERE/'backbone.py', HERE/'augmentation.py', HERE.parent/'synthetic.py',
               HERE/'experiment_core.py', HERE/'quality_filter.py', HERE/'validation_plan.py',
               HERE.parent/'models16.py', HERE.parent/'physics16.py')
    config['source_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    config.update(revision='gr2r-g-d4-virtual-procedural-6plus2-lin10-v2',
                  synthetic_augmentation=True, synthetic_policy=virtual_pool.policy(),
                  supervision_weight=args.supervision_weight,
                  supervision='Masked linear-intensity relative MSE on post-B MMSE for synthetic samples')
    if args.check_config:
        print(json.dumps(dict(config,quality_status='not-scanned-read-only',
                              parameters=sum(p.numel() for p in model.parameters())),ensure_ascii=False,indent=2))
        return config
    from . import experiment_core as core
    from .quality_filter import build_quality_index, EligibleChannelDataset
    from .validation_plan import make_validation_plan, plan_config
    paths = core.load_region_paths(core.resolve_data_root(override=args.data_root))
    if args.max_regions:
        paths = paths[:args.max_regions]
    paths,channels,quality = build_quality_index(paths,min_valid_fraction=args.min_valid_fraction,
                                               cache_path=cache,write_cache=not args.resume and not cache.exists(),allow_scan=True)
    if len(paths) < args.train_regions_per_epoch:
        raise ValueError('Fewer eligible real samples than the requested full batch sampling plan')
    plan = make_validation_plan(paths,channels,seed=args.seed,max_regions=args.valid_regions)
    config.update(quality_filter_sha256=quality['filter_sha256'],**plan_config(plan))
    print('Quality: %s cache; %d eligible regions; %d fixed validation views' %
          ('reused compatible' if quality['cache_used'] else 'built',len(paths),plan['views']),flush=True)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    generators = {name:torch.Generator().manual_seed(args.seed+offset)
                  for name,offset in (('train',0),('loader_validation',2000))}
    generators['split'] = torch.Generator(device=device).manual_seed(args.seed+6000)
    weights = output/'Weight'
    last_path = weights/'PCNet-last.pth'
    completed,best,best_epoch,best_payload = 0,math.inf,0,None
    budget_predictions = {}
    if saved is not None:
        if saved.get('format') != FORMAT or saved.get('experiment') != experiment or saved.get('phase') != 'g':
            raise ValueError('Checkpoint does not belong to the selected B2-D4 configuration')
        if statistical_identity(saved['run_config']) != statistical_identity(config):
            raise ValueError('GR2R-G resume configuration changed; use a new --output-root')
        completed = int(saved['completed_epoch'])
        best,best_epoch = float(saved['best']),int(saved['best_epoch'])
        best_payload = saved['best_prediction_payload']
        if not 0 <= completed <= args.epochs:
            raise ValueError('Invalid completed epoch')
        budget_predictions = dict(saved.get('budget_prediction_payloads',{}))
        expected_budgets = {budget for budget in CHECKPOINT_BUDGETS if budget <= completed}
        if set(budget_predictions) != expected_budgets:
            raise ValueError('Last checkpoint is missing the frozen best-through-budget EMA state')
        for budget, payload in budget_predictions.items():
            if (not isinstance(payload, dict) or payload.get('training_budget_epoch') != budget
                    or payload.get('experiment') != experiment or not payload.get('model_state_dict')):
                raise ValueError('Invalid frozen best-through-budget EMA state')
    model = model.to(device)
    ema = AveragedModel(model,avg_fn=lambda average,latest,n:
                        args.ema_decay*average+(1.-args.ema_decay)*latest).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=0.)
    # Separate the training RNG start from one-time framework initialization
    # (e.g. an optimizer's lazy imports in a new Python process).
    seed_everything(args.seed)
    active_rng = capture_rng_state(generators)
    if saved is not None:
        model.load_state_dict(saved['model_state_dict'],strict=True)
        ema.load_state_dict(saved['ema_state_dict'],strict=True)
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        active_rng = saved['rng_state']
        print('Resume %s: completed%d/%d' % (method_name,completed,args.epochs),flush=True)
    backend = prepare_backend(device)
    # Backend imports/compilation must not perturb data, augmentation or split
    # streams, including when a fresh process resumes a saved epoch.
    restore_rng_state(active_rng,generators)
    if saved is not None:
        repair_history(output,saved)
        repair_prediction(weights/'PCNet-best.pth',best_payload)
        for budget,payload in budget_predictions.items():
            repair_prediction(weights/f'PCNet-best-through-E{budget:03d}.pth',payload)
        del saved
    weights.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'config.json',config)
    atomic_json(output/'sampling.json',dict(quality_filter=quality,validation=plan_config(plan)))
    atomic_json(output/'numerical_backend.json',backend)
    print(json.dumps(dict(experiment=experiment,method_name=method_name,from_scratch=completed==0,
        completed=completed,total_epochs=args.epochs,lr=args.lr,L2=args.l2_weight,TV=args.tv_weight,
        EMA=args.ema_decay,batch=args.batch_size,micro_batch=args.micro_batch_size,
        output_root=str(output)),indent=2),flush=True)
    dataset = EligibleChannelDataset(paths,channels,augment=not args.no_augment)
    validation = Subset(core.dataReader(paths,channel_mode='all'),plan['indices'])
    valid_loader = core.make_loader(validation,args.eval_batch_size,num_workers=args.num_workers,
                                   generator=generators['loader_validation'],device=device)
    for zero_epoch in range(completed,min(args.epochs,args.stop_after or args.epochs)):
        epoch = zero_epoch+1
        sample_count = min(len(paths),args.train_regions_per_epoch)
        try:
            sampler = RandomSampler(dataset,replacement=False,num_samples=sample_count,
                                    generator=generators['train'])
        except ValueError as error:
            if 'num_samples' not in str(error) or 'replacement' not in str(error):
                raise
            sampler = _LegacyRandomSubset(dataset,sample_count,generators['train'])
        loader = core.make_loader(dataset,args.batch_size,sampler=sampler,num_workers=args.num_workers,
                                  generator=generators['train'],device=device)
        try:
            train = mixed_epoch_pass(model,loader,config,device,epoch,optimizer,ema,
                                     generators,virtual_pool,(clip_gradients,sync_buffers))
            valid = epoch_pass(ema,valid_loader,config,device,epoch)
        except Exception as error:
            atomic_json(output/'failure.json',dict(epoch=epoch,last_completed=zero_epoch,
                        error=type(error).__name__,message=str(error)))
            raise
        if valid['grad_enabled'] or valid['backward_batches']:
            raise AssertionError('Validation accidentally used backward')
        metric = valid['total']
        improved = metric < best
        if improved:
            best,best_epoch = metric,epoch
            best_payload = prediction_payload(ema.module,config,epoch,metric)
        record = dict(epoch=epoch,train=train,validation=valid,best=best,best_epoch=best_epoch,
                      lr=args.lr,best_metric='G_NLL_TV_L2')
        if epoch in CHECKPOINT_BUDGETS:
            budget_name = f'PCNet-best-through-E{epoch:03d}.pth'
            budget_predictions[epoch] = dict(best_payload,training_budget_epoch=epoch,
                                             checkpoint_kind='best-through-budget')
            record['best_through_budget'] = dict(training_budget_epoch=epoch,completed_epoch=best_epoch,
                                                 validation_loss=best,path=f'Weight/{budget_name}')
        state = prediction_payload(model,config,epoch,metric)
        state.update(ema_state_dict=ema.state_dict(),optimizer_state_dict=optimizer.state_dict(),
            rng_state=capture_rng_state(generators),best=best,best_epoch=best_epoch,
            best_prediction_payload=best_payload,budget_prediction_payloads=budget_predictions,
            last_epoch_record=record)
        # Commit recoverable branch snapshots together with the resumable state first.
        atomic_torch_save(state,last_path)
        if improved:
            atomic_torch_save(best_payload,weights/'PCNet-best.pth')
        if epoch in CHECKPOINT_BUDGETS:
            atomic_torch_save(budget_predictions[epoch],weights/budget_name)
            print(f'Frozen best through E{epoch:03d}: selected E{best_epoch:03d} | {weights/budget_name}',flush=True)
        core.append_history(output/'history.jsonl',record)
        print('Epoch %02d/%d best=%02d' % (epoch,args.epochs,best_epoch),flush=True)
    return config


if __name__ == '__main__':
    main()
