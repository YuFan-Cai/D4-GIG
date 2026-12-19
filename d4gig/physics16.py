"""GR2R split supervision and explicit G/GIG probability interfaces for group16.

The network conditions on A only. B is a complementary Gamma observation.
No complete-Z update is applied after the B posterior update.
"""
import hashlib
import math
import os
from pathlib import Path
import torch

FORMAT = 'sar-gr2r-g-conditional-v1'
MMSE_MIN, MMSE_MAX = 4e-5, 1000.


def prepare_backend(device):
    from .backend16 import Loss_torch as loss
    device = torch.device(device)
    mode = os.environ.get('PCNET_LOGK_BACKEND', 'cuda' if device.type == 'cuda' else 'torch').strip().lower()
    os.environ.setdefault('PCNET_CUDA_COMPILER', 'nvrtc')
    info = dict(N=50, p=3.12, m=1e-6, dtype='float32', requested_backend=mode,
                method=FORMAT, torch_version=torch.__version__)
    if device.type == 'cuda' and mode != 'torch':
        function = loss._pcnet_logk_initialize_fused()
        if function is None:
            raise RuntimeError('Group16 CUDA50 initialization failed: ' + str(loss._PCNET_LOGK_INIT_FAILURE))
        from .backend16.fused_logk import backend_info
        info.update(backend='fused-CUDA50', implementation=backend_info(), gpu=torch.cuda.get_device_name(device))
    else:
        info['backend'] = 'native-torch'
    source = Path(__file__).parent/'backend16/fused_logk/csrc/logk50_core.cuh'
    info['core_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    return info


def prepare_observation(z, invalid=None):
    if z.ndim != 4 or z.shape[1] != 1:
        raise ValueError('Expected B1HW linear SAR intensity')
    bad = ~torch.isfinite(z) | (z <= 0)
    if invalid is not None:
        if invalid.shape != z.shape:
            raise ValueError('Invalid-mask shape mismatch')
        bad = bad | invalid.bool()
    valid = ~bad
    if not bool(valid.flatten(1).any(1).all()):
        raise ValueError('Each input image needs positive finite valid observations')
    return torch.where(valid, z, torch.full_like(z, 1e-6)), valid


def _positive_gamma(shape, concentration, device, generator):
    boosted = concentration + 1. if concentration < 1. else concentration
    draw = torch._standard_gamma(torch.full(shape, boosted, dtype=torch.float64, device=device),
                                 generator=generator)
    if concentration < 1.:
        # Use open-interval FP64 uniforms when raising them to a large power.
        uniform = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
        uniform = uniform.clamp_min(torch.finfo(uniform.dtype).eps / 2.)
        draw = draw * uniform.pow(1. / concentration)
    return draw


def split_observation(z, valid, looks=4., split_fraction=.5, generator=None):
    """A has r*L looks; B has (1-r)*L. Conditional independence is given X.

    Fixed-Z repetitions are NOT independent new physical measurements.
    Gamma sampling uses FP64. In the fractional-look case, tails below the
    smallest positive normal output are floored before conversion.
    """
    r, L = float(split_fraction), float(looks)
    if not (0 < r < 1 and math.isfinite(L) and L > 0):
        raise ValueError('Invalid Gamma splitting configuration')
    shape = z.shape
    if min(L*r, L*(1-r)) < 1.:
        ga = _positive_gamma(shape, L*r, z.device, generator)
        gb = _positive_gamma(shape, L*(1-r), z.device, generator)
        total = ga+gb
        # Compute both halves directly: 1-u can round to zero when the
        # complementary half-look Gamma draw is very small.
        # Keep numerically unrepresentable tails positive in the FP32 likelihood.
        smallest = torch.finfo(z.dtype).tiny
        a = (z.double()*(ga/total)/r).clamp_min(smallest).to(z.dtype)
        b = (z.double()*(gb/total)/(1-r)).clamp_min(smallest).to(z.dtype)
    else:
        ga = torch._standard_gamma(torch.full(shape, L*r, dtype=torch.float64, device=z.device), generator=generator)
        gb = torch._standard_gamma(torch.full(shape, L*(1-r), dtype=torch.float64, device=z.device), generator=generator)
        u = ga/(ga+gb)
        a = (z.double()*u/r).to(z.dtype)
        b = (z.double()*(1-u)/(1-r)).to(z.dtype)
    if bool((valid & (~torch.isfinite(a) | ~torch.isfinite(b) | (a <= 0) | (b <= 0))).any()):
        raise FloatingPointError('Gamma split produced nonpositive/nonfinite values; observations were not clipped')
    fill = torch.full_like(z, 1e-6)
    return torch.where(valid, a, fill), torch.where(valid, b, fill)




def normalizers(valid):
    support = []
    for axis in (-2, -1):
        lo, hi = [slice(None)]*4, [slice(None)]*4
        lo[axis], hi[axis] = slice(1,None), slice(None,-1)
        support.append(int((valid[tuple(lo)] & valid[tuple(hi)]).flatten(1).any(1).sum()))
    return dict(valid_pixels=int(valid.sum()), images=valid.shape[0], tv_supported=support)


def evaluate_g(g, observed, valid, looks=2.):
    from .backend16.map_numerical_guard import protect_g_output, guarded_mixture_observation
    g = protect_g_output(g)
    restored = torch.full_like(observed, float('nan'))
    post = g.clone()
    post[:, 0] = g[:, 0]-float(looks)
    post[:, 1] = g[:, 1]+2.*float(looks)*observed[:, 0]
    losses, clips, fp64 = [], 0, 0
    for i in range(g.shape[0]):
        mask = valid[i]
        if not bool(mask.any()):
            continue
        params = g[i].reshape(3,-1)[:,mask.reshape(-1)][None]
        values = observed[i][mask]
        result = guarded_mixture_observation(params, torch.zeros_like(values)[None], values, looks)
        log_mean = result['log_mean']
        clips += int(((log_mean < math.log(MMSE_MIN)) | (log_mean > math.log(MMSE_MAX))).sum())
        fp64 += int(result['numerical_guard']['fp64_pixels'])
        restored[i][mask] = log_mean.clamp(math.log(MMSE_MIN), math.log(MMSE_MAX)).exp()
        losses.append(-result['log_prob'])
    if not losses:
        raise ValueError('No valid likelihood pixels')
    losses = torch.cat(losses)
    if not bool(torch.isfinite(losses).all()):
        raise FloatingPointError('Nonfinite G predictive NLL')
    return dict(g=g, posterior_g=post, mmse=restored, losses=losses,
                clip_pixels=clips, fp64_pixels=fp64)


def spatial_tv(restored, valid, weight, norm):
    clean = torch.where(valid, restored, torch.zeros_like(restored))
    total = clean.sum()*0.
    for k, axis in enumerate((-2,-1)):
        lo, hi = [slice(None)]*4, [slice(None)]*4
        lo[axis], hi[axis] = slice(1,None), slice(None,-1)
        mask = valid[tuple(lo)] & valid[tuple(hi)]
        count = mask.flatten(1).sum(1)
        keep = count > 0
        if bool(keep.any()):
            difference = clean[tuple(lo)]-clean[tuple(hi)]
            values = torch.where(mask, difference.square(), torch.zeros_like(difference)).flatten(1).sum(1)
            total = total+2.*float(weight)*(values[keep]/count[keep]).sum()/max(1,norm['tv_supported'][k])
    return total


def distribution_loss(model, a, b, z, valid, config):
    """Complementary-target G NLL + adjacent physical squared TV.

    The network reads only A. Z is used solely for detached Z/R diagnostics.
    Contributions are normalized to the complete logical batch; the trainer
    adds the Gaussian weight prior once, then clips the combined gradient.
    """
    target_looks = float(config.get('looks',4.))*(1.-float(config.get('split_fraction',.5)))
    norm = config.get('_normalizers') or normalizers(valid)
    output = evaluate_g(model(a, valid), b, valid, target_looks)
    nll = output['losses'].sum()/max(1,norm['valid_pixels'])
    tv = spatial_tv(output['mmse'], valid, config.get('tv_weight',5e-5), norm)
    ratio = [z[i][valid[i]]/output['mmse'][i][valid[i]] for i in range(z.shape[0])]
    stats = dict(NLL=float(output['losses'].detach().mean()), TV=float(tv.detach()),
        images=z.shape[0], valid_pixels=int(valid.sum()), clip_pixels=output['clip_pixels'],
        fp64_pixels=output['fp64_pixels'], ratio_mean=float(torch.stack([x.detach().mean() for x in ratio]).mean()),
        ratio_var=float(torch.stack([x.detach().var(unbiased=False) for x in ratio]).mean()))
    if config.get('_return_mmse', False):
        stats['mmse'] = output['mmse']
    return nll+tv, stats


def original_observation_log_density(g, a, zgrid, looks=4., split_fraction=.5, chunk=16):
    """Conditional original-Z density, not an erroneous L4 update of q(X|A).

    g[3,N], a[N], zgrid[J] -> log p(Z=zgrid | A)[J,N].
    Z=r*A+(1-r)*B, so density has shift, rescaling, and Jacobian 1/(1-r).
    This allows observed-histogram evaluation with explicit conditioning labels.
    """
    from .backend16.mixture_ops import component_log_prob
    if g.ndim != 2 or g.shape[0] != 3 or a.ndim != 1 or a.numel() != g.shape[1]:
        raise ValueError('Expected G parameters3N and sourceA N')
    r = float(split_fraction)
    if not 0 < r < 1 or int(chunk) < 1 or g.shape[1] < 1:
        raise ValueError('Invalid density split/chunk/pixel count')
    if zgrid.ndim != 1 or zgrid.numel() == 0 or not bool(torch.isfinite(zgrid).all()):
        raise ValueError('Expected a finite nonempty density grid')
    rows = []
    for start in range(0, zgrid.numel(), int(chunk)):
        grid = zgrid[start:start+int(chunk), None]
        pixel_chunk = max(1, 131072 // grid.shape[0])
        columns = []
        # Bound Bessel workspace even for a full512x512 parameter field.
        for first in range(0, a.numel(), pixel_chunk):
            aa = a[first:first+pixel_chunk]
            gg = g[:,first:first+pixel_chunk]
            target = (grid-r*aa[None])/(1-r)
            supported = target > 0
            flat_params = gg[:,None,:].expand(3,target.shape[0],aa.numel()).reshape(3,-1)
            flat_target = target.reshape(-1)
            mask = supported.reshape(-1)
            values = torch.full_like(flat_target, -float('inf'))
            if bool(mask.any()):
                logp = component_log_prob(flat_params[:,mask][None], flat_target[mask], float(looks)*(1-r))[0]
                if not bool(torch.isfinite(logp).all()):
                    raise FloatingPointError('Nonfinite supported conditional-Z density')
                values[mask] = logp-math.log(1-r)
            columns.append(values.reshape_as(target))
        rows.append(torch.cat(columns, dim=1))
    return torch.cat(rows, dim=0)
