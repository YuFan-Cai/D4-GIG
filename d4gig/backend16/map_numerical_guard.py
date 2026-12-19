"""Opt-in numerical domain and checked G calculations for MAP controls13--15.

Original head mappings are applied before this module. Finite values inside the
recorded domain are unchanged. Failed likelihoods are recomputed, never replaced
by clipped losses, NaNs, or constants. The FP32 graph is built only on a subset
whose no-gradient probe passed, avoiding 0*NaN contamination in backward.
"""
import math
import torch
from .mixture_ops import mixture_observation

POLICY='map13-15-bounded-g-head-checked-fp32-fp64-fallback-v1'
ALPHA_LIMIT=1e4
POSITIVE_FLOOR=1e-8
POSITIVE_LIMIT=1e4
CHECK_TOLERANCE=5e-3


class NumericalProtectionError(FloatingPointError):
    """The recorded numerical policy could not produce a valid G result."""


def configuration():
    return dict(policy=POLICY,alpha_min=-ALPHA_LIMIT,alpha_max=ALPHA_LIMIT,
        gamma_lambda_min=POSITIVE_FLOOR,gamma_lambda_max=POSITIVE_LIMIT,
        check_log_tolerance=CHECK_TOLERANCE,normal_dtype='float32',
        fallback_dtype='float64',fallback_changes_sampling=False,
        original_head_mapping_retained=True,
        likelihood_guard='Gamma observation kernel maximum',
        posterior_mean_guard='exact GIG first/second-moment bounds',
        invalid_fallback='raise NumericalProtectionError; no loss clipping or NaN replacement')


def protect_g_output(output):
    """Bound finite B3HW physical-head output without altering its interior."""
    if output.ndim!=4 or output.shape[1]!=3 or not output.is_floating_point():
        raise ValueError('Numerical G output protection expects floating B3HW')
    if not bool(torch.isfinite(output).all()):
        raise NumericalProtectionError('Nonfinite G head output before numerical protection')
    return torch.cat((output[:,:1].clamp(-ALPHA_LIMIT,ALPHA_LIMIT),
        output[:,1:2].clamp(POSITIVE_FLOOR,POSITIVE_LIMIT),
        output[:,2:3].clamp(POSITIVE_FLOOR,POSITIVE_LIMIT)),dim=1)


def _bad_pixels(result,g,observed,looks):
    """Checks use FP64 and no autograd; return one bad flag per observation."""
    with torch.no_grad():
        alpha,b,c=(part.double() for part in g.detach().unbind(dim=1))
        z=observed.detach().double()
        a=alpha-float(looks)
        b=b+2.*float(looks)*z[None]
        log_scale=.5*(b.log()-c.log())
        kappa=(.5*(b.log()+c.log())).exp()
        lower=log_scale+torch.asinh(a/kappa)
        upper=log_scale+torch.asinh((a+1.)/kappa)
        ceiling=(float(looks)*math.log(float(looks))-math.lgamma(float(looks))
                 -float(looks)-z.log())
        component_mean=result['component_log_mean'].detach().double()
        component_prob=result['component_log_prob'].detach().double()
        bad=(~torch.isfinite(result['log_prob'].detach())|
             ~torch.isfinite(result['log_mean'].detach()))
        bad=bad|((~torch.isfinite(component_mean))|(~torch.isfinite(component_prob))|
            (component_mean<lower-CHECK_TOLERANCE)|
            (component_mean>upper+CHECK_TOLERANCE)|
            (component_prob>ceiling[None]+CHECK_TOLERANCE)).any(dim=0)
        bad=bad|(result['log_prob'].detach().double()>ceiling+CHECK_TOLERANCE)
        for value in result['cache'].values():
            if torch.is_tensor(value):
                invalid=~torch.isfinite(value.detach())
                if invalid.ndim>1:invalid=invalid.reshape(-1,invalid.shape[-1]).any(dim=0)
                bad=bad|invalid
        return bad


def _join(parts,count,dtype):
    """Join the same nested tensor schema along its pixel axis, retaining graph."""
    sample=parts[0][1]
    if isinstance(sample,dict):
        keys=set(sample)
        if any(set(value)!=keys for _,value in parts):
            raise NumericalProtectionError('G fallback returned a different result schema')
        return {key:_join([(index,value[key]) for index,value in parts],count,dtype) for key in sample}
    if not torch.is_tensor(sample) or sample.ndim<1:
        raise NumericalProtectionError('Unexpected nonpixel value in G result')
    shape=list(sample.shape);shape[-1]=count
    joined=sample.new_empty(shape,dtype=dtype)
    for index,value in parts:
        joined=joined.index_copy(-1,index,value.to(dtype=dtype))
    return joined


def guarded_mixture_observation(g,log_weights,observed,looks=4.):
    """Checked usual G result dictionary, using the unchanged N50 approximation."""
    if g.ndim!=3 or g.shape[1]!=3 or g.shape[-1]<1:
        raise ValueError('Expected G parameters K3N')
    if not math.isfinite(float(looks)) or looks<=0:
        raise ValueError('looks must be positive finite')
    if not bool(torch.isfinite(g).all()):
        raise NumericalProtectionError('Nonfinite G parameters at checked likelihood')
    if bool((g[:,0].abs()>ALPHA_LIMIT).any()) or bool((g[:,1:]<POSITIVE_FLOOR).any()) or bool((g[:,1:]>POSITIVE_LIMIT).any()):
        raise NumericalProtectionError('G parameters exceed the recorded numerical head domain')
    count=g.shape[-1]
    with torch.no_grad():
        probe=mixture_observation(g.detach(),log_weights.detach(),observed.detach(),looks)
        bad=_bad_pixels(probe,g,observed,looks)
    promoted_after_probe=0
    if not bool(bad.any()):
        result=mixture_observation(g,log_weights,observed,looks)
        actual_bad=_bad_pixels(result,g,observed,looks)
        if not bool(actual_bad.any()):
            result['numerical_guard']=dict(policy=POLICY,pixels=count,fp32_pixels=count,fp64_pixels=0)
            return result
        # Probe and differentiable CUDA paths can differ at a numerical seam.
        # A failed second check must select FP64, not abort a recoverable batch.
        bad=bad|actual_bad
        promoted_after_probe+=int(actual_bad.sum())
        del result
    parts=[]
    good_index=torch.nonzero(~bad,as_tuple=False).flatten()
    for retry in range(3):
        if not good_index.numel():
            break
        valid_g=g.index_select(-1,good_index)
        valid_z=observed.index_select(-1,good_index)
        result=mixture_observation(valid_g,log_weights.index_select(-1,good_index),valid_z,looks)
        actual_bad=_bad_pixels(result,valid_g,valid_z,looks)
        if not bool(actual_bad.any()):
            parts.append((good_index,result))
            break
        failed=good_index[actual_bad]
        bad[failed]=True
        promoted_after_probe+=int(failed.numel())
        # Do not index a graph containing invalid arithmetic: build a fresh
        # graph only on the remaining subset, so backward never sees0*NaN.
        del result
        good_index=good_index[~actual_bad]
        if retry==2:
            # Bounded retries: precision-promote the unresolved remainder.
            bad[good_index]=True
            promoted_after_probe+=int(good_index.numel())
            good_index=good_index[:0]
    bad_index=torch.nonzero(bad,as_tuple=False).flatten()
    fallback_g=g.index_select(-1,bad_index).double()
    fallback_z=observed.index_select(-1,bad_index).double()
    fallback=mixture_observation(fallback_g,log_weights.index_select(-1,bad_index).double(),fallback_z,looks)
    if bool(_bad_pixels(fallback,fallback_g,fallback_z,looks).any()):
        raise NumericalProtectionError('FP64 G fallback failed finite/density/mean checks for %d pixels'%bad_index.numel())
    parts.append((bad_index,fallback))
    result=_join(parts,count,g.dtype)
    result['numerical_guard']=dict(policy=POLICY,pixels=count,fp32_pixels=int(good_index.numel()),
        fp64_pixels=int(bad_index.numel()),promoted_after_probe=promoted_after_probe)
    return result
