"""Inference-only 16×16, stride-8 diagonal checker correction."""

from itertools import product
import math

import torch
from torch.nn import functional as F

from .models16 import _inputs

BLOCK = 16
STEP = 8
BORDER = 16
GAIN = .75


def _centered_blocks(size):
    length = max(0, size-2*BORDER)
    length -= length % BLOCK
    start = (size-length)//2
    return start,length


def _overlap_cells(contrast,valid):
    """Estimate signed contrasts and combine the estimates with a symmetric taper."""
    h,w = contrast.shape[-2:]
    k = BLOCK//2
    unfold = dict(kernel_size=k,stride=STEP//2)
    weights = F.unfold(valid.to(contrast.dtype),**unfold)
    patches = F.unfold(contrast,**unfold).reshape(contrast.shape[0],3,k*k,-1)
    totals = weights.sum(dim=1,keepdim=True)
    support = totals >= k*k/2
    amplitudes = (patches*weights[:,None]).sum(dim=2)/totals.clamp_min(1.)
    axis = (torch.arange(k,device=contrast.device,dtype=contrast.dtype)+.5)*(math.pi/k)
    taper = axis.sin().square()
    taper = (taper[:,None]*taper[None,:]).reshape(1,k*k,1)
    blend = taper*support
    fold = dict(output_size=(h,w),**unfold)
    correction = F.fold((amplitudes[:,:,None]*blend[:,None]).flatten(1,2),**fold)
    return correction/F.fold(blend,**fold).clamp_min(torch.finfo(contrast.dtype).eps)*valid


def correct_prior(prior,a,valid):
    """Suppress alternating components in a GIG field.

    Learned aggregation calls this after the held-out C update. The optional
    single-split path calls it on the prior before the B update.
    """
    h,w = prior.shape[-2:]
    top,bh = _centered_blocks(h)
    left,bw = _centered_blocks(w)
    if not bh or not bw:
        return prior
    _,valid,scale = _inputs(a,valid,True)
    alpha,gamma,lam = prior.split(1,dim=1)
    log_gamma,log_lam = gamma.log(),lam.log()
    coords = torch.cat((alpha,.5*(log_gamma+log_lam),.5*(log_gamma-log_lam)),dim=1)
    starts = tuple(product(range(1+h%2),range(1+w%2)))
    parity = 1-2*((torch.arange(bh,device=prior.device)[:,None]
                  +torch.arange(bw,device=prior.device)[None,:])%2)
    total = torch.zeros_like(prior)
    for dy,dx in starts:
        y,x = top+dy,left+dx
        bot,end = y+bh,x+bw
        v,m = coords[...,y:bot,x:end],valid[...,y:bot,x:end]
        complete = m[...,::2,::2] & m[...,::2,1::2] & m[...,1::2,::2] & m[...,1::2,1::2]
        contrast = .25*((v[...,::2,::2]-v[...,::2,1::2])-(v[...,1::2,::2]-v[...,1::2,1::2]))
        contrast = torch.where(complete,contrast,torch.zeros_like(contrast))
        cells = _overlap_cells(contrast,complete)
        field = cells.repeat_interleave(2,dim=-2).repeat_interleave(2,dim=-1)*parity
        total = total+F.pad(field,(x,w-end,y,h-bot))

    da,dk,ds = (total*(GAIN/len(starts))).split(1,dim=1)
    log_floor = math.log(1.e-8)
    log_ceiling = math.log(torch.finfo(prior.dtype).max)-1.

    def update(value,delta,normalizer):
        normalized_log = (value/normalizer).log()
        changed = (normalized_log-delta).clamp(log_floor,log_ceiling).exp()*normalizer
        return torch.where(delta != 0.,changed,value)

    return torch.cat((alpha-da,update(gamma,dk+ds,scale),
                      update(lam,dk-ds,scale.reciprocal())),dim=1)
