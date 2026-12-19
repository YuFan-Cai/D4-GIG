"""D4-covariant nonperiodic source colors; target-group values are excluded."""
import numbers
import torch

NORMALIZATION = 'strict-aperiodic-four-color-source-mean-v1'
PARTITION_POLICY = 'd4-covariant-quadrant-ordered-hash-four-colors-v1'
FOLD_COUNT = 4
TILE_SIZE = 2  # Compatibility contract: even H/W, not a repeated 2x2 mask.
TRAIN_PARTITION_SEEDS = tuple(5101+104729*i for i in range(16))
EVAL_PARTITION_SEEDS = (5101,)


def validate_seed(seed):
    if isinstance(seed,bool) or not isinstance(seed,numbers.Integral) or not 0 <= int(seed) <= 0x7fffffff:
        raise ValueError('Partition seed must be an integer in [0,2^31-1]')
    return int(seed)


def _ordered_hash(first,second,seed):
    # Every multiplication after masking stays below signed int64 overflow.
    x=((first*73856093)^(second*19349663)^int(seed*83492791))&0x7fffffff
    x=((x^(x>>16))*1274126177)&0x7fffffff
    x=((x^(x>>15))*2246822519)&0x7fffffff
    return x^(x>>16)


def partition_labels(height,width,seed=EVAL_PARTITION_SEEDS[0],device=None):
    """Four exactly balanced colors on even rectangles, covariant under D4.

    Reflections/rotations induce one global color permutation. The labels
    need not be numerically invariant. Hashing uses coordinates only.
    """
    seed=validate_seed(seed)
    if isinstance(height,bool) or isinstance(width,bool) or min(height,width)<2 or height%2 or width%2:
        raise ValueError('Aperiodic anchor inputs require even H/W >=2; no resizing is applied')
    r=torch.arange(height,device=device,dtype=torch.long)[:,None]
    c=torch.arange(width,device=device,dtype=torch.long)[None,:]
    u=torch.minimum(r,height-1-r).expand(height,width)
    v=torch.minimum(c,width-1-c).expand(height,width)
    sy=(r>=height//2).long().expand(height,width)
    sx=(c>=width//2).long().expand(height,width)
    by=sy^(_ordered_hash(u,v,seed)%2)
    bx=sx^(_ordered_hash(v,u,seed)%2)
    return 2*by+bx


def checkerboard_mask(height,width,fold=0,block_size=2,device=None,seed=EVAL_PARTITION_SEEDS[0]):
    """Compatibility name: now returns one nonperiodic source-color target."""
    if isinstance(fold,bool) or fold not in range(FOLD_COUNT):
        raise ValueError('fold must be 0,1,2 or3')
    if isinstance(block_size,bool) or block_size != TILE_SIZE:
        raise ValueError('Compatibility block_size is fixed at2')
    return (partition_labels(height,width,seed=seed,device=device)==fold)[None,None]


parity_mask = checkerboard_mask


def prepare_observation(sar,invalid_mask=None):
    if sar.ndim != 4 or sar.shape[1] != 1:
        raise ValueError('Expected SAR [B,1,H,W]')
    if sar.dtype not in (torch.float32,torch.float64):sar=sar.float()
    invalid=~torch.isfinite(sar)|(sar<=0)
    if invalid_mask is not None:
        if invalid_mask.shape != sar.shape:raise ValueError('invalid_mask must match SAR')
        invalid=invalid|invalid_mask.to(device=sar.device,dtype=torch.bool)
    return torch.where(invalid,torch.zeros_like(sar),sar),invalid


def normalize_fold(sar,fold=0,invalid_mask=None,block_size=2,seed=EVAL_PARTITION_SEEDS[0]):
    safe,invalid=prepare_observation(sar,invalid_mask)
    target_mask=parity_mask(*safe.shape[-2:],fold=fold,block_size=block_size,device=safe.device,seed=seed)
    anchors,targets=(~invalid)&~target_mask,(~invalid)&target_mask
    anchor_count=anchors.sum((1,2,3),keepdim=True)
    target_count=targets.sum((1,2,3),keepdim=True)
    source=torch.where(anchors,safe,torch.zeros_like(safe))
    anchor_sum=source.double().sum((1,2,3),keepdim=True)
    raw_scale=(anchor_sum/anchor_count.clamp_min(1).double()).to(safe.dtype)
    has_anchor=anchor_count>0
    if bool((has_anchor&(~torch.isfinite(raw_scale)|(raw_scale<=0))).any()):
        raise FloatingPointError('Source scale must be finite and positive')
    scale=torch.where(has_anchor,raw_scale,torch.ones_like(raw_scale))
    available=has_anchor&(target_count>0)
    normalized=torch.where(available,source/scale,torch.zeros_like(source))
    anchor_mask=anchors&available
    if not bool(torch.isfinite(normalized).all()):
        raise FloatingPointError('Anchor normalization overflowed; no clipping applied')
    if bool((anchor_mask&(normalized<=0)).any()):
        raise FloatingPointError('Positive source normalization underflowed; no silent masking')
    valid=targets&available
    return dict(normalized=normalized,scale=scale,anchor_mask=anchor_mask,
        valid=valid,invalid_mask=~valid,observation_invalid=invalid,target_mask=target_mask,
        available=available,anchor_count=anchor_count,target_count=target_count,
        has_anchor=has_anchor,fold=int(fold),partition_seed=validate_seed(seed),
        partition_policy=PARTITION_POLICY)


def restore_g_parameters(g_normalized,scale):
    """T_s(alpha,gamma,lambda)=(alpha,s*gamma,lambda/s)."""
    if g_normalized.ndim != 4 or g_normalized.shape[1] != 3:
        raise ValueError('Expected G [B,3,H,W]')
    if scale.ndim != 4 or scale.shape[0] != g_normalized.shape[0] or scale.shape[1] != 1:
        raise ValueError('scale must be [B,1,1,1] or [B,1,H,W]')
    if scale.shape[-2:] not in ((1,1),g_normalized.shape[-2:]):
        raise ValueError('Scale shape does not match G')
    if not bool(torch.isfinite(scale).all()) or bool((scale<=0).any()):
        raise ValueError('Scale must be finite and positive')
    return torch.cat((g_normalized[:,:1],g_normalized[:,1:2]*scale,g_normalized[:,2:3]/scale),dim=1)
