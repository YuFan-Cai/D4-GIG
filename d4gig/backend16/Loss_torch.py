import numpy as np
import torch
import torch.nn.functional as F
import math


def mask_mu3(v, z, eps=1e-30):
    v0 = torch.where(v == 0, eps, v)
    cond1 = (z > 1400) & (v0 < 3.05)
    cond2 = ((0.6229 * torch.log(z) - 3.2318) > torch.log(v0)) & (v0 > 3.1)
    return cond1 | cond2


def mask_mu20(v, z, eps=1e-30):
    v0 = torch.where(v == 0, eps, v)
    cond1 = (z > 30) & (v0 < 15.3919)
    cond2 = ((0.5113 * torch.log(z) + 0.7939) > torch.log(v0)) & (z > 59.6925)
    return cond1 | cond2


def mask_U4(v, z):
    return ((z > 274.2377) & (v > 0.3)) | (v > 163.6993)


def mask_U6(v, z):
    return ((z > 84.4153) & (v > 0.46)) | (v > 56.9971)


def mask_U9(v, z):
    return ((z > 35.9074) & (v > 0.6)) | (v > 20.1534)


def mask_U13(v, z):
    return ((z > 19.6931) & (v > 0.7)) | (v > 12.6964)


def log_integral_fvz_ap(v, z, c0, beta, N_, n):
    v0 = v.unsqueeze(0)
    z0 = z.unsqueeze(0)

    k = torch.arange(1, N_, device=v.device, dtype=v.dtype)
    k = k.view(N_ - 1, 1).expand(-1, v.shape[0])
    x = k / N_

    p = 3.12 * c0
    u = x ** p + 1e-6
    w = torch.log(torch.where(k % 2 == 1, 4.0, 2.0))

    lg_p = torch.log(p)
    log_jac = lg_p + (p - 1.0) * torch.log(x)
    u_beta = u ** beta
    lg_u = torch.log(u)
    v0_2 = v0 - 0.5
    lg_beta = torch.log(beta)
    share = v0_2 * torch.log(2.0 * z0 + 1)

    G = log_jac + lg_beta - u_beta + v0_2 * torch.log((2.0 * z0 + u_beta)) + (n - 1.0) * lg_u + w
    H = log_jac - u ** (-1) + (-2.0 * v0 - 1.0) * lg_u + v0_2 * torch.log(2.0 * z0 * u + 1.0) + w

    H1 = -c0 + share + lg_p
    G1 = lg_beta + H1

    gmax = torch.max(G, dim=0, keepdim=True).values
    gmax = torch.maximum(gmax, G1)
    hmax = torch.max(H, dim=0, keepdim=True).values
    hmax = torch.maximum(hmax, H1)
    T = torch.maximum(gmax, hmax)

    a = torch.sum(torch.exp(G - T), dim=0) + torch.exp(G1 - T)
    b = torch.sum(torch.exp(H - T), dim=0) + torch.exp(H1 - T)
    c = torch.log(a + b)
    return T.squeeze(dim=0) - torch.log(c0*3*N_) + c


def log_kv_ap(v, z, N_=50, n=8):
    v0 = torch.abs(v)
    constant = torch.tensor(1.0, device=v0.device)
    beta = 2.0 * n / (2.0 * v0 + 1.0)
    term0 = 0.5 * torch.log(torch.pi * constant) - torch.lgamma(v0 + 0.5) - v0 * torch.log(2 * z) - z
    term1 = log_integral_fvz_ap(v0, z, constant, beta, N_=N_, n=n)
    return term0 + term1


def log_kv_mu(v, z, K_=20, eps=1e-8):
    v0 = torch.abs(v)
    constant = torch.tensor(1.0, device=v.device)
    mu = 4.0 * v0 ** 2
    term0 = 0.5 * (torch.log(torch.pi * constant) - torch.log(2.0 * z)) - z
    series = 1.0
    term = 1.0
    for k in range(1, K_ + 1):
        factor = (mu - (2*k - 1)**2) / (k * 8.0 * z)
        term *= factor
        series += term
    series[series == 0] = eps
    out = term0 + torch.log(torch.abs(series))
    return out


def log_kv_U(v, z, K_=4, eps=1e-8):
    K_ = np.floor(K_)
    constant = torch.tensor(1.0, device=v.device)
    v0 = torch.where(v == 0, eps, torch.abs(v))

    xp = z / v0
    x1p = 1.0 + xp ** 2
    s = torch.sqrt(x1p)
    t = 1.0 / s
    eta = s + torch.log(xp / (1.0 + s))

    term0 = 0.5 * (torch.log(torch.pi * constant) - torch.log(2.0 * v0))
    term1 = -v0 * eta
    term2 = -0.25 * torch.log(x1p)

    series = 0.0
    if K_ not in (4, 6, 9, 13):
        print('Not support !')
        exit()

    if K_ >= 4:  # U4
        u1 = t*(-0.20833333333333334*t**2 + 0.125)
        u2 = t**2*(0.334201388888889*t**4 - 0.401041666666667*t**2 + 0.0703125)
        u3 = t**3*(-1.02581259645062*t**6 + 1.84646267361111*t**4 - 0.8912109375*t**2 + 0.0732421875)
        u4 = t**4*(4.66958442342625*t**8 - 11.207002616223*t**6 + 8.78912353515625*t**4 - 2.3640869140625*t**2 + 0.112152099609375)
        series += -u1 / v0 + u2 / v0 ** 2 - u3 / v0 ** 3 + u4 / v0 ** 4

    if K_ >= 6:  # U6
        u5 = t**5*(-28.2120725582003*t**10 + 84.6362176746008*t**8 - 91.81824154324*t**6 + 42.5349987453885*t**4 - 7.36879435947963*t**2 + 0.227108001708984)
        u6 = t**6*(212.570130039217*t**12 - 765.252468141182*t**10 + 1059.990452528*t**8 - 699.579627376133*t**6 + 218.190511744212*t**4 - 26.4914304869516*t**2 + 0.572501420974731)
        series += - u5 / v0 ** 5 + u6 / v0 ** 6

    if K_ >= 9:  # U9
         u7 = t**7*(-1919.45766231841*t**14 + 8061.72218173731*t**12 - 13586.5500064341*t**10 + 11655.3933368645*t**8 - 5305.6469786134*t**6 + 1200.90291321635*t**4 - 108.090919788395*t**2 + 1.72772750258446)
         u8 = t**8*(20204.2913309662*t**16 - 96980.5983886375*t**14 + 192547.001232532*t**12 - 203400.177280416*t**10 + 122200.464983018*t**8 - 41192.6549688976*t**6 + 7109.51430248937*t**4 - 493.915304773088*t**2 + 6.07404200127348)
         u9 = t**9*(-242919.187900551*t**18 + 1311763.61466298*t**16 - 2998015.91853811*t**14 + 3763271.2976564*t**12 - 2813563.22658654*t**10 + 1268365.27332163*t**8 - 331645.172484564*t**6 + 45218.7689813627*t**4 - 2499.83048181121*t**2 + 24.3805296995561)
         series += - u7 / v0 ** 7 + u8 / v0 ** 8 - u9 / v0 ** 9

    if K_ >= 13:  # U13
        u10 = t**10*(3284469.85307204*t**20 - 19706819.1184322*t**18 + 50952602.4926647*t**16 - 74105148.2115327*t**14 + 66344512.274729*t**12 - 37567176.6607634*t**10 + 13288767.1664218*t**8 - 2785618.12808646*t**6 + 308186.404612662*t**4 - 13886.089753717*t**2 + 110.017140269247)
        u11 = t**11*(-49329253.66451*t**22 + 325573074.185766*t**20 - 939462359.681579*t**18 + 1553596899.57058*t**16 - 1621080552.10834*t**14 + 1106842816.82301*t**12 - 495889784.275031*t**10 + 142062907.797533*t**8 - 24474062.7257387*t**6 + 2243768.17792245*t**4 - 84005.4336030241*t**2 + 551.335896122021)
        u12 = t**12*(814789096.118312*t**24 - 5866481492.05185*t**22 + 18688207509.2958*t**20 - 34632043388.1588*t**18 + 41280185579.754*t**16 - 33026599749.8007*t**14 + 17954213731.1556*t**12 - 6563293792.61929*t**10 + 1559279864.87926*t**8 - 225105661.889415*t**6 + 17395107.5539782*t**4 - 549842.327572289*t**2 + 3038.09051092238)
        u13 = t**13*(-14679261247.6956*t**26 + 114498237732.026*t**24 - 399096175224.467*t**22 + 819218669548.577*t**20 - 1098375156081.22*t**18 + 1008158106865.38*t**16 - 645364869245.377*t**14 + 287900649906.151*t**12 - 87867072178.0233*t**10 + 17634730606.835*t**8 - 2167164983.2238*t**6 + 143157876.718889*t**4 - 3871833.44257261*t**2 + 18257.7554742932)
        series += u10 / v0 ** 10 - u11 / v0 ** 11 + u12 / v0 ** 12 - u13 / v0 ** 13

    series[series == 0] = eps
    term3 = torch.log(torch.abs(1.0 + series))
    out = term0 + term1 + term2 + term3
    return out


def _opt_log_kv_torch(v, z, N_=50):
    v0 = torch.abs(v)
    out = torch.empty_like(z)
    mask_used = torch.zeros_like(z, dtype=torch.bool)

    mask = mask_mu3(v0, z)
    mask_used |= mask

    if mask.any():
        out[mask] = log_kv_mu(v0[mask], z[mask], K_=3)

    mask = mask_mu20(v0, z) & (~mask_used)
    mask_used |= mask
    if mask.any():
        out[mask] = log_kv_mu(v0[mask], z[mask], K_=20)

    mask = mask_U4(v0, z) & (~mask_used)
    mask_used |= mask
    if mask.any():
        out[mask] = log_kv_U(v0[mask], z[mask], K_=4)

    mask = mask_U6(v0, z) & (~mask_used)
    mask_used |= mask
    if mask.any():
        out[mask] = log_kv_U(v0[mask], z[mask], K_=6)

    mask = mask_U9(v0, z) & (~mask_used)
    mask_used |= mask
    if mask.any():
        out[mask] = log_kv_U(v0[mask], z[mask], K_=9)

    mask = mask_U13(v0, z) & (~mask_used)
    mask_used |= mask
    if mask.any():
        out[mask] = log_kv_U(v0[mask], z[mask], K_=13)

    rest = ~mask_used
    if rest.any():
        out[rest] = log_kv_ap(v0[rest], z[rest], N_=N_)
    return out


def gamma_ks_loss(noise, l, temperature=50.0):
    noise = noise.reshape(-1)
    noise = noise[torch.isfinite(noise)]
    noise = torch.clamp(noise, min=1e-8)
    x, _ = torch.sort(noise)
    N = x.numel()
    if N == 0:
        return noise.sum() * 0.0
    Fn = torch.arange(1, N + 1, device=noise.device, dtype=noise.dtype) / N

    F = torch.special.gammainc(l, l * x)
    d1 = torch.abs(Fn - F)
    d2 = torch.abs((Fn - 1.0 / N) - F)
    D = torch.maximum(d1, d2)

    # Remove the sample-count constant without changing any gradients.
    ks_loss = (torch.logsumexp(temperature * D, dim=0) - math.log(N)) / temperature
    return ks_loss


def _flatten_g(g, z):
    """Accept G [B,3,H,W] with Z [B,1,H,W], or G [3,N] with Z [N]."""
    if g.ndim == 4 and z.ndim == 4:
        if g.shape[1] != 3 or z.shape[1] != 1 or g.shape[0] != z.shape[0] or g.shape[2:] != z.shape[2:]:
            raise ValueError("Expected G [B,3,H,W] and Z [B,1,H,W]")
        channels = g.unbind(dim=1)
    elif g.ndim == 2 and z.ndim == 1 and g.shape == (3, z.numel()):
        channels = g.unbind(dim=0)
    else:
        raise ValueError("Expected G [B,3,H,W]/Z [B,1,H,W], or G [3,N]/Z [N]")
    return tuple(channel.reshape(-1) for channel in channels), z.reshape(-1)


def posterior_log_mean(g, z, looks=4):
    """Log MMSE from decoded physical G parameters; no intensity clipping.

    Conditional GIG parameters are a=alpha-L, b=gamma+2*L*Z, c=lambda.
    Uses the 50-point Bessel implementation with p=3.12 and offset=1e-6.
    """
    (alpha, gamma, lam), observed = _flatten_g(g, z)
    if looks <= 0:
        raise ValueError("looks must be positive")
    a = alpha - float(looks)
    b = gamma + 2.0 * float(looks) * observed.clamp_min(0.0)
    argument = torch.sqrt(b * lam)
    log_mean = (0.5 * (b.log() - lam.log())
                + opt_log_kv(a + 1.0, argument) - opt_log_kv(a, argument))
    return log_mean.reshape(z.shape)


def mmse_from_g(g, z, looks=4, log_min=None, log_max=None):
    """Physical posterior mean; optional bounds are log intensity bounds."""
    log_mean = posterior_log_mean(g, z, looks=looks)
    if log_min is not None or log_max is not None:
        log_mean = log_mean.clamp(min=log_min, max=log_max)
    return log_mean.exp()


def _mmse_log_bounds(mmse_scale, z):
    """Protect MMSE in its network coordinate units, then restore intensity."""
    scale = torch.as_tensor(mmse_scale, device=z.device, dtype=z.dtype)
    if scale.ndim == 1 and z.ndim == 4 and scale.numel() == z.shape[0]:
        scale = scale[:, None, None, None]
    scale = torch.broadcast_to(scale, z.shape)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("mmse_scale must be finite and positive")
    log_scale = scale.log()
    return math.log(4e-5) + log_scale, math.log(1e3) + log_scale


def clipped_mmse_from_g(g, z, looks=4, mmse_scale=1.0):
    """Physical MMSE with exactly the same protection bounds as g_loss_terms.

    Use 1 for raw/pretraining mode, or each image's normalization mean [B,1,1,1]
    for mean-normalized/main mode. This only restores the clipping interval.
    """
    log_mean = posterior_log_mean(g, z, looks=looks)
    lower, upper = _mmse_log_bounds(mmse_scale, z)
    return log_mean.clamp(min=lower, max=upper).exp()


def g_loss_terms(g, z, looks=4, mmse_scale=1.0):
    """Original G / speckle losses with decoded physical parameters.

    Caller selects valid pixels before calling (recommended G [3,N], Z [N]).
    G parameters, observations and MMSE are all in original physical
    intensity units. mmse_scale only restores the MMSE protection interval from
    network coordinates: raw mode uses 1; main mode uses its normalization mean.
    Returns scalar terms and clipped MMSE in the same shape as z. No scale
    augmentation, consistency penalty or loss weights are hidden here.
    """
    (alpha, gamma, lam), observed = _flatten_g(g, z)
    if observed.numel() == 0:
        raise ValueError("g_loss_terms needs at least one valid pixel")
    if looks <= 0:
        raise ValueError("looks must be positive")
    if not (torch.isfinite(observed).all() and (observed > 0).all()
            and torch.isfinite(g).all() and (gamma > 0).all() and (lam > 0).all()):
        raise ValueError("Select finite positive observations and valid G parameters before loss")
    l = z.new_tensor(float(looks))
    log_z = observed.log()
    posterior_b = 2.0 * l * observed + gamma
    prior_k = opt_log_kv(alpha, torch.sqrt(lam * gamma))
    posterior_arg = torch.sqrt(lam * posterior_b)
    posterior_k = opt_log_kv(alpha - l, posterior_arg)
    p1 = l * l.log() + (l - 1.0) * log_z + 0.5 * l * lam.log()
    p2 = torch.lgamma(l) + 0.5 * alpha * gamma.log() + prior_k
    p4 = 0.5 * (alpha - l) * posterior_b.log()
    g_nll = (-p1 + p2 - posterior_k - p4).mean()

    log_mean = (0.5 * (posterior_b.log() - lam.log())
                + opt_log_kv(alpha - l + 1.0, posterior_arg) - posterior_k)
    lower, upper = _mmse_log_bounds(mmse_scale, z)
    lower, upper = lower.reshape(-1), upper.reshape(-1)
    bound = (F.relu(lower - log_mean) + F.relu(log_mean - upper)).mean()
    outside_mmse = (log_mean < lower) | (log_mean > upper)
    clipped_log_mean = log_mean.clamp(min=lower, max=upper)
    # Clamp log ratios before exp so protection also prevents overflow.
    raw_log_noise = log_z - clipped_log_mean
    noise = raw_log_noise.clamp(min=math.log(1e-8), max=math.log(100.0)).exp()
    noise = noise.clamp(min=1e-8, max=100.0)
    log_noise = noise.log()
    ratio_mean = noise.mean()
    ratio_var = noise.var(unbiased=True) if noise.numel() > 1 else noise.sum() * 0.0
    mean_diff = (ratio_mean - 1.0).square()
    var_diff = (ratio_var - 1.0 / l).abs()
    e_log_n = torch.digamma(l) - l.log()
    theory_score = l - (l - 1.0) * e_log_n - l * l.log() + torch.lgamma(l)
    gamma_score = (l * noise - (l - 1.0) * log_noise - l * l.log() + torch.lgamma(l)).mean()
    gamma_loss = (gamma_score - theory_score).abs()
    mmse = clipped_log_mean.exp().reshape(z.shape)
    outside_ratio = (raw_log_noise < math.log(1e-8)) | (raw_log_noise > math.log(100.0))
    terms = dict(G_nll=g_nll, mean=mean_diff, var=var_diff, gamma=gamma_loss,
                 ks=gamma_ks_loss(noise, l), bound=bound,
                 clip_fraction=(outside_mmse | outside_ratio).to(dtype=z.dtype).mean(),
                 ratio_mean=ratio_mean, ratio_var=ratio_var)
    return terms, mmse


# ---- Optional fused implementation of the same fixed N50 approximation ----
_PCNET_CUDA50_WRAPPER_VERSION = 1
import os as _pcnet_logk_os
import threading as _pcnet_logk_threading
import warnings as _pcnet_logk_warnings

_PCNET_LOGK_INIT_LOCK = _pcnet_logk_threading.Lock()
_PCNET_LOGK_FUSED_FUNCTION = None
_PCNET_LOGK_INIT_FAILURE = None
_PCNET_LOGK_WARNED = False


def _pcnet_logk_initialize_fused():
    """Initialize once; cache only import/build failure, never kernel errors."""
    global _PCNET_LOGK_FUSED_FUNCTION, _PCNET_LOGK_INIT_FAILURE
    if _PCNET_LOGK_FUSED_FUNCTION is not None:
        return _PCNET_LOGK_FUSED_FUNCTION
    if _PCNET_LOGK_INIT_FAILURE is not None:
        return None
    with _PCNET_LOGK_INIT_LOCK:
        if _PCNET_LOGK_FUSED_FUNCTION is not None:
            return _PCNET_LOGK_FUSED_FUNCTION
        if _PCNET_LOGK_INIT_FAILURE is not None:
            return None
        try:
            from .fused_logk import available as _available, log_kv as _log_kv
            if not _available():
                raise RuntimeError("fused_logk.available() returned False")
        except Exception as _error:
            # Do not retain the exception/traceback: it could retain caller
            # tensors and accidentally keep a large training graph alive.
            _PCNET_LOGK_INIT_FAILURE = type(_error).__name__ + ": " + str(_error)
            return None
        _PCNET_LOGK_FUSED_FUNCTION = _log_kv
        print('[PCNet logK] fused CUDA float32, N=50, p=3.12, m=1e-6; nu/z gradients enabled.', flush=True)
        return _PCNET_LOGK_FUSED_FUNCTION


def _pcnet_logk_warn_fallback_once():
    global _PCNET_LOGK_WARNED
    with _PCNET_LOGK_INIT_LOCK:
        if _PCNET_LOGK_WARNED:
            return
        _PCNET_LOGK_WARNED = True
    _summary = (_PCNET_LOGK_INIT_FAILURE or "unknown initialization error").splitlines()[0][:400]
    _pcnet_logk_warnings.warn(
        "PCNet fused CUDA logK initialization failed; using the unchanged Torch "
        "implementation for this process. Initialization will not be retried. "
        "Set PCNET_LOGK_BACKEND=cuda to raise the full error, or torch to select "
        "the original implementation explicitly. " + _summary,
        RuntimeWarning, stacklevel=3,
    )


def opt_log_kv(v, z, N_=50):
    """Original interface; CUDA float32 N50 can use the fused first-order backend.

    PCNET_LOGK_BACKEND=auto (default): try CUDA initialization once and warn once
    if import/build fails, then use the original tensor implementation.
    PCNET_LOGK_BACKEND=cuda: eligible inputs require successful CUDA backend
    initialization; failures are raised instead of silently changing backend.
    PCNET_LOGK_BACKEND=torch: always use the original tensor implementation.

    CPU, float64, mixed-device inputs, other N, and differing shapes use the
    original implementation. Actual CUDA execution/validation errors propagate
    in both auto and cuda modes. Use torch mode for higher-order derivatives.
    """
    _mode = _pcnet_logk_os.environ.get("PCNET_LOGK_BACKEND", "auto").strip().lower()
    if _mode not in ("auto", "cuda", "torch"):
        raise ValueError("PCNET_LOGK_BACKEND must be auto, cuda, or torch; got %r" % _mode)
    _eligible = (
        N_ == 50 and torch.is_tensor(v) and torch.is_tensor(z)
        and v.is_cuda and z.is_cuda and v.dtype == z.dtype == torch.float32
        and v.device == z.device and v.shape == z.shape
    )
    if _mode == "torch" or not _eligible:
        return _opt_log_kv_torch(v, z, N_=N_)
    _function = _pcnet_logk_initialize_fused()
    if _function is None:
        if _mode == "cuda":
            raise RuntimeError("PCNet fused CUDA logK initialization failed: " +
                               (_PCNET_LOGK_INIT_FAILURE or "unknown initialization error"))
        _pcnet_logk_warn_fallback_once()
        return _opt_log_kv_torch(v, z, N_=N_)
    # Outside the initialization try/except deliberately: numerical/kernel
    # errors must be visible, never silently retried using another algorithm.
    return _function(v, z)
