"""Lazy, current-stream CUDA extension with explicit first-order autograd."""
from pathlib import Path
import os
import shutil
import threading
import torch
from torch.autograd.function import once_differentiable

_extension = None
_lock = threading.Lock()
_compiler = None

def _load():
    global _extension, _compiler
    if _extension is not None:
        return _extension
    with _lock:
        if _extension is not None:
            return _extension
        root = Path(__file__).resolve().parent / 'csrc'
        selected=os.environ.get('PCNET_CUDA_COMPILER','auto').strip().lower()
        if selected not in ('auto','extension','nvrtc'):
            raise ValueError('PCNET_CUDA_COMPILER must be auto, extension, or nvrtc')
        order=([selected] if selected!='auto' else
               (['nvrtc','extension'] if os.name=='nt' and shutil.which('cl') is None else ['extension','nvrtc']))
        errors=[]
        for compiler in order:
            try:
                if compiler=='nvrtc':
                    from .nvrtc_backend import NvrtcExtension
                    extension=NvrtcExtension(root)
                else:
                    from torch.utils.cpp_extension import load
                    host_flags=['/O2','/Zc:preprocessor'] if os.name=='nt' else ['-O3']
                    cuda_flags=['-O3','-lineinfo']
                    if os.name=='nt':cuda_flags+=['-D__NV_NO_HOST_COMPILER_CHECK=1','-Xcompiler=/Zc:preprocessor']
                    extension=load(name='pcnet_logk50_fp32_v1',
                        sources=[str(root/'binding.cpp'),str(root/'kernels.cu')],
                        extra_cflags=host_flags,extra_cuda_cflags=cuda_flags,with_cuda=True,
                        verbose=os.environ.get('PCNET_CUDA_VERBOSE','0')=='1')
            except Exception as error:
                errors.append(compiler+': '+type(error).__name__+': '+str(error))
                continue
            _extension=extension;_compiler=compiler
            print('[CUDA50] compiler='+compiler+'; same FP32 mathematical kernels.',flush=True)
            break
        if _extension is None:
            raise RuntimeError('No CUDA50 compiler backend could be initialized.\n'+'\n'.join(errors))
    return _extension

def available():
    """Build/load or raise the build error; never silently switch algorithms."""
    return _load() is not None

def backend_info():
    details=None
    if _extension is not None and _compiler=='nvrtc':
        value=getattr(_extension,'backend_info',None)
        details=value() if callable(value) else value
    return dict(name='pcnet_logk50_fp32_v1', subintervals=50, interior_nodes=49, p=3.12, m=1e-6,
                storage_dtype='float32', arithmetic='float32',
                first_order_gradients=['order', 'argument'],
                variants={'power':(3.12,1e-6),'uniform':(1.,0.)},
                compiler=_compiler,compiler_details=details,
                higher_order_gradients=False, loaded=_extension is not None)

class _LogK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nu, z, variant):
        out, dnu, dz = _load().forward(nu, z, True, variant)
        ctx.save_for_backward(dnu, dz)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        dnu, dz = ctx.saved_tensors
        grad_nu, grad_z = _load().backward(grad_output.contiguous(), dnu, dz)
        return grad_nu if ctx.needs_input_grad[0] else None, grad_z if ctx.needs_input_grad[1] else None, None

def log_kv(nu, z, variant='power'):
    """Same broadcast semantics as elementwise PyTorch ops, CUDA float32 only."""
    if not (nu.is_cuda and z.is_cuda and nu.dtype == z.dtype == torch.float32):
        raise TypeError('fused logK requires two CUDA float32 tensors')
    if nu.device != z.device:
        raise ValueError('order and argument must be on the same CUDA device')
    if variant not in ('power','uniform'):
        raise ValueError('variant must be power or uniform')
    code = 0 if variant == 'power' else 1
    nu, z = torch.broadcast_tensors(nu, z)
    nu, z = nu.contiguous(), z.contiguous()
    if torch.is_grad_enabled() and (nu.requires_grad or z.requires_grad):
        return _LogK.apply(nu, z, code)
    return _load().forward(nu, z, False, code)[0]
