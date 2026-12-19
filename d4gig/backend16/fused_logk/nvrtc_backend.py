"""Device-only NVRTC backend for the existing fixed FP32 CUDA50 formulas.

No MSVC, Ninja, nvcc, ATen C++ headers, or CUDA runtime API is used here.
PyTorch owns every Tensor allocation; kernels launch on its current stream.
The caller's existing autograd.Function owns first-order differentiation.
"""
from pathlib import Path
import ctypes as ct
import ctypes.util
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import uuid

import torch


_KERNEL_SOURCE = r'''
#include "logk50_core.cuh"
#include "logk50_uniform_core.cuh"

#define PCNET_FORWARD(NAME, NS, DERIVATIVES) \
extern "C" __global__ void NAME(const float* __restrict__ nu, const float* __restrict__ z, \
    float* __restrict__ out, float* __restrict__ dnu, float* __restrict__ dz, unsigned long long count) { \
    for (unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x; \
         i<count; i+=(unsigned long long)blockDim.x*gridDim.x) { \
        if (DERIVATIVES) { \
            const auto result=NS::eval_with_grads(nu[i],z[i]); \
            out[i]=result.value;dnu[i]=result.dnu;dz[i]=result.dz; \
        } else {out[i]=NS::eval_value(nu[i],z[i]);} \
    } \
}
PCNET_FORWARD(pcnet_power_value, pcnet_logk50, false)
PCNET_FORWARD(pcnet_power_partials, pcnet_logk50, true)
PCNET_FORWARD(pcnet_uniform_value, pcnet_logk50_uniform, false)
PCNET_FORWARD(pcnet_uniform_partials, pcnet_logk50_uniform, true)

extern "C" __global__ void pcnet_chain_rule(const float* __restrict__ grad,
    const float* __restrict__ dnu,const float* __restrict__ dz,
    float* __restrict__ gnu,float* __restrict__ gz,unsigned long long count) {
    for (unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
         i<count;i+=(unsigned long long)blockDim.x*gridDim.x) {
        gnu[i]=grad[i]*dnu[i];gz[i]=grad[i]*dz[i];
    }
}
'''

_HEADERS = ('logk50_core.cuh', 'generated_tables.cuh',
            'logk50_uniform_core.cuh', 'generated_uniform_tables.cuh')
_FUNCTIONS = ('pcnet_power_value', 'pcnet_power_partials',
              'pcnet_uniform_value', 'pcnet_uniform_partials', 'pcnet_chain_rule')


def _ordered_unique(values):
    result, seen = [], set()
    for value in values:
        key = str(value)
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _library_candidates():
    torch_root = Path(torch.__file__).resolve().parent
    prefix = Path(sys.prefix)
    directories = [torch_root / 'lib', prefix / 'Library' / 'bin', prefix / 'lib']
    for variable in ('CUDA_PATH', 'CUDA_HOME'):
        value = os.environ.get(variable)
        if value:
            directories.extend((Path(value) / 'bin', Path(value) / 'lib64', Path(value) / 'lib'))
    for variable in ('PATH', 'LD_LIBRARY_PATH'):
        directories.extend(Path(value) for value in os.environ.get(variable, '').split(os.pathsep) if value)
    for base in (torch_root.parent, prefix / 'Lib' / 'site-packages'):
        directories.extend((base / 'nvidia' / 'cuda_nvrtc' / 'lib',
                            base / 'nvidia' / 'cuda_nvrtc' / 'bin'))
    if os.name == 'nt':
        base = Path(os.environ.get('ProgramFiles', r'C:\Program Files'))
        toolkit = base / 'NVIDIA GPU Computing Toolkit' / 'CUDA'
        if toolkit.is_dir():
            directories.extend(path / 'bin' for path in sorted(toolkit.glob('v*'), reverse=True))
        patterns = ('nvrtc64_*.dll',)
    else:
        directories.extend(Path('/usr/local').glob('cuda*/lib64'))
        directories.extend((Path('/usr/lib/x86_64-linux-gnu'), Path('/usr/lib64')))
        patterns = ('libnvrtc.so*',)
    candidates = []
    for directory in _ordered_unique(directories):
        try:
            for pattern in patterns:
                candidates.extend(sorted(directory.glob(pattern), reverse=True))
        except OSError:
            continue
    found = ctypes.util.find_library('nvrtc')
    if found:
        candidates.append(found)
    return _ordered_unique(candidates)


def _bind(library, name, result, arguments, optional=False):
    try:
        function = getattr(library, name)
    except AttributeError:
        if optional:
            return None
        raise
    function.restype = result
    function.argtypes = arguments
    return function


class NvrtcExtension:
    """Matching forward/backward surface of the ATen extension, first-order only."""

    def __init__(self, csrc):
        if not torch.cuda.is_available():
            raise RuntimeError('NVRTC CUDA50 requires CUDA-enabled PyTorch and an available CUDA GPU')
        self.csrc = Path(csrc).resolve()
        self._dll_directory_handles = []
        self._builtins_handles = []
        self._builtins_paths = []
        self._modules = {}
        self._module_lock = threading.RLock()
        self._headers = self._read_headers()
        self._nvrtc, self._nvrtc_path = self._load_nvrtc()
        self._configure_nvrtc()
        self._driver = self._load_driver()
        self._configure_driver()
        self._driver_check(self._driver.cuInit(0), 'cuInit')
        self._info = dict(compiler='NVRTC + CUDA Driver API',
                          nvrtc_version=list(self._nvrtc_version),
                          nvrtc_library=str(self._nvrtc_path),
                          preloaded_nvrtc_builtins=list(self._builtins_paths),
                          arithmetic='float32', fast_math=False,
                          host_compiler_required=False, ninja_required=False,
                          nvcc_required=False, asynchronous_current_stream=True,
                          first_order_gradients=['order', 'argument'],
                          context_initialization='one-float Torch allocation retained through module load',
                          source='same four CUDA50 mathematical headers, device-only include adaptation',
                          devices=[])
        # Preflight compilation/loading happens here, before training starts.
        with torch.cuda.device(torch.cuda.current_device()):
            device = torch.cuda.current_device()
            # empty(0) does not necessarily initialize a primary context with
            # older CUDART. A genuine allocation is required before driver
            # module loading, and its lifetime must span that loading.
            context_keepalive = torch.empty(1, device=torch.device('cuda', device), dtype=torch.float32)
            self._get_module(device, context_keepalive)

    def backend_info(self):
        return json.loads(json.dumps(self._info))

    def _read_headers(self):
        headers = {}
        for name in _HEADERS:
            text = (self.csrc / name).read_text(encoding='utf-8-sig')
            # NVRTC already supplies device math and CUDA built-ins. Do not
            # bring host CRT/MSVC include files into a device-only program.
            text = re.sub(r'^[ \t]*#[ \t]*include[ \t]*<(math\.h|cmath|cuda_runtime\.h)>[ \t]*$',
                          '// device-only NVRTC uses built-in CUDA math', text, flags=re.MULTILINE)
            text = text.replace('#if defined(__CUDA_ARCH__)',
                                '#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)')
            headers[name] = text
        return headers

    def _load_nvrtc(self):
        failures = []
        for value in _library_candidates():
            path = Path(value)
            try:
                if os.name == 'nt' and path.is_file() and hasattr(os, 'add_dll_directory'):
                    self._dll_directory_handles.append(os.add_dll_directory(str(path.parent)))
                library = ct.CDLL(str(value))
                version = _bind(library, 'nvrtcVersion', ct.c_int,
                                [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)])
                major, minor = ct.c_int(), ct.c_int()
                status = version(ct.byref(major), ct.byref(minor))
                if status != 0:
                    raise RuntimeError('nvrtcVersion returned %d' % status)
                self._nvrtc_version = major.value, minor.value
                if os.name == 'nt':
                    # CUDA10 NVRTC may use legacy delayed LoadLibrary calls
                    # that ignore Python's AddDllDirectory search flags.
                    # Preload only the matching builtins beside this NVRTC.
                    self._preload_windows_builtins(library, path, major.value, minor.value)
                return library, value
            except (OSError, AttributeError, RuntimeError) as error:
                failures.append('%s: %s' % (path.name, error))
        detail = '; '.join(failures[-4:]) or 'no NVRTC library was found'
        raise RuntimeError('Could not load NVIDIA NVRTC and its matching builtins library. '
                           'Searched Torch, the Python environment, and CUDA toolkit locations. ' + detail)

    def _preload_windows_builtins(self, library, supplied_path, major, minor):
        path = Path(supplied_path)
        if not path.is_file():
            kernel32 = ct.WinDLL('kernel32', use_last_error=True)
            get_path = _bind(kernel32, 'GetModuleFileNameW', ct.c_uint,
                             [ct.c_void_p, ct.c_wchar_p, ct.c_uint])
            buffer = ct.create_unicode_buffer(32768)
            length = get_path(ct.c_void_p(library._handle), buffer, len(buffer))
            if length and length < len(buffer):
                path = Path(buffer.value)
        if not path.is_file():
            return  # Keep NVRTC's own search behavior when its path is unknown.
        directory = path.resolve().parent
        code = '%d%d' % (major, minor)
        exact = directory / ('nvrtc-builtins64_' + code + '.dll')
        candidates = [exact] if exact.is_file() else []
        if not candidates:
            # Accept alternate separators/patch suffixes only if their parsed
            # compiler major/minor exactly matches nvrtcVersion(). Never load
            # an arbitrary builtins DLL from another CUDA release.
            for candidate in sorted(directory.glob('nvrtc-builtins64_*.dll')):
                suffix = candidate.name[len('nvrtc-builtins64_'):-len('.dll')]
                pieces = suffix.split('_')
                same_compact_version = pieces[0] == code
                same_split_version = (len(pieces) >= 2 and pieces[0] == str(major)
                                      and pieces[1] == str(minor))
                if same_compact_version or same_split_version:
                    candidates.append(candidate)
        if not candidates:
            return  # Newer NVRTC distributions can use a different layout.
        errors = []
        for candidate in candidates:
            try:
                handle = ct.WinDLL(str(candidate.resolve()))
                self._builtins_handles.append(handle)
                self._builtins_paths.append(str(candidate.resolve()))
                return
            except OSError as error:
                errors.append(candidate.name + ': ' + str(error))
        raise RuntimeError('Matching NVRTC builtins could not be preloaded: ' + '; '.join(errors))

    def _configure_nvrtc(self):
        lib = self._nvrtc
        pointer = ct.c_void_p
        _bind(lib, 'nvrtcGetErrorString', ct.c_char_p, [ct.c_int])
        _bind(lib, 'nvrtcCreateProgram', ct.c_int,
              [ct.POINTER(pointer), ct.c_char_p, ct.c_char_p, ct.c_int,
               ct.POINTER(ct.c_char_p), ct.POINTER(ct.c_char_p)])
        _bind(lib, 'nvrtcCompileProgram', ct.c_int,
              [pointer, ct.c_int, ct.POINTER(ct.c_char_p)])
        _bind(lib, 'nvrtcGetProgramLogSize', ct.c_int, [pointer, ct.POINTER(ct.c_size_t)])
        _bind(lib, 'nvrtcGetProgramLog', ct.c_int, [pointer, pointer])
        _bind(lib, 'nvrtcGetPTXSize', ct.c_int, [pointer, ct.POINTER(ct.c_size_t)])
        _bind(lib, 'nvrtcGetPTX', ct.c_int, [pointer, pointer])
        _bind(lib, 'nvrtcDestroyProgram', ct.c_int, [ct.POINTER(pointer)])
        self._supported_arch_count = _bind(lib, 'nvrtcGetNumSupportedArchs', ct.c_int,
                                          [ct.POINTER(ct.c_int)], optional=True)
        self._supported_archs = _bind(lib, 'nvrtcGetSupportedArchs', ct.c_int,
                                     [ct.POINTER(ct.c_int)], optional=True)

    def _nvrtc_check(self, status, operation):
        if status:
            message = self._nvrtc.nvrtcGetErrorString(status)
            raise RuntimeError('%s failed (%d): %s' % (operation, status,
                               message.decode('utf-8', errors='replace') if message else 'unknown error'))

    def _load_driver(self):
        try:
            return ct.WinDLL('nvcuda.dll') if os.name == 'nt' else ct.CDLL('libcuda.so.1')
        except OSError as error:
            raise RuntimeError('CUDA driver library is unavailable: %s' % error) from error

    def _configure_driver(self):
        lib = self._driver
        pointer = ct.c_void_p
        _bind(lib, 'cuInit', ct.c_int, [ct.c_uint])
        _bind(lib, 'cuCtxGetCurrent', ct.c_int, [ct.POINTER(pointer)])
        _bind(lib, 'cuCtxSetCurrent', ct.c_int, [pointer])
        _bind(lib, 'cuDriverGetVersion', ct.c_int, [ct.POINTER(ct.c_int)])
        _bind(lib, 'cuGetErrorName', ct.c_int, [ct.c_int, ct.POINTER(ct.c_char_p)])
        _bind(lib, 'cuGetErrorString', ct.c_int, [ct.c_int, ct.POINTER(ct.c_char_p)])
        _bind(lib, 'cuModuleLoadDataEx', ct.c_int,
              [ct.POINTER(pointer), pointer, ct.c_uint, ct.POINTER(ct.c_int), ct.POINTER(pointer)])
        _bind(lib, 'cuModuleGetFunction', ct.c_int, [ct.POINTER(pointer), pointer, ct.c_char_p])
        _bind(lib, 'cuLaunchKernel', ct.c_int,
              [pointer] + [ct.c_uint] * 7 + [pointer, ct.POINTER(pointer), ct.POINTER(pointer)])

    def _driver_check(self, status, operation):
        if not status:
            return
        name, message = ct.c_char_p(), ct.c_char_p()
        self._driver.cuGetErrorName(status, ct.byref(name))
        self._driver.cuGetErrorString(status, ct.byref(message))
        text = (message.value or b'unknown CUDA driver error').decode('utf-8', errors='replace')
        label = (name.value or b'CUDA_ERROR').decode('utf-8', errors='replace')
        raise RuntimeError('%s failed: %s (%d): %s' % (operation, label, status, text))

    def _target_arch(self, device_arch):
        if self._supported_arch_count is not None and self._supported_archs is not None:
            count = ct.c_int()
            self._nvrtc_check(self._supported_arch_count(ct.byref(count)), 'nvrtcGetNumSupportedArchs')
            values = (ct.c_int * count.value)()
            self._nvrtc_check(self._supported_archs(values), 'nvrtcGetSupportedArchs')
            supported = [value for value in values if value <= device_arch]
            if not supported:
                raise RuntimeError('Installed NVRTC does not support this GPU architecture')
            return max(supported)
        major, minor = self._nvrtc_version
        if major < 10:
            raise RuntimeError('CUDA50 NVRTC fallback requires NVRTC 10 or newer')
        limit = 75 if major == 10 else (80 if major == 11 and minor == 0 else (86 if major == 11 else 90))
        return min(device_arch, limit)

    def _cache_directory(self):
        explicit = os.environ.get('PCNET_NVRTC_CACHE_DIR') or os.environ.get('PCNET_NVRTC_CACHE')
        if explicit:
            base = Path(explicit).expanduser()
        elif os.name == 'nt':
            base = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / '.cache'))) / 'PCNet' / 'CUDA50_NVRTC'
        else:
            base = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'pcnet' / 'cuda50_nvrtc'
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError:
            base = Path(tempfile.gettempdir()) / 'pcnet_cuda50_nvrtc'
            base.mkdir(parents=True, exist_ok=True)
        return base

    def _get_log(self, program):
        size = ct.c_size_t()
        self._nvrtc_check(self._nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size)), 'nvrtcGetProgramLogSize')
        buffer = ct.create_string_buffer(max(1, size.value))
        self._nvrtc_check(self._nvrtc.nvrtcGetProgramLog(program, buffer), 'nvrtcGetProgramLog')
        return buffer.value.decode('utf-8', errors='replace')

    def _compile(self, options):
        program = ct.c_void_p()
        names = [name.encode('utf-8') for name in _HEADERS]
        sources = [self._headers[name].encode('utf-8') for name in _HEADERS]
        name_array = (ct.c_char_p * len(names))(*names)
        source_array = (ct.c_char_p * len(sources))(*sources)
        self._nvrtc_check(self._nvrtc.nvrtcCreateProgram(ct.byref(program), _KERNEL_SOURCE.encode('utf-8'),
                          b'pcnet_cuda50_runtime.cu', len(names), source_array, name_array), 'nvrtcCreateProgram')
        try:
            encoded = [value.encode('ascii') for value in options]
            arguments = (ct.c_char_p * len(encoded))(*encoded)
            status = self._nvrtc.nvrtcCompileProgram(program, len(encoded), arguments)
            if status:
                raise RuntimeError('NVRTC %d.%d could not compile CUDA50 for %s:\n%s' %
                                   (self._nvrtc_version + (options[0], self._get_log(program))))
            size = ct.c_size_t()
            self._nvrtc_check(self._nvrtc.nvrtcGetPTXSize(program, ct.byref(size)), 'nvrtcGetPTXSize')
            buffer = ct.create_string_buffer(size.value)
            self._nvrtc_check(self._nvrtc.nvrtcGetPTX(program, buffer), 'nvrtcGetPTX')
            return bytes(buffer.raw)
        finally:
            self._nvrtc.nvrtcDestroyProgram(ct.byref(program))

    def _get_module(self, device, context_keepalive=None):
        # current_stream performs lazy setup but, for old CUDART, does not
        # guarantee a fully initialized context until a real allocation.
        torch.cuda.current_stream(device)
        context = ct.c_void_p()
        self._driver_check(self._driver.cuCtxGetCurrent(ct.byref(context)), 'cuCtxGetCurrent')
        key = int(device), int(context.value or 0)
        with self._module_lock:
            if context.value and key in self._modules:
                return self._modules[key]
            if context_keepalive is None:
                context_keepalive = torch.empty(1, device=torch.device('cuda', int(device)), dtype=torch.float32)
            self._driver_check(self._driver.cuCtxGetCurrent(ct.byref(context)), 'cuCtxGetCurrent after real allocation')
            if context.value is None:
                raise RuntimeError('A real Torch allocation did not establish a current CUDA context')
            expected_context = int(context.value)
            key = int(device), expected_context
            if key in self._modules:
                return self._modules[key]
            capability = torch.cuda.get_device_capability(device)
            actual_arch = 10 * capability[0] + capability[1]
            target_arch = self._target_arch(actual_arch)
            options = ['--gpu-architecture=compute_%d' % target_arch, '--std=c++14',
                       '--ftz=false', '--prec-div=true', '--prec-sqrt=true', '--fmad=true']
            identity = json.dumps(dict(source=_KERNEL_SOURCE, headers=self._headers,
                                       options=options, nvrtc=self._nvrtc_version), sort_keys=True).encode('utf-8')
            digest = hashlib.sha256(identity).hexdigest()
            cache = self._cache_directory() / (digest + '.ptx')
            cached = cache.is_file()
            ptx = cache.read_bytes() if cached else self._compile(options)
            if not cached:
                temporary = cache.with_name(cache.name + '.tmp-' + uuid.uuid4().hex)
                temporary.write_bytes(ptx)
                os.replace(str(temporary), str(cache))
            # NVRTC should be context-independent. Recheck after compilation
            # rather than assuming that a potentially long host call left the
            # same current context. Restore only the known live Torch context.
            after_compile = ct.c_void_p()
            self._driver_check(self._driver.cuCtxGetCurrent(ct.byref(after_compile)),
                               'cuCtxGetCurrent after NVRTC compilation')
            if after_compile.value != expected_context:
                self._driver_check(self._driver.cuCtxSetCurrent(ct.c_void_p(expected_context)),
                                   'cuCtxSetCurrent restoring Torch context')
                self._driver_check(self._driver.cuCtxGetCurrent(ct.byref(after_compile)),
                                   'cuCtxGetCurrent after restoration')
                if after_compile.value != expected_context:
                    raise RuntimeError('CUDA current context does not match the live Torch allocation')
            module = ct.c_void_p()
            image = ct.create_string_buffer(ptx)
            status = self._driver.cuModuleLoadDataEx(ct.byref(module), image, 0, None, None)
            if status and cached:
                # A user-edited/truncated cache must not permanently break the
                # runtime. Recompile exactly once before exposing the error.
                ptx = self._compile(options)
                image = ct.create_string_buffer(ptx)
                status = self._driver.cuModuleLoadDataEx(ct.byref(module), image, 0, None, None)
                if not status:
                    temporary = cache.with_name(cache.name + '.tmp-' + uuid.uuid4().hex)
                    temporary.write_bytes(ptx);os.replace(str(temporary), str(cache))
                    cached = False
            self._driver_check(status, 'cuModuleLoadDataEx (NVRTC PTX; check driver/NVRTC compatibility)')
            functions = {}
            for name in _FUNCTIONS:
                handle = ct.c_void_p()
                self._driver_check(self._driver.cuModuleGetFunction(ct.byref(handle), module, name.encode('ascii')),
                                   'cuModuleGetFunction '+name)
                functions[name] = handle
            result = dict(module=module, functions=functions)
            self._modules[key] = result
            driver_version = ct.c_int()
            self._driver_check(self._driver.cuDriverGetVersion(ct.byref(driver_version)), 'cuDriverGetVersion')
            self._info['devices'].append(dict(index=int(device), actual_compute_arch=actual_arch,
                ptx_target_compute_arch=target_arch, ptx_forward_jit=target_arch < actual_arch,
                nvrtc_default_optimization=True, options=options, driver_version=driver_version.value,
                ptx_cache=str(cache), loaded_from_disk_cache=cached, source_sha256=digest))
            return result

    @staticmethod
    def _check(*tensors):
        first = tensors[0]
        if not all(t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() for t in tensors):
            raise TypeError('NVRTC CUDA50 inputs must be contiguous CUDA float32 tensors')
        if not all(t.device == first.device and t.shape == first.shape for t in tensors):
            raise ValueError('NVRTC CUDA50 inputs must have matching shape and device')

    def _launch(self, name, arrays, count, device, stream):
        if count == 0:
            return
        module = self._get_module(device)
        values = [ct.c_void_p(tensor.data_ptr()) if tensor is not None else ct.c_void_p() for tensor in arrays]
        values.append(ct.c_ulonglong(count))
        pointers = (ct.c_void_p * len(values))(*[ct.cast(ct.byref(value), ct.c_void_p) for value in values])
        blocks = min(4096, (count + 255) // 256)
        self._driver_check(self._driver.cuLaunchKernel(module['functions'][name], blocks, 1, 1,
                            256, 1, 1, 0, ct.c_void_p(stream.cuda_stream), pointers, None), 'cuLaunchKernel '+name)

    def forward(self, nu, z, derivatives, variant):
        self._check(nu, z)
        if variant not in (0, 1):
            raise ValueError('NVRTC CUDA50 variant must be 0 (power) or 1 (uniform)')
        with torch.cuda.device(nu.device):
            stream = torch.cuda.current_stream(nu.device)
            output = torch.empty_like(z)
            dnu = torch.empty_like(z) if derivatives else torch.empty(0, device=z.device, dtype=z.dtype)
            dz = torch.empty_like(z) if derivatives else torch.empty(0, device=z.device, dtype=z.dtype)
            name = 'pcnet_' + ('uniform' if variant else 'power') + ('_partials' if derivatives else '_value')
            self._launch(name, [nu, z, output, dnu if derivatives else None, dz if derivatives else None],
                         z.numel(), z.device.index, stream)
            for tensor in (nu, z, output, dnu, dz):
                if tensor.numel():tensor.record_stream(stream)
            return [output, dnu, dz]

    def backward(self, grad, dnu, dz):
        self._check(grad, dnu, dz)
        with torch.cuda.device(grad.device):
            stream = torch.cuda.current_stream(grad.device)
            gnu, gz = torch.empty_like(grad), torch.empty_like(grad)
            self._launch('pcnet_chain_rule', [grad, dnu, dz, gnu, gz], grad.numel(), grad.device.index, stream)
            for tensor in (grad, dnu, dz, gnu, gz):
                if tensor.numel():tensor.record_stream(stream)
            return [gnu, gz]
