#include <cuda_runtime.h>
#include <stdint.h>
#include "logk50_core.cuh"
#include "logk50_uniform_core.cuh"
namespace core = pcnet_logk50;

template<bool derivatives, bool uniform>
__global__ void evaluate(const float* __restrict__ nu, const float* __restrict__ z,
                         float* __restrict__ output, float* __restrict__ dnu,
                         float* __restrict__ dz, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
         i < count; i += static_cast<int64_t>(blockDim.x)*gridDim.x) {
        if (derivatives) {
            if (uniform) {
                auto r = pcnet_logk50_uniform::eval_with_grads(nu[i], z[i]);
                output[i] = r.value; dnu[i] = r.dnu; dz[i] = r.dz;
            } else {
                auto r = core::eval_with_grads(nu[i], z[i]);
                output[i] = r.value; dnu[i] = r.dnu; dz[i] = r.dz;
            }
        } else {
            output[i] = uniform ? pcnet_logk50_uniform::eval_value(nu[i], z[i]) : core::eval_value(nu[i], z[i]);
        }
    }
}

__global__ void chain_rule(const float* __restrict__ grad, const float* __restrict__ dnu,
                           const float* __restrict__ dz, float* __restrict__ gnu,
                           float* __restrict__ gz, int64_t count) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x)*blockDim.x + threadIdx.x;
         i < count; i += static_cast<int64_t>(blockDim.x)*gridDim.x) {
        gnu[i] = grad[i]*dnu[i]; gz[i] = grad[i]*dz[i];
    }
}

int pcnet_logk50_forward(const float* nu, const float* z, float* output, float* dnu,
                         float* dz, int64_t count, int variant, void* current_stream) {
    if (count == 0) return 0;
    int blocks = static_cast<int>((count + 255)/256);
    if (blocks > 4096) blocks = 4096;
    auto stream = reinterpret_cast<cudaStream_t>(current_stream);
    if (variant == 1) {
        if (dnu != nullptr) evaluate<true,true><<<blocks,256,0,stream>>>(nu,z,output,dnu,dz,count);
        else evaluate<false,true><<<blocks,256,0,stream>>>(nu,z,output,nullptr,nullptr,count);
    } else {
        if (dnu != nullptr) evaluate<true,false><<<blocks,256,0,stream>>>(nu,z,output,dnu,dz,count);
        else evaluate<false,false><<<blocks,256,0,stream>>>(nu,z,output,nullptr,nullptr,count);
    }
    return static_cast<int>(cudaGetLastError());
}

int pcnet_logk50_backward(const float* grad, const float* dnu, const float* dz,
                          float* gnu, float* gz, int64_t count, void* current_stream) {
    if (count == 0) return 0;
    int blocks = static_cast<int>((count + 255)/256);
    if (blocks > 4096) blocks = 4096;
    chain_rule<<<blocks,256,0,reinterpret_cast<cudaStream_t>(current_stream)>>>(grad,dnu,dz,gnu,gz,count);
    return static_cast<int>(cudaGetLastError());
}
