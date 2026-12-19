#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <vector>

int pcnet_logk50_forward(const float*, const float*, float*, float*, float*, int64_t, int, void*);
int pcnet_logk50_backward(const float*, const float*, const float*, float*, float*, int64_t, void*);

static void check_input(const torch::Tensor& value) {
    TORCH_CHECK(value.is_cuda(), "logK inputs must be CUDA tensors");
    TORCH_CHECK(value.scalar_type() == torch::kFloat32, "logK inputs must be float32");
    TORCH_CHECK(value.is_contiguous(), "logK inputs must be contiguous");
}

std::vector<torch::Tensor> forward(torch::Tensor nu, torch::Tensor z, bool derivatives, int variant) {
    check_input(nu); check_input(z);
    TORCH_CHECK(nu.device() == z.device(), "logK inputs must share a device");
    TORCH_CHECK(nu.sizes() == z.sizes(), "logK input shapes must match");
    TORCH_CHECK(variant == 0 || variant == 1, "logK variant must be 0 (power) or 1 (uniform)");
    c10::cuda::CUDAGuard guard(nu.device());
    auto output = torch::empty_like(z);
    auto dnu = derivatives ? torch::empty_like(z) : torch::empty({0}, z.options());
    auto dz = derivatives ? torch::empty_like(z) : torch::empty({0}, z.options());
    auto stream = c10::cuda::getCurrentCUDAStream(nu.get_device()).stream();
    int status = pcnet_logk50_forward(nu.data_ptr<float>(), z.data_ptr<float>(), output.data_ptr<float>(),
        derivatives ? dnu.data_ptr<float>() : nullptr, derivatives ? dz.data_ptr<float>() : nullptr,
        nu.numel(), variant, reinterpret_cast<void*>(stream));
    TORCH_CHECK(status == 0, "logK CUDA launch failed: ", cudaGetErrorString(static_cast<cudaError_t>(status)));
    return {output, dnu, dz};
}

std::vector<torch::Tensor> backward(torch::Tensor grad, torch::Tensor dnu, torch::Tensor dz) {
    check_input(grad); check_input(dnu); check_input(dz);
    TORCH_CHECK(grad.device() == dnu.device() && grad.device() == dz.device(), "gradient devices must match");
    TORCH_CHECK(grad.sizes() == dnu.sizes() && grad.sizes() == dz.sizes(), "gradient shapes must match");
    c10::cuda::CUDAGuard guard(grad.device());
    auto gnu = torch::empty_like(grad), gz = torch::empty_like(grad);
    auto stream = c10::cuda::getCurrentCUDAStream(grad.get_device()).stream();
    int status = pcnet_logk50_backward(grad.data_ptr<float>(), dnu.data_ptr<float>(), dz.data_ptr<float>(),
        gnu.data_ptr<float>(), gz.data_ptr<float>(), grad.numel(), reinterpret_cast<void*>(stream));
    TORCH_CHECK(status == 0, "logK backward launch failed: ", cudaGetErrorString(static_cast<cudaError_t>(status)));
    return {gnu, gz};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward, "Float32 fused logK and optional partial derivatives");
    module.def("backward", &backward, "Chain rule for logK partial derivatives");
}
