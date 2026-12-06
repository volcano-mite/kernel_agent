#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

// Incomplete starting point. Replace the zero fill with routed expert computation.
__global__ void initialize_output(at::BFloat16* output, int64_t count) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = at::BFloat16(0.0f);
}

void run(const torch::Tensor& routing_logits,
         const torch::Tensor& routing_bias,
         const torch::Tensor& hidden_states,
         const torch::Tensor& hidden_states_scale,
         const torch::Tensor& gemm1_weights,
         const torch::Tensor& gemm1_weights_scale,
         const torch::Tensor& gemm2_weights,
         const torch::Tensor& gemm2_weights_scale,
         int64_t local_expert_offset,
         double routed_scaling_factor,
         torch::Tensor output) {
    const c10::cuda::CUDAGuard guard(output.device());
    int64_t count = output.numel();
    initialize_output<<<(count + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        output.data_ptr<at::BFloat16>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
