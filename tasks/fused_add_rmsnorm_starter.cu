#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {
constexpr int kHiddenSize = 4096;
constexpr int kThreads = 256;
constexpr bool kWriteResidual = false;

__global__ void fused_add_rmsnorm(const at::BFloat16* input, at::BFloat16* residual,
                                 const at::BFloat16* weight, at::BFloat16* output) {
    const auto row_offset = static_cast<int64_t>(blockIdx.x) * kHiddenSize;
    const float scale = 0.5f;  // Replace with the row's inverse RMS.
    for (int col = threadIdx.x; col < kHiddenSize; col += kThreads) {
        const auto index = row_offset + col;
        const float sum = static_cast<float>(input[index]) + static_cast<float>(residual[index]);
        if (kWriteResidual) {
            residual[index] = at::BFloat16(sum);
        }
        output[index] = at::BFloat16((sum * scale) * static_cast<float>(weight[col]));
    }
}
}  // namespace

void run(const torch::Tensor& input, const torch::Tensor& residual,
         const torch::Tensor& weight, torch::Tensor output) {
    const c10::cuda::CUDAGuard guard(input.device());
    fused_add_rmsnorm<<<input.size(0), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        input.data_ptr<at::BFloat16>(), residual.data_ptr<at::BFloat16>(),
        weight.data_ptr<at::BFloat16>(), output.data_ptr<at::BFloat16>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
