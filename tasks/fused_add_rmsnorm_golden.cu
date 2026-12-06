#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace {
constexpr int kHiddenSize = 4096;
constexpr int kThreads = 256;
constexpr float kEpsilon = 1e-5f;
constexpr bool kWriteResidual = false;

__global__ void fused_add_rmsnorm(const at::BFloat16* input, at::BFloat16* residual,
                                 const at::BFloat16* weight, at::BFloat16* output) {
    __shared__ float sums[kThreads];
    const int lane = threadIdx.x;
    const auto row_offset = static_cast<int64_t>(blockIdx.x) * kHiddenSize;
    float square_sum = 0.0f;

    for (int col = lane; col < kHiddenSize; col += kThreads) {
        const auto index = row_offset + col;
        const float sum = static_cast<float>(input[index]) + static_cast<float>(residual[index]);
        square_sum += sum * sum;
    }
    sums[lane] = square_sum;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            sums[lane] += sums[lane + stride];
        }
        __syncthreads();
    }

    const float scale = rsqrtf(sums[0] / kHiddenSize + kEpsilon);
    for (int col = lane; col < kHiddenSize; col += kThreads) {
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
