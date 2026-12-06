#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <math_constants.h>

namespace {
constexpr int kDim = 128;
constexpr int kQueryHeads = 32;
constexpr int kKVHeads = 8;
constexpr bool kWriteLse = true;

__global__ void paged_decode(const at::BFloat16* q, const at::BFloat16* k, const at::BFloat16* v,
                             const int* indptr, const int* indices, float scale_log2,
                             at::BFloat16* output, float* lse) {
    const int head = blockIdx.x % kQueryHeads;
    const int batch = blockIdx.x / kQueryHeads;
    const int kv_head = head / (kQueryHeads / kKVHeads);
    const int dim = threadIdx.x;
    const int row = blockIdx.x * kDim;
    const float query = static_cast<float>(q[row + dim]);
    float value = 0.0f;
    float max_score = -CUDART_INF_F;
    float normalizer = 0.0f;
    __shared__ float partial[kDim / 32];
    __shared__ float old_weight, new_weight, denominator;

    for (int pos = indptr[batch]; pos < indptr[batch + 1]; ++pos) {
        const auto page = (static_cast<int64_t>(indices[pos]) * kKVHeads + kv_head) * kDim;
        float dot = query * static_cast<float>(k[page + dim]);
        for (int step = 16; step > 0; step /= 2) {
            dot += __shfl_down_sync(0xffffffff, dot, step);
        }
        if (dim % 32 == 0) partial[dim / 32] = dot;
        __syncthreads();
        if (dim == 0) {
            const float score = (partial[0] + partial[1] + partial[2] + partial[3]) * scale_log2;
            const float next_max = fmaxf(max_score, score);
            old_weight = exp2f(max_score - next_max);
            new_weight = exp2f(score - next_max);
            normalizer = fmaf(old_weight, normalizer, new_weight);
            max_score = next_max;
        }
        __syncthreads();
        value = fmaf(old_weight, value, new_weight * static_cast<float>(v[page + dim]));
    }
    if (dim == 0) {
        denominator = normalizer;
        if (kWriteLse) lse[blockIdx.x] = max_score + log2f(normalizer);
    }
    __syncthreads();
    output[row + dim] = at::BFloat16(denominator > 0 ? value / denominator : 0.0f);
}
}  // namespace

void run(const torch::Tensor& q, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
         const torch::Tensor& kv_indptr, const torch::Tensor& kv_indices, double sm_scale,
         torch::Tensor output, torch::Tensor lse) {
    const c10::cuda::CUDAGuard guard(q.device());
    paged_decode<<<q.size(0) * kQueryHeads, kDim, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q.data_ptr<at::BFloat16>(), k_cache.data_ptr<at::BFloat16>(), v_cache.data_ptr<at::BFloat16>(),
        kv_indptr.data_ptr<int>(), kv_indices.data_ptr<int>(), static_cast<float>(sm_scale * 1.4426950408889634),
        output.data_ptr<at::BFloat16>(), lse.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
