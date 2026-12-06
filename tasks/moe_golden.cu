#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/Tensor.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cmath>

namespace {
constexpr int H = 7168, I = 2048, experts = 256, local = 32, topk = 8;
constexpr int tile_tokens = 4, tile_rows = 8, scale_block = 128;

struct Route {
    int slot;  // token * topk + position among its selected experts
    float weight;
};

__global__ void route_tokens(const float* logits, const at::BFloat16* bias,
                             int offset, float factor, int tokens, int* counts, Route* routes) {
    const int token = blockIdx.x, e = threadIdx.x;
    __shared__ float score[experts], sigmoid[experts], group_score[8];
    sigmoid[e] = 1.0f / (1.0f + expf(-logits[token * experts + e]));
    score[e] = sigmoid[e] + static_cast<float>(bias[e]);
    __syncthreads();
    if (e < 8) {
        float first = -INFINITY, second = -INFINITY;
        for (int j = 0; j < 32; ++j) {
            float s = score[e * 32 + j];
            second = fmaxf(second, fminf(first, s));
            first = fmaxf(first, s);
        }
        group_score[e] = first + second;
    }
    __syncthreads();
    if (e != 0) return;
    unsigned kept = 0;
    for (int i = 0; i < 4; ++i) {
        int g = 0;
        for (int j = 1; j < 8; ++j)
            if (group_score[j] > group_score[g]) g = j;
        kept |= 1u << g;
        group_score[g] = -INFINITY;
    }
    int selected[topk];
    float sum = 0.0f;
    for (int i = 0; i < topk; ++i) {
        float best = -INFINITY;
        int id = 0;
        for (int j = 0; j < experts; ++j) {
            if ((kept & (1u << (j / 32))) && score[j] > best) {
                best = score[j];
                id = j;
            }
        }
        selected[i] = id;
        sum += sigmoid[id];
        score[id] = -INFINITY;
    }
    for (int i = 0; i < topk; ++i) {
        int expert = selected[i] - offset;
        if (expert < 0 || expert >= local) continue;
        int index = atomicAdd(counts + expert, 1);
        routes[expert * tokens + index] = {token * topk + i, sigmoid[selected[i]] / (sum + 1e-20f) * factor};
    }
}

__global__ void enumerate_tiles(const int* counts, int* ends) {
    int total = 0;
    for (int e = 0; e < local; ++e) {
        total += (counts[e] + tile_tokens - 1) / tile_tokens;
        ends[e] = total;
    }
}

__global__ void dequantize_input(const c10::Float8_e4m3fn* x, const float* scales,
                                 int tokens, float* decoded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tokens * H)
        decoded[i] = static_cast<float>(x[i]) * scales[((i % H) / scale_block) * tokens + i / H];
}

// Two adjacent E4M3 values share one aligned load and native FP8-to-half conversion.
__device__ float2 unpack(const uint16_t* weights, int pair) {
    __half2_raw v;
    unsigned int halves;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(weights[pair]));
    v.x = static_cast<unsigned short>(halves);
    v.y = static_cast<unsigned short>(halves >> 16);
    return __half22float2(static_cast<__half2>(v));
}

__device__ float warp_sum(float v) {
    for (int shift = 16; shift; shift >>= 1) v += __shfl_down_sync(0xffffffff, v, shift);
    return v;
}

// A warp streams one expert's weight row, sharing each weight across up to four routed tokens.
template<bool gated>
__global__ void project(const float* input, const uint16_t* weights, const float* scales,
                        const Route* routes, const int* counts, const int* ends, int tokens, float* output) {
    constexpr int cols = gated ? H : I;
    constexpr int rows = gated ? 2 * I : H;
    const int tile = blockIdx.y;
    if (tile >= ends[local - 1]) return;
    int expert = 0;
    while (tile >= ends[expert]) ++expert;
    int start = (tile - (expert == 0 ? 0 : ends[expert - 1])) * tile_tokens;
    int n = min(tile_tokens, counts[expert] - start);
    const Route* group = routes + expert * tokens + start;
    int row = blockIdx.x * tile_rows + threadIdx.y;
    int lane = threadIdx.x;
    int base = expert * rows + row;
    const uint16_t* w = weights + size_t(base) * (cols / 2);
    const float* s = scales + (base / scale_block) * (cols / scale_block);
    float sums[tile_tokens] = {}, gates[tile_tokens] = {};
    const float2* vectors[tile_tokens];
    for (int t = 0; t < n; ++t) {
        int slot = group[t].slot;
        vectors[t] = reinterpret_cast<const float2*>(input + size_t(gated ? slot / topk : slot) * cols);
    }
    for (int k = lane; k < cols / 2; k += 32) {
        float2 a = unpack(w, k);
        float scale = s[(2 * k) / scale_block];
        a.x *= scale;
        a.y *= scale;
        float2 b;
        if constexpr (gated) {
            b = unpack(w + size_t(I) * (cols / 2), k);
            float gate_scale = s[(I / scale_block) * (cols / scale_block) + (2 * k) / scale_block];
            b.x *= gate_scale;
            b.y *= gate_scale;
        }
        for (int t = 0; t < n; ++t) {
            float2 x = vectors[t][k];
            sums[t] = fmaf(a.x, x.x, fmaf(a.y, x.y, sums[t]));
            if constexpr (gated) gates[t] = fmaf(b.x, x.x, fmaf(b.y, x.y, gates[t]));
        }
    }
    for (int t = 0; t < n; ++t) {
        float v = warp_sum(sums[t]);
        int slot = group[t].slot;
        if constexpr (gated) {
            float g = warp_sum(gates[t]);
            if (lane == 0) output[size_t(slot) * I + row] = v * (g / (1.0f + expf(-g)));
        } else if (lane == 0) {
            atomicAdd(output + size_t(slot / topk) * H + row, v * group[t].weight);
        }
    }
}

__global__ void store_output(const float* sums, at::BFloat16* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = at::BFloat16(sums[i]);
}
}  // namespace

void run(const at::Tensor& routing_logits, const at::Tensor& routing_bias,
         const at::Tensor& hidden_states, const at::Tensor& hidden_states_scale,
         const at::Tensor& gemm1_weights, const at::Tensor& gemm1_weights_scale,
         const at::Tensor& gemm2_weights, const at::Tensor& gemm2_weights_scale,
         int64_t local_expert_offset, double routed_scaling_factor, at::Tensor output) {
    const c10::cuda::CUDAGuard guard(output.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    int tokens = hidden_states.size(0);
    if (!tokens) return;
    int elements = tokens * H;
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    auto metadata = allocator->allocate(2 * local * sizeof(int));
    auto assignments = allocator->allocate(size_t(local) * tokens * sizeof(Route));
    auto input = allocator->allocate(size_t(elements) * sizeof(float));
    auto intermediate = allocator->allocate(size_t(tokens) * topk * I * sizeof(float));
    auto accumulation = allocator->allocate(size_t(elements) * sizeof(float));
    auto* counts = static_cast<int*>(metadata.get());
    auto* ends = counts + local;
    auto* routes = static_cast<Route*>(assignments.get());
    auto* x = static_cast<float*>(input.get());
    auto* activation = static_cast<float*>(intermediate.get());
    auto* sums = static_cast<float*>(accumulation.get());
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, local * sizeof(int), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(sums, 0, size_t(elements) * sizeof(float), stream));
    route_tokens<<<tokens, experts, 0, stream>>>(routing_logits.data_ptr<float>(),
        routing_bias.data_ptr<at::BFloat16>(), local_expert_offset, routed_scaling_factor, tokens, counts, routes);
    enumerate_tiles<<<1, 1, 0, stream>>>(counts, ends);
    dequantize_input<<<(elements + 255) / 256, 256, 0, stream>>>(hidden_states.data_ptr<c10::Float8_e4m3fn>(),
        hidden_states_scale.data_ptr<float>(), tokens, x);
    // At most topk local assignments per token, rounded up separately for each local expert.
    int tiles = (tokens * topk + tile_tokens - 1) / tile_tokens + local;
    dim3 block(32, tile_rows);
    project<true><<<dim3(I / tile_rows, tiles), block, 0, stream>>>(x,
        static_cast<const uint16_t*>(gemm1_weights.const_data_ptr()), gemm1_weights_scale.data_ptr<float>(),
        routes, counts, ends, tokens, activation);
    project<false><<<dim3(H / tile_rows, tiles), block, 0, stream>>>(activation,
        static_cast<const uint16_t*>(gemm2_weights.const_data_ptr()), gemm2_weights_scale.data_ptr<float>(),
        routes, counts, ends, tokens, sums);
    store_output<<<(elements + 255) / 256, 256, 0, stream>>>(sums, output.data_ptr<at::BFloat16>(), elements);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
