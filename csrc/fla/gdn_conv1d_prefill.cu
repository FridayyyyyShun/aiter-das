// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstring>

namespace aiter {
namespace fla {
namespace {

constexpr int kChannels = 8192;
constexpr int kThreads  = 256;
constexpr int kWidth    = 4;
constexpr int kBlocks   = kChannels / (kThreads * kWidth);

struct ConvArgs
{
    const uint16_t* x;
    const uint16_t* weight;
    const uint16_t* bias;
    const int32_t*  offsets;
    const int32_t*  slots;
    const bool*     history;
    uint16_t*       state;
    uint16_t*       out;
    int64_t         x_stride;
    int64_t         slot_stride;
    int64_t         state_stride;
    int64_t         channel_stride;
    int64_t         history_stride;
    int             rows;
    int             tokens;
    int             chunk;
    int             parts;
};

__device__ __forceinline__ float unpack(uint16_t x)
{
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

__device__ __forceinline__ uint16_t round_bf16(float x)
{
    const uint32_t u = __float_as_uint(x);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

struct Filter
{
    float window[3][kWidth];
    float weight[4][kWidth];
    float bias[kWidth];

    __device__ __forceinline__ void step(ushort4 input, uint16_t* dst)
    {
        const uint16_t values[] = {input.x, input.y, input.z, input.w};
        uint16_t result[kWidth];
#pragma unroll
        for(int c = 0; c < kWidth; ++c)
        {
            const float x = unpack(values[c]);
            // Keep all four products independent for packed FP32 multiplies.
            const float p0 = window[0][c] * weight[0][c];
            const float p1 = window[1][c] * weight[1][c];
            const float p2 = window[2][c] * weight[2][c];
            const float p3 = x * weight[3][c];
            float acc = bias[c];
            acc += unpack(round_bf16(p0));
            acc += unpack(round_bf16(p1));
            acc += unpack(round_bf16(p2));
            acc += unpack(round_bf16(p3));
            constexpr float log2e = -1.4426950408889634f;
            const bool tiny = log2e * acc < -126.0f;
            const float exp = __builtin_amdgcn_exp2f(fmaf(log2e, acc, tiny ? 64.0f : 0.0f));
            result[c] = round_bf16(acc / (1.0f + (tiny ? exp * 0x1p-64f : exp)));
            window[0][c] = window[1][c];
            window[1][c] = window[2][c];
            window[2][c] = x;
        }
        *reinterpret_cast<ushort4*>(dst) = make_ushort4(result[0], result[1], result[2], result[3]);
    }
};

template <int kTile, bool Mixed = false>
__global__ void __launch_bounds__(kThreads, 1) conv_split_kernel(ConvArgs p)
{
    const int seq   = blockIdx.y / p.parts;
    const int part  = blockIdx.y % p.parts;
    const int start = p.offsets[seq];
    const int end   = p.offsets[seq + 1];
    const int slot  = p.slots[seq * p.slot_stride];
    if(start < 0 || end > p.tokens || start >= end || slot <= 0 || slot >= p.rows)
        return;
    const int first = start + part * p.chunk;
    if(first >= end)
        return;
    // A host length hint may be stale after graph replay. The last CTA
    // always covers the remainder, using the device offsets as ground truth.
    const int last = part + 1 == p.parts ? end : min(first + p.chunk, end);
    const int c = (blockIdx.x * kThreads + threadIdx.x) * kWidth;
    const auto* __restrict__ x = p.x + c;
    auto* state = p.state + slot * p.state_stride + c * p.channel_stride;
    const int base = Mixed || c < 2048 ? 0 : (c < 4096 ? 2048 : 4096);
    const int stride = Mixed ? kChannels : (base == 4096 ? 4096 : 2048);
    auto* __restrict__ out = p.out + static_cast<int64_t>(base) * p.tokens + c - base;

    Filter filter;
    auto load = [&](int row) { return *reinterpret_cast<const ushort4*>(x + row * p.x_stride); };
#pragma unroll
    for(int i = 0; i < kWidth; ++i)
    {
        filter.bias[i] = p.bias ? unpack(p.bias[c + i]) : 0.0f;
#pragma unroll
        for(int j = 0; j < 4; ++j)
            filter.weight[j][i] = unpack(p.weight[(c + i) * 4 + j]);
    }
    // Every non-initial CTA reuses three aligned rows, never the slot pool.
#pragma unroll
    for(int j = 0; j < 3; ++j)
    {
        if(part)
        {
            const ushort4 v = load(first - 3 + j);
            const uint16_t row[] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for(int i = 0; i < kWidth; ++i)
                filter.window[j][i] = unpack(row[i]);
        }
        else
        {
#pragma unroll
            for(int i = 0; i < kWidth; ++i)
                filter.window[j][i] = p.history[seq]
                    ? unpack(state[i * p.channel_stride + j * p.history_stride]) : 0.0f;
        }
    }

    // Double-buffer token tiles so global loads overlap the preceding SiLU.
    int t = first;
    ushort4 tile[2][kTile];
    if(t + kTile <= last)
    {
#pragma unroll
        for(int j = 0; j < kTile; ++j)
            tile[0][j] = load(t + j);
        while(true)
        {
            if(t + 2 * kTile <= last)
            {
#pragma unroll
                for(int j = 0; j < kTile; ++j)
                    tile[1][j] = load(t + kTile + j);
            }
#pragma unroll
            for(int j = 0; j < kTile; ++j)
                filter.step(tile[0][j], out + (t + j) * stride);
            t += kTile;
            if(t + kTile > last)
                break;
            // Keep the compiler from merging both prefetch groups.
            asm volatile("" ::: "memory");
            if(t + 2 * kTile <= last)
            {
#pragma unroll
                for(int j = 0; j < kTile; ++j)
                    tile[0][j] = load(t + kTile + j);
            }
#pragma unroll
            for(int j = 0; j < kTile; ++j)
                filter.step(tile[1][j], out + (t + j) * stride);
            t += kTile;
            if(t + kTile > last)
                break;
        }
    }
#pragma unroll 1
    for(; t < last; ++t)
        filter.step(load(t), out + t * stride);

    // Only the first CTA for each channel range touches the cache. Save
    // short sequences right-aligned, shifting surviving history to the left.
    if(part == 0)
    {
#pragma unroll
        for(int j = 0; j < 3; ++j)
        {
            const int row = end - 3 + j;
#pragma unroll
            for(int i = 0; i < kWidth; ++i)
                state[i * p.channel_stride + j * p.history_stride] = row >= start ? x[row * p.x_stride + i]
                    : (p.history[seq] ? state[i * p.channel_stride + (j + end - start) * p.history_stride] : 0);
        }
    }
}

} // namespace

torch::Tensor gdn_conv1d_prefill(const torch::Tensor& x,
                                const torch::Tensor& weight,
                                torch::Tensor& state,
                                const torch::Tensor& offsets,
                                const torch::Tensor& slots,
                                const torch::Tensor& history,
                                const std::optional<torch::Tensor>& bias,
                                int64_t max_seqlen,
                                int64_t ctas_per_cu,
                                bool mixed)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 &&
                    x.size(1) == kChannels && x.size(0) > 0 && x.size(0) <= 10240 &&
                    x.stride(1) == 1 && x.stride(0) >= kChannels && x.stride(0) % 4 == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0,
                "x must be aligned packed BF16 [1..10240, 8192] with 4-element row alignment");
    const c10::DeviceGuard guard(x.device());
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(std::strncmp(props->gcnArchName, "gfx936", 6) == 0, "gfx936 required");
    const auto check = [&](const torch::Tensor& t, at::ScalarType type, at::IntArrayRef shape) {
        return t.device() == x.device() && t.scalar_type() == type && t.is_contiguous() &&
               t.sizes().equals(shape);
    };
    const int tokens = x.size(0);
    TORCH_CHECK(check(weight, at::kBFloat16, {kChannels, 4}), "expected BF16 weight [8192,4]");
    TORCH_CHECK(!bias || check(*bias, at::kBFloat16, {kChannels}), "expected BF16 bias [8192]");
    TORCH_CHECK(state.device() == x.device() && state.scalar_type() == at::kBFloat16 &&
                    state.dim() == 3 && state.size(0) > 1 && state.size(0) <= INT_MAX &&
                    state.size(1) == kChannels && state.size(2) >= 3 &&
                    state.stride(0) >= kChannels * state.size(2) &&
                    ((state.stride(1) == state.size(2) && state.stride(2) == 1) ||
                     (state.stride(1) == 1 && state.stride(2) == kChannels)),
                "expected BF16 state [slots,8192,history>=3] in DS or SD layout");
    const auto batch = slots.numel();
    TORCH_CHECK(batch > 0 && batch <= tokens && slots.dim() == 1 &&
                    slots.device() == x.device() && slots.scalar_type() == at::kInt &&
                    slots.stride(0) > 0 &&
                    check(offsets, at::kInt, {batch + 1}) && check(history, at::kBool, {batch}),
                "expected int32 slots [B], int32 offsets [B+1], bool history [B]");
    TORCH_CHECK(max_seqlen >= 0 && max_seqlen <= tokens, "invalid max_seqlen");
    TORCH_CHECK(ctas_per_cu == 0 || ctas_per_cu == 6 || ctas_per_cu == 20 || ctas_per_cu == 32,
                "ctas_per_cu must be 0 (auto), 6, 20 or 32");
    if(!max_seqlen)
        max_seqlen = tokens;
    // Only select measured gfx936 schedules. Explicit overrides retain the
    // original 8-token tile so they can reproduce the two reference launches.
    int tile = 8;
    if(mixed && !ctas_per_cu)
    {
        // Size a CTA from the longest row, keeping more independent work
        // in flight for ragged batches. Short rows benefit from smaller tiles.
        const bool skewed = batch > 1 && max_seqlen * batch * 10 > tokens * 11;
        if(max_seqlen <= 96)
        {
            tile = 2;
            ctas_per_cu = 12;
        }
        else if(skewed && batch == 2 && max_seqlen >= 3072 && max_seqlen <= 4096)
        {
            tile = 2;
            ctas_per_cu = 40;
        }
        else if(skewed || max_seqlen <= 512 || max_seqlen >= 9216)
        {
            tile = 6;
            ctas_per_cu = skewed && batch >= 3 ? 48 : 24;
            if(batch == 1 && max_seqlen >= 9216)
                ctas_per_cu = 20;
        }
        else if(max_seqlen >= 2048)
        {
            tile = 4;
            ctas_per_cu = max_seqlen < 3072 ? 12 : 24;
        }
        else
            ctas_per_cu = 20;
    }
    if(!ctas_per_cu)
    {
        struct Schedule
        {
            int batch, tokens, longest, tile, ctas;
        };
        constexpr Schedule schedules[] = {
            {8, 520, 65, 2, 4},
            {1, 1280, 1280, 2, 5},
            {1, 8576, 8576, 6, 11},
            {1, 10240, 10240, 6, 20},
            {2, 8192, 4096, 6, 24},
            {2, 10240, 6145, 6, 24},
            {3, 10240, 8800, 6, 48},
        };
        ctas_per_cu = 6;
        for(const auto& s : schedules)
        {
            if(batch == s.batch && tokens == s.tokens && max_seqlen == s.longest)
            {
                tile = s.tile;
                ctas_per_cu = s.ctas;
                break;
            }
        }
    }
    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int target = ceil_div(props->multiProcessorCount * ctas_per_cu, batch * kBlocks);
    // Later CTAs need three preceding input rows, even for a two-token tile.
    const int chunk  = std::max(4, ceil_div(max_seqlen, target * tile) * tile);
    const int parts  = ceil_div(max_seqlen, chunk);
    auto out = torch::empty({tokens * kChannels}, x.options());
    ConvArgs args{static_cast<const uint16_t*>(x.data_ptr()),
                  static_cast<const uint16_t*>(weight.data_ptr()),
                  bias ? static_cast<const uint16_t*>(bias->data_ptr()) : nullptr,
                  offsets.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), history.data_ptr<bool>(),
                  static_cast<uint16_t*>(state.data_ptr()), static_cast<uint16_t*>(out.data_ptr()),
                  x.stride(0), slots.stride(0), state.stride(0), state.stride(1), state.stride(2),
                  static_cast<int>(state.size(0)), tokens, chunk, parts};
    const dim3 grid(kBlocks, batch * parts);
    const auto stream = at::hip::getCurrentHIPStream().stream();
    if(mixed && tile == 2)
        conv_split_kernel<2, true><<<grid, kThreads, 0, stream>>>(args);
    else if(mixed && tile == 4)
        conv_split_kernel<4, true><<<grid, kThreads, 0, stream>>>(args);
    else if(mixed && tile == 6)
        conv_split_kernel<6, true><<<grid, kThreads, 0, stream>>>(args);
    else if(mixed)
        conv_split_kernel<8, true><<<grid, kThreads, 0, stream>>>(args);
    else if(tile == 2)
        conv_split_kernel<2><<<grid, kThreads, 0, stream>>>(args);
    else if(tile == 6)
        conv_split_kernel<6><<<grid, kThreads, 0, stream>>>(args);
    else
        conv_split_kernel<8><<<grid, kThreads, 0, stream>>>(args);
    const auto err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "gdn_conv1d_prefill launch failed: ", hipGetErrorString(err));
    return out;
}

} // namespace fla
} // namespace aiter
