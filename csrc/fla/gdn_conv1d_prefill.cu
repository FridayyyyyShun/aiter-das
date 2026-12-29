// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.

#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace aiter {
namespace fla {
namespace {

constexpr int kChannels = 8192;
constexpr int kThreads  = 256;
constexpr int kWidth    = 4;
constexpr int kBlocks   = kChannels / (kThreads * kWidth);

// Both DS and SD are dense within each slot. Inputs are dense within each
// row, but x, slots and the state pool may have gaps between rows.
void check_state_overlap(const torch::Tensor& state, const torch::Tensor& input, const char* name)
{
    const auto      base       = reinterpret_cast<uintptr_t>(state.data_ptr());
    const uintptr_t slot_bytes = kChannels * state.size(2) * state.element_size();
    const uintptr_t pitch      = state.stride(0) * state.element_size();
    const auto      end        = base + (state.size(0) - 1) * pitch + slot_bytes;
    auto            row        = reinterpret_cast<uintptr_t>(input.data_ptr());
    const uintptr_t row_bytes  = input.numel() / input.size(0) * input.element_size();
    const uintptr_t stride     = input.stride(0) * input.element_size();
    if(row >= end || row + (input.size(0) - 1) * stride + row_bytes <= base)
        return;

    // Intersecting address ranges are safe only if every input row in the
    // pool fits entirely in the padding between two slots.
    for(int64_t i = 0; i < input.size(0) && row < end; ++i, row += stride)
    {
        if(row + row_bytes <= base)
            continue;
        const auto offset = row < base ? 0 : (row - base) % pitch;
        TORCH_CHECK(offset >= slot_bytes && row_bytes <= pitch - offset,
                    "state must not overlap ", name);
    }
}

struct Schedule
{
    int tile;
    int ctas_per_cu;
};

// gfx936. Use the host hint for sizing only. For ragged batches the longest
// row determines the critical path, whereas balanced batches share the grid.
Schedule select_schedule(int batch, int tokens, int longest, bool mixed)
{
    const bool skewed = batch > 1 && longest * batch * 10 > tokens * 11;
    if(!mixed)
    {
        if(batch <= 8 && tokens >= 512 && longest <= 72)
            return {2, 12};
        if(batch == 1 && longest >= 1152 && longest <= 2560)
            return {8, 32};
        if(batch == 1 && longest >= 8448 && longest < 8704)
            return {6, 11};
        if(!skewed && tokens >= 3968 && longest >= 1920)
            return {6, tokens >= 9728 ? 20 : 24};
        if(skewed && batch == 2 && longest >= 4096 && longest <= 6400)
            return {6, 24};
        if(skewed && batch >= 3 && batch <= 8 && longest >= 4096)
            return {6, 48};
        return {8, 6};
    }

    if(skewed && batch == 2 && longest >= 3072 && longest <= 4096)
        return {2, 40};
    if(skewed)
        return {6, batch >= 3 ? 48 : 24};
    // A single tile per CTA is sufficient for short balanced batches.
    // Wider tiles also reduce the number of history reloads in smaller grids.
    if(tokens <= 640)
        return {6, 24};
    if(batch <= 8 && longest <= 112)
        return {9, 24};
    if(batch == 1 && tokens >= 1152 && tokens <= 1536)
        return {10, 20};
    if(tokens >= 9728)
        return {6, 20};
    if(tokens >= 1920 && tokens <= 2560)
        return {batch == 1 ? 9 : 8, 32};
    if(longest > 2560 && longest < 3072)
        return {4, 12};
    if(longest >= 1920)
        return {4, 24};
    return {8, 20};
}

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

template <int kTile, bool Mixed = false, bool SingleTile = false>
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
            if(!SingleTile && t + 2 * kTile <= last)
            {
#pragma unroll
                for(int j = 0; j < kTile; ++j)
                    tile[1][j] = load(t + kTile + j);
            }
#pragma unroll
            for(int j = 0; j < kTile; ++j)
                filter.step(tile[0][j], out + (t + j) * stride);
            t += kTile;
            // One-tile CTAs need no second prefetch. The scalar loop still
            // covers a longer last chunk if the graph length hint is stale.
            if(SingleTile || t + kTile > last)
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
                                bool mixed,
                                const std::optional<torch::Tensor>& original_state)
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
    const auto batch = slots.numel();
    TORCH_CHECK(batch > 0 && batch <= tokens && slots.dim() == 1 &&
                    slots.device() == x.device() && slots.scalar_type() == at::kInt &&
                    slots.stride(0) > 0 &&
                    check(offsets, at::kInt, {batch + 1}) && check(history, at::kBool, {batch}),
                "expected int32 slots [B], int32 offsets [B+1], bool history [B]");
    TORCH_CHECK(max_seqlen >= 0 && max_seqlen <= tokens, "invalid max_seqlen");
    TORCH_CHECK(ctas_per_cu == 0 || ctas_per_cu == 6 || ctas_per_cu == 20 || ctas_per_cu == 32,
                "ctas_per_cu must be 0 (auto), 6, 20 or 32");
    const auto check_pool = [&](const torch::Tensor& pool) {
        TORCH_CHECK(pool.device() == x.device() && pool.scalar_type() == at::kBFloat16 &&
                        pool.dim() == 3 && pool.size(0) > 1 && pool.size(0) <= INT_MAX &&
                        pool.size(1) == kChannels && pool.size(2) >= 3 &&
                        pool.stride(0) >= kChannels * pool.size(2) &&
                        ((pool.stride(1) == pool.size(2) && pool.stride(2) == 1) ||
                         (pool.stride(1) == 1 && pool.stride(2) == kChannels)),
                    "expected BF16 state [slots,8192,history>=3] in DS or SD layout");
        check_state_overlap(pool, x, "x");
        check_state_overlap(pool, weight, "weight");
        if(bias)
            check_state_overlap(pool, *bias, "bias");
        check_state_overlap(pool, offsets, "offsets");
        check_state_overlap(pool, slots, "slots");
        check_state_overlap(pool, history, "history");
    };
    check_pool(state);
    // AOT may run the kernel on a clone and copy it back to the original pool.
    if(original_state && !state.is_same(*original_state))
        check_pool(*original_state);
    if(!max_seqlen)
        max_seqlen = tokens;
    // Explicit overrides retain the original eight-token tile.
    const auto [tile, ctas] = ctas_per_cu ? Schedule{8, static_cast<int>(ctas_per_cu)}
                                          : select_schedule(batch, tokens, max_seqlen, mixed);
    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    const int target = ceil_div(props->multiProcessorCount * ctas, batch * kBlocks);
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
    else if(mixed && tile == 9)
        conv_split_kernel<9, true, true><<<grid, kThreads, 0, stream>>>(args);
    else if(mixed && tile == 10)
        conv_split_kernel<10, true, true><<<grid, kThreads, 0, stream>>>(args);
    else if(mixed && tile == 6 && chunk == tile)
        conv_split_kernel<6, true, true><<<grid, kThreads, 0, stream>>>(args);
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
