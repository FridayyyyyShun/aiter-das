// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
//
// CK GDN native adapter -- slot-indexed prefill with optional 64-token
// internal FP32 checkpoint snapshot export (gfx936).
//
// CK headers must be parsed before torch to avoid ::detail ambiguity.
#include "prefill/gdn_prefill_launch.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/ops/gdn/kernel/chunk_delta_h_scan_kernel.hpp"
#include "ck_tile/ops/gdn/kernel/gdn_fwd_output_kernel.hpp"
#include "ck_gdn_slot_pipeline.hpp"

#include "ck_gdn_api.h"
#include "ck_gdn_common.h"

#include <ATen/hip/HIPContext.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace aiter {
namespace ck_gdn {
namespace {

using Scalar    = ck_tile::bf16_t;
using StateArgs = ck_tile::ChunkDeltaHScanFwdKargs<Scalar>;
using Output    = ::gdn::GdnOutputTiledMmacFwdKernel<Scalar, 2, 1, true>;

#ifdef CK_TILE_GDN_OUTPUT_HEAD_FIRST
// The Slot ABI fixes the layout. Propagate these constants across the
// kernel boundary to fold the head swizzle and tensor strides.
struct HeadFirstOutput
{
    CK_TILE_DEVICE void operator()(Output::Kargs args) const
    {
        args.num_qk_heads    = 16;
        args.num_value_heads = 32;
        args.is_varlen       = true;
        ::gdn::GdnOutputTiledMmacFwdKernel<Scalar, 2, 1, true, false, false, true>{}(args);
    }
};
#endif

enum class ScanPart
{
    All,
    Full,
    Tail
};

struct SlotCheckpoint
{
    const bool*    has_history;
    const int64_t* offsets;
    const int64_t* slots;
    int64_t        stride;
    int            rows;
};

template <bool Export, ScanPart Part>
struct IndexedScanKernel
{
    using Policy = ck_tile::ChunkDeltaHScanPolicy<64, true, Part != ScanPart::Full>;

    CK_TILE_DEVICE void operator()(StateArgs      args,
                                   const int32_t* slots,
                                   SlotCheckpoint cp) const
    {
        using Pipeline = ck_tile::ChunkDeltaHSlotWaveRegPipeline<
            ck_tile::ChunkDeltaHScanFwdTraits<Scalar>,
            Policy,
            true,
            false,
            Export>;
        __shared__ typename Pipeline::LdsStorage smem;
        if constexpr(Part != ScanPart::All)
        {
            args.num_qk_heads    = 16;
            args.num_value_heads = 32;
        }
        const int seq   = blockIdx.y / args.num_value_heads;
        const int head  = blockIdx.y % args.num_value_heads;
        const int start = args.cu_seqlens[seq];
        const int end   = args.cu_seqlens[seq + 1];
        const int live  = slots[seq];
        const bool valid = live > 0 && live < cp.rows;
        // Without checkpoints the unguarded scan only needs a count of
        // whole blocks. Packed offsets are monotonic and start at zero.
        constexpr bool count_only = Part == ScanPart::Full && !Export;
        const int full = count_only ? static_cast<int>(static_cast<unsigned>(end - start) / kChunkSize)
                                    : (end - start) / kChunkSize;
        const int mid   = start + full * kChunkSize;
        if constexpr(Part == ScanPart::Full)
        {
            // An aligned NULL row has no handoff and may run entirely here.
            if(full == 0 || (!valid && mid != end))
                return;
        }
        if constexpr(Part == ScanPart::Tail)
        {
            // A partial NULL row has no slot for the handoff. Process its
            // whole sequence with guards, without touching the shared slot.
            // Full skips empty rows. Run the zero-chunk pipeline once to
            // clear a cold live slot, just as the unsplit scan does.
            const bool clear_empty = start == end && valid && !cp.has_history[seq];
            if(mid == end && !clear_empty)
                return;
        }
        const int skip  = Part == ScanPart::Tail && valid ? full : 0;
        const int first = start + skip * kChunkSize;
        const int last  = Part == ScanPart::Full ? mid : end;
        args.has_initial_state = valid && (skip != 0 || cp.has_history[seq]);
        args.store_final_state = valid;
        auto* pool = args.final_state;
        if(valid)
        {
            args.initial_state = pool + static_cast<int64_t>(live) * cp.stride;
            args.final_state   = pool + static_cast<int64_t>(live) * cp.stride;
        }
        float*           snapshot = nullptr;
        ck_tile::index_t target   = -1;
        // A checkpoint at the split is internal to the original sequence.
        if constexpr(Export)
        {
            const int64_t offset = cp.offsets[seq];
            const int64_t slot   = cp.slots[seq];
            if(offset > 0 && offset < end - start && offset % 64 == 0 &&
               valid && slot > 0 && slot < cp.rows)
            {
                target   = static_cast<ck_tile::index_t>(offset / 64 - 1);
                snapshot = pool + slot * cp.stride + head * 128 * 128;
            }
        }
        Pipeline{}(args,
                   0,
                   head,
                   head / 2,
                   blockIdx.x * Policy::kVTile,
                   first,
                   last,
                   args.chunk_offsets[seq] + skip,
                   count_only ? full : (last - first + 63) / 64,
                   smem,
                   snapshot,
                   target);
    }
};

template <bool Export, ScanPart Part>
void launch_scan(StateArgs state, const int32_t* slots, SlotCheckpoint cp, int batch, hipStream_t stream)
{
    using Kernel = IndexedScanKernel<Export, Part>;
    using Policy = typename Kernel::Policy;
    auto scan = ck_tile::make_kernel<Policy::kBlockSize, Policy::kBlockPerCu>(
        Kernel{},
        dim3(128 / Policy::kVTile, batch * 32),
        dim3(Policy::kBlockSize),
        0,
        state,
        slots,
        cp);
    scan(ck_tile::stream_config{stream, false});
    const auto err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess, "ck_gdn_prefill_slot scan failed: ", hipGetErrorString(err));
}

struct SlotWsLayout
{
    int64_t g_cum_off = 0;
    int64_t a_off     = 0;
    int64_t w_off     = 0;
    int64_t u_off     = 0;
    int64_t h_off     = 0;
    int64_t v_new_off = 0;
    int64_t total     = 0;
};

SlotWsLayout compute_slot_ws_layout(int64_t tokens, int64_t num_chunks, int64_t h_v)
{
    SlotWsLayout l{};
    int64_t cur = 0;
    l.g_cum_off = cur;
    cur = align_up(cur + tokens * h_v * static_cast<int64_t>(sizeof(float)), kAlign);
    l.a_off = cur;
    cur = align_up(cur + tokens * h_v * kChunkSize * 2, kAlign);
    l.w_off = cur;
    cur = align_up(cur + tokens * h_v * kHeadDim * 2, kAlign);
    l.u_off = cur;
    cur = align_up(cur + tokens * h_v * kHeadDim * 2, kAlign);
    l.h_off = cur;
    cur = align_up(cur + num_chunks * h_v * kHeadDim * kHeadDim * 2, kAlign);
    l.v_new_off = cur;
    cur = align_up(cur + tokens * h_v * kHeadDim * 2, kAlign);
    l.total = cur;
    return l;
}

template <bool Export>
void launch_prefill_slot_impl(gdn_example::PrefillArguments& args,
                              float*                         pool,
                              const int32_t*                 slots,
                              const SlotCheckpoint&          cp,
                              hipStream_t                    stream)
{
    using namespace gdn_example;

    launch_cumsum(args, stream);
    launch_kkt_bf16(args, stream);
    launch_recompute_bf16(args, stream);

    StateArgs state{static_cast<const Scalar*>(args.k),
                    reinterpret_cast<Scalar*>(args.w),
                    reinterpret_cast<Scalar*>(args.u),
                    args.g_cum,
                    nullptr,
                    pool,
                    args.cu_seqlens,
                    args.chunk_offsets,
                    reinterpret_cast<Scalar*>(args.h),
                    reinterpret_cast<Scalar*>(args.v_new),
                    pool,
                    args.t,
                    args.num_sequences,
                    0,
                    args.h_qk,
                    args.h_v,
                    true,
                    true,
                    true,
                    true,
                    false,
                    true,
                    false,
                    true,
                    nullptr,
                    nullptr,
                    reinterpret_cast<Scalar*>(args.h)};

    const bool split = args.t >= 4096 && args.t <= 10240 && args.num_sequences <= 3 &&
                       std::strncmp(at::cuda::getCurrentDeviceProperties()->gcnArchName,
                                    "gfx936", 6) == 0;
    if(split)
    {
        // Live slots are exclusive. The stream orders the FP32 handoff
        // without host reads of cu_seqlens or a second workspace.
        launch_scan<Export, ScanPart::Full>(state, slots, cp, args.num_sequences, stream);
        // Graph replay may change the valid length within a fixed allocation.
        // The tail kernel checks each device-side end offset, even for batch 1.
        launch_scan<false, ScanPart::Tail>(state, slots, cp, args.num_sequences, stream);
    }
    else
    {
        launch_scan<Export, ScanPart::All>(state, slots, cp, args.num_sequences, stream);
    }

    ::gdn::GdnOutputFwdKargs<Scalar> out_args{
        static_cast<const Scalar*>(args.q),
        static_cast<const Scalar*>(args.k),
        reinterpret_cast<Scalar*>(args.v_new),
        reinterpret_cast<Scalar*>(args.h),
        args.g_cum,
        args.cu_seqlens,
        args.chunk_indices,
        reinterpret_cast<Scalar*>(args.output),
        args.scale,
        args.t,
        args.num_chunks,
        args.num_sequences,
        args.h_qk,
        args.h_v,
        true};
    auto launch_output = [&](auto kernel, dim3 grid) {
        auto write_output = ck_tile::make_kernel<Output::kBlockSize, 1>(
            kernel, grid, dim3(Output::kBlockSize), 0, out_args);
        write_output(ck_tile::stream_config{stream, false});
    };
#ifdef CK_TILE_GDN_OUTPUT_HEAD_FIRST
    if(split)
        launch_output(HeadFirstOutput{}, dim3(args.h_qk, args.num_chunks));
    else
#endif
        launch_output(Output{}, dim3(args.num_chunks, args.h_qk));

    hipError_t err = hipGetLastError();
    TORCH_CHECK(err == hipSuccess,
                "ck_gdn_prefill_slot HIP launch failed: ",
                hipGetErrorString(err));
}

}  // namespace

int64_t prefill_slot_workspace_bytes_entry(int64_t tokens,
                                           int64_t num_chunks,
                                           int64_t h_v)
{
    TORCH_CHECK(tokens > 0 && num_chunks > 0 && h_v > 0,
                "tokens, num_chunks, and h_v must be positive");
    return compute_slot_ws_layout(tokens, num_chunks, h_v).total;
}

torch::Tensor prefill_slot(
    const torch::Tensor&                q,
    const torch::Tensor&                k,
    const torch::Tensor&                v,
    const torch::Tensor&                g,
    const torch::Tensor&                beta,
    const torch::Tensor&                cu_seqlens,
    const torch::Tensor&                chunk_indices,
    const torch::Tensor&                chunk_offsets,
    torch::Tensor&                      state_pool,
    const torch::Tensor&                state_slots,
    const torch::Tensor&                has_history,
    const std::optional<torch::Tensor>& checkpoint_offsets,
    const std::optional<torch::Tensor>& checkpoint_slots,
    const std::optional<torch::Tensor>& workspace,
    const std::optional<double>&        scale)
{
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.scalar_type() == at::kBFloat16,
                "q must be contiguous CUDA bfloat16");
    TORCH_CHECK(k.is_cuda() && k.is_contiguous() && k.scalar_type() == at::kBFloat16,
                "k must be contiguous CUDA bfloat16");
    TORCH_CHECK(v.is_cuda() && v.is_contiguous() && v.scalar_type() == at::kBFloat16,
                "v must be contiguous CUDA bfloat16");
    TORCH_CHECK(g.is_cuda() && g.is_contiguous() && g.scalar_type() == at::kFloat,
                "g must be contiguous CUDA float32");
    TORCH_CHECK(beta.is_cuda() && beta.is_contiguous() && beta.scalar_type() == at::kFloat,
                "beta must be contiguous CUDA float32");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
                "q, k, v must be 3D packed tensors [tokens, heads, 128]");

    const int64_t tokens = q.size(0);
    const int64_t h_qk   = q.size(1);
    const int64_t h_v    = v.size(1);
    TORCH_CHECK(tokens > 0, "ck_gdn_prefill_slot requires non-empty input (tokens > 0)");
    TORCH_CHECK(h_qk == 16 && h_v == 32 && q.size(2) == kHeadDim &&
                    k.size(0) == tokens && k.size(1) == h_qk && k.size(2) == kHeadDim &&
                    v.size(0) == tokens && v.size(2) == kHeadDim,
                "ck_gdn_prefill_slot currently supports packed BF16 h_qk=16, h_v=32, head_dim=128");
    TORCH_CHECK(g.dim() == 2 && beta.dim() == 2 &&
                    g.size(0) == tokens && g.size(1) == h_v &&
                    beta.size(0) == tokens && beta.size(1) == h_v,
                "g and beta must be 2D tensors with shape [tokens, h_v]");

    TORCH_CHECK(cu_seqlens.is_cuda() && cu_seqlens.is_contiguous() &&
                    cu_seqlens.scalar_type() == at::kLong && cu_seqlens.dim() == 1 &&
                    cu_seqlens.size(0) >= 2,
                "cu_seqlens must be contiguous CUDA int64 [batch + 1]");
    const int64_t batch = cu_seqlens.size(0) - 1;

    TORCH_CHECK(chunk_indices.is_cuda() && chunk_indices.is_contiguous() &&
                    chunk_indices.scalar_type() == at::kLong && chunk_indices.dim() == 2 &&
                    chunk_indices.size(1) == 2,
                "chunk_indices must be contiguous CUDA int64 [num_chunks, 2]");
    const int64_t num_chunks = chunk_indices.size(0);
    TORCH_CHECK(num_chunks > 0, "ck_gdn_prefill_slot requires num_chunks > 0");

    TORCH_CHECK(chunk_offsets.is_cuda() && chunk_offsets.is_contiguous() &&
                    chunk_offsets.scalar_type() == at::kLong && chunk_offsets.dim() == 1 &&
                    chunk_offsets.size(0) == batch + 1,
                "chunk_offsets must be contiguous CUDA int64 [batch + 1]");

    TORCH_CHECK(state_pool.is_cuda() && state_pool.scalar_type() == at::kFloat &&
                    state_pool.dim() == 4 && state_pool.size(1) == h_v &&
                    state_pool.size(2) == kHeadDim && state_pool.size(3) == kHeadDim &&
                    state_pool.stride(1) == kHeadDim * kHeadDim &&
                    state_pool.stride(2) == kHeadDim && state_pool.stride(3) == 1,
                "state_pool must be CUDA float32 [num_slots, 32, 128, 128] with contiguous inner dims");
    const int64_t pool_rows   = state_pool.size(0);
    const int64_t pool_stride = state_pool.stride(0);
    TORCH_CHECK(pool_rows >= 1 && pool_stride >= h_v * kHeadDim * kHeadDim,
                "invalid state_pool rows or stride");

    TORCH_CHECK(state_slots.is_cuda() && state_slots.is_contiguous() &&
                    state_slots.scalar_type() == at::kInt && state_slots.dim() == 1 &&
                    state_slots.size(0) >= batch,
                "state_slots must be contiguous CUDA int32 [batch]");
    TORCH_CHECK(has_history.is_cuda() && has_history.is_contiguous() &&
                    has_history.scalar_type() == at::kBool && has_history.dim() == 1 &&
                    has_history.size(0) >= batch,
                "has_history must be contiguous CUDA bool [batch]");

    const bool has_cp_off  = checkpoint_offsets.has_value() && checkpoint_offsets->defined();
    const bool has_cp_slot = checkpoint_slots.has_value() && checkpoint_slots->defined();
    const bool export_cp   = has_cp_off || has_cp_slot;
    TORCH_CHECK(has_cp_off == has_cp_slot,
                "checkpoint_offsets and checkpoint_slots must both be set or both be None");
    const int64_t* cp_off_ptr  = nullptr;
    const int64_t* cp_slot_ptr = nullptr;
    if(export_cp)
    {
        const auto& co = *checkpoint_offsets;
        const auto& cs = *checkpoint_slots;
        TORCH_CHECK(co.is_cuda() && co.is_contiguous() && co.scalar_type() == at::kLong &&
                        co.dim() == 1 && co.size(0) >= batch,
                    "checkpoint_offsets must be contiguous CUDA int64 [batch]");
        TORCH_CHECK(cs.is_cuda() && cs.is_contiguous() && cs.scalar_type() == at::kLong &&
                        cs.dim() == 1 && cs.size(0) >= batch,
                    "checkpoint_slots must be contiguous CUDA int64 [batch]");
        cp_off_ptr  = co.data_ptr<int64_t>();
        cp_slot_ptr = cs.data_ptr<int64_t>();
    }

    const SlotWsLayout ws_layout = compute_slot_ws_layout(tokens, num_chunks, h_v);
    torch::Tensor      ws_tensor;
    if(workspace.has_value() && workspace->defined())
    {
        TORCH_CHECK(workspace->is_cuda() && workspace->is_contiguous() &&
                        workspace->scalar_type() == at::kByte &&
                        workspace->numel() >= ws_layout.total,
                    "workspace must be contiguous CUDA uint8 with at least ",
                    ws_layout.total,
                    " bytes");
        ws_tensor = *workspace;
    }
    else
    {
        ws_tensor = torch::empty({ws_layout.total}, q.options().dtype(at::kByte));
    }

    torch::Tensor output = torch::empty({tokens, h_v, kHeadDim}, q.options());
    uint8_t*      base   = ws_tensor.data_ptr<uint8_t>();

    gdn_example::PrefillArguments args{};
    args.q             = q.data_ptr();
    args.k             = k.data_ptr();
    args.v             = v.data_ptr();
    args.g             = g.data_ptr<float>();
    args.beta          = beta.data_ptr<float>();
    args.cu_seqlens    = cu_seqlens.data_ptr<int64_t>();
    args.chunk_indices = chunk_indices.data_ptr<int64_t>();
    args.chunk_offsets = chunk_offsets.data_ptr<int64_t>();
    args.g_cum         = reinterpret_cast<float*>(base + ws_layout.g_cum_off);
    args.a             = reinterpret_cast<uint16_t*>(base + ws_layout.a_off);
    args.w             = reinterpret_cast<uint16_t*>(base + ws_layout.w_off);
    args.u             = reinterpret_cast<uint16_t*>(base + ws_layout.u_off);
    args.h             = reinterpret_cast<uint16_t*>(base + ws_layout.h_off);
    args.v_new         = reinterpret_cast<uint16_t*>(base + ws_layout.v_new_off);
    args.output        = reinterpret_cast<uint16_t*>(output.data_ptr());
    args.t             = static_cast<int>(tokens);
    args.h_qk          = static_cast<int>(h_qk);
    args.h_v           = static_cast<int>(h_v);
    args.head_dim      = static_cast<int>(kHeadDim);
    args.num_sequences = static_cast<int>(batch);
    args.num_chunks    = static_cast<int>(num_chunks);
    args.scale         = (scale.has_value() && *scale != 0.0)
                             ? static_cast<float>(*scale)
                             : (1.0f / std::sqrt(static_cast<float>(kHeadDim)));
    args.state_use_g   = true;
    args.is_varlen     = true;
    args.is_bf16       = true;

    SlotCheckpoint cp{has_history.data_ptr<bool>(),
                      cp_off_ptr,
                      cp_slot_ptr,
                      pool_stride,
                      static_cast<int>(pool_rows)};
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    if(export_cp)
    {
        launch_prefill_slot_impl<true>(
            args, state_pool.data_ptr<float>(), state_slots.data_ptr<int32_t>(), cp, stream);
    }
    else
    {
        launch_prefill_slot_impl<false>(
            args, state_pool.data_ptr<float>(), state_slots.data_ptr<int32_t>(), cp, stream);
    }
    return output;
}

}  // namespace ck_gdn
}  // namespace aiter
