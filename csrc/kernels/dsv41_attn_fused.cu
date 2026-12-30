#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int8_t quant_i8_fast(float x) {
    float q = rintf(x);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t)((int)q);
}

// ============================================================================
// 1. Ultra-fast in-place Q RoPE on q[M, H, 512] last 64 dims (cols 448..511)
// ============================================================================
template <typename PosT>
__global__ __launch_bounds__(256)
void fast_q_rope_inplace_kernel(
    uint16_t* __restrict__ q,          // [M, H, 512] bf16
    const float2* __restrict__ freqs,  // [max_pos, 32]
    const PosT* __restrict__ pos,      // [M]
    int M, int H
) {
    int head_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    int pair = threadIdx.x & 31;
    int tok = head_global / H;
    if (tok >= M) return;

    uint32_t* ptr = reinterpret_cast<uint32_t*>(q + (int64_t)head_global * 512 + 448 + pair * 2);
    uint32_t packed = *ptr;
    float x0 = bf16_to_f32((uint16_t)(packed & 0xFFFFu));
    float x1 = bf16_to_f32((uint16_t)(packed >> 16));

    int64_t p = (int64_t)pos[tok];
    float2 f = freqs[p * 32 + pair];
    uint16_t y0 = f32_to_bf16(x0 * f.x - x1 * f.y);
    uint16_t y1 = f32_to_bf16(x1 * f.x + x0 * f.y);
    *ptr = ((uint32_t)y1 << 16) | (uint32_t)y0;
}

// ============================================================================
// 2. Ultra-fast vectorized wqkv_a split-K reduce + q_norm + per-token INT8 quant + kv split
// ============================================================================
template <int SK>
__global__ __launch_bounds__(320)
void fast_wqkv_reduce_qnorm_quant_kernel(
    const int32_t* __restrict__ partials, // [SK, M, 1792]
    const float* __restrict__ xs,         // [M]
    const float* __restrict__ ws,         // [1792]
    const uint16_t* __restrict__ q_norm_w,// [1280] bf16
    float eps,
    uint16_t* __restrict__ q_lora_bf16,   // [M, 1280]
    int8_t* __restrict__ q_i8,            // [M, 1280]
    float* __restrict__ q_scale,          // [M]
    uint16_t* __restrict__ kv_bf16,       // [M, 512]
    int M
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..319
    const int lane = tid & 63;
    const int wave = tid >> 6; // 0..4
    const float sx = xs[row];
    const int N = 1792;
    const int col4 = tid * 4;

    int4 sum4 = {0, 0, 0, 0};
    #pragma unroll
    for (int k = 0; k < SK; ++k) {
        int4 p = *reinterpret_cast<const int4*>(partials + ((int64_t)k * M + row) * N + col4);
        sum4.x += p.x; sum4.y += p.y; sum4.z += p.z; sum4.w += p.w;
    }
    float4 sw4 = *reinterpret_cast<const float4*>(ws + col4);
    float v0 = bf16_to_f32(f32_to_bf16((float)sum4.x * sx * sw4.x));
    float v1 = bf16_to_f32(f32_to_bf16((float)sum4.y * sx * sw4.y));
    float v2 = bf16_to_f32(f32_to_bf16((float)sum4.z * sx * sw4.z));
    float v3 = bf16_to_f32(f32_to_bf16((float)sum4.w * sx * sw4.w));

    if (tid < 128) {
        int kcol4 = 1280 + tid * 4;
        int4 ksum = {0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < SK; ++k) {
            int4 p = *reinterpret_cast<const int4*>(partials + ((int64_t)k * M + row) * N + kcol4);
            ksum.x += p.x; ksum.y += p.y; ksum.z += p.z; ksum.w += p.w;
        }
        float4 ksw = *reinterpret_cast<const float4*>(ws + kcol4);
        uint16_t kout[4] = {
            f32_to_bf16((float)ksum.x * sx * ksw.x),
            f32_to_bf16((float)ksum.y * sx * ksw.y),
            f32_to_bf16((float)ksum.z * sx * ksw.z),
            f32_to_bf16((float)ksum.w * sx * ksw.w)
        };
        *reinterpret_cast<uint64_t*>(kv_bf16 + (int64_t)row * 512 + tid * 4) = *reinterpret_cast<uint64_t*>(kout);
    }

    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 64);
    __shared__ float smem[5];
    if (lane == 0) smem[wave] = sq;
    __syncthreads();
    float total_sq = smem[0] + smem[1] + smem[2] + smem[3] + smem[4];
    float inv_rms = rsqrtf(total_sq * (1.0f / 1280.0f) + eps);

    uint64_t nw_raw = *reinterpret_cast<const uint64_t*>(q_norm_w + col4);
    uint16_t nw[4];
    memcpy(nw, &nw_raw, 8);
    float n0 = v0 * inv_rms * bf16_to_f32(nw[0]);
    float n1 = v1 * inv_rms * bf16_to_f32(nw[1]);
    float n2 = v2 * inv_rms * bf16_to_f32(nw[2]);
    float n3 = v3 * inv_rms * bf16_to_f32(nw[3]);
    uint16_t qout[4] = {f32_to_bf16(n0), f32_to_bf16(n1), f32_to_bf16(n2), f32_to_bf16(n3)};
    *reinterpret_cast<uint64_t*>(q_lora_bf16 + (int64_t)row * 1280 + col4) = *reinterpret_cast<uint64_t*>(qout);

    n0 = bf16_to_f32(qout[0]);
    n1 = bf16_to_f32(qout[1]);
    n2 = bf16_to_f32(qout[2]);
    n3 = bf16_to_f32(qout[3]);
    float amax = fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3)));
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    __syncthreads();
    if (lane == 0) smem[wave] = amax;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3])), fmaxf(smem[4], 1e-10f));
    float inv_s = 127.0f / row_amax;
    if (tid == 0) q_scale[row] = row_amax * (1.0f / 127.0f);

    int8_t qi[4] = {
        quant_i8_fast(n0 * inv_s),
        quant_i8_fast(n1 * inv_s),
        quant_i8_fast(n2 * inv_s),
        quant_i8_fast(n3 * inv_s)
    };
    *reinterpret_cast<int32_t*>(q_i8 + (int64_t)row * 1280 + col4) = *reinterpret_cast<int32_t*>(qi);
}

// ============================================================================
// 3. Wave-specialized ZERO-DIVERGENCE Inverse RoPE + Per-Group INT8 Quant
//    Block: 512 threads (8 waves), Grid: (M, 8 groups)
//    Each group = 8 heads x 512 dims = 4096 bf16s:
//      - Waves 0..6 (448 threads): 448 * 8 = 3584 nope dims (8 heads x 448 dims)
//        Mapping: linear_nope_idx = tid (0..447) -> h = tid / 56, c = (tid % 56) * 8 (0..440)
//      - Wave 7 (64 threads): 64 * 8 = 512 rope dims (8 heads x 64 dims)
//        Mapping: lane = 0..63 -> h = lane >> 3 (0..7), c = 448 + (lane & 7) * 8
//    ZERO branch divergence! Every wave executes 100% uniform instructions!
// ============================================================================
template <typename PosT>
__global__ __launch_bounds__(512)
void fast_inv_rope_quant_v4_kernel(
    const uint32_t* __restrict__ o_u32,   // [M, 8, 4096] bf16 as uint32
    const float2* __restrict__ freqs,     // [max_pos, 32]
    const PosT* __restrict__ pos,         // [M]
    int8_t* __restrict__ q_out,           // [M, 8, out_pitch] int8
    float* __restrict__ scales_out,       // [M, 8] fp32
    int M, int out_pitch
) {
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 63;
    const int wave = tid >> 6;   // 0..7
    const int64_t src_base = ((int64_t)row * 8 + grp) * 2048;

    int elem_base;
    float v[8];
    if (wave < 7) {
        int h = tid / 56;
        int c = (tid - h * 56) * 8;
        elem_base = h * 512 + c;
        uint4 raw = *reinterpret_cast<const uint4*>(o_u32 + src_base + (elem_base >> 1));
        uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[2 * k]     = bf16_to_f32((uint16_t)(u[k] & 0xFFFFu));
            v[2 * k + 1] = bf16_to_f32((uint16_t)(u[k] >> 16));
        }
    } else {
        int h = lane >> 3;
        int local_c = (lane & 7) * 8;
        elem_base = h * 512 + 448 + local_c;
        uint4 raw = *reinterpret_cast<const uint4*>(o_u32 + src_base + (elem_base >> 1));
        uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        int64_t p = (int64_t)pos[row];
        int pair_base = local_c >> 1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float x0 = bf16_to_f32((uint16_t)(u[k] & 0xFFFFu));
            float x1 = bf16_to_f32((uint16_t)(u[k] >> 16));
            float2 f = freqs[p * 32 + pair_base + k];
            v[2 * k]     = x0 * f.x + x1 * f.y;
            v[2 * k + 1] = x1 * f.x - x0 * f.y;
        }
    }

    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = amax;
    __syncthreads();
    float g0 = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    float g1 = fmaxf(fmaxf(smem[4], smem[5]), fmaxf(smem[6], smem[7]));
    float row_amax = fmaxf(fmaxf(g0, g1), 1e-10f);
    float inv_s = 127.0f / row_amax;
    if (tid == 0) scales_out[row * 8 + grp] = row_amax * (1.0f / 127.0f);

    int8_t qb[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) qb[k] = quant_i8_fast(v[k] * inv_s);
    int2 packed;
    memcpy(&packed, qb, 8);
    *reinterpret_cast<int2*>(q_out + ((int64_t)row * 8 + grp) * out_pitch + elem_base) = packed;
}

// ============================================================================
// 4. Ultra-fast wo_a int32 -> per-token INT8 quant (8192 cols, 256 threads = 8 int4s/thread, 2x occupancy!)
// ============================================================================
__global__ __launch_bounds__(256)
void fast_woa_scale_quant_8192_v2_kernel(
    const int32_t* __restrict__ raw,      // [M, 8, 1024] int32
    const float* __restrict__ xs,         // [M, 8] fp32
    const float* __restrict__ ws,         // [8192] fp32
    int8_t* __restrict__ q_out,           // [M, 8192] int8
    float* __restrict__ scale_out,        // [M] fp32
    int M
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 63;
    const int wave = tid >> 6;   // 0..3
    const int64_t base = (int64_t)row * 8192;

    // Preload 8 group scales into registers
    float sx_g[8];
    #pragma unroll
    for (int g = 0; g < 8; ++g) sx_g[g] = xs[row * 8 + g];

    // Each thread handles 1 int4 (4 elems) from EACH of the 8 groups!
    // col = g * 1024 + tid * 4  (100% coalesced across 64 lanes!)
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int col = g * 1024 + tid * 4;
        float sx = sx_g[g];
        int4 r4 = *reinterpret_cast<const int4*>(raw + base + col);
        float4 sw4 = *reinterpret_cast<const float4*>(ws + col);
        float y0 = (float)r4.x * sx * sw4.x;
        float y1 = (float)r4.y * sx * sw4.y;
        float y2 = (float)r4.z * sx * sw4.z;
        float y3 = (float)r4.w * sx * sw4.w;
        v[g*4+0] = y0; v[g*4+1] = y1; v[g*4+2] = y2; v[g*4+3] = y3;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    }

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
    __shared__ float smem[4];
    if (lane == 0) smem[wave] = amax;
    __syncthreads();
    float row_amax = fmaxf(fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3])), 1e-10f);
    float inv_s = 127.0f / row_amax;
    if (tid == 0) scale_out[row] = row_amax * (1.0f / 127.0f);

    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        int col = g * 1024 + tid * 4;
        int8_t qb[4] = {
            quant_i8_fast(v[g*4+0] * inv_s),
            quant_i8_fast(v[g*4+1] * inv_s),
            quant_i8_fast(v[g*4+2] * inv_s),
            quant_i8_fast(v[g*4+3] * inv_s)
        };
        *reinterpret_cast<int32_t*>(q_out + base + col) = *reinterpret_cast<int32_t*>(qb);
    }
}

void fast_q_rope_inplace(torch::Tensor q, torch::Tensor freqs, torch::Tensor pos) {
    int M = (int)q.size(0);
    int H = (int)q.size(1);
    if (M == 0) return;
    hipStream_t stream = at::hip::getCurrentHIPStream();
    int blocks = (M * H + 7) / 8;
    if (pos.scalar_type() == torch::kInt64) {
        hipLaunchKernelGGL((fast_q_rope_inplace_kernel<int64_t>), dim3(blocks), dim3(256), 0, stream,
            reinterpret_cast<uint16_t*>(q.data_ptr()),
            reinterpret_cast<const float2*>(freqs.data_ptr()), pos.data_ptr<int64_t>(), M, H);
    } else {
        hipLaunchKernelGGL((fast_q_rope_inplace_kernel<int32_t>), dim3(blocks), dim3(256), 0, stream,
            reinterpret_cast<uint16_t*>(q.data_ptr()),
            reinterpret_cast<const float2*>(freqs.data_ptr()), pos.data_ptr<int32_t>(), M, H);
    }
}

std::vector<torch::Tensor> fast_wqkv_reduce_qnorm_quant(
    torch::Tensor partials, torch::Tensor xs, torch::Tensor ws, torch::Tensor q_norm_w, double eps
) {
    int SK = (int)partials.size(0);
    int M = (int)partials.size(1);
    auto q_lora = torch::empty({M, 1280}, partials.options().dtype(torch::kBFloat16));
    auto q_i8 = torch::empty({M, 1280}, partials.options().dtype(torch::kInt8));
    auto q_scale = torch::empty({M, 1}, partials.options().dtype(torch::kFloat32));
    auto kv = torch::empty({M, 512}, partials.options().dtype(torch::kBFloat16));
    if (M == 0) return {q_lora, q_i8, q_scale, kv};
    hipStream_t stream = at::hip::getCurrentHIPStream();
    if (SK == 4) {
        hipLaunchKernelGGL((fast_wqkv_reduce_qnorm_quant_kernel<4>), dim3(M), dim3(320), 0, stream,
            partials.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(q_norm_w.data_ptr()), (float)eps,
            reinterpret_cast<uint16_t*>(q_lora.data_ptr()), q_i8.data_ptr<int8_t>(),
            q_scale.data_ptr<float>(), reinterpret_cast<uint16_t*>(kv.data_ptr()), M);
    } else if (SK == 5) {
        hipLaunchKernelGGL((fast_wqkv_reduce_qnorm_quant_kernel<5>), dim3(M), dim3(320), 0, stream,
            partials.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(q_norm_w.data_ptr()), (float)eps,
            reinterpret_cast<uint16_t*>(q_lora.data_ptr()), q_i8.data_ptr<int8_t>(),
            q_scale.data_ptr<float>(), reinterpret_cast<uint16_t*>(kv.data_ptr()), M);
    } else {
        TORCH_CHECK(false, "Unsupported SK");
    }
    return {q_lora, q_i8, q_scale, kv};
}

std::vector<torch::Tensor> fast_inv_rope_quant(
    torch::Tensor o, torch::Tensor freqs, torch::Tensor pos, int out_pitch
) {
    int M = (int)o.size(0);
    auto q_storage = torch::empty({M, 8, out_pitch}, o.options().dtype(torch::kInt8));
    auto scales = torch::empty({M, 8, 1}, o.options().dtype(torch::kFloat32));
    if (M == 0) return {q_storage.narrow(2, 0, 4096), scales};
    hipStream_t stream = at::hip::getCurrentHIPStream();
    if (pos.scalar_type() == torch::kInt64) {
        hipLaunchKernelGGL((fast_inv_rope_quant_v4_kernel<int64_t>), dim3(M, 8), dim3(512), 0, stream,
            reinterpret_cast<const uint32_t*>(o.data_ptr()),
            reinterpret_cast<const float2*>(freqs.data_ptr()), pos.data_ptr<int64_t>(),
            q_storage.data_ptr<int8_t>(), scales.data_ptr<float>(), M, out_pitch);
    } else {
        hipLaunchKernelGGL((fast_inv_rope_quant_v4_kernel<int32_t>), dim3(M, 8), dim3(512), 0, stream,
            reinterpret_cast<const uint32_t*>(o.data_ptr()),
            reinterpret_cast<const float2*>(freqs.data_ptr()), pos.data_ptr<int32_t>(),
            q_storage.data_ptr<int8_t>(), scales.data_ptr<float>(), M, out_pitch);
    }
    return {q_storage.narrow(2, 0, 4096), scales};
}

std::vector<torch::Tensor> fast_woa_scale_quant_8192(
    torch::Tensor raw, torch::Tensor xs, torch::Tensor ws
) {
    int M = (int)raw.size(0);
    auto q_out = torch::empty({M, 8192}, raw.options().dtype(torch::kInt8));
    auto scale_out = torch::empty({M, 1}, raw.options().dtype(torch::kFloat32));
    if (M == 0) return {q_out, scale_out};
    hipStream_t stream = at::hip::getCurrentHIPStream();
    hipLaunchKernelGGL(fast_woa_scale_quant_8192_v2_kernel, dim3(M), dim3(256), 0, stream,
        raw.data_ptr<int32_t>(), xs.data_ptr<float>(), ws.data_ptr<float>(),
        q_out.data_ptr<int8_t>(), scale_out.data_ptr<float>(), M);
    return {q_out, scale_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_q_rope_inplace", &fast_q_rope_inplace);
    m.def("fast_wqkv_reduce_qnorm_quant", &fast_wqkv_reduce_qnorm_quant);
    m.def("fast_inv_rope_quant", &fast_inv_rope_quant);
    m.def("fast_woa_scale_quant_8192", &fast_woa_scale_quant_8192);
}
