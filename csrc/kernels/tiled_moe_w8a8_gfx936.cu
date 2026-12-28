// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <climits>
#include <cstring>
#include <vector>

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

// The wave64 layouts and matrix instructions in this backend target gfx936.
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx936__)
namespace aiter {

static void check_device(const torch::Tensor& first, std::initializer_list<torch::Tensor> rest) {
    TORCH_CHECK(first.is_cuda(), "expected a GPU tensor");
    for (const auto& tensor : rest)
        TORCH_CHECK(tensor.device() == first.device(), "all tensors must be on the same GPU");
    const char* arch = at::cuda::getDeviceProperties(first.get_device())->gcnArchName;
    TORCH_CHECK(std::strncmp(arch, "gfx936", 6) == 0 && (arch[6] == ':' || arch[6] == 0),
                "this kernel is specialized for gfx936");
}

static void check_tile_range(
    const torch::Tensor& Experts,
    const torch::Tensor& Starts,
    const torch::Tensor& Ends,
    int64_t tile_base,
    int64_t active
) {
    TORCH_CHECK(tile_base >= 0 && active >= 0 && active <= INT_MAX / 64 && tile_base <= INT_MAX - active &&
                Experts.dim() == 1 && Experts.is_contiguous() && Starts.is_contiguous() && Ends.is_contiguous() &&
                Experts.numel() >= tile_base + active && Starts.numel() >= tile_base + active &&
                Ends.numel() >= tile_base + active, "invalid routing tile range");
}

static int64_t check_weight_experts(
    const torch::Tensor& W, int64_t d0, int64_t d1, const char* msg, bool preshuffled = false
) {
    if (preshuffled) {
        if (W.dim() == 7) {
            TORCH_CHECK(W.size(1) == d1 / 32 && W.size(2) == d0 / 32 &&
                        W.size(3) == 4 && W.size(4) == 16 && W.size(5) == 2 && W.size(6) == 8, msg);
            return W.size(0);
        }
        if (W.dim() == 5) {
            TORCH_CHECK(W.size(1) == d1 / 32 && W.size(2) == d0 / 32 && W.size(3) == 64 && W.size(4) == 16, msg);
            return W.size(0);
        }
        if (W.dim() == 3) {
            TORCH_CHECK(W.size(1) == d0 && W.size(2) == d1, msg);
            return W.size(0);
        }
        TORCH_CHECK(W.numel() % (d0 * d1) == 0, msg);
        return W.numel() / (d0 * d1);
    }
    if (W.dim() == 3) {
        TORCH_CHECK(W.size(1) == d0 && W.size(2) == d1, msg);
        return W.size(0);
    }
    TORCH_CHECK(W.numel() % (d0 * d1) == 0, msg);
    return W.numel() / (d0 * d1);
}


typedef int32_t i32x4 __attribute__((ext_vector_type(4)));
typedef int32_t i32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t v4u32 __attribute__((ext_vector_type(4)));
typedef uint32_t v2u32 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

#define LDS_PTR(p) ((int __attribute__((address_space(3)))*)(p))

static __device__ __forceinline__ float bf16_low_to_f32(uint32_t w) {
    return __uint_as_float(w << 16);
}

static __device__ __forceinline__ float bf16_high_to_f32(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

static __device__ __forceinline__ uint32_t pack4_i8(float v0, float v1, float v2, float v3, float factor) {
    int32_t q0 = (int32_t)fminf(fmaxf(nearbyintf(v0 * factor), -127.0f), 127.0f);
    int32_t q1 = (int32_t)fminf(fmaxf(nearbyintf(v1 * factor), -127.0f), 127.0f);
    int32_t q2 = (int32_t)fminf(fmaxf(nearbyintf(v2 * factor), -127.0f), 127.0f);
    int32_t q3 = (int32_t)fminf(fmaxf(nearbyintf(v3 * factor), -127.0f), 127.0f);
    uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q0;
    uint32_t b1 = (uint32_t)(uint8_t)(int8_t)q1;
    uint32_t b2 = (uint32_t)(uint8_t)(int8_t)q2;
    uint32_t b3 = (uint32_t)(uint8_t)(int8_t)q3;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <int D, int NUM_WAVES, int PACK_K = 0>
__global__ void __launch_bounds__(NUM_WAVES * 64)
quantize_dynamic_down_tiles_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ Scale,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    const float* __restrict__ Inverse,
    int tile_base,
    int BM
) {
    static_assert(D % 256 == 0, "D must be a multiple of 256");
    constexpr int ELEMS = (D % 512 == 0) ? 8 : 4;
    constexpr int STEP = 64 * ELEMS;
    constexpr int C_ITERS = D / STEP;
    static_assert(PACK_K == 0 || ((PACK_K % ELEMS == 0) && (D % PACK_K == 0)),
                  "PACK_K must divide D and be a multiple of per-lane elements");

    const int tile = blockIdx.x;
    const int expert = Experts[tile_base + tile];
    if (expert < 0) return;
    const int valid_total = Ends[tile_base + tile] - Starts[tile_base + tile];
    const int n_rows = valid_total < BM ? valid_total : BM;
    if (n_rows <= 0) return;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 6;
    const int lane = tid & 63;
    if (wave_id >= n_rows) return;

    const float* __restrict__ inv_ptr = Inverse + (int64_t)expert * D;
    float inv[C_ITERS][ELEMS];
    #pragma unroll
    for (int c = 0; c < C_ITERS; ++c) {
        const float4* __restrict__ ip = reinterpret_cast<const float4*>(inv_ptr + c * STEP + lane * ELEMS);
        float4 a = ip[0];
        inv[c][0] = a.x; inv[c][1] = a.y; inv[c][2] = a.z; inv[c][3] = a.w;
        if constexpr (ELEMS == 8) {
            float4 b = ip[1];
            inv[c][4] = b.x; inv[c][5] = b.y; inv[c][6] = b.z; inv[c][7] = b.w;
        }
    }

    const int64_t tile_q_base = (int64_t)tile * BM * D;
    for (int r = wave_id; r < n_rows; r += NUM_WAVES) {
        const int64_t row_off = ((int64_t)tile * BM + r) * D;
        const uint16_t* __restrict__ x_row = X + row_off;
        int8_t* __restrict__ q_row = Q + row_off;

        float z[C_ITERS][ELEMS];
        float local_max;
        #pragma unroll
        for (int c = 0; c < C_ITERS; ++c) {
            int col = c * STEP + lane * ELEMS;
            if constexpr (ELEMS == 8) {
            v4u32 v = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(x_row + col));
            z[c][0] = bf16_low_to_f32(v[0]) * inv[c][0];
            z[c][1] = bf16_high_to_f32(v[0]) * inv[c][1];
            z[c][2] = bf16_low_to_f32(v[1]) * inv[c][2];
            z[c][3] = bf16_high_to_f32(v[1]) * inv[c][3];
            z[c][4] = bf16_low_to_f32(v[2]) * inv[c][4];
            z[c][5] = bf16_high_to_f32(v[2]) * inv[c][5];
            z[c][6] = bf16_low_to_f32(v[3]) * inv[c][6];
            z[c][7] = bf16_high_to_f32(v[3]) * inv[c][7];
            float m0 = fmaxf(fabsf(z[c][0]), fabsf(z[c][1]));
            float m1 = fmaxf(fabsf(z[c][2]), fabsf(z[c][3]));
            float m2 = fmaxf(fabsf(z[c][4]), fabsf(z[c][5]));
            float m3 = fmaxf(fabsf(z[c][6]), fabsf(z[c][7]));
            float mc = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            local_max = (c == 0) ? mc : fmaxf(local_max, mc);
            } else {
                v2u32 v = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(x_row + col));
                z[c][0] = bf16_low_to_f32(v[0]) * inv[c][0];
                z[c][1] = bf16_high_to_f32(v[0]) * inv[c][1];
                z[c][2] = bf16_low_to_f32(v[1]) * inv[c][2];
                z[c][3] = bf16_high_to_f32(v[1]) * inv[c][3];
                float mc = fmaxf(fmaxf(fabsf(z[c][0]), fabsf(z[c][1])), fmaxf(fabsf(z[c][2]), fabsf(z[c][3])));
                local_max = (c == 0) ? mc : fmaxf(local_max, mc);
            }
        }

        #pragma unroll
        for (int offset = 32; offset >= 1; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor(local_max, offset));
        }

        double denom = (local_max > 0.0f) ? (double)local_max : 1.0;
        float factor = (local_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        float scale = (float)((double)local_max / 127.0);
        if (lane == 0) {
            Scale[(int64_t)tile * BM + r] = scale;
        }

        #pragma unroll
        for (int c = 0; c < C_ITERS; ++c) {
            int col = c * STEP + lane * ELEMS;
            if constexpr (ELEMS == 8) {
            v2u32 out_val = {
                pack4_i8(z[c][0], z[c][1], z[c][2], z[c][3], factor),
                pack4_i8(z[c][4], z[c][5], z[c][6], z[c][7], factor)
            };
            if constexpr (PACK_K > 0) {
                const int64_t q_off =
                    tile_q_base + (int64_t)(col / PACK_K) * BM * PACK_K + (int64_t)r * PACK_K + (col % PACK_K);
                __builtin_nontemporal_store(out_val, reinterpret_cast<v2u32*>(Q + q_off));
            } else {
                __builtin_nontemporal_store(out_val, reinterpret_cast<v2u32*>(q_row + col));
            }
            } else {
                uint32_t out_val = pack4_i8(z[c][0], z[c][1], z[c][2], z[c][3], factor);
                if constexpr (PACK_K > 0) {
                    const int64_t q_off =
                        tile_q_base + (int64_t)(col / PACK_K) * BM * PACK_K + (int64_t)r * PACK_K + (col % PACK_K);
                    __builtin_nontemporal_store(out_val, reinterpret_cast<uint32_t*>(Q + q_off));
                } else {
                    __builtin_nontemporal_store(out_val, reinterpret_cast<uint32_t*>(q_row + col));
                }
            }
        }
    }
}

static __device__ __forceinline__ uint32_t pack4_i8_pk(f32x2 v01, f32x2 v23, f32x2 fac2) {
    f32x2 s01 = v01 * fac2;
    f32x2 s23 = v23 * fac2;
    int32_t q0 = (int32_t)__builtin_amdgcn_fmed3f(nearbyintf(s01[0]), -127.0f, 127.0f);
    int32_t q1 = (int32_t)__builtin_amdgcn_fmed3f(nearbyintf(s01[1]), -127.0f, 127.0f);
    int32_t q2 = (int32_t)__builtin_amdgcn_fmed3f(nearbyintf(s23[0]), -127.0f, 127.0f);
    int32_t q3 = (int32_t)__builtin_amdgcn_fmed3f(nearbyintf(s23[1]), -127.0f, 127.0f);
    return ((uint32_t)(uint8_t)(int8_t)q0) |
           (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
           (((uint32_t)(uint8_t)(int8_t)q2) << 16) |
           (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

// Cold-path exact IEEE-754 RN reciprocal when d > 0x7e800000 (subnormal result or +inf).
// Kept __noinline__ so hot epilogue loops stay compact and free of inline-asm VGPR bloat.
static __device__ __noinline__ float rcp_rare_scalar(float d) {
    if (d == __uint_as_float(0x7f800000u)) return 0.0f;
    float t0 = d * __uint_as_float(0x3e800000u);
    float rs;
    __asm__ volatile("s_nop 0\n\tv_rcp_f32 %0, %1" : "=v"(rs) : "v"(t0));
    float t1 = fmaf(-t0, rs, 1.0f);
    rs = fmaf(t1, rs, rs);
    t1 = fmaf(-t0, rs, 1.0f);
    uint32_t rsu = __float_as_uint(rs);
    uint32_t mant = (rsu & 0x7fffffu) | 0x800000u;
    uint32_t exp_u = (rsu >> 23) & 255u;
    int32_t sh = max(0, 3 - (int32_t)exp_u);
    uint32_t q = mant >> sh;
    uint32_t mask = (1u << sh) - 1u;
    uint32_t rem = mant & mask;
    uint32_t half = 1u << max(0, sh - 1);
    uint32_t inc = 0u;
    if (rem > half) inc = 1u;
    else if (rem == half) {
        if (t1 > 0.0f) inc = 1u;
        else if (t1 == 0.0f) inc = q & 1u;
    }
    return __uint_as_float(q + inc);
}

static __device__ __forceinline__ f32x2 pk_fma(f32x2 a, f32x2 b, f32x2 c) {
    f32x2 r;
    __asm__("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

static __device__ __forceinline__ f32x2 pk_add(f32x2 a, f32x2 b) {
    f32x2 r;
    __asm__("v_pk_add_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

static __device__ __forceinline__ uint32_t pack_bf16_pair_fast(float a, float b) {
    uint32_t ba = __float_as_uint(a), bb = __float_as_uint(b);
    uint32_t ra = ba + 0x7fffu + ((ba >> 16) & 1u);
    uint32_t rb = bb + 0x7fffu + ((bb >> 16) & 1u);
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}

static __device__ __forceinline__ uint32_t pack_bf16_pair_perm(float a, float b) {
    uint32_t ba = __float_as_uint(a), bb = __float_as_uint(b);
    uint32_t ra = (a == a) ? (ba + 0x7fffu + ((ba >> 16) & 1u)) : 0x7fff0000u;
    uint32_t rb = (b == b) ? (bb + 0x7fffu + ((bb >> 16) & 1u)) : 0x7fff0000u;
    return __builtin_amdgcn_perm(rb, ra, 0x07060302u);
}

// Bit-exact SwiGLU7 (clamp g <= 7, clamp u in [-7, 7] + 1, exact IEEE RN sigmoid) for 4 elements.
static __device__ __forceinline__ v2u32 swiglu7_4_opt(
    i32x4 ga, i32x4 ua, f32x2 sx2,
    f32x2 gs0, f32x2 gs1, f32x2 us0, f32x2 us1)
{
    const float c17 = __uint_as_float(0x3fd9db23u);
    const float l2e = __uint_as_float(0x3fb8aa3bu);
    const f32x2 c17_2 = {c17, c17}, ml2e_2 = {-l2e, -l2e}, one_2 = {1.0f, 1.0f};
    f32x2 gf0 = {(float)ga[0], (float)ga[1]};
    f32x2 gf1 = {(float)ga[2], (float)ga[3]};
    f32x2 uf0 = {(float)ua[0], (float)ua[1]};
    f32x2 uf1 = {(float)ua[2], (float)ua[3]};
    gf0 = (gf0 * sx2) * gs0;
    gf1 = (gf1 * sx2) * gs1;
    uf0 = (uf0 * sx2) * us0;
    uf1 = (uf1 * sx2) * us1;
    f32x2 g01 = {fminf(gf0[0], 7.0f), fminf(gf0[1], 7.0f)};
    f32x2 g23 = {fminf(gf1[0], 7.0f), fminf(gf1[1], 7.0f)};
    f32x2 m01 = {-__builtin_amdgcn_fmed3f(-uf0[0], -7.0f, 7.0f), -__builtin_amdgcn_fmed3f(-uf0[1], -7.0f, 7.0f)};
    f32x2 m23 = {-__builtin_amdgcn_fmed3f(-uf1[0], -7.0f, 7.0f), -__builtin_amdgcn_fmed3f(-uf1[1], -7.0f, 7.0f)};
    f32x2 u01 = pk_add(one_2, m01);
    f32x2 u23 = pk_add(one_2, m23);
    f32x2 xe01 = (g01 * c17_2) * ml2e_2;
    f32x2 xe23 = (g23 * c17_2) * ml2e_2;
    f32x2 d01 = pk_add(one_2, f32x2{__builtin_amdgcn_exp2f(xe01[0]), __builtin_amdgcn_exp2f(xe01[1])});
    f32x2 d23 = pk_add(one_2, f32x2{__builtin_amdgcn_exp2f(xe23[0]), __builtin_amdgcn_exp2f(xe23[1])});
    f32x2 r01 = {__builtin_amdgcn_rcpf(d01[0]), __builtin_amdgcn_rcpf(d01[1])};
    f32x2 r23 = {__builtin_amdgcn_rcpf(d23[0]), __builtin_amdgcn_rcpf(d23[1])};
    f32x2 rem01 = pk_fma(-d01, r01, one_2);
    f32x2 rem23 = pk_fma(-d23, r23, one_2);
    r01 = pk_fma(rem01, r01, r01);
    r23 = pk_fma(rem23, r23, r23);
    float dmax = fmaxf(fmaxf(d01[0], d01[1]), fmaxf(d23[0], d23[1]));
    if (__builtin_expect(dmax > __uint_as_float(0x7e800000u), 0)) {
        if (d01[0] > __uint_as_float(0x7e800000u)) r01[0] = rcp_rare_scalar(d01[0]);
        if (d01[1] > __uint_as_float(0x7e800000u)) r01[1] = rcp_rare_scalar(d01[1]);
        if (d23[0] > __uint_as_float(0x7e800000u)) r23[0] = rcp_rare_scalar(d23[0]);
        if (d23[1] > __uint_as_float(0x7e800000u)) r23[1] = rcp_rare_scalar(d23[1]);
    }
    f32x2 out01 = (g01 * r01) * u01;
    f32x2 out23 = (g23 * r23) * u23;
    return {pack_bf16_pair_fast(out01[0], out01[1]), pack_bf16_pair_fast(out23[0], out23[1])};
}

// Bank-conflict-free LDS swizzles for 64x64 INT8 A, 64x256 INT8 B, and 32x64 BF16 epilogue.
static __device__ __forceinline__ int idx_qx64_st(int r, int c) {
    return (r << 3) | (c ^ ((r >> 1) & 7));
}
static __device__ __forceinline__ int idx_w256_u4(int r, int c_u4) {
    return (r << 4) | (c_u4 ^ ((r & 7) << 1));
}
static __device__ __forceinline__ int idx_sout256_u2(int r32, int slot16) {
    return (r32 << 4) | (slot16 ^ ((r32 & 7) << 1) ^ ((r32 >> 3) & 1));
}

template <int DH, int DE, bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 3)
gate_up_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU,
    const float* __restrict__ WUS,
    uint16_t* __restrict__ Hidden,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert(DH % 64 == 0 && DE % 256 == 0, "gate_up_kernel requires DH % 64 == 0 and DE % 256 == 0");
    constexpr int BM = 64, BN = 256, GROUP_M = 16;
    constexpr int K_STEPS = DH / 64, N_TILES = DE / 256;
    constexpr int QX_STRIDE_U4 = DH / 16, W_STRIDE_U4 = DE / 16, HID_STRIDE_U4 = DE / 8;
    const int local_tile = blockIdx.y * GROUP_M + (blockIdx.x & (GROUP_M - 1));
    const int col_tile = blockIdx.x >> 4;
    if (local_tile >= active_tiles || col_tile >= N_TILES) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    __shared__ struct {
        v2u32 s_QX[512];
        union {
            v4u32 s_W[1024];
            v2u32 s_out[4][512];
        };
    } smem;

    const int qx_r = tid >> 2, qx_cu4 = tid & 3;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QX + (int64_t)local_tile * BM * DH) + (int64_t)qx_r * QX_STRIDE_U4 + qx_cu4;
    const int64_t w_exp_off = (int64_t)expert * DH * DE + (int64_t)col_tile * BN;
    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const v4u32* __restrict__ wg_u4 = reinterpret_cast<const v4u32*>(WG + w_exp_off) + w_cu4;
    const v4u32* __restrict__ wu_u4 = reinterpret_cast<const v4u32*>(WU + w_exp_off) + w_cu4;

    i32x4 gate_acc[4][4], up_acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gate_acc[mi][ni] = {0, 0, 0, 0};
            up_acc[mi][ni] = {0, 0, 0, 0};
        }
    }

    const int lane_m = lane & 15, lane_kg = lane >> 4, ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_id * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_id * 2 + 1) * 2 + ds_half);
    uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 0 + lane_kg)]);
    uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 4 + lane_kg)]);

    v4u32 pq = qx_u4[0];
    v4u32 pg[4], pu[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) pg[p] = wg_u4[(int64_t)(w_r0 + p * 16) * W_STRIDE_U4];

    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 0)] = {pq[0], pq[1]};
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 1)] = {pq[2], pq[3]};
        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pg[p];
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) pu[p] = wu_u4[(int64_t)(k_step * 64 + w_r0 + p * 16) * W_STRIDE_U4];

        #if defined(__gfx936__)
        i32x4 ab0, cd0, ab1, cd1;
        __asm__ volatile(
            "ds_read2st64_b64 %[ab0], %[p0] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd0], %[p0] offset0:4 offset1:6\n\t"
            "ds_read2st64_b64 %[ab1], %[p1] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd1], %[p1] offset0:4 offset1:6\n\t"
            : [ab0] "=&v"(ab0), [cd0] "=&v"(cd0), [ab1] "=&v"(ab1), [cd1] "=&v"(cd1)
            : [p0] "v"(qx_p0), [p1] "v"(qx_p1)
        );
        i32x4 b00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
        i32x4 b01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
        i32x4 b10 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
        i32x4 b11 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
        i32x2 a0[4] = {{ab0[0], ab0[1]}, {ab0[2], ab0[3]}, {cd0[0], cd0[1]}, {cd0[2], cd0[3]}};
        i32x2 a1[4] = {{ab1[0], ab1[1]}, {ab1[2], ab1[3]}, {cd1[0], cd1[1]}, {cd1[2], cd1[3]}};
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        i32x2 bg0 = {b00[0], b00[1]}, bg1 = {b00[2], b00[3]}, bg2 = {b01[0], b01[1]}, bg3 = {b01[2], b01[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg0, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg1, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg2, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bg3, gate_acc[mi][3]);
        }
        i32x2 bg4 = {b10[0], b10[1]}, bg5 = {b10[2], b10[3]}, bg6 = {b11[0], b11[1]}, bg7 = {b11[2], b11[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg4, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg5, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg6, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bg7, gate_acc[mi][3]);
        }
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pu[p];
        __syncthreads();

        if (k_step + 1 < K_STEPS) {
            pq = qx_u4[(k_step + 1) * 4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) pg[p] = wg_u4[(int64_t)((k_step + 1) * 64 + w_r0 + p * 16) * W_STRIDE_U4];
        }
        i32x4 u00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
        i32x4 u01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
        i32x4 u10 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
        i32x4 u11 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        i32x2 bu0 = {u00[0], u00[1]}, bu1 = {u00[2], u00[3]}, bu2 = {u01[0], u01[1]}, bu3 = {u01[2], u01[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu0, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu1, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu2, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], bu3, up_acc[mi][3]);
        }
        i32x2 bu4 = {u10[0], u10[1]}, bu5 = {u10[2], u10[3]}, bu6 = {u11[0], u11[1]}, bu7 = {u11[2], u11[3]};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu4, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu5, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu6, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], bu7, up_acc[mi][3]);
        }
        #endif
        __syncthreads();
    }

    float sx[4];
    if constexpr (STATIC_SQ) {
        float sa = XS[expert];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? sa : 0.0f;
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? XS[(int64_t)local_tile * BM + mi * 16 + lane_m] : 0.0f;
        }
    }

    f32x2 gs_p[4][2], us_p[4][2];
    if constexpr (PER_CHANNEL) {
        const float* wgs_e = WGS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
        const float* wus_e = WUS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gs_p[ni][0] = {wgs_e[ni * 16 + 0], wgs_e[ni * 16 + 4]};
            gs_p[ni][1] = {wgs_e[ni * 16 + 8], wgs_e[ni * 16 + 12]};
            us_p[ni][0] = {wus_e[ni * 16 + 0], wus_e[ni * 16 + 4]};
            us_p[ni][1] = {wus_e[ni * 16 + 8], wus_e[ni * 16 + 12]};
        }
    } else {
        float gs_s = WGS[expert];
        float us_s = WUS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gs_p[ni][0] = {gs_s, gs_s};
            gs_p[ni][1] = {gs_s, gs_s};
            us_p[ni][0] = {us_s, us_s};
            us_p[ni][1] = {us_s, us_s};
        }
    }

    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* hidden_u4 = reinterpret_cast<v4u32*>(Hidden + (int64_t)local_tile * BM * DE + (int64_t)col_tile * BN);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = swiglu7_4_opt(
                    gate_acc[mi][ni], up_acc[mi][ni], sx2,
                    gs_p[ni][0], gs_p[ni][1], us_p[ni][0], us_p[ni][1]);
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                bool flip = ((r32 >> 3) & 1) != 0;
                uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                int64_t base_u4 = (int64_t)r_tile * HID_STRIDE_U4 + wave_id * 8 + ni_l * 2;
                v4u32 out_v0 = {
                    __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                    __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                    __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                    __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                };
                v4u32 out_v1 = {
                    __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                    __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                    __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                    __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                };
                __builtin_nontemporal_store(out_v0, hidden_u4 + base_u4 + 0);
                __builtin_nontemporal_store(out_v1, hidden_u4 + base_u4 + 1);
            }
        }
    }
}

// Preshuffled GateUp kernel: zero s_W LDS, 4 CTAs/CU, 1 barrier/k_step, early QX prefetch + lgkmcnt(2), 0 spill.
// HIDDEN_LAYOUT == 0: row-major Hidden [active*64, DE] with 16 KiB union LDS (WG_p/WU_p out_perm16=False).
// HIDDEN_LAYOUT == 1: dedicated block-transposed Hidden [active, 4, DE/4, 16, 4] BF16, zero s_out LDS (8 KiB total),
//                     float4 scale loads, direct coalesced NT stores (WG_p/WU_p out_perm16=True; scales unpermuted).
template <int DH, int DE, bool PER_CHANNEL, bool STATIC_SQ, int HIDDEN_LAYOUT = 0>
__global__ void __launch_bounds__(256, 4)
gate_up_preshuf_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG_p,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU_p,
    const float* __restrict__ WUS,
    uint16_t* __restrict__ Hidden,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert(DH % 64 == 0 && DE % 256 == 0, "gate_up_preshuf_kernel requires DH % 64 == 0 and DE % 256 == 0");
    constexpr int BM = 64, BN = 256, GROUP_M = 16;
    constexpr int K_STEPS = DH / 64, N_TILES = DE / 256;
    constexpr int K32 = DH / 32, N32 = DE / 32;
    constexpr int QX_STRIDE_U4 = DH / 16, HID_STRIDE_U4 = DE / 8;
    constexpr int CG_PER_TILE = DE / 4;
    const int local_tile = blockIdx.y * GROUP_M + (blockIdx.x & (GROUP_M - 1));
    const int col_tile = blockIdx.x >> 4;
    if (local_tile >= active_tiles || col_tile >= N_TILES) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const int lane_m = lane & 15, lane_kg = lane >> 4;

    __shared__ union {
        v2u32 s_QX[2][512];                              // 8 KiB double-buf
        v2u32 s_out[4][HIDDEN_LAYOUT == 1 ? 1 : 512];    // 16 KiB epilogue (unused in layout 1)
    } smem;

    const int qx_r = tid >> 2, qx_cu4 = tid & 3;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QX + (int64_t)local_tile * BM * DH) + (int64_t)qx_r * QX_STRIDE_U4 + qx_cu4;

    const int n32_base = col_tile * 8 + wave_id * 2;
    const int64_t w_base0 = (((int64_t)expert * N32 + n32_base + 0) * K32) * 64 + lane;
    const int64_t w_base1 = (((int64_t)expert * N32 + n32_base + 1) * K32) * 64 + lane;
    const v4u32* __restrict__ wg0_p = reinterpret_cast<const v4u32*>(WG_p) + w_base0;
    const v4u32* __restrict__ wg1_p = reinterpret_cast<const v4u32*>(WG_p) + w_base1;
    const v4u32* __restrict__ wu0_p = reinterpret_cast<const v4u32*>(WU_p) + w_base0;
    const v4u32* __restrict__ wu1_p = reinterpret_cast<const v4u32*>(WU_p) + w_base1;

    i32x4 gate_acc[4][4], up_acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gate_acc[mi][ni] = {0, 0, 0, 0};
            up_acc[mi][ni] = {0, 0, 0, 0};
        }
    }

    const int qx_off0 = idx_qx64_st(lane_m, 0 + lane_kg);
    const int qx_off1 = idx_qx64_st(lane_m, 4 + lane_kg);

    v4u32 pq = qx_u4[0];
    i32x4 w0 = __builtin_bit_cast(i32x4, wg0_p[0]);
    i32x4 w1 = __builtin_bit_cast(i32x4, wg1_p[0]);

    #pragma unroll 1
    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        const int slot = k_step & 1;
        const int k32_cur = k_step * 2;
        smem.s_QX[slot][idx_qx64_st(qx_r, qx_cu4 * 2 + 0)] = {pq[0], pq[1]};
        smem.s_QX[slot][idx_qx64_st(qx_r, qx_cu4 * 2 + 1)] = {pq[2], pq[3]};
        __syncthreads();

        #if defined(__gfx936__)
        uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[slot][qx_off0]);
        uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[slot][qx_off1]);
        i32x4 ab0, cd0, ab1, cd1;
        __asm__ volatile(
            "ds_read2st64_b64 %[ab0], %[p0] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd0], %[p0] offset0:4 offset1:6\n\t"
            "ds_read2st64_b64 %[ab1], %[p1] offset0:0 offset1:2\n\t"
            "ds_read2st64_b64 %[cd1], %[p1] offset0:4 offset1:6\n\t"
            : [ab0] "=&v"(ab0), [cd0] "=&v"(cd0), [ab1] "=&v"(ab1), [cd1] "=&v"(cd1)
            : [p0] "v"(qx_p0), [p1] "v"(qx_p1)
        );
        i32x4 nw0 = __builtin_bit_cast(i32x4, wg0_p[(k32_cur + 1) * 64]);
        i32x4 nw1 = __builtin_bit_cast(i32x4, wg1_p[(k32_cur + 1) * 64]);
        if (k_step + 1 < K_STEPS) pq = qx_u4[(k_step + 1) * 4];
        __asm__ volatile("s_waitcnt lgkmcnt(2)" ::: "memory");

        i32x2 a0[4] = {{ab0[0], ab0[1]}, {ab0[2], ab0[3]}, {cd0[0], cd0[1]}, {cd0[2], cd0[3]}};
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[0], w0[1]}, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[2], w0[3]}, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[0], w1[1]}, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[2], w1[3]}, gate_acc[mi][3]);
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        i32x2 a1[4] = {{ab1[0], ab1[1]}, {ab1[2], ab1[3]}, {cd1[0], cd1[1]}, {cd1[2], cd1[3]}};
        w0 = __builtin_bit_cast(i32x4, wu0_p[(k32_cur + 0) * 64]);
        w1 = __builtin_bit_cast(i32x4, wu1_p[(k32_cur + 0) * 64]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            gate_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[0], nw0[1]}, gate_acc[mi][0]);
            gate_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[2], nw0[3]}, gate_acc[mi][1]);
            gate_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[0], nw1[1]}, gate_acc[mi][2]);
            gate_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[2], nw1[3]}, gate_acc[mi][3]);
        }
        nw0 = __builtin_bit_cast(i32x4, wu0_p[(k32_cur + 1) * 64]);
        nw1 = __builtin_bit_cast(i32x4, wu1_p[(k32_cur + 1) * 64]);
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[0], w0[1]}, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[2], w0[3]}, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[0], w1[1]}, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[2], w1[3]}, up_acc[mi][3]);
        }
        if (k_step + 1 < K_STEPS) {
            w0 = __builtin_bit_cast(i32x4, wg0_p[(k32_cur + 2) * 64]);
            w1 = __builtin_bit_cast(i32x4, wg1_p[(k32_cur + 2) * 64]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            up_acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[0], nw0[1]}, up_acc[mi][0]);
            up_acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[2], nw0[3]}, up_acc[mi][1]);
            up_acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[0], nw1[1]}, up_acc[mi][2]);
            up_acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[2], nw1[3]}, up_acc[mi][3]);
        }
        #endif
    }
    if constexpr (HIDDEN_LAYOUT == 0) __syncthreads();

    float sx[4];
    if constexpr (STATIC_SQ) {
        float sa = XS[expert];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? sa : 0.0f;
    } else {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sx[mi] = ((mi * 16 + lane_m) < valid_rows) ? XS[(int64_t)local_tile * BM + mi * 16 + lane_m] : 0.0f;
        }
    }

    f32x2 gs_p[4][2], us_p[4][2];
    if constexpr (PER_CHANNEL) {
        if constexpr (HIDDEN_LAYOUT == 1) {
            const f32x4* wgs4 = reinterpret_cast<const f32x4*>(WGS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64);
            const f32x4* wus4 = reinterpret_cast<const f32x4*>(WUS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f32x4 g4 = wgs4[ni * 4 + lane_kg];
                f32x4 u4 = wus4[ni * 4 + lane_kg];
                gs_p[ni][0] = {g4[0], g4[1]};
                gs_p[ni][1] = {g4[2], g4[3]};
                us_p[ni][0] = {u4[0], u4[1]};
                us_p[ni][1] = {u4[2], u4[3]};
            }
        } else {
            const float* wgs_e = WGS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
            const float* wus_e = WUS + (int64_t)expert * DE + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                gs_p[ni][0] = {wgs_e[ni * 16 + 0], wgs_e[ni * 16 + 4]};
                gs_p[ni][1] = {wgs_e[ni * 16 + 8], wgs_e[ni * 16 + 12]};
                us_p[ni][0] = {wus_e[ni * 16 + 0], wus_e[ni * 16 + 4]};
                us_p[ni][1] = {wus_e[ni * 16 + 8], wus_e[ni * 16 + 12]};
            }
        }
    } else {
        float gs_s = WGS[expert];
        float us_s = WUS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            gs_p[ni][0] = {gs_s, gs_s};
            gs_p[ni][1] = {gs_s, gs_s};
            us_p[ni][0] = {us_s, us_s};
            us_p[ni][1] = {us_s, us_s};
        }
    }

    if constexpr (HIDDEN_LAYOUT == 1) {
        v2u32* hid_u2 = reinterpret_cast<v2u32*>(Hidden) + (int64_t)local_tile * (BM * CG_PER_TILE);
        const int base_cg = (col_tile * 4 + wave_id) * 16 + lane_kg;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi * 16 + lane_m < valid_rows) {
                f32x2 sx2 = {sx[mi], sx[mi]};
                int64_t mi_off = (int64_t)mi * (CG_PER_TILE * 16);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    v2u32 val = swiglu7_4_opt(
                        gate_acc[mi][ni], up_acc[mi][ni], sx2,
                        gs_p[ni][0], gs_p[ni][1], us_p[ni][0], us_p[ni][1]);
                    int cg = base_cg + ni * 4;
                    __builtin_nontemporal_store(val, hid_u2 + mi_off + (int64_t)cg * 16 + lane_m);
                }
            }
        }
        return;
    }

    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* hidden_u4 = reinterpret_cast<v4u32*>(Hidden + (int64_t)local_tile * BM * DE + (int64_t)col_tile * BN);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = swiglu7_4_opt(
                    gate_acc[mi][ni], up_acc[mi][ni], sx2,
                    gs_p[ni][0], gs_p[ni][1], us_p[ni][0], us_p[ni][1]);
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                bool flip = ((r32 >> 3) & 1) != 0;
                uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                int64_t base_u4 = (int64_t)r_tile * HID_STRIDE_U4 + wave_id * 8 + ni_l * 2;
                v4u32 out_v0 = {
                    __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                    __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                    __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                    __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                };
                v4u32 out_v1 = {
                    __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                    __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                    __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                    __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                };
                __builtin_nontemporal_store(out_v0, hidden_u4 + base_u4 + 0);
                __builtin_nontemporal_store(out_v1, hidden_u4 + base_u4 + 1);
            }
        }
    }
}

template <typename ProbT>
static __device__ __forceinline__ float read_prob_f32(ProbT v);

template <>
__device__ __forceinline__ float read_prob_f32<uint16_t>(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}

template <>
__device__ __forceinline__ float read_prob_f32<float>(float v) {
    return v;
}

template <int DH, int DE, bool PER_CHANNEL, typename ProbT, typename RouteT>
__global__ void __launch_bounds__(256, 2)
down_kernel(
    const int8_t* __restrict__ QH,
    const float* __restrict__ SH,
    const int8_t* __restrict__ WD,
    const float* __restrict__ WDS,
    uint16_t* __restrict__ Output,
    const ProbT* __restrict__ Prob,
    const RouteT* __restrict__ Route,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert(DH % 256 == 0 && DE % 64 == 0, "down_kernel requires DH % 256 == 0 and DE % 64 == 0");
    constexpr int BM = 64, BN = 256;
    constexpr int K_STEPS = DE / 64, N_TILES = DH / 256;
    constexpr int QX_STRIDE_U4 = DE / 16, W_STRIDE_U4 = DH / 16, OUT_STRIDE_U4 = DH / 8;
    int local_tile, col_tile;
    if constexpr (N_TILES == 2) {
        constexpr int GROUP_M = 16;
        local_tile = blockIdx.y * GROUP_M + (blockIdx.x & (GROUP_M - 1));
        col_tile = blockIdx.x >> 4;
    } else {
        local_tile = blockIdx.x;
        col_tile = blockIdx.y;
    }
    if (local_tile >= active_tiles || col_tile >= N_TILES) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int64_t start = (int64_t)Starts[tile_base + local_tile];
    const int raw_rows = (int)((int64_t)Ends[tile_base + local_tile] - start);
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;

    __shared__ struct {
        v2u32 s_QX[512];
        union {
            v4u32 s_W[1024];
            v2u32 s_out[4][512];
        };
    } smem;

    const int qx_r = tid >> 2, qx_cu4 = tid & 3;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QH + (int64_t)local_tile * BM * DE) + (int64_t)qx_r * QX_STRIDE_U4 + qx_cu4;
    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const v4u32* __restrict__ wd_u4 = reinterpret_cast<const v4u32*>(WD + (int64_t)expert * DE * DH + (int64_t)col_tile * BN) + w_cu4;

    i32x4 acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = {0, 0, 0, 0};
    }

    const int lane_m = lane & 15, lane_kg = lane >> 4, ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_id * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_id * 2 + 1) * 2 + ds_half);
    uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 0 + lane_kg)]);
    uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[idx_qx64_st(lane_m, 4 + lane_kg)]);

    v4u32 pq = qx_u4[0];
    v4u32 pw[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) pw[p] = wd_u4[(int64_t)(w_r0 + p * 16) * W_STRIDE_U4];

    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 0)] = {pq[0], pq[1]};
        smem.s_QX[idx_qx64_st(qx_r, qx_cu4 * 2 + 1)] = {pq[2], pq[3]};
        #pragma unroll
        for (int p = 0; p < 4; ++p) smem.s_W[(p >> 1) * 512 + idx_w256_u4((p & 1) * 16 + w_r0, w_cu4)] = pw[p];
        __syncthreads();

        if (k_step + 1 < K_STEPS) {
            pq = qx_u4[(k_step + 1) * 4];
            int kb = (k_step + 1) * 64;
            #pragma unroll
            for (int p = 0; p < 4; ++p) pw[p] = wd_u4[(int64_t)(kb + w_r0 + p * 16) * W_STRIDE_U4];
        }
        #if defined(__gfx936__)
        {
            i32x4 ab, cd;
            __asm__ volatile(
                "ds_read2st64_b64 %[ab], %[p] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd], %[p] offset0:4 offset1:6\n\t"
                : [ab] "=&v"(ab), [cd] "=&v"(cd) : [p] "v"(qx_p0));
            i32x4 b0 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_0]));
            i32x4 b1 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[0 * 512 + ds_off_1]));
            i32x2 af[4] = {{ab[0], ab[1]}, {ab[2], ab[3]}, {cd[0], cd[1]}, {cd[2], cd[3]}};
            i32x2 bb0 = {b0[0], b0[1]}, bb1 = {b0[2], b0[3]}, bb2 = {b1[0], b1[1]}, bb3 = {b1[2], b1[3]};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb0, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb1, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb2, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb3, acc[mi][3]);
            }
        }
        {
            i32x4 ab, cd;
            __asm__ volatile(
                "ds_read2st64_b64 %[ab], %[p] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd], %[p] offset0:4 offset1:6\n\t"
                : [ab] "=&v"(ab), [cd] "=&v"(cd) : [p] "v"(qx_p1));
            i32x4 b0 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_0]));
            i32x4 b1 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[1 * 512 + ds_off_1]));
            i32x2 af[4] = {{ab[0], ab[1]}, {ab[2], ab[3]}, {cd[0], cd[1]}, {cd[2], cd[3]}};
            i32x2 bb0 = {b0[0], b0[1]}, bb1 = {b0[2], b0[3]}, bb2 = {b1[0], b1[1]}, bb3 = {b1[2], b1[3]};
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb0, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb1, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb2, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(af[mi], bb3, acc[mi][3]);
            }
        }
        #endif
        __syncthreads();
    }

    float sx[4], pr[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r = mi * 16 + lane_m;
        bool v = r < valid_rows;
        sx[mi] = v ? SH[(int64_t)local_tile * BM + r] : 1.0f;
        pr[mi] = v ? read_prob_f32(Prob[start + r]) : 0.0f;
    }

    f32x2 ws_p[4][2];
    if constexpr (PER_CHANNEL) {
        const float* wds_e = WDS + (int64_t)expert * DH + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {wds_e[ni * 16 + 0], wds_e[ni * 16 + 4]};
            ws_p[ni][1] = {wds_e[ni * 16 + 8], wds_e[ni * 16 + 12]};
        }
    } else {
        float ws_s = WDS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {ws_s, ws_s};
            ws_p[ni][1] = {ws_s, ws_s};
        }
    }

    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* out_u4 = reinterpret_cast<v4u32*>(Output);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]}, pr2 = {pr[mi], pr[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f32x2 f0 = {(float)acc[mi][ni][0], (float)acc[mi][ni][1]};
                f32x2 f1 = {(float)acc[mi][ni][2], (float)acc[mi][ni][3]};
                f0 = ((f0 * sx2) * ws_p[ni][0]) * pr2;
                f1 = ((f1 * sx2) * ws_p[ni][1]) * pr2;
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = {
                    pack_bf16_pair_perm(f0[0], f0[1]),
                    pack_bf16_pair_perm(f1[0], f1[1])
                };
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                int64_t route = (int64_t)Route[start + r_tile];
                if (route >= 0) {
                    v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                    v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                    bool flip = ((r32 >> 3) & 1) != 0;
                    uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                    uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                    uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                    uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                    int64_t base_u4 = route * OUT_STRIDE_U4 + (int64_t)col_tile * 32 + wave_id * 8 + ni_l * 2;
                    v4u32 out_v0 = {
                        __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                        __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                        __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                        __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                    };
                    v4u32 out_v1 = {
                        __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                        __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                        __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                        __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                    };
                    __builtin_nontemporal_store(out_v0, out_u4 + base_u4 + 0);
                    __builtin_nontemporal_store(out_v1, out_u4 + base_u4 + 1);
                }
            }
        }
    }
}

// Preshuffled Down kernel: BK=128, 16 KiB union LDS, 4 CTAs/CU, 0% LDS bank conflicts (r^half_id),
// 100% 128B global coalescing (tid>>3), 0 spill. WD_p layout: (E, DH/32, DE/32, 64, 16) int8.
template <int DH, int DE, bool PER_CHANNEL, typename ProbT, typename RouteT>
__global__ void __launch_bounds__(256, 4)
down_preshuf_kernel(
    const int8_t* __restrict__ QH,
    const float* __restrict__ SH,
    const int8_t* __restrict__ WD_p,
    const float* __restrict__ WDS,
    uint16_t* __restrict__ Output,
    const ProbT* __restrict__ Prob,
    const RouteT* __restrict__ Route,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert(DH % 256 == 0 && DE % 128 == 0, "down_preshuf_kernel requires DH % 256 == 0 and DE % 128 == 0");
    constexpr int BM = 64, BN = 256;
    constexpr int K_STEPS = DE / 128, N_TILES = DH / 256;
    constexpr int K32 = DE / 32, N32 = DH / 32;
    constexpr int QX_STRIDE_U4 = DE / 16, OUT_STRIDE_U4 = DH / 8;
    int local_tile, col_tile;
    if constexpr (N_TILES == 2) {
        constexpr int GROUP_M = 16;
        local_tile = blockIdx.y * GROUP_M + (blockIdx.x & (GROUP_M - 1));
        col_tile = blockIdx.x >> 4;
    } else {
        local_tile = blockIdx.x;
        col_tile = blockIdx.y;
    }
    if (local_tile >= active_tiles || col_tile >= N_TILES) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int64_t start = (int64_t)Starts[tile_base + local_tile];
    const int raw_rows = (int)((int64_t)Ends[tile_base + local_tile] - start);
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (valid_rows <= 0) return;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const int lane_m = lane & 15, lane_kg = lane >> 4;

    __shared__ union {
        v2u32 s_QX[2][2][512]; // 16 KiB
        v2u32 s_out[4][512];   // 16 KiB
    } smem;

    const int qx_r0 = tid >> 3, qx_cu4 = tid & 7;
    const int half_id = qx_cu4 >> 2;
    const int cu4_in_half = qx_cu4 & 3;
    const int r0_swz = qx_r0 ^ half_id;
    const int r1_swz = (qx_r0 + 32) ^ half_id;
    const v4u32* __restrict__ qx_u4 = reinterpret_cast<const v4u32*>(QH + (int64_t)local_tile * BM * DE) + (int64_t)qx_r0 * QX_STRIDE_U4 + qx_cu4;

    const int n32_base = col_tile * 8 + wave_id * 2;
    const v4u32* __restrict__ wd0_p = reinterpret_cast<const v4u32*>(WD_p) + (((int64_t)expert * N32 + n32_base + 0) * K32) * 64 + lane;
    const v4u32* __restrict__ wd1_p = reinterpret_cast<const v4u32*>(WD_p) + (((int64_t)expert * N32 + n32_base + 1) * K32) * 64 + lane;

    i32x4 acc[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = {0, 0, 0, 0};

    const int qx_off0_h0 = idx_qx64_st(lane_m,     0 + lane_kg);
    const int qx_off1_h0 = idx_qx64_st(lane_m,     4 + lane_kg);
    const int qx_off0_h1 = idx_qx64_st(lane_m ^ 1, 0 + lane_kg);
    const int qx_off1_h1 = idx_qx64_st(lane_m ^ 1, 4 + lane_kg);

    v4u32 pq0 = qx_u4[0];
    v4u32 pq1 = qx_u4[(int64_t)32 * QX_STRIDE_U4];
    i32x4 w0 = __builtin_bit_cast(i32x4, wd0_p[0]);
    i32x4 w1 = __builtin_bit_cast(i32x4, wd1_p[0]);

    #pragma unroll 1
    for (int k_step = 0; k_step < K_STEPS; ++k_step) {
        const int slot = k_step & 1;
        const int k32_base = k_step * 4;
        smem.s_QX[slot][half_id][idx_qx64_st(r0_swz, cu4_in_half * 2 + 0)] = {pq0[0], pq0[1]};
        smem.s_QX[slot][half_id][idx_qx64_st(r0_swz, cu4_in_half * 2 + 1)] = {pq0[2], pq0[3]};
        smem.s_QX[slot][half_id][idx_qx64_st(r1_swz, cu4_in_half * 2 + 0)] = {pq1[0], pq1[1]};
        smem.s_QX[slot][half_id][idx_qx64_st(r1_swz, cu4_in_half * 2 + 1)] = {pq1[2], pq1[3]};
        __syncthreads();

        #if defined(__gfx936__)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t qx_p0 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[slot][h][h == 0 ? qx_off0_h0 : qx_off0_h1]);
            uint32_t qx_p1 = (uint32_t)(uintptr_t)LDS_PTR(&smem.s_QX[slot][h][h == 0 ? qx_off1_h0 : qx_off1_h1]);
            i32x4 ab0, cd0, ab1, cd1;
            __asm__ volatile(
                "ds_read2st64_b64 %[ab0], %[p0] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd0], %[p0] offset0:4 offset1:6\n\t"
                "ds_read2st64_b64 %[ab1], %[p1] offset0:0 offset1:2\n\t"
                "ds_read2st64_b64 %[cd1], %[p1] offset0:4 offset1:6\n\t"
                : [ab0] "=&v"(ab0), [cd0] "=&v"(cd0), [ab1] "=&v"(ab1), [cd1] "=&v"(cd1)
                : [p0] "v"(qx_p0), [p1] "v"(qx_p1)
            );
            i32x4 nw0 = __builtin_bit_cast(i32x4, wd0_p[(k32_base + h * 2 + 1) * 64]);
            i32x4 nw1 = __builtin_bit_cast(i32x4, wd1_p[(k32_base + h * 2 + 1) * 64]);
            i32x2 a0[4] = {{ab0[0], ab0[1]}, {ab0[2], ab0[3]}, {cd0[0], cd0[1]}, {cd0[2], cd0[3]}};
            i32x2 a1[4] = {{ab1[0], ab1[1]}, {ab1[2], ab1[3]}, {cd1[0], cd1[1]}, {cd1[2], cd1[3]}};
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[0], w0[1]}, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w0[2], w0[3]}, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[0], w1[1]}, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0[mi], {w1[2], w1[3]}, acc[mi][3]);
            }
            if (h == 0) {
                w0 = __builtin_bit_cast(i32x4, wd0_p[(k32_base + 2) * 64]);
                w1 = __builtin_bit_cast(i32x4, wd1_p[(k32_base + 2) * 64]);
            } else if (k_step + 1 < K_STEPS) {
                pq0 = qx_u4[(k_step + 1) * 8];
                pq1 = qx_u4[(int64_t)32 * QX_STRIDE_U4 + (k_step + 1) * 8];
                w0 = __builtin_bit_cast(i32x4, wd0_p[(k32_base + 4) * 64]);
                w1 = __builtin_bit_cast(i32x4, wd1_p[(k32_base + 4) * 64]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[0], nw0[1]}, acc[mi][0]);
                acc[mi][1] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw0[2], nw0[3]}, acc[mi][1]);
                acc[mi][2] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[0], nw1[1]}, acc[mi][2]);
                acc[mi][3] = __builtin_hcu_mmac_i32_16x16x32_i8(a1[mi], {nw1[2], nw1[3]}, acc[mi][3]);
            }
        }
        #endif
    }
    __syncthreads();

    float sx[4], pr[4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r = mi * 16 + lane_m;
        bool v = r < valid_rows;
        sx[mi] = v ? SH[(int64_t)local_tile * BM + r] : 1.0f;
        pr[mi] = v ? read_prob_f32(Prob[start + r]) : 0.0f;
    }

    f32x2 ws_p[4][2];
    if constexpr (PER_CHANNEL) {
        const float* wds_e = WDS + (int64_t)expert * DH + (int64_t)col_tile * BN + wave_id * 64 + lane_kg;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {wds_e[ni * 16 + 0], wds_e[ni * 16 + 4]};
            ws_p[ni][1] = {wds_e[ni * 16 + 8], wds_e[ni * 16 + 12]};
        }
    } else {
        float ws_s = WDS[expert];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            ws_p[ni][0] = {ws_s, ws_s};
            ws_p[ni][1] = {ws_s, ws_s};
        }
    }

    v2u32* wave_sout = smem.s_out[wave_id];
    const v4u32* wave_sout_u4 = reinterpret_cast<const v4u32*>(wave_sout);
    v4u32* out_u4 = reinterpret_cast<v4u32*>(Output);
    const int sr = lane >> 2, ni_l = lane & 3;

    #pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        #pragma unroll
        for (int ml = 0; ml < 2; ++ml) {
            int mi = mb * 2 + ml;
            f32x2 sx2 = {sx[mi], sx[mi]}, pr2 = {pr[mi], pr[mi]};
            int r32 = ml * 16 + lane_m;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                f32x2 f0 = {(float)acc[mi][ni][0], (float)acc[mi][ni][1]};
                f32x2 f1 = {(float)acc[mi][ni][2], (float)acc[mi][ni][3]};
                f0 = ((f0 * sx2) * ws_p[ni][0]) * pr2;
                f1 = ((f1 * sx2) * ws_p[ni][1]) * pr2;
                wave_sout[idx_sout256_u2(r32, ni * 4 + lane_kg)] = {
                    pack_bf16_pair_fast(f0[0], f0[1]),
                    pack_bf16_pair_fast(f1[0], f1[1])
                };
            }
        }
        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r32 = sr + p * 16, r_tile = mb * 32 + r32;
            if (r_tile < valid_rows) {
                int64_t route = (int64_t)Route[start + r_tile];
                if (route >= 0) {
                    v4u32 q01 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 0) >> 1];
                    v4u32 q23 = wave_sout_u4[idx_sout256_u2(r32, ni_l * 4 + 2) >> 1];
                    bool flip = ((r32 >> 3) & 1) != 0;
                    uint32_t k0 = flip ? q01[2] : q01[0], k1 = flip ? q01[3] : q01[1];
                    uint32_t k2 = flip ? q01[0] : q01[2], k3 = flip ? q01[1] : q01[3];
                    uint32_t k4 = flip ? q23[2] : q23[0], k5 = flip ? q23[3] : q23[1];
                    uint32_t k6 = flip ? q23[0] : q23[2], k7 = flip ? q23[1] : q23[3];
                    int64_t base_u4 = route * OUT_STRIDE_U4 + (int64_t)col_tile * 32 + wave_id * 8 + ni_l * 2;
                    v4u32 out_v0 = {
                        __builtin_amdgcn_perm(k2, k0, 0x05040100u),
                        __builtin_amdgcn_perm(k6, k4, 0x05040100u),
                        __builtin_amdgcn_perm(k2, k0, 0x07060302u),
                        __builtin_amdgcn_perm(k6, k4, 0x07060302u)
                    };
                    v4u32 out_v1 = {
                        __builtin_amdgcn_perm(k3, k1, 0x05040100u),
                        __builtin_amdgcn_perm(k7, k5, 0x05040100u),
                        __builtin_amdgcn_perm(k3, k1, 0x07060302u),
                        __builtin_amdgcn_perm(k7, k5, 0x07060302u)
                    };
                    __builtin_nontemporal_store(out_v0, out_u4 + base_u4 + 0);
                    __builtin_nontemporal_store(out_v1, out_u4 + base_u4 + 1);
                }
            }
        }
    }
}

// 1-pass consumer for HIDDEN_LAYOUT == 1 ([tile, mi(0..3), cg(0..DE/4-1), lane_m(0..15)] BF16 -> row-major INT8 QH).
template <int DE>
__global__ void __launch_bounds__(256, 3)
quant_down_layout1_kernel(
    const uint16_t* __restrict__ Hidden,
    int8_t* __restrict__ QH,
    float* __restrict__ SH,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    const float* __restrict__ Inverse,
    int tile_base,
    int active_tiles
) {
    static_assert(DE % 256 == 0, "quant_down_layout1_kernel requires DE % 256 == 0");
    constexpr int BM = 64;
    constexpr int CG = DE / 4;
    constexpr int N_ITERS = CG / 16;
    constexpr int N_BLKS = N_ITERS / 4;
    const int bid = blockIdx.x;
    const int tile = bid >> 2;
    const int mi = bid & 3;
    if (tile >= active_tiles) return;
    const int expert = Experts[tile_base + tile];
    if (expert < 0) return;
    const int raw_rows = Ends[tile_base + tile] - Starts[tile_base + tile];
    const int valid_rows = raw_rows < BM ? raw_rows : BM;
    if (mi * 16 >= valid_rows) return;

    const int tid = threadIdx.x;
    const int r = tid & 15;
    const int cw = tid >> 4;
    const int row_in_tile = mi * 16 + r;
    const bool r_valid = row_in_tile < valid_rows;

    const v2u32* __restrict__ hid_u2 =
        reinterpret_cast<const v2u32*>(Hidden) + (int64_t)tile * (BM * CG) + (int64_t)mi * (CG * 16);
    const f32x4* __restrict__ inv4 = reinterpret_cast<const f32x4*>(Inverse + (int64_t)expert * DE);

    float local_max = 0.0f;
    // Cache smoothed FP32 values in registers for DE<=2048 (vgpr=164, 4 CTAs/CU);
    // for DE>2048 cache raw packed BF16 (half VGPRs) to stay spill-free.
    float z[(DE <= 2048) ? N_ITERS : 1][4];
    v2u32 h_raw[(DE > 2048) ? N_ITERS : 1];
    if (r_valid) {
        #pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            int cg = it * 16 + cw;
            v2u32 v = __builtin_nontemporal_load(hid_u2 + (int64_t)cg * 16 + r);
            f32x4 iv = inv4[cg];
            float a0 = bf16_low_to_f32(v[0]) * iv[0];
            float a1 = bf16_high_to_f32(v[0]) * iv[1];
            float a2 = bf16_low_to_f32(v[1]) * iv[2];
            float a3 = bf16_high_to_f32(v[1]) * iv[3];
            if constexpr (DE <= 2048) {
                z[it][0] = a0; z[it][1] = a1; z[it][2] = a2; z[it][3] = a3;
            } else {
                h_raw[it] = v;
            }
            float mc = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
            local_max = (it == 0) ? mc : fmaxf(local_max, mc);
        }
    }

    local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 16));

    __shared__ union {
        float row_max[4][16];
        uint32_t s_q4[16][65];
    } smem;

    const int wave = tid >> 6;
    const int lane_kg = (tid >> 4) & 3;
    if (lane_kg == 0) smem.row_max[wave][r] = local_max;
    __syncthreads();

    float gmax = fmaxf(fmaxf(smem.row_max[0][r], smem.row_max[1][r]),
                       fmaxf(smem.row_max[2][r], smem.row_max[3][r]));
    double denom = (gmax > 0.0f) ? (double)gmax : 1.0;
    float factor = (gmax > 0.0f) ? (float)(127.0 / denom) : 0.0f;
    float scale = (float)((double)gmax / 127.0);
    if (cw == 0 && r_valid) {
        SH[(int64_t)tile * BM + row_in_tile] = scale;
    }
    __syncthreads();

    v4u32* q_base = reinterpret_cast<v4u32*>(QH + (int64_t)tile * BM * DE);
    const int wr_r = tid >> 4;
    const int wr_u4 = tid & 15;
    #pragma unroll
    for (int blk = 0; blk < N_BLKS; ++blk) {
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int it = blk * 4 + sub;
            uint32_t packed = 0u;
            if (r_valid) {
                if constexpr (DE <= 2048) {
                    packed = pack4_i8(z[it][0], z[it][1], z[it][2], z[it][3], factor);
                } else {
                    int cg = it * 16 + cw;
                    v2u32 v = h_raw[it];
                    f32x4 iv = inv4[cg];
                    packed = pack4_i8(
                        bf16_low_to_f32(v[0]) * iv[0],
                        bf16_high_to_f32(v[0]) * iv[1],
                        bf16_low_to_f32(v[1]) * iv[2],
                        bf16_high_to_f32(v[1]) * iv[3],
                        factor);
                }
            }
            smem.s_q4[r][sub * 16 + cw] = packed;
        }
        __syncthreads();
        int r_out = mi * 16 + wr_r;
        if (r_out < valid_rows) {
            v4u32 qv = {
                smem.s_q4[wr_r][wr_u4 * 4 + 0],
                smem.s_q4[wr_r][wr_u4 * 4 + 1],
                smem.s_q4[wr_r][wr_u4 * 4 + 2],
                smem.s_q4[wr_r][wr_u4 * 4 + 3]
            };
            __builtin_nontemporal_store(qv, q_base + (int64_t)r_out * (DE / 16) + blk * 16 + wr_u4);
        }
        __syncthreads();
    }
}

void quantize_dynamic_down_tiles(
    torch::Tensor X,
    torch::Tensor Q,
    torch::Tensor Scale,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    torch::Tensor Inverse,
    int64_t tile_base,
    int64_t active,
    int64_t BM,
    int64_t pack_k,
    int64_t hidden_layout = 0
) {
    check_device(X, {Q, Scale, Experts, Starts, Ends, Inverse});
    check_tile_range(Experts, Starts, Ends, tile_base, active);
    if (active == 0) return;
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == at::kBFloat16 && X.is_contiguous(), "X must be contiguous GPU BF16");
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == at::kChar && Q.is_contiguous(), "Q must be contiguous GPU INT8");
    TORCH_CHECK(Scale.is_cuda() && Scale.scalar_type() == at::kFloat && Scale.is_contiguous(), "Scale must be contiguous GPU FP32");
    TORCH_CHECK(Inverse.is_cuda() && Inverse.scalar_type() == at::kFloat && Inverse.is_contiguous(), "Inverse must be contiguous GPU FP32");
    TORCH_CHECK(X.dim() == 2 && Q.dim() == 2 && Inverse.dim() == 2, "QuantDown expects 2D X, Q, Inverse");
    const int64_t de = X.size(1);
    TORCH_CHECK(Q.size(1) == de && Inverse.size(1) == de, "QuantDown DE mismatch across X, Q, Inverse");
    TORCH_CHECK(de == 1280 || de == 2048 || de == 2560, "QuantDown supports DE in {1280, 2048, 2560}, got ", de);
    TORCH_CHECK(BM > 0 && (BM % 16 == 0), "BM must be positive multiple of 16");
    TORCH_CHECK(BM <= INT_MAX / active && X.size(0) >= active * BM && Q.size(0) >= active * BM &&
                Scale.numel() >= active * BM, "down tile buffers too small");
    TORCH_CHECK(pack_k == 0 || pack_k == 64 || pack_k == 128, "pack_k must be 0, 64, or 128");
    TORCH_CHECK(hidden_layout == 0 || hidden_layout == 1, "hidden_layout must be 0 or 1");
    TORCH_CHECK(hidden_layout == 0 || (BM == 64 && pack_k == 0), "hidden_layout=1 requires bm=64 and pack_k=0");

    c10::OptionalDeviceGuard guard(X.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    if (hidden_layout == 1) {
        auto run_l1 = [&]<int D>() {
            quant_down_layout1_kernel<D><<<dim3((unsigned)(active * 4)), dim3(256), 0, stream>>>(
                reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
                Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(), Ends.data_ptr<int32_t>(),
                Inverse.data_ptr<float>(), (int)tile_base, (int)active);
        };
        if (de == 2048) run_l1.template operator()<2048>();
        else if (de == 2560) run_l1.template operator()<2560>();
        else run_l1.template operator()<1280>();
        C10_HIP_CHECK(hipGetLastError());
        return;
    }

    auto launch_pk = [&]<int PK>() {
        auto run = [&]<int D>() {
            quantize_dynamic_down_tiles_kernel<D, 8, PK><<<dim3((unsigned)active), dim3(512), 0, stream>>>(
                reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
                Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(), Ends.data_ptr<int32_t>(),
                Inverse.data_ptr<float>(), (int)tile_base, (int)BM);
        };
        if (de == 2048) run.template operator()<2048>();
        else if (de == 2560) run.template operator()<2560>();
        else run.template operator()<1280>();
    };
    if (pack_k == 64) launch_pk.template operator()<64>();
    else if (pack_k == 128) launch_pk.template operator()<128>();
    else launch_pk.template operator()<0>();
    C10_HIP_CHECK(hipGetLastError());
}

template <int DH, int DE, typename Fn>
static void dispatch_pc_sq(bool per_channel, bool static_sq, Fn&& fn) {
    if (per_channel) {
        if (static_sq) fn.template operator()<DH, DE, true, true>();
        else fn.template operator()<DH, DE, true, false>();
    } else {
        if (static_sq) fn.template operator()<DH, DE, false, true>();
        else fn.template operator()<DH, DE, false, false>();
    }
}

template <typename Fn>
static void dispatch_moe_shape(int64_t dh, int64_t de, Fn&& fn) {
    if (dh == 512 && de == 2048) fn.template operator()<512, 2048>();
    else if (dh == 256 && de == 2560) fn.template operator()<256, 2560>();
    else fn.template operator()<256, 1280>();
}

void gate_up(
    torch::Tensor QX,
    torch::Tensor XS,
    torch::Tensor WG,
    torch::Tensor WGS,
    torch::Tensor WU,
    torch::Tensor WUS,
    torch::Tensor Hidden,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    bool static_sq,
    int64_t skip_expert,
    bool preshuffled = false,
    int64_t hidden_layout = 0
) {
    check_device(QX, {XS, WG, WGS, WU, WUS, Hidden, Experts, Starts, Ends});
    check_tile_range(Experts, Starts, Ends, tile_base, active);
    if (active == 0) return;
    TORCH_CHECK(hidden_layout == 0 || hidden_layout == 1, "hidden_layout must be 0 or 1");
    TORCH_CHECK(hidden_layout == 0 || preshuffled, "hidden_layout=1 requires preshuffled=True");
    TORCH_CHECK(QX.is_cuda() && QX.scalar_type() == at::kChar && QX.is_contiguous(), "QX must be contiguous GPU INT8");
    TORCH_CHECK(XS.is_cuda() && XS.scalar_type() == at::kFloat && XS.is_contiguous(), "XS must be contiguous GPU FP32");
    TORCH_CHECK(WG.is_cuda() && WG.scalar_type() == at::kChar && WG.is_contiguous(), "WG must be contiguous GPU INT8");
    TORCH_CHECK(WGS.is_cuda() && WGS.scalar_type() == at::kFloat && WGS.is_contiguous(), "WGS must be contiguous GPU FP32");
    TORCH_CHECK(WU.is_cuda() && WU.scalar_type() == at::kChar && WU.is_contiguous(), "WU must be contiguous GPU INT8");
    TORCH_CHECK(WUS.is_cuda() && WUS.scalar_type() == at::kFloat && WUS.is_contiguous(), "WUS must be contiguous GPU FP32");
    TORCH_CHECK(Hidden.is_cuda() && Hidden.scalar_type() == at::kBFloat16 && Hidden.is_contiguous(), "Hidden must be contiguous GPU BF16");
    TORCH_CHECK(QX.dim() == 2 && Hidden.dim() == 2, "GateUp expects 2D QX and Hidden");
    const int64_t dh = QX.size(1);
    const int64_t de = Hidden.size(1);
    TORCH_CHECK((dh == 512 && de == 2048) || (dh == 256 && de == 2560) || (dh == 256 && de == 1280),
                "gate_up unsupported (DH, DE)=(", dh, ", ", de, "); supported: (512,2048), (256,2560), (256,1280)");
    TORCH_CHECK(QX.size(0) >= active * 64 && Hidden.size(0) >= active * 64, "GateUp row buffer smaller than active*64");

    const int64_t expert_count = check_weight_experts(WG, dh, de, "invalid gate/up weights", preshuffled);
    TORCH_CHECK(check_weight_experts(WU, dh, de, "invalid gate/up weights", preshuffled) == expert_count, "invalid gate/up weights");
    TORCH_CHECK(static_sq ? (XS.numel() >= expert_count) : (XS.size(0) >= active * 64), "XS scale buffer too small");
    TORCH_CHECK(WGS.numel() >= expert_count * (per_channel ? de : 1) &&
                WUS.numel() >= expert_count * (per_channel ? de : 1), "invalid expert scales");
    c10::OptionalDeviceGuard guard(QX.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    const int8_t* qx_p = QX.data_ptr<int8_t>();
    const float* xs_p = XS.data_ptr<float>();
    const int8_t* wg_p = WG.data_ptr<int8_t>();
    const float* wgs_p = WGS.data_ptr<float>();
    const int8_t* wu_p = WU.data_ptr<int8_t>();
    const float* wus_p = WUS.data_ptr<float>();
    uint16_t* hid_p = reinterpret_cast<uint16_t*>(Hidden.data_ptr());
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    dispatch_moe_shape(dh, de, [&]<int DH, int DE>() {
        dim3 grid((unsigned)(16 * (DE / 256)), (unsigned)((active + 15) / 16));
        dispatch_pc_sq<DH, DE>(per_channel, static_sq, [&]<int D0, int D1, bool PC, bool SQ>() {
            if (preshuffled) {
                if (hidden_layout == 1) {
                    gate_up_preshuf_kernel<D0, D1, PC, SQ, 1><<<grid, dim3(256), 0, stream>>>(
                        qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                } else {
                    gate_up_preshuf_kernel<D0, D1, PC, SQ, 0><<<grid, dim3(256), 0, stream>>>(
                        qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                }
            } else {
                gate_up_kernel<D0, D1, PC, SQ><<<grid, dim3(256), 0, stream>>>(
                    qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, hid_p, exp_p, st_p, en_p,
                    (int)tile_base, (int)active, (int)skip_expert);
            }
        });
    });
    C10_HIP_CHECK(hipGetLastError());
}

void down_project_scatter(
    torch::Tensor QH,
    torch::Tensor SH,
    torch::Tensor WD,
    torch::Tensor WDS,
    torch::Tensor Output,
    torch::Tensor Prob,
    torch::Tensor Route,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    int64_t skip_expert,
    bool preshuffled = false
) {
    check_device(QH, {SH, WD, WDS, Output, Prob, Route, Experts, Starts, Ends});
    check_tile_range(Experts, Starts, Ends, tile_base, active);
    if (active == 0) return;
    TORCH_CHECK(QH.is_cuda() && QH.scalar_type() == at::kChar && QH.is_contiguous(), "QH must be contiguous GPU INT8");
    TORCH_CHECK(SH.is_cuda() && SH.scalar_type() == at::kFloat && SH.is_contiguous(), "SH must be contiguous GPU FP32");
    TORCH_CHECK(WD.is_cuda() && WD.scalar_type() == at::kChar && WD.is_contiguous(), "WD must be contiguous GPU INT8");
    TORCH_CHECK(WDS.is_cuda() && WDS.scalar_type() == at::kFloat && WDS.is_contiguous(), "WDS must be contiguous GPU FP32");
    TORCH_CHECK(Output.is_cuda() && Output.scalar_type() == at::kBFloat16 && Output.is_contiguous(), "Output must be contiguous GPU BF16");
    TORCH_CHECK(Prob.is_cuda() && Prob.is_contiguous() && (Prob.scalar_type() == at::kBFloat16 || Prob.scalar_type() == at::kFloat), "Prob must be contiguous GPU BF16 or FP32");
    TORCH_CHECK(Route.is_cuda() && Route.is_contiguous() && (Route.scalar_type() == at::kInt || Route.scalar_type() == at::kLong), "Route must be contiguous GPU INT32 or INT64");
    TORCH_CHECK(QH.dim() == 2 && Output.dim() == 2, "Down expects 2D QH and Output");
    const int64_t de = QH.size(1);
    const int64_t dh = Output.size(1);
    TORCH_CHECK((dh == 512 && de == 2048) || (dh == 256 && de == 2560) || (dh == 256 && de == 1280),
                "down_project_scatter unsupported (DH, DE)=(", dh, ", ", de, "); supported: (512,2048), (256,2560), (256,1280)");
    TORCH_CHECK(QH.size(0) >= active * 64 && SH.size(0) >= active * 64, "Down row buffer smaller than active*64");

    const int64_t expert_count = check_weight_experts(WD, de, dh, "invalid down projection buffers", preshuffled);
    TORCH_CHECK(WDS.numel() >= expert_count * (per_channel ? dh : 1) &&
                Prob.numel() == Route.numel(), "invalid down projection buffers");
    c10::OptionalDeviceGuard guard(QH.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    const int8_t* qh_p = QH.data_ptr<int8_t>();
    const float* sh_p = SH.data_ptr<float>();
    const int8_t* wd_p = WD.data_ptr<int8_t>();
    const float* wds_p = WDS.data_ptr<float>();
    uint16_t* out_p = reinterpret_cast<uint16_t*>(Output.data_ptr());
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    const bool prob_bf16 = (Prob.scalar_type() == at::kBFloat16);
    const bool route_i32 = (Route.scalar_type() == at::kInt);
    dispatch_moe_shape(dh, de, [&]<int DH, int DE>() {
        dim3 grid = (DH == 512)
            ? dim3((unsigned)(16 * 2), (unsigned)((active + 15) / 16))
            : dim3((unsigned)active, (unsigned)(DH / 256));
        auto run = [&]<typename ProbT, typename RouteT>(const ProbT* pr_p, const RouteT* rt_p) {
            if (preshuffled) {
                if (per_channel) {
                    down_preshuf_kernel<DH, DE, true, ProbT, RouteT><<<grid, dim3(256), 0, stream>>>(
                        qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                } else {
                    down_preshuf_kernel<DH, DE, false, ProbT, RouteT><<<grid, dim3(256), 0, stream>>>(
                        qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                }
            } else {
                if (per_channel) {
                    down_kernel<DH, DE, true, ProbT, RouteT><<<grid, dim3(256), 0, stream>>>(
                        qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                } else {
                    down_kernel<DH, DE, false, ProbT, RouteT><<<grid, dim3(256), 0, stream>>>(
                        qh_p, sh_p, wd_p, wds_p, out_p, pr_p, rt_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                }
            }
        };
        if (prob_bf16 && route_i32) run(reinterpret_cast<const uint16_t*>(Prob.data_ptr()), Route.data_ptr<int32_t>());
        else if (prob_bf16) run(reinterpret_cast<const uint16_t*>(Prob.data_ptr()), Route.data_ptr<int64_t>());
        else if (route_i32) run(Prob.data_ptr<float>(), Route.data_ptr<int32_t>());
        else run(Prob.data_ptr<float>(), Route.data_ptr<int64_t>());
    });
    C10_HIP_CHECK(hipGetLastError());
}


// ==================== M3 Kernels: RouteTiles, QuantIn, Fused GateUp+QuantDown ====================

template <int DH>
static __device__ __forceinline__ int idx_qx_u2(int r, int c8) {
    static_assert(DH == 256 || DH == 512, "idx_qx_u2 supports DH in {256, 512}");
    constexpr int SHIFT = (DH == 512) ? 6 : 5;
    return (r << SHIFT) | (c8 ^ ((r & 7) << 1) ^ ((r >> 3) & 1));
}

static __device__ __forceinline__ int idx_qout(int r, int col_u32) {
    return (r << 6) | (col_u32 ^ ((r & 7) << 2) ^ (((r >> 3) & 1) << 1));
}

template <typename OffT>
__global__ void __launch_bounds__(1024)
route_cu_tiles_kernel(
    const OffT* __restrict__ offsets,
    int32_t* __restrict__ cu_tiles,
    int experts,
    int bm
) {
    __shared__ int32_t s_scan[1024];
    int tid = threadIdx.x;
    int32_t val = (tid < experts)
        ? (int32_t)(((int64_t)offsets[tid + 1] - (int64_t)offsets[tid] + (int64_t)bm - 1) / (int64_t)bm)
        : 0;
    s_scan[tid] = val;
    __syncthreads();
    for (int off = 1; off < 1024; off <<= 1) {
        int32_t add = (tid >= off) ? s_scan[tid - off] : 0;
        __syncthreads();
        val += add;
        s_scan[tid] = val;
        __syncthreads();
    }
    if (tid == 0) cu_tiles[0] = 0;
    if (tid < experts) cu_tiles[tid + 1] = val;
}

template <typename OffT>
__global__ void __launch_bounds__(256)
route_tile_meta_kernel(
    const OffT* __restrict__ offsets,
    const int32_t* __restrict__ cu_tiles,
    int32_t* __restrict__ tile_experts,
    int32_t* __restrict__ tile_starts,
    int32_t* __restrict__ tile_ends,
    int experts,
    int max_tiles,
    int bm
) {
    __shared__ int32_t s_cu[1025];
    for (int i = threadIdx.x; i <= experts; i += 256) {
        s_cu[i] = cu_tiles[i];
    }
    __syncthreads();
    int tile = blockIdx.x * 256 + threadIdx.x;
    if (tile >= max_tiles) return;
    int total = s_cu[experts];
    if (tile >= total) {
        tile_experts[tile] = -1;
        return;
    }
    int lo = 0, hi = experts;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_cu[mid] <= tile) lo = mid; else hi = mid;
    }
    int64_t e_start = (int64_t)offsets[lo];
    int64_t e_end = (int64_t)offsets[lo + 1];
    tile_experts[tile] = lo;
    tile_starts[tile] = (int32_t)(e_start + (int64_t)(tile - s_cu[lo]) * (int64_t)bm);
    tile_ends[tile] = (int32_t)e_end;
}

template <int DH, int NUM_WAVES, typename GatherT>
__global__ void __launch_bounds__(NUM_WAVES * 64)
quantize_in_tiles_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ Scale,
    const GatherT* __restrict__ Gather,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    const float* __restrict__ Inverse,
    int tile_base,
    int heads,
    int eph,
    int bm
) {
    static_assert(DH == 256 || DH == 512, "quantize_in_tiles_kernel supports DH in {256, 512}");
    const int tile = blockIdx.x;
    const int expert = Experts[tile_base + tile];
    if (expert < 0) return;
    const int64_t start = (int64_t)Starts[tile_base + tile];
    const int valid_total = (int)((int64_t)Ends[tile_base + tile] - start);
    const int n_rows = valid_total < bm ? valid_total : bm;
    if (n_rows <= 0) return;

    const int tid = threadIdx.x;
    constexpr int LANES = DH / 8;
    constexpr int ROWS_STEP = (NUM_WAVES * 64) / LANES;
    const int hw_id = tid / LANES;
    const int hlane = tid & (LANES - 1);
    if (hw_id >= n_rows) return;

    const int col = hlane * 8;
    const float4* __restrict__ inv_p = reinterpret_cast<const float4*>(Inverse + (int64_t)expert * DH + col);
    float4 iv0 = inv_p[0], iv1 = inv_p[1];
    float inv[8] = {iv0.x, iv0.y, iv0.z, iv0.w, iv1.x, iv1.y, iv1.z, iv1.w};
    const int head_off = expert / eph;

    for (int r = hw_id; r < n_rows; r += ROWS_STEP) {
        int64_t token = (int64_t)Gather[start + r];
        v4u32 v = *reinterpret_cast<const v4u32*>(X + (token * (int64_t)heads + (int64_t)head_off) * DH + col);
        float z0 = bf16_low_to_f32(v[0]) * inv[0], z1 = bf16_high_to_f32(v[0]) * inv[1];
        float z2 = bf16_low_to_f32(v[1]) * inv[2], z3 = bf16_high_to_f32(v[1]) * inv[3];
        float z4 = bf16_low_to_f32(v[2]) * inv[4], z5 = bf16_high_to_f32(v[2]) * inv[5];
        float z6 = bf16_low_to_f32(v[3]) * inv[6], z7 = bf16_high_to_f32(v[3]) * inv[7];
        float lm = fmaxf(
            fmaxf(fmaxf(fabsf(z0), fabsf(z1)), fmaxf(fabsf(z2), fabsf(z3))),
            fmaxf(fmaxf(fabsf(z4), fabsf(z5)), fmaxf(fabsf(z6), fabsf(z7)))
        );
        #pragma unroll
        for (int off = LANES / 2; off >= 1; off >>= 1) {
            lm = fmaxf(lm, __shfl_xor(lm, off, LANES));
        }
        double denom = (lm > 0.0f) ? (double)lm : 1.0;
        float factor = (lm > 0.0f) ? (float)(127.0 / denom) : 0.0f;
        if (hlane == 0) Scale[(int64_t)tile * bm + r] = (float)((double)lm / 127.0);
        uint32_t q0 = pack4_i8(z0, z1, z2, z3, factor);
        uint32_t q1 = pack4_i8(z4, z5, z6, z7, factor);
        *reinterpret_cast<uint64_t*>(Q + ((int64_t)tile * bm + r) * DH + col) =
            (uint64_t)q0 | (((uint64_t)q1) << 32);
    }
}

template <bool PER_CHANNEL>
static __device__ __forceinline__ void fused_swi_bf16(
    i32x4 ga, i32x4 ua, f32x2 sx2,
    f32x2 gs0, f32x2 gs1, f32x2 us0, f32x2 us1,
    v2u32& pk_out
) {
    pk_out = swiglu7_4_opt(ga, ua, sx2, gs0, gs1, us0, us1);
}

// Single-CTA zero-spill zero-bank-conflict fused GateUp -> QuantDown kernel (BM_SUB=16, BK=32).
template <int DH, int DE, bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 1)
fused_gu_qd_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU,
    const float* __restrict__ WUS,
    const float* __restrict__ InvD,
    int8_t* __restrict__ QH,
    float* __restrict__ SH,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert((DH == 256 || DH == 512) && (DE == 1280 || DE == 2048 || DE == 2560),
                  "fused_gu_qd_kernel supports DH in {256, 512}, DE in {1280, 2048, 2560}");
    constexpr int BM_SUB = 16, BM = 64, BN = 256, SUBS = 4;
    constexpr int K_STEPS = DH / 32, N_TILES = DE / 256;
    constexpr int QX_U2_PER_ROW = DH / 8, W_STRIDE_U4 = DE / 16;
    const int local_tile = blockIdx.x / SUBS, row_sub = blockIdx.x % SUBS;
    if (local_tile >= active_tiles) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows_total = raw_rows < BM ? raw_rows : BM;
    const int row_base = row_sub * BM_SUB;
    if (row_base >= valid_rows_total) return;
    const int rem_rows = valid_rows_total - row_base;
    const int sub_valid = rem_rows < BM_SUB ? rem_rows : BM_SUB;

    const int tid = threadIdx.x, wave_id = tid >> 6, lane = tid & 63;
    const int wave_col = wave_id & 3, lane_m = lane & 15, lane_kg = lane >> 4;
    __shared__ struct {
        v2u32 s_QX[16 * QX_U2_PER_ROW]; // 4 KiB (DH=256) or 8 KiB (DH=512)
        union {
            v4u32 s_W[512]; // 8 KiB
            struct { uint32_t s_qout[16 * 64]; uint32_t s_c9_hi[1024]; }; // 4 KiB + 4 KiB
            v4u32 s_qout_u4[16 * 16];
            float s_rmax[4][16];
        };
    } smem;

    {
        const int qr_base = tid >> 5, qc8 = tid & 31;
        const v2u32* qx_u2 = reinterpret_cast<const v2u32*>(QX + ((int64_t)local_tile * BM + row_base) * DH);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            #pragma unroll
            for (int q = 0; q < (DH / 256); ++q) {
                int r_idx = p * 8 + qr_base;
                int c_idx = q * 32 + qc8;
                smem.s_QX[idx_qx_u2<DH>(r_idx, c_idx)] = qx_u2[r_idx * QX_U2_PER_ROW + c_idx];
            }
        }
    }
    float sx;
    if constexpr (STATIC_SQ) {
        sx = (lane_m < sub_valid) ? XS[expert] : 0.0f;
    } else {
        sx = (lane_m < sub_valid) ? XS[(int64_t)local_tile * BM + row_base + lane_m] : 0.0f;
    }
    const f32x2 sx2 = {sx, sx};

    const int w_r0 = tid >> 4, w_cu4 = tid & 15;
    const int64_t w_exp_off = (int64_t)expert * DH * DE;
    const int8_t *WG_exp = WG + w_exp_off, *WU_exp = WU + w_exp_off;
    const int ds_r = (lane >> 1) & 31, ds_half = lane & 1;
    int ds_off_0 = idx_w256_u4(ds_r, (wave_col * 2 + 0) * 2 + ds_half);
    int ds_off_1 = idx_w256_u4(ds_r, (wave_col * 2 + 1) * 2 + ds_half);
    const float* wgs_base = PER_CHANNEL ? (WGS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WGS;
    const float* wus_base = PER_CHANNEL ? (WUS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WUS;
    const float gs_scalar = PER_CHANNEL ? 0.0f : WGS[expert];
    const float us_scalar = PER_CHANNEL ? 0.0f : WUS[expert];
    const float* invd_base = InvD + (int64_t)expert * DE + wave_col * 64 + lane_kg;

    v2u32 h0_0,h0_1,h0_2,h0_3, h1_0,h1_1,h1_2,h1_3, h2_0,h2_1,h2_2,h2_3, h3_0,h3_1,h3_2,h3_3;
    v2u32 h4_0,h4_1,h4_2,h4_3, h5_0,h5_1,h5_2,h5_3, h6_0,h6_1,h6_2,h6_3, h7_0,h7_1,h7_2,h7_3;
    v2u32 h8_0,h8_1,h8_2,h8_3;
    float local_max = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        const v4u32* __restrict__ wg_u4 = reinterpret_cast<const v4u32*>(WG_exp + (int64_t)col_tile * BN) + w_cu4;
        const v4u32* __restrict__ wu_u4 = reinterpret_cast<const v4u32*>(WU_exp + (int64_t)col_tile * BN) + w_cu4;
        i32x4 gate_acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        i32x4 up_acc[4]   = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        v4u32 pg0 = wg_u4[(int64_t)w_r0 * W_STRIDE_U4], pg1 = wg_u4[(int64_t)(w_r0 + 16) * W_STRIDE_U4];
        v4u32 pu0, pu1;

        #pragma unroll 1
        for (int k_step = 0; k_step < K_STEPS; ++k_step) {
            smem.s_W[idx_w256_u4(w_r0, w_cu4)] = pg0;
            smem.s_W[idx_w256_u4(w_r0 + 16, w_cu4)] = pg1;
            __syncthreads();
            pu0 = wu_u4[(int64_t)(k_step * 32 + w_r0) * W_STRIDE_U4];
            pu1 = wu_u4[(int64_t)(k_step * 32 + w_r0 + 16) * W_STRIDE_U4];
            v2u32 r_a0 = smem.s_QX[idx_qx_u2<DH>(lane_m, k_step * 4 + lane_kg)];
            i32x2 a0 = {(int32_t)r_a0[0], (int32_t)r_a0[1]};
            #if defined(__gfx936__)
            i32x4 b00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_0]));
            i32x4 b01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_1]));
            gate_acc[0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b00[0], b00[1]}, gate_acc[0]);
            gate_acc[1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b00[2], b00[3]}, gate_acc[1]);
            gate_acc[2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b01[0], b01[1]}, gate_acc[2]);
            gate_acc[3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {b01[2], b01[3]}, gate_acc[3]);
            __syncthreads();
            smem.s_W[idx_w256_u4(w_r0, w_cu4)] = pu0;
            smem.s_W[idx_w256_u4(w_r0 + 16, w_cu4)] = pu1;
            __syncthreads();
            if (k_step + 1 < K_STEPS) {
                pg0 = wg_u4[(int64_t)((k_step + 1) * 32 + w_r0) * W_STRIDE_U4];
                pg1 = wg_u4[(int64_t)((k_step + 1) * 32 + w_r0 + 16) * W_STRIDE_U4];
            }
            i32x4 u00 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_0]));
            i32x4 u01 = __builtin_hcu_ds_read_m32x32_i8(LDS_PTR(&smem.s_W[ds_off_1]));
            up_acc[0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u00[0], u00[1]}, up_acc[0]);
            up_acc[1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u00[2], u00[3]}, up_acc[1]);
            up_acc[2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u01[0], u01[1]}, up_acc[2]);
            up_acc[3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {u01[2], u01[3]}, up_acc[3]);
            #endif
            __syncthreads();
        }
        const float* wgs_c = wgs_base + col_tile * BN;
        const float* wus_c = wus_base + col_tile * BN;
        const float* inv_c = invd_base + col_tile * BN;
        v2u32 cur[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f32x2 gs0 = PER_CHANNEL ? f32x2{wgs_c[ni*16+0], wgs_c[ni*16+4]}  : f32x2{gs_scalar, gs_scalar};
            f32x2 gs1 = PER_CHANNEL ? f32x2{wgs_c[ni*16+8], wgs_c[ni*16+12]} : f32x2{gs_scalar, gs_scalar};
            f32x2 us0 = PER_CHANNEL ? f32x2{wus_c[ni*16+0], wus_c[ni*16+4]}  : f32x2{us_scalar, us_scalar};
            f32x2 us1 = PER_CHANNEL ? f32x2{wus_c[ni*16+8], wus_c[ni*16+12]} : f32x2{us_scalar, us_scalar};
            fused_swi_bf16<PER_CHANNEL>(gate_acc[ni], up_acc[ni], sx2, gs0, gs1, us0, us1, cur[ni]);
            uint32_t pk01 = cur[ni][0], pk23 = cur[ni][1];
            float m4 = fmaxf(
                fmaxf(fabsf(bf16_low_to_f32(pk01) * inv_c[ni*16+0]), fabsf(bf16_high_to_f32(pk01) * inv_c[ni*16+4])),
                fmaxf(fabsf(bf16_low_to_f32(pk23) * inv_c[ni*16+8]), fabsf(bf16_high_to_f32(pk23) * inv_c[ni*16+12]))
            );
            local_max = (col_tile == 0 && ni == 0) ? m4 : fmaxf(local_max, m4);
        }
        if (col_tile == 0)      { h0_0=cur[0]; h0_1=cur[1]; h0_2=cur[2]; h0_3=cur[3]; }
        else if (col_tile == 1) { h1_0=cur[0]; h1_1=cur[1]; h1_2=cur[2]; h1_3=cur[3]; }
        else if (col_tile == 2) { h2_0=cur[0]; h2_1=cur[1]; h2_2=cur[2]; h2_3=cur[3]; }
        else if (col_tile == 3) { h3_0=cur[0]; h3_1=cur[1]; h3_2=cur[2]; h3_3=cur[3]; }
        else if (col_tile == 4) { h4_0=cur[0]; h4_1=cur[1]; h4_2=cur[2]; h4_3=cur[3]; }
        else if (N_TILES > 5 && col_tile == 5) { h5_0=cur[0]; h5_1=cur[1]; h5_2=cur[2]; h5_3=cur[3]; }
        else if (N_TILES > 5 && col_tile == 6) { h6_0=cur[0]; h6_1=cur[1]; h6_2=cur[2]; h6_3=cur[3]; }
        else if (N_TILES > 5 && col_tile == 7) { h7_0=cur[0]; h7_1=cur[1]; h7_2=cur[2]; h7_3=cur[3]; }
        else if (N_TILES > 8 && col_tile == 8) { h8_0=cur[0]; h8_1=cur[1]; h8_2=cur[2]; h8_3=cur[3]; }
        else if constexpr (N_TILES > 8) {
            v2u32* s_c9_hi = reinterpret_cast<v2u32*>(smem.s_c9_hi);
            smem.s_QX[0 * 256 + tid] = cur[0];
            smem.s_QX[1 * 256 + tid] = cur[1];
            s_c9_hi[0 * 256 + tid] = cur[2];
            s_c9_hi[1 * 256 + tid] = cur[3];
        }
    }

    local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
    if (lane_kg == 0) smem.s_rmax[wave_col][lane_m] = local_max;
    __syncthreads();

    float row_max = fmaxf(
        fmaxf(smem.s_rmax[0][lane_m], smem.s_rmax[1][lane_m]),
        fmaxf(smem.s_rmax[2][lane_m], smem.s_rmax[3][lane_m])
    );
    double denom = (row_max > 0.0f) ? (double)row_max : 1.0;
    float factor = (row_max > 0.0f) ? (float)(127.0 / denom) : 0.0f;
    float scale = (float)((double)row_max / 127.0);
    if (wave_col == 0 && lane_kg == 0 && lane_m < sub_valid) {
        SH[(int64_t)local_tile * BM + row_base + lane_m] = scale;
    }
    __syncthreads();

    const uint32_t sel01 = 0x00000400u | ((uint32_t)lane_kg * 0x0101u);
    int8_t* QH_row_base = QH + ((int64_t)local_tile * BM + row_base) * DE;

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        v2u32 cur[4];
        if (col_tile == 0)      { cur[0]=h0_0; cur[1]=h0_1; cur[2]=h0_2; cur[3]=h0_3; }
        else if (col_tile == 1) { cur[0]=h1_0; cur[1]=h1_1; cur[2]=h1_2; cur[3]=h1_3; }
        else if (col_tile == 2) { cur[0]=h2_0; cur[1]=h2_1; cur[2]=h2_2; cur[3]=h2_3; }
        else if (col_tile == 3) { cur[0]=h3_0; cur[1]=h3_1; cur[2]=h3_2; cur[3]=h3_3; }
        else if (col_tile == 4) { cur[0]=h4_0; cur[1]=h4_1; cur[2]=h4_2; cur[3]=h4_3; }
        else if (N_TILES > 5 && col_tile == 5) { cur[0]=h5_0; cur[1]=h5_1; cur[2]=h5_2; cur[3]=h5_3; }
        else if (N_TILES > 5 && col_tile == 6) { cur[0]=h6_0; cur[1]=h6_1; cur[2]=h6_2; cur[3]=h6_3; }
        else if (N_TILES > 5 && col_tile == 7) { cur[0]=h7_0; cur[1]=h7_1; cur[2]=h7_2; cur[3]=h7_3; }
        else if (N_TILES > 8 && col_tile == 8) { cur[0]=h8_0; cur[1]=h8_1; cur[2]=h8_2; cur[3]=h8_3; }
        else if constexpr (N_TILES > 8) {
            v2u32* s_c9_hi = reinterpret_cast<v2u32*>(smem.s_c9_hi);
            cur[0] = smem.s_QX[0 * 256 + tid];
            cur[1] = smem.s_QX[1 * 256 + tid];
            cur[2] = s_c9_hi[0 * 256 + tid];
            cur[3] = s_c9_hi[1 * 256 + tid];
        }
        const float* inv_c = invd_base + col_tile * BN;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            v2u32 pk = cur[ni];
            uint32_t my4 = pack4_i8(
                bf16_low_to_f32(pk[0]) * inv_c[ni*16+0],
                bf16_high_to_f32(pk[0]) * inv_c[ni*16+4],
                bf16_low_to_f32(pk[1]) * inv_c[ni*16+8],
                bf16_high_to_f32(pk[1]) * inv_c[ni*16+12],
                factor
            );
            uint32_t p0 = __shfl(my4, lane_m + 0), p1 = __shfl(my4, lane_m + 16);
            uint32_t p2 = __shfl(my4, lane_m + 32), p3 = __shfl(my4, lane_m + 48);
            uint32_t t01 = __builtin_amdgcn_perm(p1, p0, sel01);
            uint32_t t23 = __builtin_amdgcn_perm(p3, p2, sel01);
            smem.s_qout[idx_qout(lane_m, wave_col * 16 + ni * 4 + lane_kg)] =
                __builtin_amdgcn_perm(t23, t01, 0x05040100u);
        }
        __syncthreads();
        int wr_r = tid >> 4, wr_cu4 = tid & 15;
        if (wr_r < sub_valid) {
            v4u32 out_v = smem.s_qout_u4[(wr_r << 4) | (wr_cu4 ^ (wr_r & 7))];
            if ((wr_r >> 3) & 1) out_v = {out_v[2], out_v[3], out_v[0], out_v[1]};
            __builtin_nontemporal_store(
                out_v, reinterpret_cast<v4u32*>(QH_row_base + (int64_t)wr_r * DE + (int64_t)col_tile * BN + wr_cu4 * 16)
            );
        }
        if (col_tile + 1 < N_TILES) __syncthreads();
    }
}

// Zero-spill preshuffled fused GateUp -> QuantDown kernel (BM_SUB=32, BN=256, DE <= 2048).
// 16 KiB union LDS, 3 CTAs/CU, 0 GEMM barriers, 0 spill; eliminates BF16 hidden round-trip.
template <int DH, int DE, bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 3)
fused_gu_qd_preshuf_bm32_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG_p,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU_p,
    const float* __restrict__ WUS,
    const float* __restrict__ InvD,
    int8_t* __restrict__ QH,
    float* __restrict__ SH,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert((DH == 256 || DH == 512) && (DE == 1280 || DE == 2048),
                  "fused_gu_qd_preshuf_bm32_kernel supports DH in {256, 512}, DE in {1280, 2048}");
    constexpr int BM_SUB = 32, BM = 64, BN = 256, SUBS = 2;
    constexpr int K32 = DH / 32, N32 = DE / 32, N_TILES = DE / 256;
    constexpr int QX_U2_PER_ROW = DH / 8;
    const int local_tile = blockIdx.x / SUBS, row_sub = blockIdx.x % SUBS;
    if (local_tile >= active_tiles) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows_total = raw_rows < BM ? raw_rows : BM;
    const int row_base = row_sub * BM_SUB;
    if (row_base >= valid_rows_total) return;
    const int rem_rows = valid_rows_total - row_base;
    const int sub_valid = rem_rows < BM_SUB ? rem_rows : BM_SUB;

    const int tid = threadIdx.x, wave_col = tid >> 6, lane = tid & 63;
    const int lane_m = lane & 15, lane_kg = lane >> 4;

    __shared__ union {
        v2u32 s_QX[32 * QX_U2_PER_ROW]; // 8 KiB (DH=256) or 16 KiB (DH=512)
        struct { uint32_t s_qout[32 * 64]; float s_rmax[4][32]; }; // 8.5 KiB
        v4u32 s_qout_u4[32 * 16];
    } smem;

    {
        const int qr_base = tid >> 5, qc8 = tid & 31;
        const v2u32* qx_u2 = reinterpret_cast<const v2u32*>(QX + ((int64_t)local_tile * BM + row_base) * DH);
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int q = 0; q < (DH / 256); ++q) {
                int r_idx = p * 8 + qr_base, c_idx = q * 32 + qc8;
                smem.s_QX[idx_qx_u2<DH>(r_idx, c_idx)] = qx_u2[r_idx * QX_U2_PER_ROW + c_idx];
            }
    }

    const v4u32* __restrict__ wg_exp = reinterpret_cast<const v4u32*>(WG_p) + ((int64_t)expert * N32 * K32) * 64 + lane;
    const v4u32* __restrict__ wu_exp = reinterpret_cast<const v4u32*>(WU_p) + ((int64_t)expert * N32 * K32) * 64 + lane;
    const float* wgs_base = PER_CHANNEL ? (WGS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WGS;
    const float* wus_base = PER_CHANNEL ? (WUS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WUS;
    const float gs_scalar = PER_CHANNEL ? 0.0f : WGS[expert];
    const float us_scalar = PER_CHANNEL ? 0.0f : WUS[expert];
    const float* invd_base = InvD + (int64_t)expert * DE + wave_col * 64 + lane_kg;

    v2u32 h0_0,h0_1,h0_2,h0_3, h1_0,h1_1,h1_2,h1_3, h2_0,h2_1,h2_2,h2_3, h3_0,h3_1,h3_2,h3_3;
    v2u32 h4_0,h4_1,h4_2,h4_3, h5_0,h5_1,h5_2,h5_3, h6_0,h6_1,h6_2,h6_3, h7_0,h7_1,h7_2,h7_3;
    v2u32 k0_0,k0_1,k0_2,k0_3, k1_0,k1_1,k1_2,k1_3, k2_0,k2_1,k2_2,k2_3, k3_0,k3_1,k3_2,k3_3;
    v2u32 k4_0,k4_1,k4_2,k4_3, k5_0,k5_1,k5_2,k5_3, k6_0,k6_1,k6_2,k6_3, k7_0,k7_1,k7_2,k7_3;
    float lmax0 = 0.0f, lmax1 = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        const int n32_base = col_tile * 8 + wave_col * 2;
        const v4u32* __restrict__ wg0 = wg_exp + (int64_t)(n32_base + 0) * K32 * 64;
        const v4u32* __restrict__ wg1 = wg_exp + (int64_t)(n32_base + 1) * K32 * 64;
        const v4u32* __restrict__ wu0 = wu_exp + (int64_t)(n32_base + 0) * K32 * 64;
        const v4u32* __restrict__ wu1 = wu_exp + (int64_t)(n32_base + 1) * K32 * 64;

        i32x4 ga0_0={0,0,0,0}, ga0_1={0,0,0,0}, ga0_2={0,0,0,0}, ga0_3={0,0,0,0};
        i32x4 ga1_0={0,0,0,0}, ga1_1={0,0,0,0}, ga1_2={0,0,0,0}, ga1_3={0,0,0,0};
        i32x4 ua0_0={0,0,0,0}, ua0_1={0,0,0,0}, ua0_2={0,0,0,0}, ua0_3={0,0,0,0};
        i32x4 ua1_0={0,0,0,0}, ua1_1={0,0,0,0}, ua1_2={0,0,0,0}, ua1_3={0,0,0,0};

        i32x4 w0 = __builtin_bit_cast(i32x4, wg0[0]);
        i32x4 w1 = __builtin_bit_cast(i32x4, wg1[0]);

        #if defined(__gfx936__)
        #pragma unroll 1
        for (int ks = 0; ks < K32; ++ks) {
            v2u32 ra0 = smem.s_QX[idx_qx_u2<DH>(lane_m,      ks * 4 + lane_kg)];
            v2u32 ra1 = smem.s_QX[idx_qx_u2<DH>(16 + lane_m, ks * 4 + lane_kg)];
            i32x2 a0 = {(int32_t)ra0[0], (int32_t)ra0[1]};
            i32x2 a1 = {(int32_t)ra1[0], (int32_t)ra1[1]};
            i32x4 nw0 = __builtin_bit_cast(i32x4, wu0[ks * 64]);
            i32x4 nw1 = __builtin_bit_cast(i32x4, wu1[ks * 64]);

            ga0_0 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w0[0], w0[1]}, ga0_0);
            ga0_1 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w0[2], w0[3]}, ga0_1);
            ga0_2 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w1[0], w1[1]}, ga0_2);
            ga0_3 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w1[2], w1[3]}, ga0_3);
            ga1_0 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {w0[0], w0[1]}, ga1_0);
            ga1_1 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {w0[2], w0[3]}, ga1_1);
            ga1_2 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {w1[0], w1[1]}, ga1_2);
            ga1_3 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {w1[2], w1[3]}, ga1_3);

            if (ks + 1 < K32) {
                w0 = __builtin_bit_cast(i32x4, wg0[(ks + 1) * 64]);
                w1 = __builtin_bit_cast(i32x4, wg1[(ks + 1) * 64]);
            }
            ua0_0 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw0[0], nw0[1]}, ua0_0);
            ua0_1 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw0[2], nw0[3]}, ua0_1);
            ua0_2 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw1[0], nw1[1]}, ua0_2);
            ua0_3 = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw1[2], nw1[3]}, ua0_3);
            ua1_0 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {nw0[0], nw0[1]}, ua1_0);
            ua1_1 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {nw0[2], nw0[3]}, ua1_1);
            ua1_2 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {nw1[0], nw1[1]}, ua1_2);
            ua1_3 = __builtin_hcu_mmac_i32_16x16x32_i8(a1, {nw1[2], nw1[3]}, ua1_3);
        }
        #endif

        float sx0, sx1;
        if constexpr (STATIC_SQ) {
            float sa = XS[expert];
            sx0 = (lane_m < sub_valid) ? sa : 0.0f;
            sx1 = (16 + lane_m < sub_valid) ? sa : 0.0f;
        } else {
            sx0 = (lane_m < sub_valid) ? XS[(int64_t)local_tile * BM + row_base + lane_m] : 0.0f;
            sx1 = (16 + lane_m < sub_valid) ? XS[(int64_t)local_tile * BM + row_base + 16 + lane_m] : 0.0f;
        }
        const f32x2 sx2_0 = {sx0, sx0}, sx2_1 = {sx1, sx1};

        const float* wgs_c = wgs_base + col_tile * BN;
        const float* wus_c = wus_base + col_tile * BN;
        const float* inv_c = invd_base + col_tile * BN;

        #define DO_NI_DIRECT(NI, GA0, UA0, GA1, UA1) { \
            f32x2 gs0 = PER_CHANNEL ? f32x2{wgs_c[NI*16+0], wgs_c[NI*16+4]}  : f32x2{gs_scalar, gs_scalar}; \
            f32x2 gs1 = PER_CHANNEL ? f32x2{wgs_c[NI*16+8], wgs_c[NI*16+12]} : f32x2{gs_scalar, gs_scalar}; \
            f32x2 us0 = PER_CHANNEL ? f32x2{wus_c[NI*16+0], wus_c[NI*16+4]}  : f32x2{us_scalar, us_scalar}; \
            f32x2 us1 = PER_CHANNEL ? f32x2{wus_c[NI*16+8], wus_c[NI*16+12]} : f32x2{us_scalar, us_scalar}; \
            f32x2 iv0 = {inv_c[NI*16+0], inv_c[NI*16+4]}, iv1 = {inv_c[NI*16+8], inv_c[NI*16+12]}; \
            v2u32 r0 = swiglu7_4_opt(GA0, UA0, sx2_0, gs0, gs1, us0, us1); \
            v2u32 r1 = swiglu7_4_opt(GA1, UA1, sx2_1, gs0, gs1, us0, us1); \
            f32x2 v0a = f32x2{bf16_low_to_f32(r0[0]), bf16_high_to_f32(r0[0])} * iv0; \
            f32x2 v0b = f32x2{bf16_low_to_f32(r0[1]), bf16_high_to_f32(r0[1])} * iv1; \
            f32x2 v1a = f32x2{bf16_low_to_f32(r1[0]), bf16_high_to_f32(r1[0])} * iv0; \
            f32x2 v1b = f32x2{bf16_low_to_f32(r1[1]), bf16_high_to_f32(r1[1])} * iv1; \
            float m0 = fmaxf(fmaxf(fabsf(v0a[0]), fabsf(v0a[1])), fmaxf(fabsf(v0b[0]), fabsf(v0b[1]))); \
            float m1 = fmaxf(fmaxf(fabsf(v1a[0]), fabsf(v1a[1])), fmaxf(fabsf(v1b[0]), fabsf(v1b[1]))); \
            lmax0 = (col_tile == 0 && NI == 0) ? m0 : fmaxf(lmax0, m0); \
            lmax1 = (col_tile == 0 && NI == 0) ? m1 : fmaxf(lmax1, m1); \
            if      (col_tile == 0) { h0_##NI = r0; k0_##NI = r1; } \
            else if (col_tile == 1) { h1_##NI = r0; k1_##NI = r1; } \
            else if (col_tile == 2) { h2_##NI = r0; k2_##NI = r1; } \
            else if (col_tile == 3) { h3_##NI = r0; k3_##NI = r1; } \
            else if (col_tile == 4) { h4_##NI = r0; k4_##NI = r1; } \
            else if (N_TILES > 5 && col_tile == 5) { h5_##NI = r0; k5_##NI = r1; } \
            else if (N_TILES > 5 && col_tile == 6) { h6_##NI = r0; k6_##NI = r1; } \
            else if constexpr (N_TILES > 5) { h7_##NI = r0; k7_##NI = r1; } \
        }
        DO_NI_DIRECT(0, ga0_0, ua0_0, ga1_0, ua1_0)
        DO_NI_DIRECT(1, ga0_1, ua0_1, ga1_1, ua1_1)
        DO_NI_DIRECT(2, ga0_2, ua0_2, ga1_2, ua1_2)
        DO_NI_DIRECT(3, ga0_3, ua0_3, ga1_3, ua1_3)
        #undef DO_NI_DIRECT
    }

    __syncthreads();
    lmax0 = fmaxf(lmax0, __shfl_xor(lmax0, 16)); lmax0 = fmaxf(lmax0, __shfl_xor(lmax0, 32));
    lmax1 = fmaxf(lmax1, __shfl_xor(lmax1, 16)); lmax1 = fmaxf(lmax1, __shfl_xor(lmax1, 32));
    if (lane_kg == 0) { smem.s_rmax[wave_col][lane_m] = lmax0; smem.s_rmax[wave_col][16 + lane_m] = lmax1; }
    __syncthreads();

    float rmax0 = fmaxf(fmaxf(smem.s_rmax[0][lane_m], smem.s_rmax[1][lane_m]), fmaxf(smem.s_rmax[2][lane_m], smem.s_rmax[3][lane_m]));
    float rmax1 = fmaxf(fmaxf(smem.s_rmax[0][16+lane_m], smem.s_rmax[1][16+lane_m]), fmaxf(smem.s_rmax[2][16+lane_m], smem.s_rmax[3][16+lane_m]));
    float fac0 = (rmax0 > 0.0f) ? (float)(127.0 / (double)rmax0) : 0.0f;
    float fac1 = (rmax1 > 0.0f) ? (float)(127.0 / (double)rmax1) : 0.0f;
    f32x2 fac2_0 = {fac0, fac0}, fac2_1 = {fac1, fac1};
    if (wave_col == 0 && lane_kg == 0) {
        if (lane_m < sub_valid) SH[(int64_t)local_tile * BM + row_base + lane_m] = (float)((double)rmax0 / 127.0);
        if (16 + lane_m < sub_valid) SH[(int64_t)local_tile * BM + row_base + 16 + lane_m] = (float)((double)rmax1 / 127.0);
    }
    __syncthreads();

    const uint32_t sel01 = 0x00000400u | ((uint32_t)lane_kg * 0x0101u);
    int8_t* QH_row_base = QH + ((int64_t)local_tile * BM + row_base) * DE;

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        v2u32 c0[4], c1[4];
        if      (col_tile == 0) { c0[0]=h0_0; c0[1]=h0_1; c0[2]=h0_2; c0[3]=h0_3; c1[0]=k0_0; c1[1]=k0_1; c1[2]=k0_2; c1[3]=k0_3; }
        else if (col_tile == 1) { c0[0]=h1_0; c0[1]=h1_1; c0[2]=h1_2; c0[3]=h1_3; c1[0]=k1_0; c1[1]=k1_1; c1[2]=k1_2; c1[3]=k1_3; }
        else if (col_tile == 2) { c0[0]=h2_0; c0[1]=h2_1; c0[2]=h2_2; c0[3]=h2_3; c1[0]=k2_0; c1[1]=k2_1; c1[2]=k2_2; c1[3]=k2_3; }
        else if (col_tile == 3) { c0[0]=h3_0; c0[1]=h3_1; c0[2]=h3_2; c0[3]=h3_3; c1[0]=k3_0; c1[1]=k3_1; c1[2]=k3_2; c1[3]=k3_3; }
        else if (col_tile == 4) { c0[0]=h4_0; c0[1]=h4_1; c0[2]=h4_2; c0[3]=h4_3; c1[0]=k4_0; c1[1]=k4_1; c1[2]=k4_2; c1[3]=k4_3; }
        else if (N_TILES > 5 && col_tile == 5) { c0[0]=h5_0; c0[1]=h5_1; c0[2]=h5_2; c0[3]=h5_3; c1[0]=k5_0; c1[1]=k5_1; c1[2]=k5_2; c1[3]=k5_3; }
        else if (N_TILES > 5 && col_tile == 6) { c0[0]=h6_0; c0[1]=h6_1; c0[2]=h6_2; c0[3]=h6_3; c1[0]=k6_0; c1[1]=k6_1; c1[2]=k6_2; c1[3]=k6_3; }
        else if constexpr (N_TILES > 5) { c0[0]=h7_0; c0[1]=h7_1; c0[2]=h7_2; c0[3]=h7_3; c1[0]=k7_0; c1[1]=k7_1; c1[2]=k7_2; c1[3]=k7_3; }

        const float* inv_c = invd_base + col_tile * BN;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f32x2 iv0 = {inv_c[ni*16+0], inv_c[ni*16+4]}, iv1 = {inv_c[ni*16+8], inv_c[ni*16+12]};
            uint32_t my4_0 = pack4_i8_pk(
                f32x2{bf16_low_to_f32(c0[ni][0]), bf16_high_to_f32(c0[ni][0])} * iv0,
                f32x2{bf16_low_to_f32(c0[ni][1]), bf16_high_to_f32(c0[ni][1])} * iv1, fac2_0);
            uint32_t p0 = __shfl(my4_0, lane_m + 0), p1 = __shfl(my4_0, lane_m + 16);
            uint32_t p2 = __shfl(my4_0, lane_m + 32), p3 = __shfl(my4_0, lane_m + 48);
            uint32_t t01 = __builtin_amdgcn_perm(p1, p0, sel01);
            uint32_t t23 = __builtin_amdgcn_perm(p3, p2, sel01);
            smem.s_qout[idx_qout(lane_m, wave_col * 16 + ni * 4 + lane_kg)] = __builtin_amdgcn_perm(t23, t01, 0x05040100u);

            uint32_t my4_1 = pack4_i8_pk(
                f32x2{bf16_low_to_f32(c1[ni][0]), bf16_high_to_f32(c1[ni][0])} * iv0,
                f32x2{bf16_low_to_f32(c1[ni][1]), bf16_high_to_f32(c1[ni][1])} * iv1, fac2_1);
            p0 = __shfl(my4_1, lane_m + 0); p1 = __shfl(my4_1, lane_m + 16);
            p2 = __shfl(my4_1, lane_m + 32); p3 = __shfl(my4_1, lane_m + 48);
            t01 = __builtin_amdgcn_perm(p1, p0, sel01);
            t23 = __builtin_amdgcn_perm(p3, p2, sel01);
            smem.s_qout[idx_qout(16 + lane_m, wave_col * 16 + ni * 4 + lane_kg)] = __builtin_amdgcn_perm(t23, t01, 0x05040100u);
        }
        __syncthreads();
        int wr_r0 = tid >> 4, wr_cu4 = tid & 15;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int wr_r = wr_r0 + p * 16;
            if (wr_r < sub_valid) {
                v4u32 out_v = smem.s_qout_u4[(wr_r << 4) | (wr_cu4 ^ (wr_r & 7))];
                if ((wr_r >> 3) & 1) out_v = {out_v[2], out_v[3], out_v[0], out_v[1]};
                __builtin_nontemporal_store(
                    out_v, reinterpret_cast<v4u32*>(QH_row_base + (int64_t)wr_r * DE + (int64_t)col_tile * BN + wr_cu4 * 16));
            }
        }
        if (col_tile + 1 < N_TILES) __syncthreads();
    }
}

// Zero-spill preshuffled fused GateUp -> QuantDown kernel for DE=2560 (N_TILES=10, BM_SUB=16, 4 CTAs/CU).
template <int DH, int DE, bool PER_CHANNEL, bool STATIC_SQ>
__global__ void __launch_bounds__(256, 4)
fused_gu_qd_preshuf_bm16_kernel(
    const int8_t* __restrict__ QX,
    const float* __restrict__ XS,
    const int8_t* __restrict__ WG_p,
    const float* __restrict__ WGS,
    const int8_t* __restrict__ WU_p,
    const float* __restrict__ WUS,
    const float* __restrict__ InvD,
    int8_t* __restrict__ QH,
    float* __restrict__ SH,
    const int32_t* __restrict__ Experts,
    const int32_t* __restrict__ Starts,
    const int32_t* __restrict__ Ends,
    int tile_base,
    int active_tiles,
    int skip_expert
) {
    static_assert(DH == 256 && DE == 2560, "fused_gu_qd_preshuf_bm16_kernel is specialized for (256, 2560)");
    constexpr int BM_SUB = 16, BM = 64, BN = 256, SUBS = 4;
    constexpr int K32 = DH / 32, N32 = DE / 32, N_TILES = DE / 256; // 10
    constexpr int QX_U2_PER_ROW = DH / 8;
    const int local_tile = blockIdx.x / SUBS, row_sub = blockIdx.x % SUBS;
    if (local_tile >= active_tiles) return;
    const int expert = Experts[tile_base + local_tile];
    if (expert < 0 || expert == skip_expert) return;
    const int raw_rows = Ends[tile_base + local_tile] - Starts[tile_base + local_tile];
    const int valid_rows_total = raw_rows < BM ? raw_rows : BM;
    const int row_base = row_sub * BM_SUB;
    if (row_base >= valid_rows_total) return;
    const int rem_rows = valid_rows_total - row_base;
    const int sub_valid = rem_rows < BM_SUB ? rem_rows : BM_SUB;

    const int tid = threadIdx.x, wave_col = tid >> 6, lane = tid & 63;
    const int lane_m = lane & 15, lane_kg = lane >> 4;

    __shared__ struct {
        v2u32 s_QX[16 * QX_U2_PER_ROW]; // 4 KiB (reused for c9[0..1] after col_tile==9 GEMM)
        v2u32 s_c9_hi[512];             // 4 KiB (disjoint from s_qout and s_rmax!)
        union {
            uint32_t s_qout[16 * 64];   // 4 KiB
            v4u32 s_qout_u4[16 * 16];
            float s_rmax[4][16];
        };
    } smem; // 12 KiB total -> 4 CTAs/CU!

    {
        const int qr_base = tid >> 5, qc8 = tid & 31;
        const v2u32* qx_u2 = reinterpret_cast<const v2u32*>(QX + ((int64_t)local_tile * BM + row_base) * DH);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r_idx = p * 8 + qr_base;
            smem.s_QX[idx_qx_u2<DH>(r_idx, qc8)] = qx_u2[r_idx * QX_U2_PER_ROW + qc8];
        }
    }
    float sx;
    if constexpr (STATIC_SQ) sx = (lane_m < sub_valid) ? XS[expert] : 0.0f;
    else sx = (lane_m < sub_valid) ? XS[(int64_t)local_tile * BM + row_base + lane_m] : 0.0f;
    const f32x2 sx2 = {sx, sx};

    const v4u32* __restrict__ wg_exp = reinterpret_cast<const v4u32*>(WG_p) + ((int64_t)expert * N32 * K32) * 64 + lane;
    const v4u32* __restrict__ wu_exp = reinterpret_cast<const v4u32*>(WU_p) + ((int64_t)expert * N32 * K32) * 64 + lane;
    const float* wgs_base = PER_CHANNEL ? (WGS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WGS;
    const float* wus_base = PER_CHANNEL ? (WUS + (int64_t)expert * DE + wave_col * 64 + lane_kg) : WUS;
    const float gs_scalar = PER_CHANNEL ? 0.0f : WGS[expert];
    const float us_scalar = PER_CHANNEL ? 0.0f : WUS[expert];
    const float* invd_base = InvD + (int64_t)expert * DE + wave_col * 64 + lane_kg;

    v2u32 h0_0,h0_1,h0_2,h0_3, h1_0,h1_1,h1_2,h1_3, h2_0,h2_1,h2_2,h2_3, h3_0,h3_1,h3_2,h3_3;
    v2u32 h4_0,h4_1,h4_2,h4_3, h5_0,h5_1,h5_2,h5_3, h6_0,h6_1,h6_2,h6_3, h7_0,h7_1,h7_2,h7_3;
    v2u32 h8_0,h8_1,h8_2,h8_3;
    float local_max = 0.0f;
    __syncthreads();

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        const int n32_base = col_tile * 8 + wave_col * 2;
        const v4u32* __restrict__ wg0 = wg_exp + (int64_t)(n32_base + 0) * K32 * 64;
        const v4u32* __restrict__ wg1 = wg_exp + (int64_t)(n32_base + 1) * K32 * 64;
        const v4u32* __restrict__ wu0 = wu_exp + (int64_t)(n32_base + 0) * K32 * 64;
        const v4u32* __restrict__ wu1 = wu_exp + (int64_t)(n32_base + 1) * K32 * 64;

        i32x4 gate_acc[4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        i32x4 up_acc[4]   = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

        i32x4 w0 = __builtin_bit_cast(i32x4, wg0[0]);
        i32x4 w1 = __builtin_bit_cast(i32x4, wg1[0]);

        #if defined(__gfx936__)
        #pragma unroll 1
        for (int ks = 0; ks < K32; ++ks) {
            v2u32 r_a = smem.s_QX[idx_qx_u2<DH>(lane_m, ks * 4 + lane_kg)];
            i32x2 a0 = {(int32_t)r_a[0], (int32_t)r_a[1]};
            i32x4 nw0 = __builtin_bit_cast(i32x4, wu0[ks * 64]);
            i32x4 nw1 = __builtin_bit_cast(i32x4, wu1[ks * 64]);
            gate_acc[0] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w0[0], w0[1]}, gate_acc[0]);
            gate_acc[1] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w0[2], w0[3]}, gate_acc[1]);
            gate_acc[2] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w1[0], w1[1]}, gate_acc[2]);
            gate_acc[3] = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {w1[2], w1[3]}, gate_acc[3]);
            if (ks + 1 < K32) {
                w0 = __builtin_bit_cast(i32x4, wg0[(ks + 1) * 64]);
                w1 = __builtin_bit_cast(i32x4, wg1[(ks + 1) * 64]);
            }
            up_acc[0]   = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw0[0], nw0[1]}, up_acc[0]);
            up_acc[1]   = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw0[2], nw0[3]}, up_acc[1]);
            up_acc[2]   = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw1[0], nw1[1]}, up_acc[2]);
            up_acc[3]   = __builtin_hcu_mmac_i32_16x16x32_i8(a0, {nw1[2], nw1[3]}, up_acc[3]);
        }
        #endif

        const float* wgs_c = wgs_base + col_tile * BN;
        const float* wus_c = wus_base + col_tile * BN;
        const float* inv_c = invd_base + col_tile * BN;
        v2u32 cur[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f32x2 gs0 = PER_CHANNEL ? f32x2{wgs_c[ni*16+0], wgs_c[ni*16+4]}  : f32x2{gs_scalar, gs_scalar};
            f32x2 gs1 = PER_CHANNEL ? f32x2{wgs_c[ni*16+8], wgs_c[ni*16+12]} : f32x2{gs_scalar, gs_scalar};
            f32x2 us0 = PER_CHANNEL ? f32x2{wus_c[ni*16+0], wus_c[ni*16+4]}  : f32x2{us_scalar, us_scalar};
            f32x2 us1 = PER_CHANNEL ? f32x2{wus_c[ni*16+8], wus_c[ni*16+12]} : f32x2{us_scalar, us_scalar};
            cur[ni] = swiglu7_4_opt(gate_acc[ni], up_acc[ni], sx2, gs0, gs1, us0, us1);
            f32x2 v01 = f32x2{bf16_low_to_f32(cur[ni][0]), bf16_high_to_f32(cur[ni][0])} * f32x2{inv_c[ni*16+0], inv_c[ni*16+4]};
            f32x2 v23 = f32x2{bf16_low_to_f32(cur[ni][1]), bf16_high_to_f32(cur[ni][1])} * f32x2{inv_c[ni*16+8], inv_c[ni*16+12]};
            float m4 = fmaxf(fmaxf(fabsf(v01[0]), fabsf(v01[1])), fmaxf(fabsf(v23[0]), fabsf(v23[1])));
            local_max = (col_tile == 0 && ni == 0) ? m4 : fmaxf(local_max, m4);
        }
        if      (col_tile == 0) { h0_0=cur[0]; h0_1=cur[1]; h0_2=cur[2]; h0_3=cur[3]; }
        else if (col_tile == 1) { h1_0=cur[0]; h1_1=cur[1]; h1_2=cur[2]; h1_3=cur[3]; }
        else if (col_tile == 2) { h2_0=cur[0]; h2_1=cur[1]; h2_2=cur[2]; h2_3=cur[3]; }
        else if (col_tile == 3) { h3_0=cur[0]; h3_1=cur[1]; h3_2=cur[2]; h3_3=cur[3]; }
        else if (col_tile == 4) { h4_0=cur[0]; h4_1=cur[1]; h4_2=cur[2]; h4_3=cur[3]; }
        else if (col_tile == 5) { h5_0=cur[0]; h5_1=cur[1]; h5_2=cur[2]; h5_3=cur[3]; }
        else if (col_tile == 6) { h6_0=cur[0]; h6_1=cur[1]; h6_2=cur[2]; h6_3=cur[3]; }
        else if (col_tile == 7) { h7_0=cur[0]; h7_1=cur[1]; h7_2=cur[2]; h7_3=cur[3]; }
        else if (col_tile == 8) { h8_0=cur[0]; h8_1=cur[1]; h8_2=cur[2]; h8_3=cur[3]; }
        else {
            __syncthreads(); // Ensure all waves finished reading s_QX before reusing it for c9[0..1]
            smem.s_QX[0 * 256 + tid] = cur[0];
            smem.s_QX[1 * 256 + tid] = cur[1];
            smem.s_c9_hi[0 * 256 + tid] = cur[2];
            smem.s_c9_hi[1 * 256 + tid] = cur[3];
        }
    }

    local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
    if (lane_kg == 0) smem.s_rmax[wave_col][lane_m] = local_max;
    __syncthreads();

    float row_max = fmaxf(fmaxf(smem.s_rmax[0][lane_m], smem.s_rmax[1][lane_m]),
                          fmaxf(smem.s_rmax[2][lane_m], smem.s_rmax[3][lane_m]));
    float factor = (row_max > 0.0f) ? (float)(127.0 / (double)row_max) : 0.0f;
    f32x2 fac2 = {factor, factor};
    if (wave_col == 0 && lane_kg == 0 && lane_m < sub_valid) {
        SH[(int64_t)local_tile * BM + row_base + lane_m] = (float)((double)row_max / 127.0);
    }
    __syncthreads();

    const uint32_t sel01 = 0x00000400u | ((uint32_t)lane_kg * 0x0101u);
    int8_t* QH_row_base = QH + ((int64_t)local_tile * BM + row_base) * DE;

    #pragma unroll 1
    for (int col_tile = 0; col_tile < N_TILES; ++col_tile) {
        v2u32 cur[4];
        if      (col_tile == 0) { cur[0]=h0_0; cur[1]=h0_1; cur[2]=h0_2; cur[3]=h0_3; }
        else if (col_tile == 1) { cur[0]=h1_0; cur[1]=h1_1; cur[2]=h1_2; cur[3]=h1_3; }
        else if (col_tile == 2) { cur[0]=h2_0; cur[1]=h2_1; cur[2]=h2_2; cur[3]=h2_3; }
        else if (col_tile == 3) { cur[0]=h3_0; cur[1]=h3_1; cur[2]=h3_2; cur[3]=h3_3; }
        else if (col_tile == 4) { cur[0]=h4_0; cur[1]=h4_1; cur[2]=h4_2; cur[3]=h4_3; }
        else if (col_tile == 5) { cur[0]=h5_0; cur[1]=h5_1; cur[2]=h5_2; cur[3]=h5_3; }
        else if (col_tile == 6) { cur[0]=h6_0; cur[1]=h6_1; cur[2]=h6_2; cur[3]=h6_3; }
        else if (col_tile == 7) { cur[0]=h7_0; cur[1]=h7_1; cur[2]=h7_2; cur[3]=h7_3; }
        else if (col_tile == 8) { cur[0]=h8_0; cur[1]=h8_1; cur[2]=h8_2; cur[3]=h8_3; }
        else {
            cur[0] = smem.s_QX[0 * 256 + tid];
            cur[1] = smem.s_QX[1 * 256 + tid];
            cur[2] = smem.s_c9_hi[0 * 256 + tid];
            cur[3] = smem.s_c9_hi[1 * 256 + tid];
        }
        const float* inv_c = invd_base + col_tile * BN;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            f32x2 v01 = f32x2{bf16_low_to_f32(cur[ni][0]), bf16_high_to_f32(cur[ni][0])} * f32x2{inv_c[ni*16+0], inv_c[ni*16+4]};
            f32x2 v23 = f32x2{bf16_low_to_f32(cur[ni][1]), bf16_high_to_f32(cur[ni][1])} * f32x2{inv_c[ni*16+8], inv_c[ni*16+12]};
            uint32_t my4 = pack4_i8_pk(v01, v23, fac2);
            uint32_t p0 = __shfl(my4, lane_m + 0), p1 = __shfl(my4, lane_m + 16);
            uint32_t p2 = __shfl(my4, lane_m + 32), p3 = __shfl(my4, lane_m + 48);
            uint32_t t01 = __builtin_amdgcn_perm(p1, p0, sel01);
            uint32_t t23 = __builtin_amdgcn_perm(p3, p2, sel01);
            smem.s_qout[idx_qout(lane_m, wave_col * 16 + ni * 4 + lane_kg)] =
                __builtin_amdgcn_perm(t23, t01, 0x05040100u);
        }
        __syncthreads();
        int wr_r = tid >> 4, wr_cu4 = tid & 15;
        if (wr_r < sub_valid) {
            v4u32 out_v = smem.s_qout_u4[(wr_r << 4) | (wr_cu4 ^ (wr_r & 7))];
            if ((wr_r >> 3) & 1) out_v = {out_v[2], out_v[3], out_v[0], out_v[1]};
            __builtin_nontemporal_store(
                out_v, reinterpret_cast<v4u32*>(QH_row_base + (int64_t)wr_r * DE + (int64_t)col_tile * BN + wr_cu4 * 16));
        }
        if (col_tile + 1 < N_TILES) __syncthreads();
    }
}

std::vector<torch::Tensor> route_tiles(
    torch::Tensor offsets,
    int64_t routes,
    int64_t experts,
    int64_t bm
) {
    check_device(offsets, {});
    TORCH_CHECK(offsets.is_cuda() && offsets.is_contiguous(), "offsets must be contiguous GPU tensor");
    TORCH_CHECK(experts > 0 && experts <= 1024 && bm > 0, "route_tiles requires 0 < experts <= 1024 and bm > 0");
    TORCH_CHECK(offsets.numel() == experts + 1 && routes >= 0 && routes <= INT_MAX, "invalid route offsets");
    c10::OptionalDeviceGuard guard(offsets.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    auto cu_tiles = torch::empty({experts + 1}, offsets.options().dtype(torch::kInt32));
    int64_t max_tiles = (routes + bm - 1) / bm + experts;
    auto meta = torch::empty({3, max_tiles}, offsets.options().dtype(torch::kInt32));
    auto te = meta[0], ts = meta[1], td = meta[2];
    int blocks = (int)((max_tiles + 255) / 256);
    if (offsets.scalar_type() == at::kInt) {
        { route_cu_tiles_kernel<int32_t><<<dim3(1), dim3(1024), 0, stream>>>(
            offsets.data_ptr<int32_t>(), cu_tiles.data_ptr<int32_t>(), (int)experts, (int)bm); }
        { route_tile_meta_kernel<int32_t><<<dim3(blocks), dim3(256), 0, stream>>>(
            offsets.data_ptr<int32_t>(), cu_tiles.data_ptr<int32_t>(),
            te.data_ptr<int32_t>(), ts.data_ptr<int32_t>(), td.data_ptr<int32_t>(),
            (int)experts, (int)max_tiles, (int)bm); }
    } else {
        TORCH_CHECK(offsets.scalar_type() == at::kLong, "offsets must be int32 or int64");
        { route_cu_tiles_kernel<int64_t><<<dim3(1), dim3(1024), 0, stream>>>(
            offsets.data_ptr<int64_t>(), cu_tiles.data_ptr<int32_t>(), (int)experts, (int)bm); }
        { route_tile_meta_kernel<int64_t><<<dim3(blocks), dim3(256), 0, stream>>>(
            offsets.data_ptr<int64_t>(), cu_tiles.data_ptr<int32_t>(),
            te.data_ptr<int32_t>(), ts.data_ptr<int32_t>(), td.data_ptr<int32_t>(),
            (int)experts, (int)max_tiles, (int)bm); }
    }
    C10_HIP_CHECK(hipGetLastError());
    return {te, ts, td};
}

void quantize_dynamic_in_tiles(
    torch::Tensor X,
    torch::Tensor Q,
    torch::Tensor Scale,
    torch::Tensor Gather,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    torch::Tensor Inverse,
    int64_t tile_base,
    int64_t active,
    int64_t heads,
    int64_t eph,
    int64_t bm
) {
    check_device(X, {Q, Scale, Gather, Experts, Starts, Ends, Inverse});
    check_tile_range(Experts, Starts, Ends, tile_base, active);
    if (active == 0) return;
    TORCH_CHECK(X.is_cuda() && X.scalar_type() == at::kBFloat16 && X.is_contiguous(), "X must be contiguous GPU BF16");
    TORCH_CHECK(Q.is_cuda() && Q.scalar_type() == at::kChar && Q.is_contiguous(), "Q must be contiguous GPU INT8");
    TORCH_CHECK(Scale.is_cuda() && Scale.scalar_type() == at::kFloat && Scale.is_contiguous(), "Scale must be contiguous GPU FP32");
    TORCH_CHECK(Gather.is_cuda() && Gather.is_contiguous(), "Gather must be contiguous GPU tensor");
    TORCH_CHECK(X.dim() >= 2 && Q.dim() == 2 && Inverse.dim() == 2, "QuantIn expects >=2D X and 2D Q/Inverse");
    const int64_t dh = Q.size(1);
    TORCH_CHECK(X.size(-1) == dh && Inverse.size(1) == dh, "QuantIn DH mismatch across X, Q, Inverse");
    TORCH_CHECK(dh == 256 || dh == 512, "QuantIn supports DH in {256, 512}, got ", dh);
    TORCH_CHECK(bm > 0 && bm <= INT_MAX / active && eph > 0 && heads > 0 && Inverse.is_contiguous() &&
                Inverse.scalar_type() == at::kFloat, "invalid input tile layout");
    TORCH_CHECK(Q.size(0) >= active * bm && Scale.size(0) >= active * bm, "QuantIn row buffer smaller than active*bm");

    c10::OptionalDeviceGuard guard(X.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid((unsigned)active);
    auto run_in = [&]<int DH>() {
        if (Gather.scalar_type() == at::kInt) {
            quantize_in_tiles_kernel<DH, 8, int32_t><<<grid, dim3(512), 0, stream>>>(
                reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
                Gather.data_ptr<int32_t>(), Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(),
                Ends.data_ptr<int32_t>(), Inverse.data_ptr<float>(),
                (int)tile_base, (int)heads, (int)eph, (int)bm);
        } else {
            TORCH_CHECK(Gather.scalar_type() == at::kLong, "Gather must be int32 or int64");
            quantize_in_tiles_kernel<DH, 8, int64_t><<<grid, dim3(512), 0, stream>>>(
                reinterpret_cast<const uint16_t*>(X.data_ptr()), Q.data_ptr<int8_t>(), Scale.data_ptr<float>(),
                Gather.data_ptr<int64_t>(), Experts.data_ptr<int32_t>(), Starts.data_ptr<int32_t>(),
                Ends.data_ptr<int32_t>(), Inverse.data_ptr<float>(),
                (int)tile_base, (int)heads, (int)eph, (int)bm);
        }
    };
    if (dh == 512) run_in.template operator()<512>();
    else run_in.template operator()<256>();
    C10_HIP_CHECK(hipGetLastError());
}

void fused_gate_up_quant_down(
    torch::Tensor QX,
    torch::Tensor XS,
    torch::Tensor WG,
    torch::Tensor WGS,
    torch::Tensor WU,
    torch::Tensor WUS,
    torch::Tensor InvD,
    torch::Tensor QH,
    torch::Tensor SH,
    torch::Tensor Experts,
    torch::Tensor Starts,
    torch::Tensor Ends,
    int64_t tile_base,
    int64_t active,
    bool per_channel,
    bool static_sq,
    int64_t skip_expert,
    bool preshuffled = false
) {
    check_device(QX, {XS, WG, WGS, WU, WUS, InvD, QH, SH, Experts, Starts, Ends});
    check_tile_range(Experts, Starts, Ends, tile_base, active);
    if (active == 0) return;
    TORCH_CHECK(QX.is_cuda() && QX.scalar_type() == at::kChar && QX.is_contiguous(), "QX must be contiguous GPU INT8");
    TORCH_CHECK(XS.is_cuda() && XS.scalar_type() == at::kFloat && XS.is_contiguous(), "XS must be contiguous GPU FP32");
    TORCH_CHECK(WG.is_cuda() && WG.scalar_type() == at::kChar && WG.is_contiguous(), "WG must be contiguous GPU INT8");
    TORCH_CHECK(WU.is_cuda() && WU.scalar_type() == at::kChar && WU.is_contiguous(), "WU must be contiguous GPU INT8");
    TORCH_CHECK(WGS.is_cuda() && WGS.scalar_type() == at::kFloat && WGS.is_contiguous(), "WGS must be contiguous GPU FP32");
    TORCH_CHECK(WUS.is_cuda() && WUS.scalar_type() == at::kFloat && WUS.is_contiguous(), "WUS must be contiguous GPU FP32");
    TORCH_CHECK(InvD.is_cuda() && InvD.scalar_type() == at::kFloat && InvD.is_contiguous(), "InvD must be contiguous GPU FP32");
    TORCH_CHECK(QH.is_cuda() && QH.scalar_type() == at::kChar && QH.is_contiguous(), "QH must be contiguous GPU INT8");
    TORCH_CHECK(SH.is_cuda() && SH.scalar_type() == at::kFloat && SH.is_contiguous(), "SH must be contiguous GPU FP32");
    TORCH_CHECK(QX.dim() == 2 && QH.dim() == 2 && InvD.dim() == 2, "Fused GU+QD expects 2D QX, QH, InvD");
    const int64_t dh = QX.size(1);
    const int64_t de = QH.size(1);
    TORCH_CHECK(InvD.size(1) == de, "Fused GU+QD InvD width mismatch");
    TORCH_CHECK((dh == 512 && de == 2048) || (dh == 256 && de == 2560) || (dh == 256 && de == 1280),
                "fused_gate_up_quant_down unsupported (DH, DE)=(", dh, ", ", de, "); supported: (512,2048), (256,2560), (256,1280)");
    TORCH_CHECK(QX.size(0) >= active * 64 && QH.size(0) >= active * 64 && SH.size(0) >= active * 64, "Buffer smaller than active*64");

    const int64_t expert_count = check_weight_experts(WG, dh, de, "invalid gate/up weights", preshuffled);
    TORCH_CHECK(check_weight_experts(WU, dh, de, "invalid gate/up weights", preshuffled) == expert_count, "invalid gate/up weights");
    TORCH_CHECK(static_sq ? (XS.numel() >= expert_count) : (XS.size(0) >= active * 64), "XS scale buffer too small");
    TORCH_CHECK(WGS.numel() >= expert_count * (per_channel ? de : 1) &&
                WUS.numel() >= expert_count * (per_channel ? de : 1) &&
                InvD.numel() >= expert_count * de, "invalid expert scales");
    c10::OptionalDeviceGuard guard(QX.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const int8_t* qx_p = QX.data_ptr<int8_t>();
    const float* xs_p = XS.data_ptr<float>();
    const int8_t* wg_p = WG.data_ptr<int8_t>();
    const float* wgs_p = WGS.data_ptr<float>();
    const int8_t* wu_p = WU.data_ptr<int8_t>();
    const float* wus_p = WUS.data_ptr<float>();
    const float* invd_p = InvD.data_ptr<float>();
    int8_t* qh_p = QH.data_ptr<int8_t>();
    float* sh_p = SH.data_ptr<float>();
    const int32_t* exp_p = Experts.data_ptr<int32_t>();
    const int32_t* st_p = Starts.data_ptr<int32_t>();
    const int32_t* en_p = Ends.data_ptr<int32_t>();

    dispatch_moe_shape(dh, de, [&]<int DH, int DE>() {
        dispatch_pc_sq<DH, DE>(per_channel, static_sq, [&]<int D0, int D1, bool PC, bool SQ>() {
            if (preshuffled) {
                if constexpr (D1 <= 2048) {
                    fused_gu_qd_preshuf_bm32_kernel<D0, D1, PC, SQ><<<dim3((unsigned)(active * 2)), dim3(256), 0, stream>>>(
                        qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                } else {
                    fused_gu_qd_preshuf_bm16_kernel<D0, D1, PC, SQ><<<dim3((unsigned)(active * 4)), dim3(256), 0, stream>>>(
                        qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                        (int)tile_base, (int)active, (int)skip_expert);
                }
            } else {
                fused_gu_qd_kernel<D0, D1, PC, SQ><<<dim3((unsigned)(active * 4)), dim3(256), 0, stream>>>(
                    qx_p, xs_p, wg_p, wgs_p, wu_p, wus_p, invd_p, qh_p, sh_p, exp_p, st_p, en_p,
                    (int)tile_base, (int)active, (int)skip_expert);
            }
        });
    });
    C10_HIP_CHECK(hipGetLastError());
}


// DH=256: 2 rows/CTA x 128 threads/row; DH=512: 1 row/CTA x 256 threads/row; exact FP32 left-to-right sum.
template <int TOP_K, int DH>
__global__ void __launch_bounds__(256)
route_reduce_kernel(
    const uint16_t* __restrict__ routed,
    uint16_t* __restrict__ y,
    int64_t stride_routed_t,
    int64_t stride_y_s,
    int64_t stride_y_h,
    int64_t sequence,
    int64_t total_head_tokens,
    int runtime_top_k
) {
    static_assert(DH == 256 || DH == 512, "route_reduce_kernel supports DH in {256, 512}");
    constexpr int ROWS_PER_BLK = (DH == 256) ? 2 : 1;
    int tid = threadIdx.x;
    int r_in_blk = (ROWS_PER_BLK == 2) ? (tid >> 7) : 0;
    int lane = (ROWS_PER_BLK == 2) ? (tid & 127) : tid;
    int64_t hw = (int64_t)blockIdx.x * ROWS_PER_BLK + r_in_blk;
    if (hw >= total_head_tokens) return;
    int64_t col = (int64_t)lane * 2;
    int64_t head_id = hw / sequence;
    int64_t token_id = hw - head_id * sequence;
    int k_eff = (TOP_K > 0) ? TOP_K : runtime_top_k;
    int64_t rbase = hw * (int64_t)k_eff;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (TOP_K > 0) {
    #pragma unroll
    for (int s = 0; s < TOP_K; ++s) {
        uint32_t v = __builtin_nontemporal_load(
            reinterpret_cast<const uint32_t*>(routed + (rbase + s) * stride_routed_t + col)
        );
        a0 += bf16_low_to_f32(v);
        a1 += bf16_high_to_f32(v);
    }
    } else {
        for (int s = 0; s < runtime_top_k; ++s) {
            uint32_t v = __builtin_nontemporal_load(
                reinterpret_cast<const uint32_t*>(routed + (rbase + s) * stride_routed_t + col)
            );
            a0 += bf16_low_to_f32(v);
            a1 += bf16_high_to_f32(v);
        }
    }
    __builtin_nontemporal_store(
        pack_bf16_pair_perm(a0, a1),
        reinterpret_cast<uint32_t*>(y + token_id * stride_y_s + head_id * stride_y_h + col)
    );
}

template <int DH>
static void dispatch_route_reduce(
    const uint16_t* r_p, uint16_t* o_p,
    int64_t sr, int64_t sys, int64_t syh,
    int64_t sequence, int64_t total, int64_t top_k, hipStream_t stream
) {
    constexpr int ROWS_PER_BLK = (DH == 256) ? 2 : 1;
    const int64_t blocks = (total + ROWS_PER_BLK - 1) / ROWS_PER_BLK;
    TORCH_CHECK(blocks <= UINT_MAX, "route_reduce grid exceeds UINT_MAX");
    dim3 grid((unsigned)blocks);
    if (top_k == 8) {
        route_reduce_kernel<8, DH><<<grid, dim3(256), 0, stream>>>(r_p, o_p, sr, sys, syh, sequence, total, 8);
    } else if (top_k == 6) {
        route_reduce_kernel<6, DH><<<grid, dim3(256), 0, stream>>>(r_p, o_p, sr, sys, syh, sequence, total, 6);
    } else {
        route_reduce_kernel<0, DH><<<grid, dim3(256), 0, stream>>>(r_p, o_p, sr, sys, syh, sequence, total, (int)top_k);
    }
}

void route_reduce(
    torch::Tensor routed,
    torch::Tensor output,
    int64_t sequence,
    int64_t heads,
    int64_t top_k
) {
    check_device(routed, {output});
    TORCH_CHECK(sequence >= 0 && heads >= 0 && output.dim() == 3 && output.size(0) == sequence &&
                output.size(1) == heads && routed.dim() == 2, "invalid route_reduce layout");
    if (sequence == 0 || heads == 0) return;
    TORCH_CHECK(top_k > 0 && top_k <= INT_MAX, "route_reduce requires 0 < top_k <= INT_MAX");
    TORCH_CHECK(routed.is_cuda() && routed.scalar_type() == at::kBFloat16, "routed must be GPU BF16");
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == at::kBFloat16, "output must be GPU BF16");
    const int64_t dh = routed.size(1);
    TORCH_CHECK((dh == 256 || dh == 512) && output.size(2) == dh, "route_reduce supports DH in {256, 512}");
    const int64_t total = output.numel() / dh;
    TORCH_CHECK(routed.size(0) / top_k >= total, "routed rows smaller than sequence*heads*top_k");
    TORCH_CHECK(routed.stride(1) == 1 && output.stride(2) == 1, "route_reduce requires unit inner stride");
    int64_t sr = routed.stride(0), sys = output.stride(0), syh = output.stride(1);
    TORCH_CHECK((sr & 1) == 0 && (sys & 1) == 0 && (syh & 1) == 0, "route_reduce requires even outer strides");
    c10::OptionalDeviceGuard guard(routed.device());
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    const uint16_t* r_p = reinterpret_cast<const uint16_t*>(routed.data_ptr());
    uint16_t* o_p = reinterpret_cast<uint16_t*>(output.data_ptr());
    if (dh == 512) {
        dispatch_route_reduce<512>(r_p, o_p, sr, sys, syh, sequence, total, top_k, stream);
    } else {
        dispatch_route_reduce<256>(r_p, o_p, sr, sys, syh, sequence, total, top_k, stream);
    }
    C10_HIP_CHECK(hipGetLastError());
}

void top6_route_reduce(
    torch::Tensor routed,
    torch::Tensor output,
    int64_t sequence,
    int64_t heads
) {
    route_reduce(routed, output, sequence, heads, 6);
}

} // namespace aiter

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_dynamic_down_tiles", &aiter::quantize_dynamic_down_tiles,
          pybind11::arg("x"), pybind11::arg("q"), pybind11::arg("scale"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("inverse"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("bm") = 64, pybind11::arg("pack_k") = 0, pybind11::arg("hidden_layout") = 0);
    m.def("gate_up", &aiter::gate_up,
          pybind11::arg("qx"), pybind11::arg("xs"), pybind11::arg("wg"), pybind11::arg("wgs"), pybind11::arg("wu"), pybind11::arg("wus"), pybind11::arg("hidden"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("static_sq") = false, pybind11::arg("skip_expert") = -1, pybind11::arg("preshuffled") = false, pybind11::arg("hidden_layout") = 0);
    m.def("down_project_scatter", &aiter::down_project_scatter,
          pybind11::arg("qh"), pybind11::arg("sh"), pybind11::arg("wd"), pybind11::arg("wds"), pybind11::arg("output"), pybind11::arg("prob"), pybind11::arg("route"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("skip_expert") = -1, pybind11::arg("preshuffled") = false);
    m.def("route_tiles", &aiter::route_tiles,
          pybind11::arg("offsets"), pybind11::arg("routes"), pybind11::arg("experts"), pybind11::arg("bm") = 64);
    m.def("quantize_dynamic_in_tiles", &aiter::quantize_dynamic_in_tiles,
          pybind11::arg("x"), pybind11::arg("q"), pybind11::arg("scale"), pybind11::arg("gather"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("inverse"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("heads"), pybind11::arg("eph"), pybind11::arg("bm") = 64);
    m.def("fused_gate_up_quant_down", &aiter::fused_gate_up_quant_down,
          pybind11::arg("qx"), pybind11::arg("xs"), pybind11::arg("wg"), pybind11::arg("wgs"), pybind11::arg("wu"), pybind11::arg("wus"), pybind11::arg("invd"), pybind11::arg("qh"), pybind11::arg("sh"), pybind11::arg("experts"), pybind11::arg("starts"), pybind11::arg("ends"), pybind11::arg("tile_base"), pybind11::arg("active"), pybind11::arg("per_channel") = true, pybind11::arg("static_sq") = false, pybind11::arg("skip_expert") = -1, pybind11::arg("preshuffled") = false);
    m.def("route_reduce", &aiter::route_reduce,
          pybind11::arg("routed"), pybind11::arg("output"), pybind11::arg("sequence"), pybind11::arg("heads"), pybind11::arg("top_k") = 6);
    m.def("top6_route_reduce", &aiter::top6_route_reduce,
          pybind11::arg("routed"), pybind11::arg("output"), pybind11::arg("sequence"), pybind11::arg("heads"));
}
#endif
