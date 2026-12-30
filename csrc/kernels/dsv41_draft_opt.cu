#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Exact Philox4x32-10 matching Triton tl.philox(seed, c0, c1, c2, c3, 10)
__device__ __forceinline__ void philox4x32_10(
    uint64_t seed, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t &o0, uint32_t &o1, uint32_t &o2, uint32_t &o3
) {
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(c0, 0xD2511F53u), lo0 = c0 * 0xD2511F53u;
        uint32_t hi1 = __umulhi(c2, 0xCD9E8D57u), lo1 = c2 * 0xCD9E8D57u;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    o0 = c0; o1 = c1; o2 = c2; o3 = c3;
}

__device__ __forceinline__ float gumbel_key(float val, float inv_temp, uint32_t word) {
    // Matches markov_sample.py:124-126:
    // uniform = (bits.to(fp32) + 0.5) * 2**-32
    // exp_noise = -log1p(-uniform)
    // key = val / temp - log(exp_noise)
    float u = ((float)word + 0.5f) * 2.3283064365386963e-10f;
    float exp_noise = -__logf(1.0f - u);
    return val * inv_temp - __logf(exp_noise);
}

// Fast HIP markov_sample_partial:
// Block = 256 threads (4 wave64s), each thread handles 8 elements (2 quads = 2048 elements/block!)
// Supports X (bf16 or fp32), optional B (bf16 or fp32), optional STORE L (bf16 or fp32), SELECT (argmax or Gumbel-max)
template <typename XT, typename BT, bool HAS_BIAS, bool STORE, bool SELECT, bool SAMPLE, int ROUND>
__global__ __launch_bounds__(256)
void fast_markov_sample_partial_kernel(
    const BT* __restrict__ B,
    const XT* __restrict__ X,
    const float* __restrict__ T,
    const int64_t* __restrict__ OFFSET,
    XT* __restrict__ L,
    float* __restrict__ P,
    int64_t BS, int64_t XS, int64_t LS,
    int width, int padded, int vocab_start, int parts,
    uint64_t key_seed, int step
) {
    constexpr int BLOCK = 2048;
    constexpr int NO_INDEX = 2147483647;
    const int row = blockIdx.x;
    const int part = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int lane = tid & 63;
    const int wave = tid >> 6;   // 0..3

    float temp = 0.0f;
    float inv_temp = 0.0f;
    uint32_t off32 = 0;
    if constexpr (SELECT && SAMPLE) {
        temp = T[row];
        if (temp != 0.0f) {
            inv_temp = 1.0f / temp;
            off32 = (uint32_t)(OFFSET[0] & 0xFFFFFFFFll);
        }
    }

    float best_val = -FLT_MAX;
    int best_idx = NO_INDEX;
    bool has_nan = false;

    const int base = part * BLOCK + tid * 8;
    const int64_t x_row = (int64_t)row * XS;
    const int64_t b_row = (int64_t)row * BS;
    const int64_t l_row = (int64_t)row * LS;

    // Load 8 elements (2 quads of 4)
    float vals[8];
    if (base + 8 <= width && base + 8 <= padded) {
        // Fast vectorized path (no bounds checks!)
        if constexpr (sizeof(XT) == 2) {
            uint4 xraw = *reinterpret_cast<const uint4*>(X + x_row + base);
            uint32_t xu[4] = {xraw.x, xraw.y, xraw.z, xraw.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                vals[2*k]   = bf16_to_f32((uint16_t)(xu[k] & 0xFFFFu));
                vals[2*k+1] = bf16_to_f32((uint16_t)(xu[k] >> 16));
            }
        } else {
            float4 x0 = *reinterpret_cast<const float4*>(X + x_row + base);
            float4 x1 = *reinterpret_cast<const float4*>(X + x_row + base + 4);
            vals[0]=x0.x; vals[1]=x0.y; vals[2]=x0.z; vals[3]=x0.w;
            vals[4]=x1.x; vals[5]=x1.y; vals[6]=x1.z; vals[7]=x1.w;
        }
        if constexpr (HAS_BIAS) {
            if constexpr (sizeof(BT) == 2) {
                uint4 braw = *reinterpret_cast<const uint4*>(B + b_row + base);
                uint32_t bu[4] = {braw.x, braw.y, braw.z, braw.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vals[2*k]   += bf16_to_f32((uint16_t)(bu[k] & 0xFFFFu));
                    vals[2*k+1] += bf16_to_f32((uint16_t)(bu[k] >> 16));
                }
            } else {
                float4 b0 = *reinterpret_cast<const float4*>(B + b_row + base);
                float4 b1 = *reinterpret_cast<const float4*>(B + b_row + base + 4);
                vals[0]+=b0.x; vals[1]+=b0.y; vals[2]+=b0.z; vals[3]+=b0.w;
                vals[4]+=b1.x; vals[5]+=b1.y; vals[6]+=b1.z; vals[7]+=b1.w;
            }
        }
        if constexpr (ROUND == 1) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) vals[k] = bf16_to_f32(f32_to_bf16(vals[k]));
        }
        if constexpr (STORE) {
            if constexpr (sizeof(XT) == 2) {
                uint16_t out16[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) out16[k] = f32_to_bf16(vals[k]);
                uint4 packed;
                memcpy(&packed, out16, 16);
                *reinterpret_cast<uint4*>(L + l_row + base) = packed;
            } else {
                float4 o0 = {vals[0], vals[1], vals[2], vals[3]};
                float4 o1 = {vals[4], vals[5], vals[6], vals[7]};
                *reinterpret_cast<float4*>(L + l_row + base) = o0;
                *reinterpret_cast<float4*>(L + l_row + base + 4) = o1;
            }
        }
        if constexpr (SELECT) {
            if constexpr (SAMPLE) {
                if (temp != 0.0f) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint32_t quad = (uint32_t)((base + q * 4 + vocab_start) >> 2);
                        uint32_t w[4];
                        philox4x32_10(key_seed, quad, (uint32_t)row, (uint32_t)step, off32, w[0], w[1], w[2], w[3]);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float kv = gumbel_key(vals[q*4 + k], inv_temp, w[k]);
                            int idx = base + q * 4 + k + vocab_start;
                            if (isnan(kv)) {
                                if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                            } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                                best_val = kv; best_idx = idx;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float kv = vals[k];
                        int idx = base + k + vocab_start;
                        if (isnan(kv)) {
                            if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                        } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                            best_val = kv; best_idx = idx;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float kv = vals[k];
                    int idx = base + k + vocab_start;
                    if (isnan(kv)) {
                        if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                    } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                        best_val = kv; best_idx = idx;
                    }
                }
            }
        }
    } else {
        // Tail block path
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int i = base + k;
            bool in_shard = i < padded;
            bool valid = i < width;
            float v = 0.0f;
            if (in_shard) {
                if constexpr (sizeof(XT) == 2) v = bf16_to_f32(X[x_row + i]);
                else v = X[x_row + i];
            }
            if constexpr (HAS_BIAS) {
                if (valid) {
                    if constexpr (sizeof(BT) == 2) v += bf16_to_f32(B[b_row + i]);
                    else v += B[b_row + i];
                }
            }
            if constexpr (ROUND == 1) v = bf16_to_f32(f32_to_bf16(v));
            if constexpr (STORE) {
                if (in_shard) {
                    if constexpr (sizeof(XT) == 2) L[l_row + i] = f32_to_bf16(v);
                    else L[l_row + i] = v;
                }
            }
            vals[k] = v;
        }
        if constexpr (SELECT) {
            if constexpr (SAMPLE) {
                if (temp != 0.0f) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        uint32_t quad = (uint32_t)((base + q * 4 + vocab_start) >> 2);
                        uint32_t w[4];
                        philox4x32_10(key_seed, quad, (uint32_t)row, (uint32_t)step, off32, w[0], w[1], w[2], w[3]);
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int i = base + q * 4 + k;
                            if (i < width) {
                                float kv = gumbel_key(vals[q*4 + k], inv_temp, w[k]);
                                int idx = i + vocab_start;
                                if (isnan(kv)) {
                                    if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                                } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                                    best_val = kv; best_idx = idx;
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int i = base + k;
                        if (i < width) {
                            float kv = vals[k];
                            int idx = i + vocab_start;
                            if (isnan(kv)) {
                                if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                            } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                                best_val = kv; best_idx = idx;
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int i = base + k;
                    if (i < width) {
                        float kv = vals[k];
                        int idx = i + vocab_start;
                        if (isnan(kv)) {
                            if (!has_nan || idx < best_idx) { has_nan = true; best_idx = idx; best_val = kv; }
                        } else if (!has_nan && (kv > best_val || (kv == best_val && idx < best_idx))) {
                            best_val = kv; best_idx = idx;
                        }
                    }
                }
            }
        }
    }

    if constexpr (!SELECT) return;

    // Wave64 reduction
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_val, off, 64);
        int oi = __shfl_xor(best_idx, off, 64);
        int on = __shfl_xor((int)has_nan, off, 64);
        if (on) {
            if (!has_nan || oi < best_idx) { has_nan = true; best_idx = oi; best_val = ov; }
        } else if (!has_nan && (ov > best_val || (ov == best_val && oi < best_idx))) {
            best_val = ov; best_idx = oi;
        }
    }
    __shared__ float s_val[4];
    __shared__ int s_idx[4];
    __shared__ int s_nan[4];
    if (lane == 0) {
        s_val[wave] = best_val;
        s_idx[wave] = best_idx;
        s_nan[wave] = (int)has_nan;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = s_val[0]; int fi = s_idx[0]; int fn = s_nan[0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float ov = s_val[w]; int oi = s_idx[w]; int on = s_nan[w];
            if (on) {
                if (!fn || oi < fi) { fn = 1; fi = oi; fv = ov; }
            } else if (!fn && (ov > fv || (ov == fv && oi < fi))) {
                fv = ov; fi = oi;
            }
        }
        int64_t out_off = ((int64_t)row * parts + part) * 2;
        P[out_off] = fn ? NAN : fv;
        P[out_off + 1] = __int_as_float(fi);
    }
}

torch::Tensor fast_markov_sample_partial(
    c10::optional<torch::Tensor> bias,
    torch::Tensor x,
    torch::Tensor temperatures,
    torch::Tensor offset,
    c10::optional<torch::Tensor> store,
    int64_t width,
    int64_t vocab_start,
    uint64_t key_seed,
    int64_t step,
    int64_t round_code,
    bool select,
    bool sample
) {
    constexpr int BLOCK = 2048;
    int rows = (int)x.size(0);
    int padded = (int)x.size(1);
    int parts = (padded + BLOCK - 1) / BLOCK;
    auto partial = torch::empty({rows, parts * 2}, x.options().dtype(torch::kFloat32));
    hipStream_t stream = at::hip::getCurrentHIPStream();

    int64_t xs = x.stride(0);
    int64_t bs = bias.has_value() ? bias->stride(0) : 0;
    int64_t ls = store.has_value() ? store->stride(0) : 0;
    bool has_bias = bias.has_value();
    bool do_store = store.has_value();
    bool x_bf16 = (x.scalar_type() == torch::kBFloat16);
    bool b_bf16 = has_bias ? (bias->scalar_type() == torch::kBFloat16) : x_bf16;

    #define LAUNCH(XT, BT, HB, ST, SL, SM, RD) \
        hipLaunchKernelGGL((fast_markov_sample_partial_kernel<XT, BT, HB, ST, SL, SM, RD>), \
            dim3(rows, parts), dim3(256), 0, stream, \
            has_bias ? reinterpret_cast<const BT*>(bias->data_ptr()) : nullptr, \
            reinterpret_cast<const XT*>(x.data_ptr()), \
            temperatures.data_ptr<float>(), offset.data_ptr<int64_t>(), \
            do_store ? reinterpret_cast<XT*>(store->data_ptr()) : nullptr, \
            partial.data_ptr<float>(), bs, xs, ls, (int)width, padded, (int)vocab_start, parts, key_seed, (int)step)

    // Dispatch common DSpark cases (BF16/FP32 X & B, round_code 0 or 1)
    if (x_bf16 && b_bf16) {
        if (has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, true, true, true, true, 1); else LAUNCH(uint16_t, uint16_t, true, true, true, true, 0); }
        else if (has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, true, true, true, false, 1); else LAUNCH(uint16_t, uint16_t, true, true, true, false, 0); }
        else if (has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, true, false, true, true, 1); else LAUNCH(uint16_t, uint16_t, true, false, true, true, 0); }
        else if (has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, true, false, true, false, 1); else LAUNCH(uint16_t, uint16_t, true, false, true, false, 0); }
        else if (!has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, false, false, true, true, 1); else LAUNCH(uint16_t, uint16_t, false, false, true, true, 0); }
        else if (!has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, false, false, true, false, 1); else LAUNCH(uint16_t, uint16_t, false, false, true, false, 0); }
        else if (has_bias && do_store && !select) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, true, true, false, false, 1); else LAUNCH(uint16_t, uint16_t, true, true, false, false, 0); }
        else if (!has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, false, true, true, true, 1); else LAUNCH(uint16_t, uint16_t, false, true, true, true, 0); }
        else if (!has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, false, true, true, false, 1); else LAUNCH(uint16_t, uint16_t, false, true, true, false, 0); }
        else if (!has_bias && do_store && !select) { if (round_code == 1) LAUNCH(uint16_t, uint16_t, false, true, false, false, 1); else LAUNCH(uint16_t, uint16_t, false, true, false, false, 0); }
        else { TORCH_CHECK(false, "Unsupported bf16 markov_sample_partial combo"); }
    } else if (!x_bf16 && !b_bf16) {
        if (has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(float, float, true, true, true, true, 1); else LAUNCH(float, float, true, true, true, true, 0); }
        else if (has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(float, float, true, true, true, false, 1); else LAUNCH(float, float, true, true, true, false, 0); }
        else if (has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(float, float, true, false, true, true, 1); else LAUNCH(float, float, true, false, true, true, 0); }
        else if (has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(float, float, true, false, true, false, 1); else LAUNCH(float, float, true, false, true, false, 0); }
        else if (!has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(float, float, false, false, true, true, 1); else LAUNCH(float, float, false, false, true, true, 0); }
        else if (!has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(float, float, false, false, true, false, 1); else LAUNCH(float, float, false, false, true, false, 0); }
        else if (has_bias && do_store && !select) { if (round_code == 1) LAUNCH(float, float, true, true, false, false, 1); else LAUNCH(float, float, true, true, false, false, 0); }
        else if (!has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(float, float, false, true, true, true, 1); else LAUNCH(float, float, false, true, true, true, 0); }
        else if (!has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(float, float, false, true, true, false, 1); else LAUNCH(float, float, false, true, true, false, 0); }
        else if (!has_bias && do_store && !select) { if (round_code == 1) LAUNCH(float, float, false, true, false, false, 1); else LAUNCH(float, float, false, true, false, false, 0); }
        else { TORCH_CHECK(false, "Unsupported fp32 markov_sample_partial combo"); }
    } else if (!x_bf16 && b_bf16) {
        if (has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(float, uint16_t, true, true, true, true, 1); else LAUNCH(float, uint16_t, true, true, true, true, 0); }
        else if (has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(float, uint16_t, true, true, true, false, 1); else LAUNCH(float, uint16_t, true, true, true, false, 0); }
        else if (has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(float, uint16_t, true, false, true, true, 1); else LAUNCH(float, uint16_t, true, false, true, true, 0); }
        else if (has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(float, uint16_t, true, false, true, false, 1); else LAUNCH(float, uint16_t, true, false, true, false, 0); }
        else if (has_bias && do_store && !select) { if (round_code == 1) LAUNCH(float, uint16_t, true, true, false, false, 1); else LAUNCH(float, uint16_t, true, true, false, false, 0); }
        else { TORCH_CHECK(false, "Unsupported fp32/bf16 markov_sample_partial combo"); }
    } else if (x_bf16 && !b_bf16) {
        if (has_bias && do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, float, true, true, true, true, 1); else LAUNCH(uint16_t, float, true, true, true, true, 0); }
        else if (has_bias && do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, float, true, true, true, false, 1); else LAUNCH(uint16_t, float, true, true, true, false, 0); }
        else if (has_bias && !do_store && select && sample) { if (round_code == 1) LAUNCH(uint16_t, float, true, false, true, true, 1); else LAUNCH(uint16_t, float, true, false, true, true, 0); }
        else if (has_bias && !do_store && select && !sample) { if (round_code == 1) LAUNCH(uint16_t, float, true, false, true, false, 1); else LAUNCH(uint16_t, float, true, false, true, false, 0); }
        else if (has_bias && do_store && !select) { if (round_code == 1) LAUNCH(uint16_t, float, true, true, false, false, 1); else LAUNCH(uint16_t, float, true, true, false, false, 0); }
        else { TORCH_CHECK(false, "Unsupported bf16/fp32 markov_sample_partial combo"); }
    } else {
        TORCH_CHECK(false, "Unsupported markov_sample_partial dtypes");
    }
    #undef LAUNCH
    return partial;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fast_markov_sample_partial", &fast_markov_sample_partial);
}
