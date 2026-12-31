#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mutex>
#include <unordered_map>

#define NC_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t st__ = (call);                                             \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                      \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d (%s)\n",               \
                         static_cast<int>(st__), __FILE__, __LINE__, #call);      \
            std::exit(EXIT_FAILURE);                                              \
        }                                                                         \
    } while (0)

namespace nc {

static int g_nano_pdl_ovr = -1;
void set_nano_pdl_override(int mode) { g_nano_pdl_ovr = mode; }
static bool use_nano_pdl() {
    if (g_nano_pdl_ovr >= 0) return g_nano_pdl_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_NANO_PDL");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

template <typename KernelFn, typename... Args>
static inline void launch_maybe_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args)
{
    if (pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, smem, stream>>>(args...);
    }
}

namespace {

// Native Blackwell (SM120/SM121) 1-instruction FP4x2 -> float2 hardware decode!
// Emits `cvt.rn.f16x2.e2m1x2` — ZERO constant-cache LUT, ZERO warp serialization!
__device__ __forceinline__ float2 decode_fp4x2_hw(uint8_t byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

// Native Blackwell/Ada 1-instruction FP8 E4M3x2 -> float2 hardware decode (`cvt.rn.f16x2.e4m3x2`)
__device__ __forceinline__ float2 decode_fp8x2_hw(uint16_t packed) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

__device__ __forceinline__ uint32_t decode_fp8x2_to_bf162_u32(uint16_t packed, float sc) {
    float2 wf = decode_fp8x2_hw(packed);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// Round 8 W1B: PTX 9.0 MXFP8 -> BF16x2 exponent-rebasing decode (100% bit-exact for e in {0} U [10, 142]).
//   1) cvt.rn.f16x2.e4m3x2 -> normal FP16 (bias 15; E4M3 mantissa bits sit in FP16 bits 9..7, bits 6..0 are 0)
//   2) shift right 3 preserving sign -> BF16 with value * 2^-112 (exact, zero truncation)
//   3) mul.rn.bf16x2 by 2^(e - 15) = BF16 exp (e + 112) (or 0 when e == 0)
__device__ __forceinline__ uint32_t ue8m0_to_bf162_rebased(uint8_t e) {
    return (e == 0) ? 0u : (((static_cast<uint32_t>(e) + 112u) << 7) * 0x00010001u);
}

__device__ __forceinline__ uint32_t decode_mx8_pair_rebase(uint16_t packed, uint32_t s_bf16x2) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(packed));
    uint32_t x = ((h >> 3) & 0x0fff0fffu) | (h & 0x80008000u);
    uint32_t y;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(x), "r"(s_bf16x2));
    return y;
}

__device__ __forceinline__ uint32_t decode_fp4x2_to_bf162_u32(uint8_t byte, float sc) {
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// L2 cache streaming hints (learned from GB10 bandwidth tuning):
//   - Weights use `ld.global.cs` (streaming/evict-first) so huge weights never thrash activations/KV out of L2
//   - Activations use `ld.global.ca` (cache-all) so small input vectors stay pinned in L1/L2 across all rows
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ uint8_t quantize_fp4_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code;
    if (ax < 0.25f)      code = 0u; // 0.0
    else if (ax < 0.75f) code = 1u; // 0.5
    else if (ax < 1.25f) code = 2u; // 1.0
    else if (ax < 1.75f) code = 3u; // 1.5
    else if (ax < 2.50f) code = 4u; // 2.0
    else if (ax < 3.50f) code = 5u; // 3.0
    else if (ax < 5.00f) code = 6u; // 4.0
    else                 code = 7u; // 6.0
    return sign | code;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// Online GPU Weight Quantizers: BF16 -> MXFP8 / MXFP4 (Block-32, UE8M0)
// ============================================================================

__global__ void quantize_bf16_to_mxfp8_kernel_cutlass(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ opt_qscale_f32,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    int64_t base = blk * 32;
    float val = __bfloat162float(src[base + lane]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    uint8_t e8m0 = 0;
    if (opt_qscale_f32 != nullptr) {
        float sc = opt_qscale_f32[blk];
        // Checkpoint stores power-of-two FP32 scale; convert directly to UE8M0 exponent
        if (sc > 0.0f) {
            uint32_t bits = __float_as_uint(sc);
            uint32_t exp = (bits >> 23) & 0xFFu;
            e8m0 = static_cast<uint8_t>(exp > 254u ? 254u : exp);
        }
    } else {
        e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    }

    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    float qf = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(qf);
    dst_fp8[base + lane] = q8.__x;
    if (lane == 0) {
        dst_ue8m0[blk] = e8m0;
    }
}

__global__ void quantize_bf16_to_mxfp4_kernel_cutlass(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4_packed,
    uint8_t* __restrict__ dst_ue8m0,
    int N, int K)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk >= total_blocks) return;

    int64_t base = blk * 32;
    float val = __bfloat162float(src[base + lane]);
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
    uint8_t q4 = quantize_fp4_e2m1(val * inv_scale);

    // Pack pairs (lane 2*i -> low nibble, lane 2*i+1 -> high nibble)
    uint32_t hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(q4), 1);
    if ((lane & 1) == 0) {
        dst_fp4_packed[blk * 16 + (lane >> 1)] = static_cast<uint8_t>((q4 & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    if (lane == 0) {
        dst_ue8m0[blk] = e8m0;
    }
}

// ============================================================================
// Round 8 W3A: Opt-In E32-Class MSE-Clipped Asymmetric INT4-g32 / INT4-g16
//   - Row-major packed 4-bit unsigned codes q in [0..15] (lo nibble=even, hi=odd)
//   - Per-group metadata: __nv_bfloat162 (scale, bias), w = q * scale + bias
//   - Asymmetric 6x6 clip grid + 1 exact closed-form least-squares (scale, bias) refinement
//     scored under actual BF16-rounded (scale, bias) arithmetic!
//   - Exact 3-instruction zero-cancellation PTX BF16x2 reconstruct (lop3 + sub + fma)!
// ============================================================================

template <int G>
__device__ __forceinline__ float int4_grp_reduce_sum(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int G>
__device__ __forceinline__ float int4_grp_reduce_min(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int G>
__device__ __forceinline__ float int4_grp_reduce_max(float v) {
    #pragma unroll
    for (int off = G >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t decode_int4_pair_bf162(uint8_t packed_byte, uint32_t s_bf2, uint32_t b_bf2) {
    uint32_t pair_bits = (static_cast<uint32_t>(packed_byte) & 0x0Fu) |
                         ((static_cast<uint32_t>(packed_byte) & 0xF0u) << 12);
    uint32_t q128, q_bf, w_bf;
    asm("lop3.b32 %0, %1, 0x000f000f, 0x43004300, 0xea;" : "=r"(q128) : "r"(pair_bits));
    asm("sub.bf16x2 %0, %1, %2;" : "=r"(q_bf) : "r"(q128), "r"(0x43004300u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(w_bf) : "r"(q_bf), "r"(s_bf2), "r"(b_bf2));
    return w_bf;
}

template <int G>
__global__ void quantize_bf16_to_int4_mse_kernel_cutlass(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    __nv_bfloat162* __restrict__ dst_meta,
    int N, int K)
{
    static_assert(G == 16 || G == 32);
    const int64_t total_grps = static_cast<int64_t>(N) * (K / G);
    const int grps_per_blk = blockDim.x / G;
    const int64_t grp = static_cast<int64_t>(blockIdx.x) * grps_per_blk + (threadIdx.x / G);
    const int sl = threadIdx.x & (G - 1);
    if (grp >= total_grps) return;

    const float val = __bfloat162float(src[grp * G + sl]);
    const float wmin = int4_grp_reduce_min<G>(val);
    const float wmax = int4_grp_reduce_max<G>(val);

    float best_s = 0.0f;
    float best_b = __bfloat162float(__float2bfloat16(wmin));
    float best_mse = 1e30f;

    if (wmax - wmin > 1e-12f) {
        // Asymmetric clip search anchored around 0 (if 0 in [wmin, wmax]) or group midpoint
        const float anchor = (wmin < 0.0f && wmax > 0.0f) ? 0.0f : 0.5f * (wmin + wmax);
        const float d_lo = anchor - wmin;
        const float d_hi = wmax - anchor;
        const float clips[6] = {1.00f, 0.94f, 0.88f, 0.82f, 0.76f, 0.70f};

        #pragma unroll
        for (int il = 0; il < 6; ++il) {
            float lo = anchor - d_lo * clips[il];
            #pragma unroll
            for (int ih = 0; ih < 6; ++ih) {
                float hi = anchor + d_hi * clips[ih];
                if (hi - lo <= 1e-12f) continue;
                float s_bf = __bfloat162float(__float2bfloat16((hi - lo) * (1.0f / 15.0f)));
                float b_bf = __bfloat162float(__float2bfloat16(lo));
                if (s_bf <= 0.0f) continue;
                float qf = rintf((val - b_bf) / s_bf);
                qf = fminf(fmaxf(qf, 0.0f), 15.0f);
                float rec = fmaf(qf, s_bf, b_bf);
                float err = val - rec;
                float mse = int4_grp_reduce_sum<G>(err * err);
                if (mse < best_mse) {
                    best_mse = mse;
                    best_s = s_bf;
                    best_b = b_bf;
                }
            }
        }

        // Closed-form least-squares refinement of (scale, bias) for the best integer codes!
        if (best_s > 0.0f) {
            float qf = fminf(fmaxf(rintf((val - best_b) / best_s), 0.0f), 15.0f);
            float sum_q  = int4_grp_reduce_sum<G>(qf);
            float sum_x  = int4_grp_reduce_sum<G>(val);
            float sum_qq = int4_grp_reduce_sum<G>(qf * qf);
            float sum_qx = int4_grp_reduce_sum<G>(qf * val);
            float inv_g  = 1.0f / static_cast<float>(G);
            float mean_q = sum_q * inv_g;
            float mean_x = sum_x * inv_g;
            float var_q  = sum_qq - sum_q * mean_q;
            float cov_qx = sum_qx - sum_q * mean_x;
            if (var_q > 1e-6f) {
                float s_ls = __bfloat162float(__float2bfloat16(fmaxf(0.0f, cov_qx / var_q)));
                float b_ls = __bfloat162float(__float2bfloat16(mean_x - s_ls * mean_q));
                if (s_ls > 0.0f) {
                    float q2 = fminf(fmaxf(rintf((val - b_ls) / s_ls), 0.0f), 15.0f);
                    float err = val - fmaf(q2, s_ls, b_ls);
                    float mse = int4_grp_reduce_sum<G>(err * err);
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_s = s_ls;
                        best_b = b_ls;
                    }
                }
            }
        }
    }

    uint32_t q4 = 0u;
    if (best_s > 0.0f) {
        float qf = fminf(fmaxf(rintf((val - best_b) / best_s), 0.0f), 15.0f);
        q4 = static_cast<uint32_t>(qf);
    }
    uint32_t hi = __shfl_down_sync(0xffffffffu, q4, 1);
    if ((sl & 1) == 0) {
        dst_packed[grp * (G / 2) + (sl >> 1)] = static_cast<uint8_t>((q4 & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
    if (sl == 0) {
        dst_meta[grp] = __floats2bfloat162_rn(best_s, best_b);
    }
}

template <int G>
__global__ void dequant_int4_to_bf16_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    static_assert(G == 16 || G == 32);
    const int64_t total_pairs = static_cast<int64_t>(rows) * (K / 2);
    const int64_t pidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pidx >= total_pairs) return;

    const int64_t grp = pidx / (G / 2);
    const uint32_t m_u32 = *reinterpret_cast<const uint32_t*>(W_meta + grp);
    const uint32_t s_bf2 = __byte_perm(m_u32, m_u32, 0x1010u);
    const uint32_t b_bf2 = __byte_perm(m_u32, m_u32, 0x3232u);
    uint32_t out2 = decode_int4_pair_bf162(W_data[pidx], s_bf2, b_bf2);
    reinterpret_cast<uint32_t*>(dst_bf16)[pidx] = out2;
}

// High-bandwidth vectorized decode GEMV (M = 1..4) for INT4-g32 / INT4-g16!
// Algebraic identity: sum((q_j * s + b) * x_j) = s * sum(q_j * x_j) + b * sum(x_j) -> ZERO per-weight scale/bias ops!
template <int G, int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_int4_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(G == 16 || G == 32);
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int num_blk32 = K >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n) * (K >> 1));
    const __nv_bfloat162* m_row = W_meta + static_cast<int64_t>(n) * (K / G);

    for (int bk = lane; bk < num_blk32; bk += 32) {
        uint4 wv = ld_cs_u4(w_row + bk); // 16 bytes = 32 INT4 codes!
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

        // Hoist integer nibble unpack to float2 outside M loop (exact integer 0..15)
        float2 qf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = wb[j];
            qf[j] = make_float2(static_cast<float>(byte & 0x0Fu), static_cast<float>(byte >> 4));
        }

        if constexpr (G == 32) {
            float2 sb = __bfloat1622float2(m_row[bk]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                    float q_dot = 0.0f;
                    float x_sum = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot = fmaf(qf[c * 4 + j].x, xf.x, q_dot);
                            q_dot = fmaf(qf[c * 4 + j].y, xf.y, q_dot);
                            x_sum += xf.x + xf.y;
                        }
                    }
                    acc[m] = fmaf(q_dot, sb.x, fmaf(x_sum, sb.y, acc[m]));
                }
            }
        } else {
            float2 sb0 = __bfloat1622float2(m_row[bk * 2 + 0]);
            float2 sb1 = __bfloat1622float2(m_row[bk * 2 + 1]);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                    float q_dot0 = 0.0f, x_sum0 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot0 = fmaf(qf[c * 4 + j].x, xf.x, q_dot0);
                            q_dot0 = fmaf(qf[c * 4 + j].y, xf.y, q_dot0);
                            x_sum0 += xf.x + xf.y;
                        }
                    }
                    float q_dot1 = 0.0f, x_sum1 = 0.0f;
                    #pragma unroll
                    for (int c = 2; c < 4; ++c) {
                        uint4 xv = ld_ca_u4(xp + c);
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 xf = __bfloat1622float2(x2[j]);
                            q_dot1 = fmaf(qf[c * 4 + j].x, xf.x, q_dot1);
                            q_dot1 = fmaf(qf[c * 4 + j].y, xf.y, q_dot1);
                            x_sum1 += xf.x + xf.y;
                        }
                    }
                    acc[m] = fmaf(q_dot0, sb0.x, fmaf(x_sum0, sb0.y, acc[m]));
                    acc[m] = fmaf(q_dot1, sb1.x, fmaf(x_sum1, sb1.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// 128B-Coalesced Double-Buffered Tensor Core INT4-g32 / INT4-g16 GEMV (M = 5..32)
//   - BK = 256 weights = 128 contiguous bytes of packed nibbles per row (1 full 128B L2 line!)
//   - Reconstructs BF16x2 B-fragments directly via 3-inst zero-cancellation PTX (`lop3`+`sub`+`fma`)
//   - M_TILES=1 (M=5..16, 30.2 KiB SMEM) and M_TILES=2 (M=17..32, 47.1 KiB SMEM)
template <int G, int M_TILES, bool ACCUM, bool F32_OUT>
__global__ void gemv_int4_tc_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const __nv_bfloat162* __restrict__ W_meta,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(G == 16 || G == 32);
    static_assert(M_TILES == 1 || M_TILES == 2);
    constexpr int BN      = 32;
    constexpr int THREADS = 128;
    constexpr int M_MAX   = M_TILES * 16;
    constexpr int GRPS_PER_TILE = 256 / G; // 8 for G=32, 16 for G=16

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][264];
    __shared__ uint8_t       s_W[2][BN][144];
    __shared__ uint32_t      s_M[2][BN][GRPS_PER_TILE];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int num_grps_k = K / G;
    constexpr int A_U4_TOT = M_MAX * 32; // M_MAX rows x 256 BF16 / 8
    constexpr int A_PER_T  = A_U4_TOT / THREADS; // 4 for M=16, 8 for M=32
    constexpr int W_PER_T  = 2;                  // 32 rows x 8 uint4 / 128 threads = 2
    constexpr int M_U32_TOT = BN * GRPS_PER_TILE; // 256 for G=32, 512 for G=16
    constexpr int M_PER_T   = M_U32_TOT / THREADS; // 2 for G=32, 4 for G=16

    auto prefetch_all = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T], uint32_t m_reg[M_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            int am  = idx >> 5;
            int c32 = idx & 31;
            a_reg[i] = (am < M && (k0 + c32 * 8) < K)
                ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + c32)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const int kb_byte = k0 >> 1;
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int wn    = idx >> 3;
            int col8  = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 32) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs) * (K >> 1) + kb_byte) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        const int grp0 = k0 / G;
        #pragma unroll
        for (int i = 0; i < M_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int mn    = idx / GRPS_PER_TILE;
            int mg    = idx - mn * GRPS_PER_TILE;
            int n_abs = n_base + mn;
            m_reg[i] = (n_abs < N && (grp0 + mg) < num_grps_k)
                ? reinterpret_cast<const uint32_t*>(W_meta + static_cast<int64_t>(n_abs) * num_grps_k)[grp0 + mg]
                : 0u;
        }
    };

    auto store_all = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T], const uint32_t m_reg[M_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_A[buf][idx >> 5][(idx & 31) * 8]) = a_reg[i];
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 16]) = w_reg[i];
        }
        #pragma unroll
        for (int i = 0; i < M_PER_T; ++i) {
            int idx = tid + i * THREADS;
            int mn  = idx / GRPS_PER_TILE;
            int mg  = idx - mn * GRPS_PER_TILE;
            s_M[buf][mn][mg] = m_reg[i];
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    uint32_t r_m[M_PER_T];
    prefetch_all(0, r_a, r_w, r_m);
    store_all(0, r_a, r_w, r_m);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 256, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int k_next = k0 + 256;

        if (k_next < K) {
            prefetch_all(k_next, r_a, r_w, r_m);
        }

        const int n_steps = ((k0 + 256) <= K) ? 16 : ((K - k0) >> 4);
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            if (s < n_steps) {
                const int m_idx = (G == 32) ? (s >> 1) : s;
                const uint32_t m_u32 = s_M[cur][n_loc][m_idx];
                const uint32_t s_bf2 = __byte_perm(m_u32, m_u32, 0x1010u);
                const uint32_t b_bf2 = __byte_perm(m_u32, m_u32, 0x3232u);

                const uint8_t* w8 = &s_W[cur][n_loc][s * 8];
                uint32_t b0 = decode_int4_pair_bf162(w8[t    ], s_bf2, b_bf2);
                uint32_t b1 = decode_int4_pair_bf162(w8[t + 4], s_bf2, b_bf2);

                const int ks = s * 16;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mb = mt * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }

        if (k_next < K) {
            store_all(nxt, r_a, r_w, r_m);
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

// ============================================================================
// High-Bandwidth Vectorized Decode/Verify GEMV Kernels (M = 1..8)
// Each warp computes 1 output row n for all M rows of X simultaneously,
// reading the weight row W[n, :] ONCE for all M tokens!
// ============================================================================

template <int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    int k_vec = K / 8; // 8 bf16 per uint4 (128-bit coalesced load)

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = ld_cs_u4(w_row + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// Flash R4: 100% deterministic multi-warp K-cooperative BF16 GEMV (1 output row/CTA, W_CTA warps along K).
// Eliminates SM starvation on small-N Flash BF16 projections (w_decay_beta [20x5632] 4.4x, router_gate [128x5632] 2.8x,
// idx_wk_wproj [136x5632] 2.8x, routed_down [384x5632] 1.9-2.4x, routed_up [1408x1536], smqa.wq_a [1536x5632]).
// Zero scratch, zero 2nd kernel, zero atomics, 0 register spills!
template <int W_CTA, int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void __launch_bounds__(W_CTA * 32) gemv_bf16_kcoop_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += W_CTA * 32) {
        uint4 wv = ld_cs_u4(w_row + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }

    __shared__ float s_red[W_CTA][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) s_red[warp][m] = v;
        }
    }
    __syncthreads();

    if (tid < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < W_CTA; ++w) sum += s_red[w][tid];
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if constexpr (ACCUM) Y[static_cast<int64_t>(tid) * N + n] += sum;
            else                 Y[static_cast<int64_t>(tid) * N + n]  = sum;
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if constexpr (ACCUM) {
                float prev = __bfloat162float(Y[static_cast<int64_t>(tid) * N + n]);
                Y[static_cast<int64_t>(tid) * N + n] = __float2bfloat16(prev + sum);
            } else {
                Y[static_cast<int64_t>(tid) * N + n] = __float2bfloat16(sum);
            }
        }
    }
}

template <bool ACCUM, bool F32_OUT>
static inline void dispatch_bf16_kcoop(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    void* Y,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M == 1)      gemv_bf16_kcoop_kernel_cutlass<8, 1,  ACCUM, F32_OUT><<<N, 256, 0, stream>>>(X, W, Y, M, N, K);
    else if (M <= 4) gemv_bf16_kcoop_kernel_cutlass<8, 4,  ACCUM, F32_OUT><<<N, 256, 0, stream>>>(X, W, Y, M, N, K);
    else if (M <= 8)  gemv_bf16_kcoop_kernel_cutlass<8, 8,  ACCUM, F32_OUT><<<N, 256, 0, stream>>>(X, W, Y, M, N, K);
    else if (M <= 16) gemv_bf16_kcoop_kernel_cutlass<4, 16, ACCUM, F32_OUT><<<N, 128, 0, stream>>>(X, W, Y, M, N, K);
    else              gemv_bf16_kcoop_kernel_cutlass<4, 32, ACCUM, F32_OUT><<<N, 128, 0, stream>>>(X, W, Y, M, N, K);
}

// Round 5 Decode Roofline: Fused Dual K-Cooperative BF16 GEMV (blocks 0..N_gate-1 -> FP32 Y_gate,
// blocks N_gate..N_gate+N_down-1 -> BF16 Y_down; single L2 read of X, eliminates 36 launches & wave tails!)
template <int W_CTA, int MAX_M>
__global__ void __launch_bounds__(W_CTA * 32) gemv_bf16_kcoop_dual_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate,
    float* __restrict__ Y_gate,
    int N_gate,
    const __nv_bfloat16* __restrict__ W_down,
    __nv_bfloat16* __restrict__ Y_down,
    int N_down,
    int M, int K)
{
    const int bid = blockIdx.x;
    const bool is_gate = (bid < N_gate);
    const int n = is_gate ? bid : (bid - N_gate);
    if (!is_gate && n >= N_down) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int k_vec = K >> 3;
    const __nv_bfloat16* W_base = is_gate ? W_gate : W_down;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_base + static_cast<int64_t>(n) * K);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += W_CTA * 32) {
        uint4 wv = ld_cs_u4(w_row + kv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(wf[j].x, xf.x, acc[m]);
                    acc[m] = fmaf(wf[j].y, xf.y, acc[m]);
                }
            }
        }
    }

    __shared__ float s_red[W_CTA][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) s_red[warp][m] = v;
        }
    }
    __syncthreads();

    if (tid < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < W_CTA; ++w) sum += s_red[w][tid];
        if (is_gate) {
            Y_gate[static_cast<int64_t>(tid) * N_gate + n] = sum;
        } else {
            Y_down[static_cast<int64_t>(tid) * N_down + n] = __float2bfloat16(sum);
        }
    }
}

// MXFP8 GEMV: W_data [N, K] fp8_e4m3, W_scale [N, K/32] UE8M0
// Each block-32 of K maps cleanly to 4 threads (8 elements/thread) or 1 lane per 32-block!
// Here each lane handles one full 32-element MX block per loop step -> ZERO cross-lane scale sharing!
template <int MAX_M, bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int num_blocks_k = K / 32;
    const uint8_t* w_row = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* s_row = W_scale + static_cast<int64_t>(n) * num_blocks_k;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(s_row + bk));
        // Load 32 FP8 bytes as 2x uint4 (128-bit L2-streaming loads)
        const uint4* wp = reinterpret_cast<const uint4*>(w_row + bk * 32);
        uint4 w0 = ld_cs_u4(wp);
        uint4 w1 = ld_cs_u4(wp + 1);
        const uint16_t* w16_0 = reinterpret_cast<const uint16_t*>(&w0);
        const uint16_t* w16_1 = reinterpret_cast<const uint16_t*>(&w1);

        // Hardware FP8x2 -> float2 decode (`cvt.rn.f16x2.e4m3x2`) hoisted OUTSIDE the M loop!
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j]     = decode_fp8x2_hw(w16_0[j]);
            wf[8 + j] = decode_fp8x2_hw(w16_1[j]);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf[c * 4 + j].x, xf.x, blk_sum);
                        blk_sum = fmaf(wf[c * 4 + j].y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// MXFP4 GEMV: W_data [N, K/2] packed 2x fp4_e2m1, W_scale [N, K/32] UE8M0
// Each lane loads 16 bytes (1 uint4) = 32 FP4 weights = 1 complete MXFP4 block!
template <int MAX_M, bool ACCUM, bool F32_OUT = false>
__global__ void gemv_mxfp4_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int n       = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int num_blocks_k = K / 32;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n) * (K / 2));
    const uint8_t* s_row = W_scale + static_cast<int64_t>(n) * num_blocks_k;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        float sc = ue8m0_to_float(ld_cs_u8(s_row + bk));
        uint4 wv = ld_cs_u4(w_row + bk); // 16 bytes = 32 FP4 values!
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

        // Hoist hardware FP4x2 decode outside M loop!
        float2 wf[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = decode_fp4x2_hw(wb[j]);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf[c * 4 + j].x, xf.x, blk_sum);
                        blk_sum = fmaf(wf[c * 4 + j].y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n]);
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Native Tensor Core (`mma.sync.aligned.m16n8k16`) Multi-Draft Verify GEMV (M = 3..16):
// ============================================================================
// Round 5 v5.1: Double-Buffered 1-Barrier Tensor Core MXFP8 GEMV (M = 5..16)
//   - Coalesced 1024-K cached scale supertiles (32 B/row via uint2 -> 1 L2 sector/row!)
//     + explicit 512-K remainder (gdp.wo K=1536) + generic tail for arbitrary K%32==0
//   - Double-buffered s_A[2][16][136] + s_W[2][32][144] + s_S[2][8][33] (20,032 B static -> 4 CTAs/SM)
//   - Strictly 1 __syncthreads() per K-tile (halves barrier count vs v4!)
//   - Exact FP32 UE8M0 scale decode (0 bit diffs vs v4 across all 65,536 (fp8,e8m0) pairs!)
// ============================================================================
template <bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_tc_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int tid    = threadIdx.x;
    int warp   = tid >> 5;  // 0..3 (each warp owns 8 output rows)
    int lane   = tid & 31;
    int g      = lane >> 2; // 0..7
    int t      = lane & 3;  // 0..3
    int n_base = blockIdx.x * 32;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][16][136]; // 8,704 B (stride 136 bank-conflict-free)
    __shared__ uint8_t       s_W[2][32][144]; // 9,216 B (stride 144 B = 36 banks -> 0-conflict!)
    __shared__ uint32_t      s_S[2][8][33];   // 2,112 B (double-buffered 1024-K scale supertiles!)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int num_blocks_k = K >> 5;

    // 8 consecutive threads read 128 contiguous bytes (8 uint4s) of ONE weight row!
    int w_row_half = tid >> 3; // 0..15
    int w_col_u4   = tid & 7;  // 0..7
    int s_row      = tid >> 2; // 0..31
    int s_col      = tid & 3;  // 0..3
    int a_row_half = tid >> 4; // 0..7
    int a_col_u4   = tid & 15; // 0..15

    int wn0 = w_row_half,      n_abs0 = n_base + wn0;
    int wn1 = 16 + w_row_half, n_abs1 = n_base + wn1;
    int am0 = a_row_half,      am1    = 8 + a_row_half;
    int sn  = n_base + s_row;

    auto prefetch_aw = [&](int k0, uint4& a0, uint4& a1, uint4& w0, uint4& w1) {
        a0 = (am0 < M && (k0 + a_col_u4 * 8) < K)
            ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am0) * K + k0) + a_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (am1 < M && (k0 + a_col_u4 * 8) < K)
            ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am1) * K + k0) + a_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        w0 = (n_abs0 < N && (k0 + w_col_u4 * 16) < K)
            ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs0) * K + k0) + w_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (n_abs1 < N && (k0 + w_col_u4 * 16) < K)
            ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs1) * K + k0) + w_col_u4)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto prefetch_scales_super = [&](int bk_super, uint2& sv) {
        if (sn < N && bk_super < num_blocks_k) {
            const uint8_t* sp = W_scale + static_cast<int64_t>(sn) * num_blocks_k + bk_super;
            if (bk_super + 32 <= num_blocks_k && (num_blocks_k & 7) == 0) {
                // 100% coalesced 32B/row sector load (cached in L2, zero .cs thrashing!)
                sv = *reinterpret_cast<const uint2*>(sp + s_col * 8);
            } else if (bk_super + 16 == num_blocks_k && (num_blocks_k & 3) == 0) {
                // Exact 512-K remainder (e.g. gdp.wo K=1536 -> 48 blocks = 32 + 16)
                sv.x = *reinterpret_cast<const uint32_t*>(sp + s_col * 4);
                sv.y = 0u;
            } else {
                // Generic tail for arbitrary K % 32 == 0
                int rem = num_blocks_k - bk_super;
                uint32_t p0 = 0u, p1 = 0u;
                int b0 = s_col * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (b0 + j < rem)     p0 |= static_cast<uint32_t>(sp[b0 + j]) << (j * 8);
                    if (b0 + 4 + j < rem) p1 |= static_cast<uint32_t>(sp[b0 + 4 + j]) << (j * 8);
                }
                sv = make_uint2(p0, p1);
            }
        } else {
            sv = make_uint2(0u, 0u);
        }
    };

    auto store_scales_super = [&](int sbuf, int bk_super, uint2 sv) {
        if (bk_super + 32 <= num_blocks_k && (num_blocks_k & 7) == 0) {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        } else if (bk_super + 16 == num_blocks_k && (num_blocks_k & 3) == 0) {
            s_S[sbuf][s_col][s_row] = sv.x;
        } else {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        }
    };

    // Prologue: load tile 0 (A, W) and supertile 0 (scales) into stage 0
    uint4 r_a0, r_a1, r_w0, r_w1;
    uint2 r_sv;
    prefetch_aw(0, r_a0, r_a1, r_w0, r_w1);
    prefetch_scales_super(0, r_sv);
    *reinterpret_cast<uint4*>(&s_A[0][am0][a_col_u4 * 8])  = r_a0;
    *reinterpret_cast<uint4*>(&s_A[0][am1][a_col_u4 * 8])  = r_a1;
    *reinterpret_cast<uint4*>(&s_W[0][wn0][w_col_u4 * 16]) = r_w0;
    *reinterpret_cast<uint4*>(&s_W[0][wn1][w_col_u4 * 16]) = r_w1;
    store_scales_super(0, 0, r_sv);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 128, ++tile_idx) {
        int cur  = tile_idx & 1;
        int nxt  = cur ^ 1;
        int sub  = tile_idx & 7;
        int sbuf = (tile_idx >> 3) & 1;
        int k_next = k0 + 128;

        // Issue NEXT tile DRAM loads into registers BEFORE running 8 Tensor Core MMAs!
        if (k_next < K) {
            prefetch_aw(k_next, r_a0, r_a1, r_w0, r_w1);
            if (sub == 7) {
                prefetch_scales_super(k_next >> 5, r_sv);
            }
        }

        int bk0 = k0 >> 5;
        int n_blocks = (bk0 + 4 <= num_blocks_k) ? 4 : (num_blocks_k - bk0);
        uint32_t sc_pack = s_S[sbuf][sub][n_loc];

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < n_blocks) {
                int kb = b * 32;
                float sc = ue8m0_to_float(static_cast<uint8_t>((sc_pack >> (b * 8)) & 0xFFu));
                uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t     ]);
                uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t     ]);
                uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t +  8]);
                uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t +  8]);
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&s_W[cur][n_loc][kb]);
                uint32_t b0_lo = decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                uint32_t b1_lo = decode_fp8x2_to_bf162_u32(w16[t +  4], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t + 16]);
                uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t + 16]);
                uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g    ][kb + 2 * t + 24]);
                uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_A[cur][g + 8][kb + 2 * t + 24]);
                uint32_t b0_hi = decode_fp8x2_to_bf162_u32(w16[t +  8], sc);
                uint32_t b1_hi = decode_fp8x2_to_bf162_u32(w16[t + 12], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
            }
        }

        if (k_next < K) {
            *reinterpret_cast<uint4*>(&s_A[nxt][am0][a_col_u4 * 8])  = r_a0;
            *reinterpret_cast<uint4*>(&s_A[nxt][am1][a_col_u4 * 8])  = r_a1;
            *reinterpret_cast<uint4*>(&s_W[nxt][wn0][w_col_u4 * 16]) = r_w0;
            *reinterpret_cast<uint4*>(&s_W[nxt][wn1][w_col_u4 * 16]) = r_w1;
            if (sub == 7) {
                store_scales_super(sbuf ^ 1, k_next >> 5, r_sv);
            }
            __syncthreads();
        }
    }

    int col = n_base + warp * 8 + 2 * t;
    if constexpr (!ACCUM) {
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g)     * N + col]) = make_float2(d0, d1);
                if (g + 8 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = make_float2(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = d0;
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = d2;
            }
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g)     * N + col]) = __floats2bfloat162_rn(d0, d1);
                if (g + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = __floats2bfloat162_rn(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = __float2bfloat16(d0);
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = __float2bfloat16(d2);
            }
        }
    } else {
        auto store_val = [&](int row, int c, float v) {
            if (row < M && c < N) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    Y[static_cast<int64_t>(row) * N + c] += v;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                    Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                }
            }
        };
        store_val(g,     col,     d0);
        store_val(g,     col + 1, d1);
        store_val(g + 8, col,     d2);
        store_val(g + 8, col + 1, d3);
    }
}

// ============================================================================
// Round 8 W1B: Zero-s_W Register-Direct Tensor Core GEMV (M = 5..32)
//   1) certify_mxfp8_rebase_kernel: one-time load-time certification for PTX 9.0 rebase
//   2) gemv_bf16_tc_kernel<M_TILES, BN>: 8-lane 2-row octet + 1 SHFL.BFLY(4), zero s_W
//   3) gemv_bf16_tc_smalln_kernel<M_TILES>: 4-warp intra-CTA Split-K for N <= 192
//   4) gemv_mxfp8_tc_v2_kernel<M_TILES, BN, REBASE>: zero s_W, zero s_S, transpose_mx32
// ============================================================================

__global__ void certify_mxfp8_rebase_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    int64_t n_data,
    int64_t n_scale,
    int32_t* __restrict__ d_bad_flag)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int bad = 0;
    for (int64_t i = tid; i < n_scale; i += stride) {
        uint8_t e = W_scale[i];
        if (e != 0 && (e < 10 || e > 142)) {
            bad = 1;
            break;
        }
    }
    if (!bad) {
        // Check 4 FP8 bytes at a time for E4M3 NaN (0x7f or 0xff -> (b & 0x7f) == 0x7f)
        int64_t n_u32 = n_data >> 2;
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(W_data);
        for (int64_t i = tid; i < n_u32; i += stride) {
            uint32_t v = wp[i];
            if (((v & 0x7Fu) == 0x7Fu) || (((v >> 8) & 0x7Fu) == 0x7Fu) ||
                (((v >> 16) & 0x7Fu) == 0x7Fu) || (((v >> 24) & 0x7Fu) == 0x7Fu)) {
                bad = 1;
                break;
            }
        }
    }
    if (bad) atomicExch(d_bad_flag, 1);
}

// ============================================================================
// Round 8 W1B: 128B-Coalesced Double-Buffered Tensor Core GEMV (M = 5..32)
//   Why 128B coalesced s_W? On GB10 LPDDR5X, 8 consecutive threads x uint4 (128B/row)
//   achieves 248 GB/s (100% DRAM roof), whereas 32B strided row loads hit only ~110 GB/s!
//   1) gemv_bf16_tc_kernel<M_TILES, BN>: 128B-coalesced BF16 TC (M=5..32, BN=16/32)
//   2) gemv_bf16_tc_smalln_kernel<M_TILES>: 4-warp intra-CTA Split-K w/ 128B coalesced loads (N<=192)
//   3) gemv_mxfp8_tc_v2_kernel<M_TILES, BN, REBASE>: 128B-coalesced MXFP8 TC (M=5..32, BN=32/64, PTX 9.0 rebase)
// ============================================================================

template <int M_TILES, int BN, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_tc_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    static_assert(BN == 8 || BN == 16 || BN == 32);
    constexpr int WARPS   = BN / 8;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    // Double-buffered 128B-coalesced BK=64 tiles (stride 72 BF16 = 144 B = 36 banks -> 0 bank conflicts!)
    __shared__ __nv_bfloat16 s_A[2][M_MAX][72];
    __shared__ __nv_bfloat16 s_W[2][BN][72];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    // 8 consecutive threads read 128 contiguous bytes (64 BF16 = 8 uint4s) of ONE row!
    constexpr int A_U4_TOT  = M_MAX * 8;
    constexpr int W_U4_TOT  = BN * 8;
    constexpr int A_PER_T   = (A_U4_TOT + THREADS - 1) / THREADS;
    constexpr int W_PER_T   = W_U4_TOT / THREADS; // exact: BN=16 -> 2, BN=32 -> 2!

    auto prefetch_aw = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                int am   = idx >> 3;
                int col8 = idx & 7;
                a_reg[i] = (am < M && (k0 + col8 * 8) < K)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx  = tid + i * THREADS;
            int wn   = idx >> 3;
            int col8 = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 8) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_abs) * K + k0) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                *reinterpret_cast<uint4*>(&s_A[buf][idx >> 3][(idx & 7) * 8]) = a_reg[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 8]) = w_reg[i];
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    prefetch_aw(0, r_a, r_w);
    store_aw(0, r_a, r_w);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 64, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int k_next = k0 + 64;

        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t    ]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t    ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t    ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

// Intra-CTA 4-warp Split-K BF16 TC GEMV for tiny N (N <= 192) with 128B coalesced loads!
template <int M_TILES, bool ACCUM, bool F32_OUT>
__global__ void gemv_bf16_tc_smalln_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    constexpr int WARPS   = 4;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_base = blockIdx.x * 8;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[M_MAX][264];       // 8,448 B (M=16) or 16,896 B (M=32)
    __shared__ __nv_bfloat16 s_W[WARPS][8][72];     // 4,608 B (each warp loads 8 rows x 128B coalesced!)
    __shared__ float         s_red[WARPS][32][4 * M_TILES];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int wr_lo = lane >> 3; // 0..3 (8 consecutive lanes load 128B = 64 BF16 of 1 row!)
    const int wc8   = lane & 7;  // 0..7
    constexpr int TOTAL_A_U4 = M_MAX * 32;

    for (int k0 = 0; k0 < K; k0 += 256) {
        #pragma unroll
        for (int idx = tid; idx < TOTAL_A_U4; idx += THREADS) {
            int am    = idx >> 5;
            int col32 = idx & 31;
            uint4 v = (am < M && (k0 + col32 * 8) < K)
                ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col32)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[am][col32 * 8]) = v;
        }
        const int kw = k0 + warp * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r_loc = p * 4 + wr_lo;
            int n_abs = n_base + r_loc;
            uint4 wv = (n_abs < N && (kw + wc8 * 8) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n_abs) * K + kw) + wc8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_W[warp][r_loc][wc8 * 8]) = wv;
        }
        __syncthreads();

        if (kw < K) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int ks = warp * 64 + s * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[warp][g][s * 16 + 2 * t    ]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[warp][g][s * 16 + 2 * t + 8]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int mb = mt * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g    ][ks + 2 * t    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g + 8][ks + 2 * t    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g    ][ks + 2 * t + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[mb + g + 8][ks + 2 * t + 8]);
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        s_red[warp][lane][mt * 4 + 0] = d0[mt];
        s_red[warp][lane][mt * 4 + 1] = d1[mt];
        s_red[warp][lane][mt * 4 + 2] = d2[mt];
        s_red[warp][lane][mt * 4 + 3] = d3[mt];
    }
    __syncthreads();

    if (warp == 0) {
        const int col = n_base + 2 * t;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s0 = s_red[0][lane][mt * 4 + 0] + s_red[1][lane][mt * 4 + 0] + s_red[2][lane][mt * 4 + 0] + s_red[3][lane][mt * 4 + 0];
            float s1 = s_red[0][lane][mt * 4 + 1] + s_red[1][lane][mt * 4 + 1] + s_red[2][lane][mt * 4 + 1] + s_red[3][lane][mt * 4 + 1];
            float s2 = s_red[0][lane][mt * 4 + 2] + s_red[1][lane][mt * 4 + 2] + s_red[2][lane][mt * 4 + 2] + s_red[3][lane][mt * 4 + 2];
            float s3 = s_red[0][lane][mt * 4 + 3] + s_red[1][lane][mt * 4 + 3] + s_red[2][lane][mt * 4 + 3] + s_red[3][lane][mt * 4 + 3];
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if constexpr (!ACCUM) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if (col + 1 < N) {
                        if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(s0, s1);
                        if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(s2, s3);
                    } else if (col < N) {
                        if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = s0;
                        if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = s2;
                    }
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if (col + 1 < N) {
                        if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(s0, s1);
                        if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(s2, s3);
                    } else if (col < N) {
                        if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(s0);
                        if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(s2);
                    }
                }
            } else {
                auto store_val = [&](int row, int c, float v) {
                    if (row < M && c < N) {
                        if constexpr (F32_OUT) {
                            float* Y = reinterpret_cast<float*>(Y_ptr);
                            Y[static_cast<int64_t>(row) * N + c] += v;
                        } else {
                            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                            float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                            Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                        }
                    }
                };
                store_val(r0, col,     s0);
                store_val(r0, col + 1, s1);
                store_val(r1, col,     s2);
                store_val(r1, col + 1, s3);
            }
        }
    }
}

// Round 8 W1B: 128B-Coalesced Double-Buffered 1-Barrier MXFP8 TC GEMV v2 (M = 5..32, BN = 32 or 64)
//   - Preserves 100% 128B-burst coalescing through s_W (sustains 248 GB/s DRAM roof on GB10!)
//   - Adds M_TILES=2 (M=17..32) dual-tile weight reuse + BN=64 (2x s_A reuse) + PTX 9.0 BF16x2 rebase!
template <int M_TILES, int BN, bool REBASE, bool ACCUM, bool F32_OUT, int M_CAP = M_TILES * 16>
__global__ void gemv_mxfp8_tc_v2_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    static_assert(M_TILES == 1 || M_TILES == 2);
    static_assert(BN == 16 || BN == 32 || BN == 64);
    constexpr int WARPS   = BN / 8;
    constexpr int THREADS = WARPS * 32;
    constexpr int M_MAX   = M_TILES * 16;

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2; // 0..7
    const int t      = lane & 3;  // 0..3
    const int n_base = blockIdx.x * BN;
    if (n_base >= N) return;

    static_assert(M_CAP >= 4 && M_CAP <= M_MAX, "M_CAP must be in [4, M_MAX]");
    __shared__ __nv_bfloat16 s_A[2][M_CAP][136];
    __shared__ uint8_t       s_W[2][BN][144];
    __shared__ uint32_t      s_S[2][8][BN + 1];

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = 0.0f; d1[mt] = 0.0f; d2[mt] = 0.0f; d3[mt] = 0.0f;
    }

    const int num_blocks_k = K >> 5;
    // 8 consecutive threads read 128 contiguous bytes (8 uint4s) of ONE weight row!
    // 16 consecutive threads read 256 contiguous bytes (16 uint4s = 128 BF16) of ONE X row!
    constexpr int A_U4_TOT = M_CAP * 16;
    constexpr int W_U4_TOT = BN * 8;
    constexpr int A_PER_T  = (A_U4_TOT + THREADS - 1) / THREADS;
    constexpr int W_PER_T  = W_U4_TOT / THREADS; // Always 2!
    const int s_row = tid >> 2; // 0..BN-1
    const int s_col = tid & 3;  // 0..3
    const int sn    = n_base + s_row;

    auto prefetch_aw = [&](int k0, uint4 a_reg[A_PER_T], uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                int am    = idx >> 4;
                int col16 = idx & 15;
                a_reg[i] = (am < M && (k0 + col16 * 8) < K)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K + k0) + col16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx   = tid + i * THREADS;
            int wn    = idx >> 3;
            int col8  = idx & 7;
            int n_abs = n_base + wn;
            w_reg[i] = (n_abs < N && (k0 + col8 * 16) < K)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs) * K + k0) + col8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_aw = [&](int buf, const uint4 a_reg[A_PER_T], const uint4 w_reg[W_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                *reinterpret_cast<uint4*>(&s_A[buf][idx >> 4][(idx & 15) * 8]) = a_reg[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < W_PER_T; ++i) {
            int idx = tid + i * THREADS;
            *reinterpret_cast<uint4*>(&s_W[buf][idx >> 3][(idx & 7) * 16]) = w_reg[i];
        }
    };

    auto prefetch_scales_super = [&](int bk_super, uint2& sv) {
        if (sn < N && bk_super < num_blocks_k) {
            const uint8_t* sp = W_scale + static_cast<int64_t>(sn) * num_blocks_k + bk_super;
            if (bk_super + 32 <= num_blocks_k && (num_blocks_k & 7) == 0) {
                sv = *reinterpret_cast<const uint2*>(sp + s_col * 8);
            } else if (bk_super + 24 == num_blocks_k && (num_blocks_k & 7) == 0) {
                sv = (s_col < 3) ? *reinterpret_cast<const uint2*>(sp + s_col * 8) : make_uint2(0u, 0u);
            } else if (bk_super + 20 == num_blocks_k && (num_blocks_k & 3) == 0) {
                if (s_col < 2) {
                    sv.x = *reinterpret_cast<const uint32_t*>(sp + s_col * 8);
                    sv.y = *reinterpret_cast<const uint32_t*>(sp + s_col * 8 + 4);
                } else if (s_col == 2) {
                    sv.x = *reinterpret_cast<const uint32_t*>(sp + 16);
                    sv.y = 0u;
                } else {
                    sv = make_uint2(0u, 0u);
                }
            } else if (bk_super + 16 == num_blocks_k && (num_blocks_k & 3) == 0) {
                sv.x = *reinterpret_cast<const uint32_t*>(sp + s_col * 4);
                sv.y = 0u;
            } else {
                int rem = num_blocks_k - bk_super;
                uint32_t p0 = 0u, p1 = 0u;
                int b0 = s_col * 8;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (b0 + j < rem)     p0 |= static_cast<uint32_t>(sp[b0 + j]) << (j * 8);
                    if (b0 + 4 + j < rem) p1 |= static_cast<uint32_t>(sp[b0 + 4 + j]) << (j * 8);
                }
                sv = make_uint2(p0, p1);
            }
        } else {
            sv = make_uint2(0u, 0u);
        }
    };

    auto store_scales_super = [&](int sbuf, int bk_super, uint2 sv) {
        if (bk_super + 32 <= num_blocks_k && (num_blocks_k & 7) == 0) {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        } else if (bk_super + 16 == num_blocks_k && (num_blocks_k & 3) == 0) {
            s_S[sbuf][s_col][s_row] = sv.x;
        } else {
            s_S[sbuf][s_col * 2 + 0][s_row] = sv.x;
            s_S[sbuf][s_col * 2 + 1][s_row] = sv.y;
        }
    };

    uint4 r_a[A_PER_T], r_w[W_PER_T];
    uint2 r_sv;
    // Wave 6 SM121a PDL: prefetch first weight tile & scales from DRAM BEFORE syncing on producer's X!
    #pragma unroll
    for (int i = 0; i < W_PER_T; ++i) {
        int idx   = tid + i * THREADS;
        int wn    = idx >> 3;
        int col8  = idx & 7;
        int n_abs = n_base + wn;
        r_w[i] = (n_abs < N && (col8 * 16) < K)
            ? ld_cs_u4(reinterpret_cast<const uint4*>(W_data + static_cast<int64_t>(n_abs) * K) + col8)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    prefetch_scales_super(0, r_sv);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    #pragma unroll
    for (int i = 0; i < A_PER_T; ++i) {
        int idx = tid + i * THREADS;
        if (idx < A_U4_TOT) {
            int am    = idx >> 4;
            int col16 = idx & 15;
            r_a[i] = (am < M && (col16 * 8) < K)
                ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(am) * K) + col16)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    store_aw(0, r_a, r_w);
    store_scales_super(0, 0, r_sv);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    for (int k0 = 0, tile_idx = 0; k0 < K; k0 += 128, ++tile_idx) {
        const int cur    = tile_idx & 1;
        const int nxt    = cur ^ 1;
        const int sub    = tile_idx & 7;
        const int sbuf   = (tile_idx >> 3) & 1;
        const int k_next = k0 + 128;

        if (k_next < K) {
            prefetch_aw(k_next, r_a, r_w);
            if (sub == 7) {
                prefetch_scales_super(k_next >> 5, r_sv);
            }
        }

        const int bk0 = k0 >> 5;
        const int n_blocks = (bk0 + 4 <= num_blocks_k) ? 4 : (num_blocks_k - bk0);
        const uint32_t sc_pack = s_S[sbuf][sub][n_loc];

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < n_blocks) {
                const int kb = b * 32;
                const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&s_W[cur][n_loc][kb]);
                uint8_t e8 = static_cast<uint8_t>((sc_pack >> (b * 8)) & 0xFFu);
                uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                if constexpr (REBASE) {
                    uint32_t s_bf = ue8m0_to_bf162_rebased(e8);
                    b0_lo = decode_mx8_pair_rebase(w16[t     ], s_bf);
                    b1_lo = decode_mx8_pair_rebase(w16[t +  4], s_bf);
                    b0_hi = decode_mx8_pair_rebase(w16[t +  8], s_bf);
                    b1_hi = decode_mx8_pair_rebase(w16[t + 12], s_bf);
                } else {
                    float sc = ue8m0_to_float(e8);
                    b0_lo = decode_fp8x2_to_bf162_u32(w16[t     ], sc);
                    b1_lo = decode_fp8x2_to_bf162_u32(w16[t +  4], sc);
                    b0_hi = decode_fp8x2_to_bf162_u32(w16[t +  8], sc);
                    b1_hi = decode_fp8x2_to_bf162_u32(w16[t + 12], sc);
                }

                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int mb = mt * 16;
                    constexpr bool full_lo = (M_TILES == 1 && M_CAP >= 8);
                    const bool ok0 = full_lo ? true : (mb + g < M_CAP);
                    const bool ok1 = (M_CAP > 8) ? (mb + g + 8 < M_CAP) : false;
                    uint32_t a0_lo = ok0 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t     ]) : 0u;
                    uint32_t a1_lo = ok1 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t     ]) : 0u;
                    uint32_t a2_lo = ok0 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t +  8]) : 0u;
                    uint32_t a3_lo = ok1 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t +  8]) : 0u;
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                    uint32_t a0_hi = ok0 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 16]) : 0u;
                    uint32_t a1_hi = ok1 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 16]) : 0u;
                    uint32_t a2_hi = ok0 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 24]) : 0u;
                    uint32_t a3_hi = ok1 ? *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 24]) : 0u;
                    mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
                }
            }
        }

        if (k_next < K) {
            store_aw(nxt, r_a, r_w);
            if (sub == 7) {
                store_scales_super(sbuf ^ 1, k_next >> 5, r_sv);
            }
            __syncthreads();
        }
    }

    const int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = d0[mt];
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = d2[mt];
                }
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (col + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
                } else if (col < N) {
                    if (r0 < M) Y[static_cast<int64_t>(r0) * N + col] = __float2bfloat16(d0[mt]);
                    if (r1 < M) Y[static_cast<int64_t>(r1) * N + col] = __float2bfloat16(d2[mt]);
                }
            }
        } else {
            auto store_val = [&](int row, int c, float v) {
                if (row < M && c < N) {
                    if constexpr (F32_OUT) {
                        float* Y = reinterpret_cast<float*>(Y_ptr);
                        Y[static_cast<int64_t>(row) * N + c] += v;
                    } else {
                        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                        float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                        Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                    }
                }
            };
            store_val(r0, col,     d0[mt]);
            store_val(r0, col + 1, d1[mt]);
            store_val(r1, col,     d2[mt]);
            store_val(r1, col + 1, d3[mt]);
        }
    }
}

template <bool ACCUM, bool F32_OUT = false>
__global__ void gemv_mxfp4_tc_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_ptr,
    int M, int N, int K)
{
    int tid    = threadIdx.x;
    int warp   = tid >> 5;
    int lane   = tid & 31;
    int g      = lane >> 2;
    int t      = lane & 3;
    int n_base = blockIdx.x * 32;
    if (n_base >= N) return;

    // BK = 256 -> 128 contiguous bytes of packed MXFP4 per row (8 MX blocks = 1 full 128B L2 line!)
    __shared__ __nv_bfloat16 s_A[16][264]; // 8,448 B (stride 264 bank-conflict-free)
    __shared__ uint8_t       s_W[32][144]; // 4,608 B (stride 144 B = 36 banks -> 0-conflict 16B-aligned!)
    __shared__ float         s_S[32][8];   // 1,024 B (32 rows x 8 UE8M0 scales)

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int num_blocks_k = K / 32;

    int w_row_half = tid >> 3; // 0..15 (8 consecutive threads load 128 contiguous bytes!)
    int w_col_u4   = tid & 7;  // 0..7
    int a_row_q    = tid >> 5; // 0..3 (32 consecutive threads load 256 BF16 = 512 B!)
    int a_col_u4   = tid & 31; // 0..31

    for (int k0 = 0; k0 < K; k0 += 256) {
        int bk0 = k0 >> 5;
        int n_blocks = (bk0 + 8 <= num_blocks_k) ? 8 : (num_blocks_k - bk0);

        // 1. Coalesced load of s_A[0..15][0..255] (4 iterations of 128 threads)
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int am = p * 4 + a_row_q;
            if (am < M && (k0 + a_col_u4 * 8) < K) {
                const uint4* a_ptr = reinterpret_cast<const uint4*>(
                    X + static_cast<int64_t>(am) * K + k0);
                *reinterpret_cast<uint4*>(&s_A[am][a_col_u4 * 8]) = ld_ca_u4(a_ptr + a_col_u4);
            } else {
                *reinterpret_cast<uint4*>(&s_A[am][a_col_u4 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 2. 128-byte coalesced streaming load of s_W[0..31][0..127] (2 iterations of 128 threads)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int wn = p * 16 + w_row_half;
            int n_abs = n_base + wn;
            if (n_abs < N && (k0 / 2 + w_col_u4 * 16) < (K / 2)) {
                const uint4* w_ptr = reinterpret_cast<const uint4*>(
                    W_data + static_cast<int64_t>(n_abs) * (K / 2) + (k0 / 2));
                *reinterpret_cast<uint4*>(&s_W[wn][w_col_u4 * 16]) = ld_cs_u4(w_ptr + w_col_u4);
            } else {
                *reinterpret_cast<uint4*>(&s_W[wn][w_col_u4 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        // 3. Load 32x8 UE8M0 scales: coalesced 8-byte uint2 per row when aligned (K=5632 -> num_blocks_k=176!)
        if (n_blocks == 8 && (num_blocks_k & 7) == 0) {
            if (tid < 32) {
                int n_abs = n_base + tid;
                if (n_abs < N) {
                    uint2 sc8 = *reinterpret_cast<const uint2*>(
                        W_scale + static_cast<int64_t>(n_abs) * num_blocks_k + bk0);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        s_S[tid][j]     = ue8m0_to_float(static_cast<uint8_t>((sc8.x >> (j * 8)) & 0xFFu));
                        s_S[tid][j + 4] = ue8m0_to_float(static_cast<uint8_t>((sc8.y >> (j * 8)) & 0xFFu));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) s_S[tid][j] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int sn = p * 16 + w_row_half;
                int n_abs = n_base + sn;
                s_S[sn][w_col_u4] = (n_abs < N && (bk0 + w_col_u4) < num_blocks_k)
                    ? ue8m0_to_float(ld_cs_u8(W_scale + static_cast<int64_t>(n_abs) * num_blocks_k + bk0 + w_col_u4))
                    : 0.0f;
            }
        }
        __syncthreads();

        // 4. Execute 8 consecutive BK=32 MXFP4 blocks (16 m16n8k16 Tensor Core MMAs!)
        int n_loc = warp * 8 + g;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < n_blocks) {
                int kb = b * 32;
                int wb = b * 16;
                float sc = s_S[n_loc][b];
                uint32_t a0_lo = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t     ]);
                uint32_t a1_lo = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t     ]);
                uint32_t a2_lo = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t +  8]);
                uint32_t a3_lo = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t +  8]);
                uint32_t b0_lo = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t     ], sc);
                uint32_t b1_lo = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t +  4], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo, a1_lo, a2_lo, a3_lo, b0_lo, b1_lo);

                uint32_t a0_hi = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t + 16]);
                uint32_t a1_hi = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t + 16]);
                uint32_t a2_hi = *reinterpret_cast<const uint32_t*>(&s_A[g    ][kb + 2 * t + 24]);
                uint32_t a3_hi = *reinterpret_cast<const uint32_t*>(&s_A[g + 8][kb + 2 * t + 24]);
                uint32_t b0_hi = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t +  8], sc);
                uint32_t b1_hi = decode_fp4x2_to_bf162_u32(s_W[n_loc][wb + t + 12], sc);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0_hi, a1_hi, a2_hi, a3_hi, b0_hi, b1_hi);
            }
        }
        __syncthreads();
    }

    int col = n_base + warp * 8 + 2 * t;
    if constexpr (!ACCUM) {
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g)     * N + col]) = make_float2(d0, d1);
                if (g + 8 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = make_float2(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = d0;
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = d2;
            }
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (col + 1 < N) {
                if (g < M)     *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g)     * N + col]) = __floats2bfloat162_rn(d0, d1);
                if (g + 8 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(g + 8) * N + col]) = __floats2bfloat162_rn(d2, d3);
            } else if (col < N) {
                if (g < M)     Y[static_cast<int64_t>(g)     * N + col] = __float2bfloat16(d0);
                if (g + 8 < M) Y[static_cast<int64_t>(g + 8) * N + col] = __float2bfloat16(d2);
            }
        }
    } else {
        auto store_val = [&](int row, int c, float v) {
            if (row < M && c < N) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    Y[static_cast<int64_t>(row) * N + c] += v;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    float prev = __bfloat162float(Y[static_cast<int64_t>(row) * N + c]);
                    Y[static_cast<int64_t>(row) * N + c] = __float2bfloat16(prev + v);
                }
            }
        };
        store_val(g,     col,     d0);
        store_val(g,     col + 1, d1);
        store_val(g + 8, col,     d2);
        store_val(g + 8, col + 1, d3);
    }
}

// Fast vectorized GPU Dequantization kernels for tiled cuBLAS prefill GEMM (M > 16)
// 16 threads per 32-element MX block -> each thread writes 1 packed __nv_bfloat162!
__global__ void dequant_mxfp8_to_bf16_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;
    float sc = ue8m0_to_float(ld_cs_u8(W_scale + half_warp));
    uint16_t packed = reinterpret_cast<const uint16_t*>(W_data + half_warp * 32)[pair];
    float2 wf = decode_fp8x2_hw(packed);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16 + half_warp * 32)[pair] = out2;
}

__global__ void dequant_mxfp4_to_bf16_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows, int K)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;
    float sc = ue8m0_to_float(W_scale[half_warp]);
    uint8_t byte = W_data[half_warp * 16 + pair];
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16 + half_warp * 32)[pair] = out2;
}

__global__ void dequant_mxfp4_experts_batch_kernel_cutlass(
    const uint8_t* __restrict__ W_data_base,
    const uint8_t* __restrict__ W_scale_base,
    const int32_t* __restrict__ expert_ids,
    __nv_bfloat16* __restrict__ dst_bf16_base,
    int num_experts_batch, int rows, int K)
{
    int64_t blks_per_expert = static_cast<int64_t>(rows) * (K / 32);
    int64_t total_blks = static_cast<int64_t>(num_experts_batch) * blks_per_expert;
    int64_t half_warp  = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    int pair           = threadIdx.x & 15;
    if (half_warp >= total_blks) return;

    int bi = static_cast<int>(half_warp / blks_per_expert);
    int64_t local_blk = half_warp - static_cast<int64_t>(bi) * blks_per_expert;
    int e = expert_ids[bi];

    int64_t src_blk = static_cast<int64_t>(e) * blks_per_expert + local_blk;
    float sc = ue8m0_to_float(W_scale_base[src_blk]);
    uint8_t byte = W_data_base[src_blk * 16 + pair];
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 out2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    reinterpret_cast<__nv_bfloat162*>(dst_bf16_base + half_warp * 32)[pair] = out2;
}

void* get_cached_cublas_ws(size_t* out_bytes = nullptr) {
    static void* g_ws = nullptr;
    static std::once_flag g_ws_once;
    constexpr size_t WS_BYTES = 32ULL * 1024 * 1024;
    std::call_once(g_ws_once, []() {
        NC_CUDA_CHECK(cudaMalloc(&g_ws, WS_BYTES));
    });
    if (out_bytes) *out_bytes = WS_BYTES;
    return g_ws;
}

// Persistent per-stream cached cuBLAS handles + 32 MiB workspaces (zero cublasSetStream() workspace resets!)
cublasHandle_t get_cached_cublas_handle(cudaStream_t stream) {
    struct Entry {
        cudaStream_t stream = nullptr;
        cublasHandle_t handle = nullptr;
        void* ws = nullptr;
    };
    static constexpr int MAX_HANDLES = 8;
    static Entry g_entries[MAX_HANDLES];
    static int g_count = 0;
    static std::mutex g_mu;

    // Lock-free fast path for already-registered streams (main_stream_ / moe_stream_)
    int n = g_count;
    for (int i = 0; i < n; ++i) {
        if (g_entries[i].stream == stream) {
            return g_entries[i].handle;
        }
    }

    std::lock_guard<std::mutex> lk(g_mu);
    for (int i = 0; i < g_count; ++i) {
        if (g_entries[i].stream == stream) {
            return g_entries[i].handle;
        }
    }
    if (g_count < MAX_HANDLES) {
        constexpr size_t WS_BYTES = 32ULL * 1024 * 1024;
        cublasHandle_t h = nullptr;
        void* ws = nullptr;
        NC_CUBLAS_CHECK(cublasCreate(&h));
        NC_CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
        NC_CUBLAS_CHECK(cublasSetStream(h, stream));
        NC_CUDA_CHECK(cudaMalloc(&ws, WS_BYTES));
        NC_CUBLAS_CHECK(cublasSetWorkspace(h, ws, WS_BYTES));
        g_entries[g_count] = Entry{stream, h, ws};
        g_count++;
        return h;
    }
    // Fallback if >8 distinct streams (e.g. unit tests)
    NC_CUBLAS_CHECK(cublasSetStream(g_entries[0].handle, stream));
    NC_CUBLAS_CHECK(cublasSetWorkspace(g_entries[0].handle, g_entries[0].ws, 32ULL * 1024 * 1024));
    return g_entries[0].handle;
}

// Round 3 Bet 1B: 128x4 cuBLASLt MXFP8 UE8M0 scale tiling + vectorized activation quantizer
__device__ __forceinline__ size_t mxfp8_lt_offset_dev(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

__global__ void pack_mxfp8_scales_lt_kernel_cutlass(
    const uint8_t* __restrict__ src_flat, // [N, K/32]
    uint8_t* __restrict__ dst_lt,
    int N, int K, int sf_rows)
{
    int G = K >> 5;
    int64_t total = static_cast<int64_t>(sf_rows) * G;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int r = static_cast<int>(idx / G);
    int g = static_cast<int>(idx - static_cast<int64_t>(r) * G);
    uint8_t val = (r < N) ? src_flat[static_cast<int64_t>(r) * G + g] : 0u;
    dst_lt[mxfp8_lt_offset_dev(r, g, K)] = val;
}

// Fast vectorized BF16 [M, K] -> E4M3 [M, K] + 128x4 tiled UE8M0 scales (zero-filling padded rows M..sf_rows-1!)
// 4 threads per 32-element MX block -> each thread loads 8 BF16 (uint4) and writes 8 E4M3 (uint2)!
__global__ void quantize_bf16_to_mxfp8_lt_kernel_cutlass(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int M, int K, int sf_rows)
{
    int G = K >> 5;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * G;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int sub = threadIdx.x & 3; // 0..3 (8 elements per thread)
    if (blk >= total_blks) return;

    int r = static_cast<int>(blk / G);
    int g = static_cast<int>(blk - static_cast<int64_t>(r) * G);

    if (r >= M) {
        if (sub == 0) {
            dst_scale_lt[mxfp8_lt_offset_dev(r, g, K)] = 0u;
        }
        return;
    }

    int64_t base = static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 32 + sub * 8;
    uint4 xv = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(x2[j]);
        vf[j * 2 + 0] = f2.x;
        vf[j * 2 + 1] = f2.y;
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t e8m0 = float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
    float inv_scale = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);

    uint8_t q8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float qf = fminf(fmaxf(vf[j] * inv_scale, -448.0f), 448.0f);
        __nv_fp8_e4m3 qv(qf);
        q8[j] = qv.__x;
    }
    uint2 packed;
    packed.x = static_cast<uint32_t>(q8[0]) | (static_cast<uint32_t>(q8[1]) << 8) |
               (static_cast<uint32_t>(q8[2]) << 16) | (static_cast<uint32_t>(q8[3]) << 24);
    packed.y = static_cast<uint32_t>(q8[4]) | (static_cast<uint32_t>(q8[5]) << 8) |
               (static_cast<uint32_t>(q8[6]) << 16) | (static_cast<uint32_t>(q8[7]) << 24);
    *reinterpret_cast<uint2*>(dst_fp8 + base) = packed;

    if (sub == 0) {
        dst_scale_lt[mxfp8_lt_offset_dev(r, g, K)] = e8m0;
    }
}

struct Mx8PlanKey {
    int M, N, K;
    bool accum;
    bool operator==(const Mx8PlanKey& o) const {
        return M == o.M && N == o.N && K == o.K && accum == o.accum;
    }
};
struct Mx8PlanKeyHash {
    size_t operator()(const Mx8PlanKey& k) const {
        size_t h = static_cast<size_t>(k.M) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 40503ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 12289ULL + (h << 6) + (h >> 2);
        h ^= k.accum ? 0x9e3779b9ULL : 0ULL;
        return h;
    }
};
struct Mx8CachedPlan {
    bool valid = false;
    bool tuned = false;
    int  num_cands = 0;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulAlgo_t cands[16]{};
    cublasLtMatmulDesc_t   desc   = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
};

struct Mx8BucketKey {
    int M_bucket, N, K;
    bool operator==(const Mx8BucketKey& o) const {
        return M_bucket == o.M_bucket && N == o.N && K == o.K;
    }
};
struct Mx8BucketKeyHash {
    size_t operator()(const Mx8BucketKey& k) const {
        size_t h = static_cast<size_t>(k.M_bucket) * 2654435761ULL;
        h ^= static_cast<size_t>(k.N) * 40503ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 12289ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static int mx8_m_bucket(int M) {
    if (M >= 12288) return 16384;
    if (M >= 6144)  return 8192;
    if (M >= 3072)  return 4096;
    if (M >= 1536)  return 2048;
    return 128;
}

static std::mutex g_mx8_plan_mu;
static std::unordered_map<Mx8BucketKey, cublasLtMatmulAlgo_t, Mx8BucketKeyHash> g_mx8_bucket_best;

Mx8CachedPlan* get_or_create_mx8_plan(cublasLtHandle_t lt, int M, int N, int K, bool accumulate_y) {
    static std::unordered_map<Mx8PlanKey, Mx8CachedPlan*, Mx8PlanKeyHash> g_cache;
    Mx8PlanKey key{M, N, K, accumulate_y};
    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto it = g_cache.find(key);
        if (it != g_cache.end()) return it->second;
    }

    auto* plan = new Mx8CachedPlan();
    if (lt == nullptr || M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || ((2 * N) % 16) != 0) {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }

    size_t ws_bytes = 0;
    void* ws = get_cached_cublas_ws(&ws_bytes);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr, d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup_all = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc) cublasLtMatmulDescDestroy(desc);
    };

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        cleanup_all();
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* dummy_sf = ws;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sf, sizeof(dummy_sf));

    if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_16BF,    N, M, N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup_all();
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        g_cache.emplace(key, plan);
        return plan;
    }
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

    // Round 5 v5.5: Check if an empirically-tuned winning algo already exists for this (M_bucket, N, K)!
    bool matched_bucket = false;
    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto bit = g_mx8_bucket_best.find(Mx8BucketKey{mx8_m_bucket(M), N, K});
        if (bit != g_mx8_bucket_best.end()) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(lt, desc, a_desc, b_desc, c_desc, d_desc, &bit->second, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
                plan->valid = true;
                plan->tuned = true;
                plan->algo  = bit->second;
                matched_bucket = true;
            }
        }
    }

    if (!matched_bucket) {
        cublasLtMatmulHeuristicResult_t results[16]{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, desc, a_desc, b_desc, c_desc, d_desc, pref, 16, results, &returned);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            bool picked_s1 = false;
            for (int i = 0; i < returned; ++i) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (results[i].state == CUBLAS_STATUS_SUCCESS &&
                    results[i].workspaceSize <= ws_bytes &&
                    cublasLtMatmulAlgoCheck(lt, desc, a_desc, b_desc, c_desc, d_desc, &results[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS &&
                    chk.workspaceSize <= ws_bytes) {
                    int splitk = 1, red = 0;
                    cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), nullptr);
                    cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), nullptr);
                    if (!plan->valid) {
                        plan->valid = true;
                        plan->algo  = results[i].algo;
                    }
                    if (splitk == 1 && red == 0) {
                        if (!picked_s1) {
                            plan->valid = true;
                            plan->algo  = results[i].algo;
                            picked_s1   = true;
                        }
                        if (plan->num_cands < 16) {
                            plan->cands[plan->num_cands++] = results[i].algo;
                        }
                    }
                }
            }
        }
    }

    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (plan->valid) {
        // Persist immutable descriptors on cached plan (eliminates 700 create/destroy calls per 4K prefill!)
        plan->desc   = desc;
        plan->a_desc = a_desc;
        plan->b_desc = b_desc;
        plan->c_desc = c_desc;
        plan->d_desc = d_desc;
    } else {
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (desc)   cublasLtMatmulDescDestroy(desc);
    }

    {
        std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
        auto res = g_cache.emplace(key, plan);
        if (!res.second) {
            if (plan->d_desc) cublasLtMatrixLayoutDestroy(plan->d_desc);
            if (plan->c_desc) cublasLtMatrixLayoutDestroy(plan->c_desc);
            if (plan->b_desc) cublasLtMatrixLayoutDestroy(plan->b_desc);
            if (plan->a_desc) cublasLtMatrixLayoutDestroy(plan->a_desc);
            if (plan->desc)   cublasLtMatmulDescDestroy(plan->desc);
            delete plan;
            return res.first->second;
        }
    }
    return plan;
}

// Fast Tensor Core BF16 GEMM: Y[M, N] (stride ldy) = X[M, K] @ W[N, K]^T
void run_cublas_bf16_gemm_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K,
    int ldy,
    bool accumulate_y,
    cudaStream_t stream)
{
    cublasHandle_t handle = get_cached_cublas_handle(stream);
    float alpha = 1.0f;
    float beta  = accumulate_y ? 1.0f : 0.0f;
    // Col-major: Y^T[N, M] = W^T[K, N]^T @ X^T[K, M]
    cublasStatus_t cb_st = cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, ldy,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cb_st != CUBLAS_STATUS_SUCCESS) {
        cudaError_t last_cu = cudaPeekAtLastError();
        std::fprintf(stderr,
                     "cuBLAS error %d at %s:%d | M=%d N=%d K=%d ldy=%d acc=%d X=%p W=%p Y=%p stream=%p last_cuda=%d(%s)\n",
                     static_cast<int>(cb_st), __FILE__, __LINE__,
                     M, N, K, ldy, accumulate_y ? 1 : 0,
                     static_cast<const void*>(X), static_cast<const void*>(W),
                     static_cast<const void*>(Y), static_cast<void*>(stream),
                     static_cast<int>(last_cu), cudaGetErrorString(last_cu));
        std::exit(EXIT_FAILURE);
    }
}

// Fast Tensor Core BF16 -> FP32 GEMM (used for MoE router gate during prefill!)
void run_cublas_bf16_to_f32_gemm_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    cublasHandle_t handle = get_cached_cublas_handle(stream);
    float alpha = 1.0f;
    float beta  = 0.0f;
    NC_CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

} // namespace

void launch_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* src_bf16,
    const float* opt_qscale_f32,
    uint8_t* dst_fp8,
    uint8_t* dst_ue8m0,
    int N, int K,
    cudaStream_t stream)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int warps_per_blk = 8;
    int grid = static_cast<int>((total_blocks + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_mxfp8_kernel_cutlass<<<grid, warps_per_blk * 32, 0, stream>>>(
        src_bf16, opt_qscale_f32, dst_fp8, dst_ue8m0, N, K);
}

void launch_quantize_bf16_to_mxfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_fp4_packed,
    uint8_t* dst_ue8m0,
    int N, int K,
    cudaStream_t stream)
{
    int64_t total_blocks = static_cast<int64_t>(N) * (K / 32);
    int warps_per_blk = 8;
    int grid = static_cast<int>((total_blocks + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_mxfp4_kernel_cutlass<<<grid, warps_per_blk * 32, 0, stream>>>(
        src_bf16, dst_fp4_packed, dst_ue8m0, N, K);
}

void launch_quantize_bf16_to_int4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_int4_packed,
    uint8_t* dst_meta_bf162,
    int N, int K, int group_size,
    cudaStream_t stream)
{
    auto* meta = reinterpret_cast<__nv_bfloat162*>(dst_meta_bf162);
    if (group_size == 16) {
        int64_t total_grps = static_cast<int64_t>(N) * (K / 16);
        int grps_per_blk = 16; // 256 threads / 16
        int grid = static_cast<int>((total_grps + grps_per_blk - 1) / grps_per_blk);
        quantize_bf16_to_int4_mse_kernel_cutlass<16><<<grid, 256, 0, stream>>>(
            src_bf16, dst_int4_packed, meta, N, K);
    } else {
        int64_t total_grps = static_cast<int64_t>(N) * (K / 32);
        int grps_per_blk = 8; // 256 threads / 32
        int grid = static_cast<int>((total_grps + grps_per_blk - 1) / grps_per_blk);
        quantize_bf16_to_int4_mse_kernel_cutlass<32><<<grid, 256, 0, stream>>>(
            src_bf16, dst_int4_packed, meta, N, K);
    }
}

void launch_dequant_int4_rows(
    const uint8_t* W_data,
    const uint8_t* W_meta_bf162,
    __nv_bfloat16* dst_bf16,
    int rows, int K, int group_size,
    cudaStream_t stream)
{
    int64_t total_pairs = static_cast<int64_t>(rows) * (K / 2);
    int grid = static_cast<int>((total_pairs + 255) / 256);
    const auto* meta = reinterpret_cast<const __nv_bfloat162*>(W_meta_bf162);
    if (group_size == 16) {
        dequant_int4_to_bf16_kernel_cutlass<16><<<grid, 256, 0, stream>>>(W_data, meta, dst_bf16, rows, K);
    } else {
        dequant_int4_to_bf16_kernel_cutlass<32><<<grid, 256, 0, stream>>>(W_data, meta, dst_bf16, rows, K);
    }
}

bool launch_certify_mxfp8_rebase(
    LinearWeight& W,
    cudaStream_t stream)
{
    W.mx8_rebase_ok = false;
    if (W.mode != WeightQuantMode::MXFP8 || !W.data || !W.scale || W.N <= 0 || W.K <= 0 || (W.K % 32) != 0) {
        return false;
    }
    int32_t* d_bad = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(int32_t), stream));
    int64_t n_data  = static_cast<int64_t>(W.N) * W.K;
    int64_t n_scale = static_cast<int64_t>(W.N) * (W.K / 32);
    certify_mxfp8_rebase_kernel_cutlass<<<256, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W.data), W.scale, n_data, n_scale, d_bad);
    int32_t h_bad = 1;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    NC_CUDA_CHECK(cudaFree(d_bad));
    W.mx8_rebase_ok = (h_bad == 0);
    return W.mx8_rebase_ok;
}

namespace {

inline bool env_dense_bf16_tc() {
    static const bool v = []() {
        const char* e = std::getenv("NC_DENSE_BF16_TC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool env_mxfp8_tc_v2() {
    static const bool v = []() {
        const char* e = std::getenv("NC_MXFP8_TC_V2");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool env_mxfp8_rebase() {
    static const bool v = []() {
        const char* e = std::getenv("NC_MXFP8_REBASE");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline int env_mxfp8_bn_override() {
    static const int v = []() {
        const char* e = std::getenv("NC_MXFP8_BN");
        return e ? std::atoi(e) : 0; // 0 = shape-adaptive
    }();
    return v;
}

template <bool ACCUM, bool F32_OUT>
void dispatch_bf16_tc(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    void* Y,
    int M, int N, int K,
    cudaStream_t stream)
{
    // Intra-CTA 4-warp Split-K (BN=8, 4 warps/CTA) saturates all 48 SMs for N <= 768
    // (w_decay_beta N=96, idx_wk N=132, gate_weight N=512, routed_down_proj N=768)!
    if (M <= 16) {
        if (N <= 768) {
            gemv_bf16_tc_smalln_kernel_cutlass<1, ACCUM, F32_OUT><<<(N + 7) / 8, 128, 0, stream>>>(X, W, Y, M, N, K);
        } else {
            gemv_bf16_tc_kernel_cutlass<1, 32, ACCUM, F32_OUT><<<(N + 31) / 32, 128, 0, stream>>>(X, W, Y, M, N, K);
        }
    } else {
        if (N <= 768) {
            gemv_bf16_tc_smalln_kernel_cutlass<2, ACCUM, F32_OUT><<<(N + 7) / 8, 128, 0, stream>>>(X, W, Y, M, N, K);
        } else {
            gemv_bf16_tc_kernel_cutlass<2, 32, ACCUM, F32_OUT><<<(N + 31) / 32, 128, 0, stream>>>(X, W, Y, M, N, K);
        }
    }
}

// Round 4: Lossless Stage B 7-bit E4M3 + 2-bit scale + 68x12b exception list (3168 B -> 2816 B/row = -11.11% DRAM!)
//   Tile-SoA [N/32][24] SbTileK128 (3584 B = 28x128B bursts, 100% coalesced!) + meta [N][128 B].
//   byte 25 == 255 marks raw fallback row (reads existing W.data / W.scale; 0 extra fallback buffer!).
struct alignas(128) SbTileK128 {
    uint4    lo4[32][4]; // 2048 B: bits [3:0]
    uint2    hi2[32][4]; // 1024 B: bits [5:4]
    uint32_t sgn[32][4]; //  512 B: bit 7 (sign)
};
static_assert(sizeof(SbTileK128) == 3584, "SbTileK128 must be 3584 B (28 x 128B)");

__device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}
__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}
__device__ __forceinline__ uint2 dec8_u8_sb(uint32_t lw, uint32_t hw, uint32_t sw, uint32_t bw) {
    uint32_t e_lo = ((lw & 0x0000000Fu)) | ((lw & 0x000000F0u) << 4) | ((lw & 0x00000F00u) << 8) | ((lw & 0x0000F000u) << 12);
    uint32_t e_hi = ((lw & 0x000F0000u) >> 16) | ((lw & 0x00F00000u) >> 12) | ((lw & 0x0F000000u) >> 8) | ((lw & 0xF0000000u) >> 4);
    uint32_t h_lo = ((hw & 0x0003u) << 4) | ((hw & 0x000Cu) << 10) | ((hw & 0x0030u) << 16) | ((hw & 0x00C0u) << 22);
    uint32_t h_hi = ((hw & 0x0300u) >> 4) | ((hw & 0x0C00u) << 2) | ((hw & 0x3000u) << 8) | ((hw & 0xC000u) << 14);
    uint32_t s_lo = (((sw & 0xFu) * 0x10204080u) & 0x80808080u);
    uint32_t s_hi = ((((sw >> 4) & 0xFu) * 0x10204080u) & 0x80808080u);
    uint32_t b_lo = ((((bw & 0xFu) * 0x10204080u) & 0x80808080u) >> 1);
    uint32_t b_hi = (((((bw >> 4) & 0xFu) * 0x10204080u) & 0x80808080u) >> 1);
    return make_uint2(e_lo | h_lo | s_lo | b_lo, e_hi | h_hi | s_hi | b_hi);
}
__device__ __forceinline__ void dec32_u8_sb(uint4 lo, uint2 hi, uint32_t sg, uint32_t b6m, uint4& o0, uint4& o1) {
    uint2 a = dec8_u8_sb(lo.x, hi.x & 0xFFFFu, sg & 0xFFu, b6m & 0xFFu);
    uint2 b = dec8_u8_sb(lo.y, hi.x >> 16, (sg >> 8) & 0xFFu, (b6m >> 8) & 0xFFu);
    uint2 c = dec8_u8_sb(lo.z, hi.y & 0xFFFFu, (sg >> 16) & 0xFFu, (b6m >> 16) & 0xFFu);
    uint2 d = dec8_u8_sb(lo.w, hi.y >> 16, sg >> 24, b6m >> 24);
    o0 = make_uint4(a.x, a.y, b.x, b.y);
    o1 = make_uint4(c.x, c.y, d.x, d.y);
}

static int g_mx8_sb_ovr = -1;
static int g_mx8_sb_ln_ovr = -1;
static int g_mx8_sb_sc4_ovr = -1;
static int g_mx8_sb_exc4_ovr = 0; // R9 (Astra #1): 0=legacy s_exc (default), 1=s_exc4[24][32][4]+s_sc4[24][32]
static int g_mx8_sb_m24_tc_ovr = -1;
static int g_lm_m5_tc_ovr = -1;
static int g_bf16_p12_up_ovr = -1;
static int g_dense_w2_sp_ovr = -1;
inline bool use_mx8_sb() {
    if (g_mx8_sb_ovr >= 0) return g_mx8_sb_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_mx8_sb_ln() {
    if (g_mx8_sb_ln_ovr >= 0) return g_mx8_sb_ln_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB_LN");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_mx8_sb_254() {
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB_254");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_mx8_sb_sc4() {
    if (g_mx8_sb_sc4_ovr >= 0) return g_mx8_sb_sc4_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB_SC4");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_mx8_sb_exc4() {
    if (g_mx8_sb_exc4_ovr != 0) return true;
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB_EXC4");
        return e ? (std::atoi(e) != 0) : false;
    }();
    return v;
}
inline bool use_mx8_sb_m24_tc() {
    if (g_mx8_sb_m24_tc_ovr >= 0) return g_mx8_sb_m24_tc_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MX8_SB_M24_TC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_lm_m5_tc() {
    if (g_lm_m5_tc_ovr >= 0) return g_lm_m5_tc_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_LM_M5_TC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
inline bool use_bf16_p12_up() {
    if (g_bf16_p12_up_ovr >= 0) return g_bf16_p12_up_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_BF16_P12_UP");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}
__device__ __forceinline__ uint32_t qg_dec_mx8_pair_lo(uint32_t p, uint32_t s_bf16x2) {
    return decode_mx8_pair_rebase(static_cast<uint16_t>(p & 0xFFFFu), s_bf16x2);
}
__device__ __forceinline__ uint32_t qg_dec_mx8_pair_hi(uint32_t p, uint32_t s_bf16x2) {
    return decode_mx8_pair_rebase(static_cast<uint16_t>(p >> 16), s_bf16x2);
}
__device__ __forceinline__ void qg_cp_async_cg_16(void* smem, const void* gmem, bool pred) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(gmem), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void qg_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void qg_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ uint2 dec8_u8_sb_fast(uint32_t lw, uint32_t hw16, uint32_t sw, uint32_t bw) {
    uint32_t h0 = hw16 & 0xFFu;
    h0 = (h0 | (h0 << 12)) & 0x000F000Fu;
    h0 = (h0 | (h0 << 6)) & 0x03030303u;
    uint32_t h1 = (hw16 >> 8) & 0xFFu;
    h1 = (h1 | (h1 << 12)) & 0x000F000Fu;
    h1 = (h1 | (h1 << 6)) & 0x03030303u;
    uint32_t s0 = ((sw & 0xFu) * 0x10204080u) & 0x80808080u;
    uint32_t s1 = (((sw >> 4) & 0xFu) * 0x10204080u) & 0x80808080u;
    uint32_t b0 = (((bw & 0xFu) * 0x10204080u) & 0x80808080u) >> 1;
    uint32_t b1 = ((((bw >> 4) & 0xFu) * 0x10204080u) & 0x80808080u) >> 1;
    return make_uint2((lw & 0x0F0F0F0Fu) | (h0 << 4) | s0 | b0, ((lw >> 4) & 0x0F0F0F0Fu) | (h1 << 4) | s1 | b1);
}
__device__ __forceinline__ void dec8_lane_to_mma_b(
    uint32_t lw, uint32_t hw16, uint32_t sw, uint32_t bw, uint32_t s_bf,
    uint32_t& b0l, uint32_t& b1l, uint32_t& b0h, uint32_t& b1h)
{
    uint2 p = dec8_u8_sb_fast(lw, hw16, sw, bw);
    b0l = qg_dec_mx8_pair_lo(p.x, s_bf);
    b1l = qg_dec_mx8_pair_hi(p.x, s_bf);
    b0h = qg_dec_mx8_pair_lo(p.y, s_bf);
    b1h = qg_dec_mx8_pair_hi(p.y, s_bf);
}
__device__ __forceinline__ __nv_bfloat16 qg_clamped_relu2_bf16(float d, float clamp_scale, float inv_clamp_scale) {
    float v = __bfloat162float(__float2bfloat16(d));
    float r = fmaxf(0.0f, clamp_scale * tanhf(v * inv_clamp_scale));
    return __float2bfloat16(r * r);
}
inline bool use_dense_w2_sp() {
    if (g_dense_w2_sp_ovr >= 0) return g_dense_w2_sp_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_DENSE_W2_SP");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

// GPU packer: raw MXFP8 [N, 3072] + [N, 96] -> SbTileK128 [N/32, 24] + meta [N, 128]
__global__ void build_mx8_sb3072_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    SbTileK128* __restrict__ W_tiles,
    uint8_t* __restrict__ W_meta,
    int N)
{
    constexpr int K = 3072, NB = 96, NTILES = 24, WARPS = 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS + warp;
    if (n >= N) return;

    __shared__ uint8_t  s_sc[WARPS][NB];
    __shared__ uint16_t s_ex[WARPS][72];
    __shared__ uint8_t  s_mb[WARPS][128];

    const uint8_t* wr = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* sr = W_scale + static_cast<int64_t>(n) * NB;
    uint8_t* mb_out = W_meta + static_cast<int64_t>(n) * 128;

    uint32_t mn = 255u, mx = 0u;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int bk = it * 32 + lane;
        uint8_t s = sr[bk];
        s_sc[warp][bk] = s;
        if (s < mn) mn = s;
        if (s > mx) mx = s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    bool span_ok = (mx - mn <= 3u);
    int tot_exc = 0;
    if (span_ok) {
        for (int it = 0; it < 3; ++it) {
            int bk = it * 32 + lane;
            const uint8_t* bp = wr + bk * 32;
            uint32_t bm = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                if ((bp[i] & 0x40u) == 0u) bm |= (1u << i);
            }
            int pc = __popc(bm);
            int inc = pc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += v;
            }
            int blk_base = tot_exc + (inc - pc);
            int it_tot = __shfl_sync(0xffffffffu, inc, 31);
            if (tot_exc + it_tot <= 68) {
                int dst = blk_base;
                while (bm != 0u) {
                    int bit = __ffs(bm) - 1;
                    bm &= bm - 1u;
                    s_ex[warp][dst++] = static_cast<uint16_t>(bk * 32 + bit);
                }
            }
            tot_exc += it_tot;
            if (tot_exc > 68) break;
        }
    }
    __syncwarp();
    if (!span_ok || tot_exc > 68) {
        s_mb[warp][lane * 4 + 0] = 0u;
        s_mb[warp][lane * 4 + 1] = 0u;
        s_mb[warp][lane * 4 + 2] = 0u;
        s_mb[warp][lane * 4 + 3] = 0u;
        __syncwarp();
        if (lane == 0) s_mb[warp][25] = 255u;
        __syncwarp();
        *reinterpret_cast<uint32_t*>(mb_out + lane * 4) = *reinterpret_cast<const uint32_t*>(&s_mb[warp][lane * 4]);
        return;
    }

    // Pack metadata
    s_mb[warp][lane * 4 + 0] = 0u;
    s_mb[warp][lane * 4 + 1] = 0u;
    s_mb[warp][lane * 4 + 2] = 0u;
    s_mb[warp][lane * 4 + 3] = 0u;
    __syncwarp();
    if (lane == 0) {
        s_mb[warp][0] = static_cast<uint8_t>(mn);
        s_mb[warp][25] = static_cast<uint8_t>(tot_exc);
    }
    if (lane < 24) {
        int b0 = lane * 4;
        uint8_t p = static_cast<uint8_t>(
            ((s_sc[warp][b0 + 0] - mn) << 0) | ((s_sc[warp][b0 + 1] - mn) << 2) |
            ((s_sc[warp][b0 + 2] - mn) << 4) | ((s_sc[warp][b0 + 3] - mn) << 6));
        s_mb[warp][1 + lane] = p;
    }
    __syncwarp();
    int n_pairs = (tot_exc + 1) >> 1;
    for (int pi = lane; pi < n_pairs; pi += 32) {
        uint32_t p0 = s_ex[warp][pi * 2];
        uint32_t p1 = (pi * 2 + 1 < tot_exc) ? s_ex[warp][pi * 2 + 1] : 0u;
        int bo = 26 + pi * 3;
        s_mb[warp][bo + 0] = static_cast<uint8_t>(p0 & 0xFFu);
        s_mb[warp][bo + 1] = static_cast<uint8_t>(((p0 >> 8) & 0xFu) | ((p1 & 0xFu) << 4));
        s_mb[warp][bo + 2] = static_cast<uint8_t>((p1 >> 4) & 0xFFu);
    }
    __syncwarp();
    *reinterpret_cast<uint32_t*>(mb_out + lane * 4) = *reinterpret_cast<const uint32_t*>(&s_mb[warp][lane * 4]);

    // Pack lo4/hi2/sgn into SbTileK128
    int n_tile = n >> 5;
    int r_loc  = n & 31;
    SbTileK128* tbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    for (int it = 0; it < 3; ++it) {
        int bk = it * 32 + lane;
        const uint8_t* bp = wr + bk * 32;
        uint8_t lo16[16], hi8[8];
        uint32_t sg = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) lo16[i] = static_cast<uint8_t>((bp[2 * i] & 0xFu) | ((bp[2 * i + 1] & 0xFu) << 4));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            hi8[i] = static_cast<uint8_t>(
                (((bp[4 * i + 0] >> 4) & 3u) << 0) | (((bp[4 * i + 1] >> 4) & 3u) << 2) |
                (((bp[4 * i + 2] >> 4) & 3u) << 4) | (((bp[4 * i + 3] >> 4) & 3u) << 6));
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) sg |= static_cast<uint32_t>((bp[i] >> 7) & 1u) << i;
        SbTileK128& tb = tbase[bk >> 2];
        int sub = bk & 3;
        tb.lo4[r_loc][sub] = *reinterpret_cast<const uint4*>(lo16);
        tb.hi2[r_loc][sub] = *reinterpret_cast<const uint2*>(hi8);
        tb.sgn[r_loc][sub] = sg;
    }
}

// GPU transpose: raw dense_w2 [N, K] + [N, K/32] -> [K/32, 32, N] + [K/32, N]
__global__ void build_mx8_kmajor_w2_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    uint8_t* __restrict__ W_kmaj,
    uint8_t* __restrict__ S_kmaj,
    int N, int K)
{
    int bk = blockIdx.x;
    int n  = blockIdx.y * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int nb = K >> 5;
    S_kmaj[static_cast<int64_t>(bk) * N + n] = W_scale[static_cast<int64_t>(n) * nb + bk];
    const uint8_t* src = W_data + static_cast<int64_t>(n) * K + bk * 32;
    uint8_t* dst = W_kmaj + static_cast<int64_t>(bk) * 32 * N + n;
    #pragma unroll
    for (int ki = 0; ki < 32; ++ki) dst[static_cast<int64_t>(ki) * N] = src[ki];
}

// Round 6+7: Lane-native SbTileK128 packer (row-local permutation, 0 extra VRAM, preserves slice_linear_rows).
// Exception bitmap bit position = bk*32 + ((t<<3)|(p<<1)|s) so consumer thread t reads 1 bitfield directly!
// Round 7 (allow_254): rows with scale span > 3 AND n_exc <= 68 still pack weights and set mb[25]=254,
// storing n_exc in mb[0] (free because scales come from W_scale_fb) — zero collision with mb[127] at n_exc=67..68!
__global__ void build_mx8_sb3072_ln_kernel_cutlass(
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    SbTileK128* __restrict__ W_tiles,
    uint8_t* __restrict__ W_meta,
    int N,
    bool allow_254 = true)
{
    constexpr int K = 3072, NB = 96, NTILES = 24, WARPS = 4;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS + warp;
    if (n >= N) return;

    __shared__ uint8_t  s_sc[WARPS][NB];
    __shared__ uint16_t s_ex[WARPS][72];
    __shared__ uint8_t  s_mb[WARPS][128];

    const uint8_t* wr = W_data + static_cast<int64_t>(n) * K;
    const uint8_t* sr = W_scale + static_cast<int64_t>(n) * NB;
    uint8_t* mb_out = W_meta + static_cast<int64_t>(n) * 128;

    uint32_t mn = 255u, mx = 0u;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int bk = it * 32 + lane;
        uint8_t s = sr[bk];
        s_sc[warp][bk] = s;
        mn = min(mn, static_cast<uint32_t>(s));
        mx = max(mx, static_cast<uint32_t>(s));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, off));
        mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    bool span_ok = (mx - mn <= 3u);
    bool do_pack = allow_254 ? true : span_ok;
    int tot = 0;
    if (do_pack) {
        for (int it = 0; it < 3; ++it) {
            int bk = it * 32 + lane;
            const uint8_t* bp = wr + bk * 32;
            uint32_t bm = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                if ((bp[i] & 0x40u) == 0u) bm |= (1u << i);
            }
            int pc = __popc(bm), inc = pc;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += v;
            }
            int base = tot + (inc - pc);
            int it_tot = __shfl_sync(0xffffffffu, inc, 31);
            if (tot + it_tot <= 68) {
                int d = base;
                while (bm) {
                    int bit = __ffs(bm) - 1;
                    bm &= bm - 1u;
                    int p = bit >> 3, t = (bit >> 1) & 3, s = bit & 1;
                    s_ex[warp][d++] = static_cast<uint16_t>(bk * 32 + ((t << 3) | (p << 1) | s));
                }
            }
            tot += it_tot;
            if (tot > 68) break;
        }
    }
    __syncwarp();
    s_mb[warp][lane * 4 + 0] = 0u;
    s_mb[warp][lane * 4 + 1] = 0u;
    s_mb[warp][lane * 4 + 2] = 0u;
    s_mb[warp][lane * 4 + 3] = 0u;
    __syncwarp();
    if (!do_pack || tot > 68) {
        if (lane == 0) s_mb[warp][25] = 255u;
        __syncwarp();
        *reinterpret_cast<uint32_t*>(mb_out + lane * 4) = *reinterpret_cast<const uint32_t*>(&s_mb[warp][lane * 4]);
        return;
    }
    if (lane == 0) {
        s_mb[warp][0]  = span_ok ? static_cast<uint8_t>(mn)  : static_cast<uint8_t>(tot);
        s_mb[warp][25] = span_ok ? static_cast<uint8_t>(tot) : 254u;
    }
    if (span_ok && lane < 24) {
        int b0 = lane * 4;
        s_mb[warp][1 + lane] = static_cast<uint8_t>(
            ((s_sc[warp][b0 + 0] - mn) << 0) | ((s_sc[warp][b0 + 1] - mn) << 2) |
            ((s_sc[warp][b0 + 2] - mn) << 4) | ((s_sc[warp][b0 + 3] - mn) << 6));
    }
    __syncwarp();
    int np = (tot + 1) >> 1;
    for (int pi = lane; pi < np; pi += 32) {
        uint32_t p0 = s_ex[warp][pi * 2];
        uint32_t p1 = (pi * 2 + 1 < tot) ? s_ex[warp][pi * 2 + 1] : 0u;
        int bo = 26 + pi * 3;
        s_mb[warp][bo + 0] = static_cast<uint8_t>(p0 & 0xFFu);
        s_mb[warp][bo + 1] = static_cast<uint8_t>(((p0 >> 8) & 0xFu) | ((p1 & 0xFu) << 4));
        s_mb[warp][bo + 2] = static_cast<uint8_t>((p1 >> 4) & 0xFFu);
    }
    __syncwarp();
    *reinterpret_cast<uint32_t*>(mb_out + lane * 4) = *reinterpret_cast<const uint32_t*>(&s_mb[warp][lane * 4]);

    int nt = n >> 5, rl = n & 31;
    SbTileK128* tb0 = W_tiles + static_cast<size_t>(nt) * NTILES;
    for (int ti = 0; ti < NTILES; ++ti) {
        if (lane < 16) {
            int b = lane & 3, t = lane >> 2;
            const uint8_t* bp = wr + (ti * 4 + b) * 32;
            uint8_t v[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) { v[p * 2] = bp[p * 8 + 2 * t]; v[p * 2 + 1] = bp[p * 8 + 2 * t + 1]; }
            uint32_t lw = 0u, hw = 0u, sg = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                lw |= static_cast<uint32_t>(v[i] & 0xFu) << (i * 8);
                lw |= static_cast<uint32_t>(v[i + 4] & 0xFu) << (i * 8 + 4);
                hw |= static_cast<uint32_t>((v[i] >> 4) & 3u) << (i * 2);
                hw |= static_cast<uint32_t>((v[i + 4] >> 4) & 3u) << (i * 2 + 8);
                sg |= static_cast<uint32_t>((v[i] >> 7) & 1u) << i;
                sg |= static_cast<uint32_t>((v[i + 4] >> 7) & 1u) << (i + 4);
            }
            SbTileK128& tb = tb0[ti];
            reinterpret_cast<uint32_t*>(&tb.lo4[rl][t])[b] = lw;
            reinterpret_cast<uint16_t*>(&tb.hi2[rl][t])[b] = static_cast<uint16_t>(hw);
            reinterpret_cast<uint8_t*>(&tb.sgn[rl][t])[b]  = static_cast<uint8_t>(sg);
        }
    }
}

// Round 6: Scalar GEMV for lane-native SbTileK128 (used at M=1, M=2..4 fallback, M=5 F32 fallback, optional FUSE_RELU2).
template <int MAX_M, bool ACCUM, bool F32_OUT, int TPB = 2, bool FUSE_RELU2 = false>
__global__ void gemv_mxfp8_sb_ln_sc_k(
    const __nv_bfloat16* __restrict__ X,
    const SbTileK128* __restrict__ W_tiles,
    const uint8_t* __restrict__ W_meta,
    const uint8_t* __restrict__ W_data_fb,
    const uint8_t* __restrict__ W_scale_fb,
    void* __restrict__ Y_ptr,
    int M, int N,
    float clamp_scale = 16.0f, float inv_clamp_scale = 1.0f / 16.0f)
{
    constexpr int K = 3072, NB = 96, NTILES = 24, BN = 32, THREADS = 128;
    const int tid = threadIdx.x, r = tid >> 2, sub = tid & 3;
    const int n_tile = blockIdx.x, n_abs = n_tile * BN + r;
    if (n_abs >= N) return;

    __shared__ uint32_t s_meta[BN][32];
    __shared__ uint32_t s_exc[BN][NB];
    __shared__ __nv_bfloat16 s_X[2][MAX_M][TPB * 128];

    const uint8_t* tm = W_meta + static_cast<size_t>(n_tile) * 32 * 128;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        reinterpret_cast<uint32_t*>(s_meta)[idx] = ld_cs_u32(tm + idx * 4);
    }
    #pragma unroll
    for (int i = tid; i < BN * NB; i += THREADS) reinterpret_cast<uint32_t*>(s_exc)[i] = 0u;
    __syncthreads();

    const uint8_t* mb = reinterpret_cast<const uint8_t*>(s_meta[r]);
    const uint8_t tag = mb[25];
    const bool is_fb = (tag == 255u);
    const bool is_raw_sc = (tag == 254u);
    const uint8_t n_exc = is_raw_sc ? mb[0] : tag;
    if (!is_fb) {
        int np = (n_exc + 1) >> 1;
        for (int pi = sub; pi < np; pi += 4) {
            int bo = 26 + pi * 3;
            uint32_t b0 = mb[bo], b1 = mb[bo + 1], b2 = mb[bo + 2];
            uint32_t p0 = b0 | ((b1 & 0xFu) << 8);
            atomicOr(&s_exc[r][p0 >> 5], 1u << (p0 & 31));
            if (pi * 2 + 1 < n_exc) {
                uint32_t p1 = (b1 >> 4) | (b2 << 4);
                atomicOr(&s_exc[r][p1 >> 5], 1u << (p1 & 31));
            }
        }
    }
    constexpr int X_U4 = MAX_M * TPB * 16;
    for (int i = tid; i < X_U4; i += THREADS) {
        int m = i / (TPB * 16), k8 = i % (TPB * 16);
        if (m < M) {
            *reinterpret_cast<uint4*>(&s_X[0][m][k8 * 8]) =
                ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + k8);
        }
    }
    __syncthreads();

    const uint32_t sc_base = mb[0];
    const SbTileK128* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    auto ld_w = [&](int ti, uint4& lo, uint2& hi, uint32_t& sg, uint4& fb0, uint4& fb1) {
        if (!is_fb) {
            const SbTileK128& tb = wbase[ti];
            lo = ld_cs_u4(&tb.lo4[r][sub]);
            hi = ld_cs_u2(&tb.hi2[r][sub]);
            sg = ld_cs_u32(&tb.sgn[r][sub]);
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(
                W_data_fb + static_cast<int64_t>(n_abs) * K + (ti * 4 + sub) * 32);
            fb0 = ld_cs_u4(wp);
            fb1 = ld_cs_u4(wp + 1);
        }
    };

    uint4 lo, fb0, fb1; uint2 hi; uint32_t sg;
    ld_w(0, lo, hi, sg, fb0, fb1);
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = (ti / TPB) & 1, lt = ti % TPB, nxt = cur ^ 1;
        uint4 nlo, nfb0, nfb1; uint2 nhi; uint32_t nsg;
        if (ti + 1 < NTILES) ld_w(ti + 1, nlo, nhi, nsg, nfb0, nfb1);
        if (lt == 0 && ti + TPB < NTILES) {
            for (int i = tid; i < X_U4; i += THREADS) {
                int m = i / (TPB * 16), k8 = i % (TPB * 16);
                if (m < M) {
                    *reinterpret_cast<uint4*>(&s_X[nxt][m][k8 * 8]) =
                        ld_ca_u4(reinterpret_cast<const uint4*>(
                            X + static_cast<int64_t>(m) * K + (ti + TPB) * 128) + k8);
                }
            }
        }
        uint32_t sc_pk = (!is_fb && !is_raw_sc) ? static_cast<uint32_t>(mb[1 + ti]) : 0u;
        const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint32_t hw[4] = {hi.x & 0xFFFFu, hi.x >> 16, hi.y & 0xFFFFu, hi.y >> 16};
        if (!is_fb) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int bk = ti * 4 + b;
                uint32_t b6 = (~s_exc[r][bk] >> (sub * 8)) & 0xFFu;
                uint2 p = dec8_u8_sb_fast(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6);
                uint8_t e8 = is_raw_sc ? ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk)
                                       : static_cast<uint8_t>(sc_base + ((sc_pk >> (b * 2)) & 3u));
                float sc = ue8m0_to_float(e8);
                float2 wf0 = decode_fp8x2_hw(static_cast<uint16_t>(p.x & 0xFFFFu));
                float2 wf1 = decode_fp8x2_hw(static_cast<uint16_t>(p.x >> 16));
                float2 wf2 = decode_fp8x2_hw(static_cast<uint16_t>(p.y & 0xFFFFu));
                float2 wf3 = decode_fp8x2_hw(static_cast<uint16_t>(p.y >> 16));
                int kbase = (lt * 4 + b) * 32 + 2 * sub;
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const __nv_bfloat16* xm = &s_X[cur][m][kbase];
                        float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm +  0));
                        float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm +  8));
                        float2 xf2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + 16));
                        float2 xf3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xm + 24));
                        float bs = 0.0f;
                        bs = fmaf(wf0.x, xf0.x, bs); bs = fmaf(wf0.y, xf0.y, bs);
                        bs = fmaf(wf1.x, xf1.x, bs); bs = fmaf(wf1.y, xf1.y, bs);
                        bs = fmaf(wf2.x, xf2.x, bs); bs = fmaf(wf2.y, xf2.y, bs);
                        bs = fmaf(wf3.x, xf3.x, bs); bs = fmaf(wf3.y, xf3.y, bs);
                        acc[m] = fmaf(bs, sc, acc[m]);
                    }
                }
            }
        } else {
            int bk = ti * 4 + sub;
            float sc = ue8m0_to_float(ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk));
            const uint32_t ww[8] = {fb0.x, fb0.y, fb0.z, fb0.w, fb1.x, fb1.y, fb1.z, fb1.w};
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float bs = 0.0f;
                    const uint4* xp = reinterpret_cast<const uint4*>(&s_X[cur][m][(lt * 4 + sub) * 32]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv = xp[c];
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                        uint32_t w0 = ww[c * 2], w1 = ww[c * 2 + 1];
                        float2 wf0 = decode_fp8x2_hw(static_cast<uint16_t>(w0 & 0xFFFFu));
                        float2 wf1 = decode_fp8x2_hw(static_cast<uint16_t>(w0 >> 16));
                        float2 wf2 = decode_fp8x2_hw(static_cast<uint16_t>(w1 & 0xFFFFu));
                        float2 wf3 = decode_fp8x2_hw(static_cast<uint16_t>(w1 >> 16));
                        float2 xf0 = __bfloat1622float2(x2[0]); float2 xf1 = __bfloat1622float2(x2[1]);
                        float2 xf2 = __bfloat1622float2(x2[2]); float2 xf3 = __bfloat1622float2(x2[3]);
                        bs = fmaf(wf0.x, xf0.x, bs); bs = fmaf(wf0.y, xf0.y, bs);
                        bs = fmaf(wf1.x, xf1.x, bs); bs = fmaf(wf1.y, xf1.y, bs);
                        bs = fmaf(wf2.x, xf2.x, bs); bs = fmaf(wf2.y, xf2.y, bs);
                        bs = fmaf(wf3.x, xf3.x, bs); bs = fmaf(wf3.y, xf3.y, bs);
                    }
                    acc[m] = fmaf(bs, sc, acc[m]);
                }
            }
        }
        if (ti + 1 < NTILES) {
            lo = nlo; hi = nhi; sg = nsg; fb0 = nfb0; fb1 = nfb1;
            if (lt == TPB - 1) __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = acc[m];
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (sub == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n_abs] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n_abs]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (FUSE_RELU2) {
                        Y[static_cast<int64_t>(m) * N + n_abs] = qg_clamped_relu2_bf16(sum, clamp_scale, inv_clamp_scale);
                    } else if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n_abs]);
                        Y[static_cast<int64_t>(m) * N + n_abs] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n_abs] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// Round 6+7: Lane-native SbTileK128 TC v2 kernel (NO s_W, s_meta aliased inside s_A, cp.async).
// UNIFORM_SC4=true (Round 7): s_sc[32][96] expanded in prologue (handles mb[25]=254 scale-overflow rows
// with 0 raw-weight fallback!) + uint32_t sc4 load + CTA-uniform !any_fb branchless K-loop!
// M_CAP=4 -> 19,492 B (5 CTAs/SM) | M_CAP=16 -> 24,100 B (4 CTAs/SM) | M_CAP=32 -> 32,804 B (3 CTAs/SM), 0 spills!
// Exact 0 bit_diffs vs legacy TC v2 (and with FUSE_RELU2=true: exact 0 bit_diffs vs unfused TC + clamped_relu2!).
template <int M_TILES, bool F32_OUT, int M_CAP = M_TILES * 16, int MIN_BLK = 4, bool FUSE_RELU2 = false, bool UNIFORM_SC4 = true, bool EXC4 = false>
__global__ __launch_bounds__(128, MIN_BLK) void gemv_mxfp8_tc_v2_sb_ln_k(
    const __nv_bfloat16* __restrict__ X,
    const SbTileK128* __restrict__ W_tiles,
    const uint8_t* __restrict__ W_meta,
    const uint8_t* __restrict__ W_data_fb,
    const uint8_t* __restrict__ W_scale_fb,
    void* __restrict__ Y_ptr,
    int M, int N,
    float clamp_scale = 16.0f, float inv_clamp_scale = 1.0f / 16.0f)
{
    constexpr int K = 3072, NB = 96, BN = 32, NTILES = 24, THREADS = 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tile = blockIdx.x, n_base = n_tile * BN;
    if (n_base >= N) return;

    __shared__ union {
        __nv_bfloat16 s_A[2][M_CAP][136];
        uint32_t      s_meta[BN][32];
    } smem;
    __shared__ uint32_t s_exc[EXC4 ? NTILES : BN][EXC4 ? BN : NB][EXC4 ? 4 : 1];
    __shared__ uint8_t  s_sc[(UNIFORM_SC4 && EXC4) ? NTILES : BN][(UNIFORM_SC4 && EXC4) ? (BN * 4) : (UNIFORM_SC4 ? 96 : 24)];
    __shared__ uint8_t  s_base[BN];
    __shared__ uint8_t  s_fb[BN];
    __shared__ uint32_t s_any_fb;

    const uint8_t* tm = W_meta + static_cast<size_t>(n_tile) * 32 * 128;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        reinterpret_cast<uint32_t*>(smem.s_meta)[idx] = ld_cs_u32(tm + idx * 4);
    }
    constexpr uint32_t EXC_INIT = EXC4 ? 0xFFFFFFFFu : 0u;
    #pragma unroll
    for (int i = tid; i < BN * NB; i += THREADS) reinterpret_cast<uint32_t*>(s_exc)[i] = EXC_INIT;
    if (tid == 0) s_any_fb = 0u;
    __syncthreads();

    {
        int r = tid >> 2, sub = tid & 3;
        const uint8_t* mb = reinterpret_cast<const uint8_t*>(smem.s_meta[r]);
        uint8_t tag = mb[25];
        if (sub == 0) {
            s_base[r] = mb[0];
            s_fb[r] = (tag == 255u) ? 1u : ((tag == 254u && !UNIFORM_SC4) ? 2u : 0u);
            if constexpr (UNIFORM_SC4) {
                if (tag == 255u) atomicOr(&s_any_fb, 1u);
            }
        }
        if constexpr (UNIFORM_SC4) {
            if (tag == 254u) {
                if constexpr (EXC4) {
                    for (int ti = sub; ti < 24; ti += 4) {
                        const uint8_t* sp = W_scale_fb + static_cast<int64_t>(n_base + r) * NB + ti * 4;
                        uint32_t v = static_cast<uint32_t>(ld_cs_u8(sp + 0)) |
                                     (static_cast<uint32_t>(ld_cs_u8(sp + 1)) << 8) |
                                     (static_cast<uint32_t>(ld_cs_u8(sp + 2)) << 16) |
                                     (static_cast<uint32_t>(ld_cs_u8(sp + 3)) << 24);
                        reinterpret_cast<uint32_t*>(s_sc[ti])[r] = v;
                    }
                } else {
                    for (int bk = sub; bk < 96; bk += 4)
                        s_sc[r][bk] = ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_base + r) * NB + bk);
                }
            } else if (tag != 255u) {
                uint32_t bs = mb[0];
                for (int ti = sub; ti < 24; ti += 4) {
                    uint32_t pk = mb[1 + ti];
                    uint32_t b0 = bs + ((pk >> 0) & 3u), b1 = bs + ((pk >> 2) & 3u);
                    uint32_t b2 = bs + ((pk >> 4) & 3u), b3 = bs + ((pk >> 6) & 3u);
                    if constexpr (EXC4) {
                        reinterpret_cast<uint32_t*>(s_sc[ti])[r] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    } else {
                        s_sc[r][ti * 4 + 0] = static_cast<uint8_t>(b0);
                        s_sc[r][ti * 4 + 1] = static_cast<uint8_t>(b1);
                        s_sc[r][ti * 4 + 2] = static_cast<uint8_t>(b2);
                        s_sc[r][ti * 4 + 3] = static_cast<uint8_t>(b3);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int ci = sub; ci < 24; ci += 4) s_sc[r][ci] = mb[1 + ci];
        }
        if (tag != 255u) {
            uint8_t n_exc = (tag == 254u) ? mb[0] : tag;
            int np = (n_exc + 1) >> 1;
            auto put_exc = [&](uint32_t p) {
                if constexpr (EXC4) {
                    uint32_t ti = p >> 7, b = (p >> 5) & 3u, tx = (p >> 3) & 3u, bit = (b << 3) | (p & 7u);
                    atomicAnd(&s_exc[ti][r][tx], ~(1u << bit));
                } else {
                    atomicOr(&s_exc[r][p >> 5][0], 1u << (p & 31));
                }
            };
            for (int pi = sub; pi < np; pi += 4) {
                int bo = 26 + pi * 3;
                uint32_t b0 = mb[bo], b1 = mb[bo + 1], b2 = mb[bo + 2];
                put_exc(b0 | ((b1 & 0xFu) << 8));
                if (pi * 2 + 1 < n_exc) put_exc((b1 >> 4) | (b2 << 4));
            }
        }
    }
    __syncthreads();

    const SbTileK128* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    const int n_loc = warp * 8 + g, n_abs = n_base + n_loc;
    const uint8_t fb_flag = s_fb[n_loc];
    const bool n_fb = (fb_flag == 1u);
    const bool n_raw_sc = (!UNIFORM_SC4) && (fb_flag == 2u);
    const bool any_fb = (s_any_fb != 0u);
    const uint32_t n_sc_base = s_base[n_loc];
    constexpr int A_U4_TOT = M_CAP * 16, A_PER_T = (A_U4_TOT + THREADS - 1) / THREADS;

    auto issue_a = [&](int buf, int k0) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                int r = idx >> 4, c = idx & 15;
                bool pred = (r < M);
                qg_cp_async_cg_16(&smem.s_A[buf][r][c * 8],
                    pred ? static_cast<const void*>(X + static_cast<int64_t>(r) * K + k0 + c * 8) : static_cast<const void*>(X),
                    pred);
            }
        }
        qg_cp_async_commit();
    };
    auto load_w = [&](int ti, uint4& lo, uint2& hi, uint32_t& sg) {
        if (!n_fb) {
            const SbTileK128& tb = wbase[ti];
            lo = ld_cs_u4(&tb.lo4[n_loc][t]);
            hi = ld_cs_u2(&tb.hi2[n_loc][t]);
            sg = ld_cs_u32(&tb.sgn[n_loc][t]);
        } else { lo = make_uint4(0u, 0u, 0u, 0u); hi = make_uint2(0u, 0u); sg = 0u; }
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    auto do_mma = [&](int cur, int kb, uint32_t b0l, uint32_t b1l, uint32_t b0h, uint32_t b1h) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int mb = mt * 16;
            uint32_t a0l = (mb + g     < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g    ][kb + 2 * t     ]) : 0u;
            uint32_t a1l = (mb + g + 8 < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t     ]) : 0u;
            uint32_t a2l = (mb + g     < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g    ][kb + 2 * t +  8]) : 0u;
            uint32_t a3l = (mb + g + 8 < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t +  8]) : 0u;
            mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0l, a1l, a2l, a3l, b0l, b1l);
            uint32_t a0h = (mb + g     < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g    ][kb + 2 * t + 16]) : 0u;
            uint32_t a1h = (mb + g + 8 < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t + 16]) : 0u;
            uint32_t a2h = (mb + g     < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g    ][kb + 2 * t + 24]) : 0u;
            uint32_t a3h = (mb + g + 8 < M_CAP) ? *reinterpret_cast<const uint32_t*>(&smem.s_A[cur][mb + g + 8][kb + 2 * t + 24]) : 0u;
            mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0h, a1h, a2h, a3h, b0h, b1h);
        }
    };

    uint4 lo, nlo; uint2 hi, nhi; uint32_t sg, nsg;
    load_w(0, lo, hi, sg);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    issue_a(0, 0);
    qg_cp_async_wait<0>();
    __syncthreads();

    if constexpr (UNIFORM_SC4) {
        if (!any_fb) {
            for (int ti = 0; ti < NTILES; ++ti) {
                int cur = ti & 1, nxt = cur ^ 1, bk0 = ti * 4;
                if (ti + 1 < NTILES) { issue_a(nxt, (ti + 1) * 128); load_w(ti + 1, nlo, nhi, nsg); }
                const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
                const uint32_t hw[4] = {hi.x & 0xFFFFu, hi.x >> 16, hi.y & 0xFFFFu, hi.y >> 16};
                uint32_t sc4 = EXC4 ? reinterpret_cast<const uint32_t*>(s_sc[ti])[n_loc]
                                    : *reinterpret_cast<const uint32_t*>(&s_sc[n_loc][bk0]);
                uint32_t exc4 = EXC4 ? s_exc[ti][n_loc][t] : 0u;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t s_bf = ue8m0_to_bf162_rebased(static_cast<uint8_t>((sc4 >> (b * 8)) & 0xFFu));
                    uint32_t b6 = EXC4 ? ((exc4 >> (b * 8)) & 0xFFu) : ((~s_exc[n_loc][bk0 + b][0] >> (t * 8)) & 0xFFu);
                    uint32_t b0l, b1l, b0h, b1h;
                    dec8_lane_to_mma_b(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6, s_bf, b0l, b1l, b0h, b1h);
                    do_mma(cur, b * 32, b0l, b1l, b0h, b1h);
                }
                if (ti + 1 < NTILES) { lo = nlo; hi = nhi; sg = nsg; qg_cp_async_wait<0>(); __syncthreads(); }
            }
        } else {
            for (int ti = 0; ti < NTILES; ++ti) {
                int cur = ti & 1, nxt = cur ^ 1, bk0 = ti * 4;
                if (ti + 1 < NTILES) { issue_a(nxt, (ti + 1) * 128); load_w(ti + 1, nlo, nhi, nsg); }
                const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
                const uint32_t hw[4] = {hi.x & 0xFFFFu, hi.x >> 16, hi.y & 0xFFFFu, hi.y >> 16};
                uint32_t sc4 = (EXC4 && !n_fb) ? reinterpret_cast<const uint32_t*>(s_sc[ti])[n_loc] : 0u;
                uint32_t exc4 = (EXC4 && !n_fb) ? s_exc[ti][n_loc][t] : 0u;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint8_t e8 = (!n_fb)
                        ? (EXC4 ? static_cast<uint8_t>((sc4 >> (b * 8)) & 0xFFu) : s_sc[n_loc][bk0 + b])
                        : ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk0 + b);
                    uint32_t s_bf = ue8m0_to_bf162_rebased(e8);
                    uint32_t b0l, b1l, b0h, b1h;
                    if (!n_fb) {
                        uint32_t b6 = EXC4 ? ((exc4 >> (b * 8)) & 0xFFu) : ((~s_exc[n_loc][bk0 + b][0] >> (t * 8)) & 0xFFu);
                        dec8_lane_to_mma_b(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6, s_bf, b0l, b1l, b0h, b1h);
                    } else {
                        const uint8_t* rawp = W_data_fb + static_cast<int64_t>(n_abs) * K + (bk0 + b) * 32;
                        b0l = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t     ), s_bf);
                        b1l = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t +  8), s_bf);
                        b0h = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t + 16), s_bf);
                        b1h = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t + 24), s_bf);
                    }
                    do_mma(cur, b * 32, b0l, b1l, b0h, b1h);
                }
                if (ti + 1 < NTILES) { lo = nlo; hi = nhi; sg = nsg; qg_cp_async_wait<0>(); __syncthreads(); }
            }
        }
    } else {
        for (int ti = 0; ti < NTILES; ++ti) {
            int cur = ti & 1, nxt = cur ^ 1, bk0 = ti * 4;
            if (ti + 1 < NTILES) { issue_a(nxt, (ti + 1) * 128); load_w(ti + 1, nlo, nhi, nsg); }
            uint32_t sc_pk = (!n_fb && !n_raw_sc) ? static_cast<uint32_t>(s_sc[n_loc][ti]) : 0u;
            const uint32_t lw[4] = {lo.x, lo.y, lo.z, lo.w};
            const uint32_t hw[4] = {hi.x & 0xFFFFu, hi.x >> 16, hi.y & 0xFFFFu, hi.y >> 16};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint8_t e8 = (!n_fb && !n_raw_sc)
                    ? static_cast<uint8_t>(n_sc_base + ((sc_pk >> (b * 2)) & 3u))
                    : ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk0 + b);
                uint32_t s_bf = ue8m0_to_bf162_rebased(e8);
                uint32_t b0l, b1l, b0h, b1h;
                if (!n_fb) {
                    uint32_t b6 = (~s_exc[n_loc][bk0 + b][0] >> (t * 8)) & 0xFFu;
                    dec8_lane_to_mma_b(lw[b], hw[b], (sg >> (b * 8)) & 0xFFu, b6, s_bf, b0l, b1l, b0h, b1h);
                } else {
                    const uint8_t* rawp = W_data_fb + static_cast<int64_t>(n_abs) * K + (bk0 + b) * 32;
                    b0l = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t     ), s_bf);
                    b1l = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t +  8), s_bf);
                    b0h = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t + 16), s_bf);
                    b1h = decode_mx8_pair_rebase(*reinterpret_cast<const uint16_t*>(rawp + 2 * t + 24), s_bf);
                }
                do_mma(cur, b * 32, b0l, b1l, b0h, b1h);
            }
            if (ti + 1 < NTILES) { lo = nlo; hi = nhi; sg = nsg; qg_cp_async_wait<0>(); __syncthreads(); }
        }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if constexpr (FUSE_RELU2) {
                if (r0 < M) {
                    __nv_bfloat162 o0 = __halves2bfloat162(
                        qg_clamped_relu2_bf16(d0[mt], clamp_scale, inv_clamp_scale),
                        qg_clamped_relu2_bf16(d1[mt], clamp_scale, inv_clamp_scale));
                    *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = o0;
                }
                if (r1 < M) {
                    __nv_bfloat162 o1 = __halves2bfloat162(
                        qg_clamped_relu2_bf16(d2[mt], clamp_scale, inv_clamp_scale),
                        qg_clamped_relu2_bf16(d3[mt], clamp_scale, inv_clamp_scale));
                    *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = o1;
                }
            } else {
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
            }
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Round 4.1 Stage B coalesced low-register pipelined scalar GEMV reading unified SbTileK128 SoA.
// 128 threads = 1 n_tile (32 rows), 4 threads/row (sub=0..3), 100% 128B bursts on lo4/hi2/sgn!
// Handles n_exc==255 raw fallback per-row with zero extra fallback buffer.
template <int MAX_M, bool ACCUM, bool F32_OUT, int TPB = 2>
__global__ void gemv_mxfp8_sb_soa_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const SbTileK128* __restrict__ W_tiles,
    const uint8_t* __restrict__ W_meta,
    const uint8_t* __restrict__ W_data_fb,
    const uint8_t* __restrict__ W_scale_fb,
    void* __restrict__ Y_ptr,
    int M, int N)
{
    constexpr int K = 3072, NB = 96, NTILES = 24, BN = 32, THREADS = 128;
    const int tid    = threadIdx.x;
    const int r      = tid >> 2;
    const int sub    = tid & 3;
    const int n_tile = blockIdx.x;
    const int n_abs  = n_tile * BN + r;
    if (n_abs >= N) return;

    __shared__ uint32_t s_meta[BN][32];
    __shared__ uint32_t s_exc[BN][NB];
    __shared__ __nv_bfloat16 s_X[2][MAX_M][TPB * 128];

    const uint8_t* tm = W_meta + static_cast<size_t>(n_tile) * 32 * 128;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        reinterpret_cast<uint32_t*>(s_meta)[idx] = ld_cs_u32(tm + idx * 4);
    }
    #pragma unroll
    for (int i = tid; i < BN * NB; i += THREADS) {
        reinterpret_cast<uint32_t*>(s_exc)[i] = 0u;
    }
    __syncthreads();

    const uint8_t* mb = reinterpret_cast<const uint8_t*>(s_meta[r]);
    const uint8_t n_exc = mb[25];
    const bool is_fb = (n_exc == 255u);
    if (!is_fb) {
        int n_pairs = (n_exc + 1) >> 1;
        for (int pi = sub; pi < n_pairs; pi += 4) {
            int bo = 26 + pi * 3;
            uint32_t b0 = mb[bo], b1 = mb[bo + 1], b2 = mb[bo + 2];
            uint32_t p0 = b0 | ((b1 & 0xFu) << 8);
            atomicOr(&s_exc[r][p0 >> 5], 1u << (p0 & 31));
            if (pi * 2 + 1 < n_exc) {
                uint32_t p1 = (b1 >> 4) | (b2 << 4);
                atomicOr(&s_exc[r][p1 >> 5], 1u << (p1 & 31));
            }
        }
    }
    constexpr int X_U4 = MAX_M * TPB * 16;
    for (int i = tid; i < X_U4; i += THREADS) {
        int m = i / (TPB * 16), k8 = i % (TPB * 16);
        if (m < M) {
            *reinterpret_cast<uint4*>(&s_X[0][m][k8 * 8]) =
                ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + k8);
        }
    }
    __syncthreads();

    const uint32_t sc_base = mb[0];
    const SbTileK128* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    auto ld_w = [&](int ti, uint4& lo, uint2& hi, uint32_t& sg, uint4& fb0, uint4& fb1) {
        if (!is_fb) {
            const SbTileK128& tb = wbase[ti];
            lo = ld_cs_u4(&reinterpret_cast<const uint4*>(tb.lo4)[tid]);
            hi = ld_cs_u2(&reinterpret_cast<const uint2*>(tb.hi2)[tid]);
            sg = ld_cs_u32(&reinterpret_cast<const uint32_t*>(tb.sgn)[tid]);
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(
                W_data_fb + static_cast<int64_t>(n_abs) * K + (ti * 4 + sub) * 32);
            fb0 = ld_cs_u4(wp);
            fb1 = ld_cs_u4(wp + 1);
        }
    };

    uint4 lo, fb0, fb1; uint2 hi; uint32_t sg;
    ld_w(0, lo, hi, sg, fb0, fb1);
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = (ti / TPB) & 1;
        int lt  = ti % TPB;
        int nxt = cur ^ 1;
        uint4 nlo, nfb0, nfb1; uint2 nhi; uint32_t nsg;
        if (ti + 1 < NTILES) ld_w(ti + 1, nlo, nhi, nsg, nfb0, nfb1);
        if (lt == 0 && ti + TPB < NTILES) {
            for (int i = tid; i < X_U4; i += THREADS) {
                int m = i / (TPB * 16), k8 = i % (TPB * 16);
                if (m < M) {
                    *reinterpret_cast<uint4*>(&s_X[nxt][m][k8 * 8]) =
                        ld_ca_u4(reinterpret_cast<const uint4*>(
                            X + static_cast<int64_t>(m) * K + (ti + TPB) * 128) + k8);
                }
            }
        }
        int bk = ti * 4 + sub;
        uint4 o0, o1;
        float sc;
        if (!is_fb) {
            dec32_u8_sb(lo, hi, sg, ~s_exc[r][bk], o0, o1);
            sc = ue8m0_to_float(static_cast<uint8_t>(sc_base + ((mb[1 + ti] >> (sub * 2)) & 3u)));
        } else {
            o0 = fb0;
            o1 = fb1;
            sc = ue8m0_to_float(ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk));
        }
        const uint32_t w4[4] = {o0.x, o0.y, o0.z, o0.w};
        const uint32_t w5[4] = {o1.x, o1.y, o1.z, o1.w};
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float bs = 0.0f;
                const uint4* xp = reinterpret_cast<const uint4*>(&s_X[cur][m][(lt * 4 + sub) * 32]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = xp[c];
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    uint32_t ww0 = (c < 2) ? w4[c * 2 + 0] : w5[(c - 2) * 2 + 0];
                    uint32_t ww1 = (c < 2) ? w4[c * 2 + 1] : w5[(c - 2) * 2 + 1];
                    float2 wf0 = decode_fp8x2_hw(static_cast<uint16_t>(ww0 & 0xFFFFu));
                    float2 wf1 = decode_fp8x2_hw(static_cast<uint16_t>(ww0 >> 16));
                    float2 wf2 = decode_fp8x2_hw(static_cast<uint16_t>(ww1 & 0xFFFFu));
                    float2 wf3 = decode_fp8x2_hw(static_cast<uint16_t>(ww1 >> 16));
                    float2 xf0 = __bfloat1622float2(x2[0]);
                    float2 xf1 = __bfloat1622float2(x2[1]);
                    float2 xf2 = __bfloat1622float2(x2[2]);
                    float2 xf3 = __bfloat1622float2(x2[3]);
                    bs = fmaf(wf0.x, xf0.x, bs); bs = fmaf(wf0.y, xf0.y, bs);
                    bs = fmaf(wf1.x, xf1.x, bs); bs = fmaf(wf1.y, xf1.y, bs);
                    bs = fmaf(wf2.x, xf2.x, bs); bs = fmaf(wf2.y, xf2.y, bs);
                    bs = fmaf(wf3.x, xf3.x, bs); bs = fmaf(wf3.y, xf3.y, bs);
                }
                acc[m] = fmaf(bs, sc, acc[m]);
            }
        }
        if (ti + 1 < NTILES) {
            lo = nlo; hi = nhi; sg = nsg; fb0 = nfb0; fb1 = nfb1;
            if (lt == TPB - 1) __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float sum = acc[m];
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (sub == 0) {
                if constexpr (F32_OUT) {
                    float* Y = reinterpret_cast<float*>(Y_ptr);
                    if constexpr (ACCUM) Y[static_cast<int64_t>(m) * N + n_abs] += sum;
                    else                 Y[static_cast<int64_t>(m) * N + n_abs]  = sum;
                } else {
                    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                    if constexpr (ACCUM) {
                        float prev = __bfloat162float(Y[static_cast<int64_t>(m) * N + n_abs]);
                        Y[static_cast<int64_t>(m) * N + n_abs] = __float2bfloat16(prev + sum);
                    } else {
                        Y[static_cast<int64_t>(m) * N + n_abs] = __float2bfloat16(sum);
                    }
                }
            }
        }
    }
}

// Round 4 Stage B TC v2 reading SbTileK128 SoA (128B-burst coalesced, 0 bit_diffs vs gemv_mxfp8_tc_v2!)
template <int M_TILES, bool ACCUM, bool F32_OUT>
__global__ void gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const SbTileK128* __restrict__ W_tiles,
    const uint8_t* __restrict__ W_meta,
    const uint8_t* __restrict__ W_data_fb,
    const uint8_t* __restrict__ W_scale_fb,
    void* __restrict__ Y_ptr,
    int M, int N)
{
    constexpr int K = 3072, NB = 96, BN = 32, NTILES = 24, THREADS = 128, M_MAX = M_TILES * 16;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tile = blockIdx.x, n_base = n_tile * BN;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ uint8_t       s_W[2][BN][144];
    __shared__ uint32_t      s_exc[BN][NB];
    __shared__ uint32_t      s_meta[BN][32];

    const uint8_t* tm = W_meta + static_cast<size_t>(n_tile) * 32 * 128;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = tid + i * 128;
        reinterpret_cast<uint32_t*>(s_meta)[idx] = ld_cs_u32(tm + idx * 4);
    }
    #pragma unroll
    for (int i = tid; i < BN * NB; i += THREADS) reinterpret_cast<uint32_t*>(s_exc)[i] = 0u;
    __syncthreads();
    {
        int r = tid >> 2, sub = tid & 3;
        const uint8_t* mb = reinterpret_cast<const uint8_t*>(s_meta[r]);
        uint8_t n_exc = mb[25];
        if (n_exc != 255u) {
            int n_pairs = (n_exc + 1) >> 1;
            for (int pi = sub; pi < n_pairs; pi += 4) {
                int bo = 26 + pi * 3;
                uint32_t b0 = mb[bo], b1 = mb[bo + 1], b2 = mb[bo + 2];
                uint32_t p0 = b0 | ((b1 & 0xFu) << 8);
                atomicOr(&s_exc[r][p0 >> 5], 1u << (p0 & 31));
                if (pi * 2 + 1 < n_exc) {
                    uint32_t p1 = (b1 >> 4) | (b2 << 4);
                    atomicOr(&s_exc[r][p1 >> 5], 1u << (p1 & 31));
                }
            }
        }
    }
    __syncthreads();

    const SbTileK128* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    constexpr int A_U4_TOT = M_MAX * 16, A_PER_T = (A_U4_TOT + THREADS - 1) / THREADS;
    const int wr_row = tid >> 2, wr_blk = tid & 3;
    const int wr_na  = n_base + wr_row;
    const bool wr_fb = (reinterpret_cast<const uint8_t*>(s_meta[wr_row])[25] == 255u);

    auto pref_a = [&](int k0, uint4 ar[A_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) {
                ar[i] = ((idx >> 4) < M)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(idx >> 4) * K + k0) + (idx & 15))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_a = [&](int buf, const uint4 ar[A_PER_T]) {
        #pragma unroll
        for (int i = 0; i < A_PER_T; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4_TOT) *reinterpret_cast<uint4*>(&s_A[buf][idx >> 4][(idx & 15) * 8]) = ar[i];
        }
    };
    auto load_w = [&](int ti, uint4& lo, uint2& hi, uint32_t& sg, uint4& fb0, uint4& fb1) {
        if (!wr_fb) {
            const SbTileK128& tb = wbase[ti];
            lo = ld_cs_u4(&reinterpret_cast<const uint4*>(tb.lo4)[tid]);
            hi = ld_cs_u2(&reinterpret_cast<const uint2*>(tb.hi2)[tid]);
            sg = ld_cs_u32(&reinterpret_cast<const uint32_t*>(tb.sgn)[tid]);
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(W_data_fb + static_cast<int64_t>(wr_na) * K + (ti * 4 + wr_blk) * 32);
            fb0 = ld_cs_u4(wp);
            fb1 = ld_cs_u4(wp + 1);
        }
    };
    auto store_w = [&](int buf, int bk0, uint4 lo, uint2 hi, uint32_t sg, uint4 fb0, uint4 fb1) {
        uint4 o0, o1;
        if (!wr_fb) dec32_u8_sb(lo, hi, sg, ~s_exc[wr_row][bk0 + wr_blk], o0, o1);
        else { o0 = fb0; o1 = fb1; }
        *reinterpret_cast<uint4*>(&s_W[buf][wr_row][wr_blk * 32 +  0]) = o0;
        *reinterpret_cast<uint4*>(&s_W[buf][wr_row][wr_blk * 32 + 16]) = o1;
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;
    uint4 ra[A_PER_T], lo, fb0, fb1; uint2 hi; uint32_t sg;
    pref_a(0, ra);
    load_w(0, lo, hi, sg, fb0, fb1);
    store_a(0, ra);
    store_w(0, 0, lo, hi, sg, fb0, fb1);
    __syncthreads();

    const int n_loc = warp * 8 + g;
    const int n_abs = n_base + n_loc;
    const uint8_t* n_mb = reinterpret_cast<const uint8_t*>(s_meta[n_loc]);
    const bool n_fb = (n_mb[25] == 255u);
    const uint32_t n_sc_base = n_mb[0];
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = ti & 1, nxt = cur ^ 1, bk0 = ti * 4;
        if (ti + 1 < NTILES) {
            pref_a((ti + 1) * 128, ra);
            load_w(ti + 1, lo, hi, sg, fb0, fb1);
        }
        uint32_t sc_pk = (!n_fb) ? static_cast<uint32_t>(n_mb[1 + ti]) : 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int kb = b * 32;
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&s_W[cur][n_loc][kb]);
            uint8_t e8 = (!n_fb)
                ? static_cast<uint8_t>(n_sc_base + ((sc_pk >> (b * 2)) & 3u))
                : ld_cs_u8(W_scale_fb + static_cast<int64_t>(n_abs) * NB + bk0 + b);
            uint32_t s_bf = ue8m0_to_bf162_rebased(e8);
            uint32_t b0l = decode_mx8_pair_rebase(w16[t     ], s_bf);
            uint32_t b1l = decode_mx8_pair_rebase(w16[t +  4], s_bf);
            uint32_t b0h = decode_mx8_pair_rebase(w16[t +  8], s_bf);
            uint32_t b1h = decode_mx8_pair_rebase(w16[t + 12], s_bf);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mb = mt * 16;
                uint32_t a0l = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t     ]);
                uint32_t a1l = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t     ]);
                uint32_t a2l = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t +  8]);
                uint32_t a3l = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t +  8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0l, a1l, a2l, a3l, b0l, b1l);
                uint32_t a0h = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 16]);
                uint32_t a1h = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 16]);
                uint32_t a2h = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g    ][kb + 2 * t + 24]);
                uint32_t a3h = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][kb + 2 * t + 24]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0h, a1h, a2h, a3h, b0h, b1h);
            }
        }
        if (ti + 1 < NTILES) {
            store_a(nxt, ra);
            store_w(nxt, (ti + 1) * 4, lo, hi, sg, fb0, fb1);
            __syncthreads();
        }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if constexpr (!ACCUM) {
            if constexpr (F32_OUT) {
                float* Y = reinterpret_cast<float*>(Y_ptr);
                if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
                if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
            } else {
                __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
            }
        }
    }
}

// Round 4 Astra #2: Reduction-order-preserving sparse dense W2 [N=3072, K=12288] (0 bit_diffs vs raw scalar!)
__global__ void dense_w2_build_mask_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    uint32_t* __restrict__ mask,
    int M, int K)
{
    int bk = blockIdx.x;
    int k_in = threadIdx.x;
    int any = 0;
    for (int m = 0; m < M; ++m) {
        if ((__bfloat16_as_ushort(X[static_cast<int64_t>(m) * K + bk * 32 + k_in]) & 0x7FFFu) != 0u) any = 1;
    }
    uint32_t bm = __ballot_sync(0xffffffffu, any != 0);
    if (k_in == 0) mask[bk] = bm;
}

template <int MAX_M>
__global__ void dense_w2_sparse_part_v4_kernel_cutlass(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ mask,
    const uint8_t* __restrict__ W_kmaj,
    const uint8_t* __restrict__ S_kmaj,
    float* __restrict__ part,
    int M, int N, int K)
{
    int n4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int l  = blockIdx.y;
    if (n4 >= N) return;
    int nb = K >> 5;
    float acc[MAX_M][4];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    for (int bk = l; bk < nb; bk += 32) {
        uint32_t msk = __ldg(mask + bk);
        if (msk == 0u) continue;
        uint32_t s4 = ld_cs_u32(S_kmaj + static_cast<int64_t>(bk) * N + n4);
        float sc[4] = {
            ue8m0_to_float(static_cast<uint8_t>(s4 & 0xFFu)),
            ue8m0_to_float(static_cast<uint8_t>((s4 >> 8) & 0xFFu)),
            ue8m0_to_float(static_cast<uint8_t>((s4 >> 16) & 0xFFu)),
            ue8m0_to_float(static_cast<uint8_t>(s4 >> 24))
        };
        float bs[MAX_M][4];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) bs[m][0] = bs[m][1] = bs[m][2] = bs[m][3] = 0.0f;
        const uint8_t* wb = W_kmaj + static_cast<int64_t>(bk) * 32 * N + n4;
        while (msk != 0u) {
            int k_in = __ffs(msk) - 1;
            msk &= msk - 1u;
            uint32_t w4 = ld_cs_u32(wb + static_cast<int64_t>(k_in) * N);
            float2 w01 = decode_fp8x2_hw(static_cast<uint16_t>(w4 & 0xFFFFu));
            float2 w23 = decode_fp8x2_hw(static_cast<uint16_t>(w4 >> 16));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float x = __bfloat162float(__ldg(X + static_cast<int64_t>(m) * K + bk * 32 + k_in));
                    bs[m][0] = fmaf(w01.x, x, bs[m][0]);
                    bs[m][1] = fmaf(w01.y, x, bs[m][1]);
                    bs[m][2] = fmaf(w23.x, x, bs[m][2]);
                    bs[m][3] = fmaf(w23.y, x, bs[m][3]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][c] = fmaf(bs[m][c], sc[c], acc[m][c]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            *reinterpret_cast<float4*>(&part[(static_cast<int64_t>(m) * 32 + l) * N + n4]) =
                make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        }
    }
}

__global__ void dense_w2_sparse_red_kernel_cutlass(
    const float* __restrict__ part,
    __nv_bfloat16* __restrict__ Y,
    int M, int N)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    float v[32];
    const float* pb = part + static_cast<int64_t>(m) * 32 * N + n;
    #pragma unroll
    for (int l = 0; l < 32; ++l) v[l] = pb[static_cast<int64_t>(l) * N];
    #pragma unroll
    for (int step = 16; step >= 1; step >>= 1) {
        #pragma unroll
        for (int i = 0; i < step; ++i) v[i] = v[i] + v[i + step];
    }
    Y[static_cast<int64_t>(m) * N + n] = __float2bfloat16(v[0]);
}

// ============================================================================
// Round 5 (Opus #3): Lossless 12-bit BF16 SoA Packing + TC v2 + Fused Dual
//   Covers Nano gate [512,3072], routed_down_proj [768,3072], routed_up_proj [3072,768]
//   100.000% of all 126,208 checkpoint rows fit with <=5 exceptions (max=6, 255=raw fallback).
//   Exact 0 bit_diffs vs gemv_bf16_tc_kernel_cutlass across M=1..32!
// ============================================================================
static int g_bf16_p12_ovr = -1;

inline int get_bf16_p12_mode() {
    if (g_bf16_p12_ovr >= 0) return g_bf16_p12_ovr;
    static const int v = []() {
        const char* e = std::getenv("NC_BF16_P12");
        return e ? std::atoi(e) : 2; // 0=raw, 1=p12_sep, 2=p12_dual
    }();
    return v;
}

__device__ __forceinline__ uint32_t dec_p12_pair(uint32_t m0, uint32_t m1, uint32_t e0, uint32_t e1, uint32_t be) {
    uint32_t b0 = ((m0 & 0x80u) << 8) | ((be + e0) << 7) | (m0 & 0x7Fu);
    uint32_t b1 = ((m1 & 0x80u) << 8) | ((be + e1) << 7) | (m1 & 0x7Fu);
    return b0 | (b1 << 16);
}

__device__ __forceinline__ void dec16_p12_u4(uint4 ms, uint2 e4, uint32_t be, uint4& o0, uint4& o1) {
    uint32_t ma[4] = {ms.x, ms.y, ms.z, ms.w};
    uint32_t ea[2] = {e4.x, e4.y};
    uint32_t out[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        uint32_t mw = (ma[w >> 1] >> ((w & 1) * 16)) & 0xFFFFu;
        uint32_t eb = (ea[w >> 2] >> ((w & 3) * 8)) & 0xFFu;
        out[w] = dec_p12_pair(mw & 0xFFu, mw >> 8, eb & 0xFu, eb >> 4, be);
    }
    o0 = make_uint4(out[0], out[1], out[2], out[3]);
    o1 = make_uint4(out[4], out[5], out[6], out[7]);
}

__global__ void build_bf16_p12_kernel_cutlass(
    const __nv_bfloat16* __restrict__ W_bf16,
    Bf16P12Tile* __restrict__ W_tiles,
    Bf16P12Meta* __restrict__ W_meta,
    int N, int K)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    __shared__ uint32_t s_hist[4][256];
    __shared__ uint32_t s_exc_cnt[4];
    __shared__ uint16_t s_epos[4][8];
    __shared__ uint16_t s_eval[4][8];
    __shared__ uint8_t  s_base[4];
    __shared__ uint32_t s_tmask[4];

    for (int i = lane; i < 256; i += 32) s_hist[warp][i] = 0u;
    if (lane == 0) s_exc_cnt[warp] = 0u;
    __syncwarp();

    const uint16_t* row = reinterpret_cast<const uint16_t*>(W_bf16 + static_cast<int64_t>(n) * K);
    for (int k = lane; k < K; k += 32) {
        uint16_t bits = row[k];
        uint16_t mag = bits & 0x7FFFu;
        int e = (mag >> 7) & 0xFF;
        if (mag != 0u && e != 255) {
            atomicAdd(&s_hist[warp][e], 1u);
        }
    }
    __syncwarp();

    if (lane == 0) {
        uint32_t best_in = 0u, best_b = 110u, win = 0u;
        for (int e = 0; e <= 254; ++e) {
            win += s_hist[warp][e];
            if (e >= 16) win -= s_hist[warp][e - 16];
            if (e >= 15 && win > best_in) {
                best_in = win;
                best_b = static_cast<uint32_t>(e - 15);
            }
        }
        s_base[warp] = static_cast<uint8_t>(best_b);
        s_tmask[warp] = 0u;
    }
    __syncwarp();

    uint32_t be = s_base[warp];
    for (int k = lane; k < K; k += 32) {
        uint16_t bits = row[k];
        uint16_t mag = bits & 0x7FFFu;
        uint32_t e = (mag >> 7) & 0xFFu;
        bool is_exc = (mag == 0u) || (e == 255u) || (e < be) || (e > be + 15u);
        if (is_exc) {
            uint32_t slot = atomicAdd(&s_exc_cnt[warp], 1u);
            if (slot < 6u) {
                s_epos[warp][slot] = static_cast<uint16_t>(k);
                s_eval[warp][slot] = bits;
                atomicOr(&s_tmask[warp], 1u << (k >> 7));
            }
        }
    }
    __syncwarp();

    uint32_t n_exc = s_exc_cnt[warp];
    if (lane == 0) {
        Bf16P12Meta meta{};
        meta.base_exp = static_cast<uint8_t>(be);
        meta.n_exc = (n_exc <= 6u) ? static_cast<uint8_t>(n_exc) : 255u;
        meta.pad = 0u;
        meta.exc_tile_mask = (n_exc <= 6u) ? s_tmask[warp] : 0u;
        for (int i = 0; i < 6; ++i) {
            meta.exc_pos[i] = (i < static_cast<int>(n_exc) && n_exc <= 6u) ? s_epos[warp][i] : 0u;
            meta.exc_val[i] = (i < static_cast<int>(n_exc) && n_exc <= 6u) ? s_eval[warp][i] : 0u;
        }
        W_meta[n] = meta;
    }
    if (n_exc > 6u) return;

    int ntiles = K >> 7;
    int n_tile = n >> 5;
    int r_loc = n & 31;
    Bf16P12Tile* tbase = W_tiles + static_cast<size_t>(n_tile) * ntiles;
    for (int ti = 0; ti < ntiles; ++ti) {
        Bf16P12Tile& tb = tbase[ti];
        const uint16_t* src = row + ti * 128;
        for (int c = lane; c < 128; c += 32) {
            uint16_t bits = src[c];
            tb.ms[r_loc][c] = static_cast<uint8_t>(((bits >> 8) & 0x80u) | (bits & 0x7Fu));
        }
        for (int c2 = lane; c2 < 64; c2 += 32) {
            uint16_t b0 = src[c2 * 2];
            uint16_t b1 = src[c2 * 2 + 1];
            uint32_t e0 = (b0 >> 7) & 0xFFu;
            uint32_t e1 = (b1 >> 7) & 0xFFu;
            uint32_t d0 = (e0 >= be && e0 <= be + 15u) ? (e0 - be) : 0u;
            uint32_t d1 = (e1 >= be && e1 <= be + 15u) ? (e1 - be) : 0u;
            tb.e4[r_loc][c2] = static_cast<uint8_t>(d0 | (d1 << 4));
        }
    }
}

template <int M_TILES, int K_CONST, bool F32_OUT>
__global__ void bf16_p12_soa_tc_k(
    const __nv_bfloat16* __restrict__ X,
    const Bf16P12Tile* __restrict__ W_tiles,
    const Bf16P12Meta* __restrict__ W_meta,
    const __nv_bfloat16* __restrict__ W_raw_fb,
    void* __restrict__ Y_ptr,
    int M, int N)
{
    constexpr int NTILES = K_CONST / 128, BN = 32, THREADS = 128, M_MAX = M_TILES * 16;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n_tile = blockIdx.x, n_base = n_tile * BN;
    if (n_base >= N) return;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ __nv_bfloat16 s_W[2][BN][136];
    __shared__ uint8_t  s_base[BN];
    __shared__ uint8_t  s_nexc[BN];
    __shared__ uint32_t s_tmask[BN];

    if (tid < BN) {
        const Bf16P12Meta& m = W_meta[n_base + tid];
        s_base[tid]  = m.base_exp;
        s_nexc[tid]  = m.n_exc;
        s_tmask[tid] = m.exc_tile_mask;
    }
    __syncthreads();

    const Bf16P12Tile* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    constexpr int A_U4 = M_MAX * 16, A_PT = (A_U4 + THREADS - 1) / THREADS;
    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) {
                ra[i] = ((idx >> 4) < M)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(idx >> 4) * K_CONST + k0) + (idx & 15))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto pref_w = [&](int ti, uint4 rm[2], uint2 re[2]) {
        const Bf16P12Tile& tb = wbase[ti];
        const uint4* mp = reinterpret_cast<const uint4*>(tb.ms);
        const uint2* ep = reinterpret_cast<const uint2*>(tb.e4);
        rm[0] = ld_cs_u4(mp + tid);
        rm[1] = ld_cs_u4(mp + tid + 128);
        re[0] = ld_cs_u2(ep + tid);
        re[1] = ld_cs_u2(ep + tid + 128);
    };
    auto store_aw = [&](int b, int ti, const uint4 ra[A_PT], const uint4 rm[2], const uint2 re[2]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&s_A[b][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int wr = idx >> 3, c16 = idx & 7;
            uint4 o0, o1;
            if (s_nexc[wr] == 255u) {
                const uint4* rp = reinterpret_cast<const uint4*>(W_raw_fb + static_cast<int64_t>(n_base + wr) * K_CONST + ti * 128);
                o0 = ld_cs_u4(rp + c16 * 2);
                o1 = ld_cs_u4(rp + c16 * 2 + 1);
            } else {
                dec16_p12_u4(rm[i], re[i], s_base[wr], o0, o1);
                if (s_tmask[wr] & (1u << ti)) {
                    const Bf16P12Meta& meta = W_meta[n_base + wr];
                    uint16_t* o16 = reinterpret_cast<uint16_t*>(&o0);
                    uint16_t* o17 = reinterpret_cast<uint16_t*>(&o1);
                    int col_lo = ti * 128 + c16 * 16;
                    for (int e = 0; e < meta.n_exc; ++e) {
                        int rel = static_cast<int>(meta.exc_pos[e]) - col_lo;
                        if (rel >= 0 && rel < 16) {
                            if (rel < 8) o16[rel] = meta.exc_val[e];
                            else         o17[rel - 8] = meta.exc_val[e];
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 0]) = o0;
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 8]) = o1;
        }
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    uint4 ra[A_PT], rm[2]; uint2 re[2];
    pref_a(0, ra); pref_w(0, rm, re); store_aw(0, 0, ra, rm, re);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = ti & 1, nxt = cur ^ 1;
        if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); pref_w(ti + 1, rm, re); }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (ti + 1 < NTILES) { store_aw(nxt, ti + 1, ra, rm, re); __syncthreads(); }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
        }
    }
}

// Fused dual gate (FP32) + routed_down_proj (BF16) for K=3072 -> removes 28 launches/step & fills 40/48 SMs!
template <int M_TILES>
__global__ void bf16_p12_soa_tc_dual_k(
    const __nv_bfloat16* __restrict__ X,
    const Bf16P12Tile* __restrict__ Wg_tiles, const Bf16P12Meta* __restrict__ Wg_meta, const __nv_bfloat16* __restrict__ Wg_raw_fb, float* __restrict__ Yg_f32, int Ng,
    const Bf16P12Tile* __restrict__ Wd_tiles, const Bf16P12Meta* __restrict__ Wd_meta, const __nv_bfloat16* __restrict__ Wd_raw_fb, __nv_bfloat16* __restrict__ Yd_bf16, int Nd,
    int M)
{
    constexpr int K_CONST = 3072, NTILES = 24, BN = 32, THREADS = 128, M_MAX = M_TILES * 16;
    int gtiles = Ng >> 5;
    int bid = blockIdx.x;
    bool is_gate = (bid < gtiles);
    int n_tile = is_gate ? bid : (bid - gtiles);
    int N = is_gate ? Ng : Nd;
    int n_base = n_tile * BN;
    if (n_base >= N) return;
    const Bf16P12Tile* W_tiles = is_gate ? Wg_tiles : Wd_tiles;
    const Bf16P12Meta* W_meta  = is_gate ? Wg_meta  : Wd_meta;
    const __nv_bfloat16* W_raw_fb = is_gate ? Wg_raw_fb : Wd_raw_fb;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ __nv_bfloat16 s_W[2][BN][136];
    __shared__ uint8_t  s_base[BN];
    __shared__ uint8_t  s_nexc[BN];
    __shared__ uint32_t s_tmask[BN];

    if (tid < BN) {
        const Bf16P12Meta& m = W_meta[n_base + tid];
        s_base[tid]  = m.base_exp;
        s_nexc[tid]  = m.n_exc;
        s_tmask[tid] = m.exc_tile_mask;
    }
    __syncthreads();

    const Bf16P12Tile* wbase = W_tiles + static_cast<size_t>(n_tile) * NTILES;
    constexpr int A_U4 = M_MAX * 16, A_PT = (A_U4 + THREADS - 1) / THREADS;
    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) {
                ra[i] = ((idx >> 4) < M)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(idx >> 4) * K_CONST + k0) + (idx & 15))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto pref_w = [&](int ti, uint4 rm[2], uint2 re[2]) {
        const Bf16P12Tile& tb = wbase[ti];
        const uint4* mp = reinterpret_cast<const uint4*>(tb.ms);
        const uint2* ep = reinterpret_cast<const uint2*>(tb.e4);
        rm[0] = ld_cs_u4(mp + tid);
        rm[1] = ld_cs_u4(mp + tid + 128);
        re[0] = ld_cs_u2(ep + tid);
        re[1] = ld_cs_u2(ep + tid + 128);
    };
    auto store_aw = [&](int b, int ti, const uint4 ra[A_PT], const uint4 rm[2], const uint2 re[2]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&s_A[b][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int wr = idx >> 3, c16 = idx & 7;
            uint4 o0, o1;
            if (s_nexc[wr] == 255u) {
                const uint4* rp = reinterpret_cast<const uint4*>(W_raw_fb + static_cast<int64_t>(n_base + wr) * K_CONST + ti * 128);
                o0 = ld_cs_u4(rp + c16 * 2);
                o1 = ld_cs_u4(rp + c16 * 2 + 1);
            } else {
                dec16_p12_u4(rm[i], re[i], s_base[wr], o0, o1);
                if (s_tmask[wr] & (1u << ti)) {
                    const Bf16P12Meta& meta = W_meta[n_base + wr];
                    uint16_t* o16 = reinterpret_cast<uint16_t*>(&o0);
                    uint16_t* o17 = reinterpret_cast<uint16_t*>(&o1);
                    int col_lo = ti * 128 + c16 * 16;
                    for (int e = 0; e < meta.n_exc; ++e) {
                        int rel = static_cast<int>(meta.exc_pos[e]) - col_lo;
                        if (rel >= 0 && rel < 16) {
                            if (rel < 8) o16[rel] = meta.exc_val[e];
                            else         o17[rel - 8] = meta.exc_val[e];
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 0]) = o0;
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 8]) = o1;
        }
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    uint4 ra[A_PT], rm[2]; uint2 re[2];
    pref_a(0, ra); pref_w(0, rm, re); store_aw(0, 0, ra, rm, re);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = ti & 1, nxt = cur ^ 1;
        if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); pref_w(ti + 1, rm, re); }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (ti + 1 < NTILES) { store_aw(nxt, ti + 1, ra, rm, re); __syncthreads(); }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if (is_gate) {
            if (r0 < M) *reinterpret_cast<float2*>(&Yg_f32[static_cast<int64_t>(r0) * Ng + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(&Yg_f32[static_cast<int64_t>(r1) * Ng + col]) = make_float2(d2[mt], d3[mt]);
        } else {
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Yd_bf16[static_cast<int64_t>(r0) * Nd + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Yd_bf16[static_cast<int64_t>(r1) * Nd + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
        }
    }
}


static int g_bf16_p12_bn16_ovr = -1;
inline bool use_bf16_p12_bn16() {
    if (g_bf16_p12_bn16_ovr >= 0) return g_bf16_p12_bn16_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_BF16_P12_BN16");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

// Wave 7A: BN=16 (64 thr, 2 warps) lossless 12-bit BF16 SoA TC kernel
// Reads exact same Bf16P12Tile rows [half*16..half*16+15] (0 extra VRAM, 0 bit_diffs!).
// Doubles CTA count (40->80 on dual gate+down, 96->192 on routed_up) & supports SM121a PDL!
template <int M_TILES, int K_CONST, bool F32_OUT, bool USE_PDL = false>
__global__ void bf16_p12_soa_tc_bn16_k(
    const __nv_bfloat16* __restrict__ X,
    const Bf16P12Tile* __restrict__ W_tiles,
    const Bf16P12Meta* __restrict__ W_meta,
    const __nv_bfloat16* __restrict__ W_raw_fb,
    void* __restrict__ Y_ptr,
    int M, int N)
{
    constexpr int NTILES = K_CONST / 128, BN = 16, THREADS = 64, M_MAX = M_TILES * 16;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n_tile16 = blockIdx.x, n_base = n_tile16 * BN;
    if (n_base >= N) return;
    int n_tile32 = n_tile16 >> 1;
    int half = n_tile16 & 1;

    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ __nv_bfloat16 s_W[2][BN][136];
    __shared__ uint8_t  s_base[BN];
    __shared__ uint8_t  s_nexc[BN];
    __shared__ uint32_t s_tmask[BN];

    if (tid < BN) {
        const Bf16P12Meta& m = W_meta[n_base + tid];
        s_base[tid]  = m.base_exp;
        s_nexc[tid]  = m.n_exc;
        s_tmask[tid] = m.exc_tile_mask;
    }

    const Bf16P12Tile* wbase = W_tiles + static_cast<size_t>(n_tile32) * NTILES;
    constexpr int A_U4 = M_MAX * 16, A_PT = (A_U4 + THREADS - 1) / THREADS;
    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) {
                ra[i] = ((idx >> 4) < M)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(idx >> 4) * K_CONST + k0) + (idx & 15))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto pref_w = [&](int ti, uint4 rm[2], uint2 re[2]) {
        const Bf16P12Tile& tb = wbase[ti];
        const uint4* mp = reinterpret_cast<const uint4*>(tb.ms) + half * 128;
        const uint2* ep = reinterpret_cast<const uint2*>(tb.e4) + half * 128;
        rm[0] = ld_cs_u4(mp + tid);
        rm[1] = ld_cs_u4(mp + tid + 64);
        re[0] = ld_cs_u2(ep + tid);
        re[1] = ld_cs_u2(ep + tid + 64);
    };
    auto store_aw = [&](int b, int ti, const uint4 ra[A_PT], const uint4 rm[2], const uint2 re[2]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&s_A[b][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 64;
            int wr = idx >> 3, c16 = idx & 7;
            uint4 o0, o1;
            if (s_nexc[wr] == 255u) {
                const uint4* rp = reinterpret_cast<const uint4*>(W_raw_fb + static_cast<int64_t>(n_base + wr) * K_CONST + ti * 128);
                o0 = ld_cs_u4(rp + c16 * 2);
                o1 = ld_cs_u4(rp + c16 * 2 + 1);
            } else {
                dec16_p12_u4(rm[i], re[i], s_base[wr], o0, o1);
                if (s_tmask[wr] & (1u << ti)) {
                    const Bf16P12Meta& meta = W_meta[n_base + wr];
                    uint16_t* o16 = reinterpret_cast<uint16_t*>(&o0);
                    uint16_t* o17 = reinterpret_cast<uint16_t*>(&o1);
                    int col_lo = ti * 128 + c16 * 16;
                    for (int e = 0; e < meta.n_exc; ++e) {
                        int rel = static_cast<int>(meta.exc_pos[e]) - col_lo;
                        if (rel >= 0 && rel < 16) {
                            if (rel < 8) o16[rel] = meta.exc_val[e];
                            else         o17[rel - 8] = meta.exc_val[e];
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 0]) = o0;
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 8]) = o1;
        }
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    uint4 ra[A_PT], rm[2]; uint2 re[2];
    pref_w(0, rm, re);
    __syncthreads();
    if constexpr (USE_PDL) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
    pref_a(0, ra);
    store_aw(0, 0, ra, rm, re);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = ti & 1, nxt = cur ^ 1;
        if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); pref_w(ti + 1, rm, re); }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (ti + 1 < NTILES) { store_aw(nxt, ti + 1, ra, rm, re); __syncthreads(); }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if constexpr (F32_OUT) {
            float* Y = reinterpret_cast<float*>(Y_ptr);
            if (r0 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r0) * N + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(&Y[static_cast<int64_t>(r1) * N + col]) = make_float2(d2[mt], d3[mt]);
        } else {
            __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_ptr);
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r0) * N + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Y[static_cast<int64_t>(r1) * N + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
        }
    }
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

template <int M_TILES, bool USE_PDL = false>
__global__ void bf16_p12_soa_tc_dual_bn16_k(
    const __nv_bfloat16* __restrict__ X,
    const Bf16P12Tile* __restrict__ Wg_tiles, const Bf16P12Meta* __restrict__ Wg_meta, const __nv_bfloat16* __restrict__ Wg_raw_fb, float* __restrict__ Yg_f32, int Ng,
    const Bf16P12Tile* __restrict__ Wd_tiles, const Bf16P12Meta* __restrict__ Wd_meta, const __nv_bfloat16* __restrict__ Wd_raw_fb, __nv_bfloat16* __restrict__ Yd_bf16, int Nd,
    int M)
{
    constexpr int K_CONST = 3072, NTILES = 24, BN = 16, THREADS = 64, M_MAX = M_TILES * 16;
    int gtiles = Ng >> 4;
    int bid = blockIdx.x;
    bool is_gate = (bid < gtiles);
    int n_tile16 = is_gate ? bid : (bid - gtiles);
    int N = is_gate ? Ng : Nd;
    int n_base = n_tile16 * BN;
    if (n_base >= N) return;
    int n_tile32 = n_tile16 >> 1;
    int half = n_tile16 & 1;

    const Bf16P12Tile* W_tiles = is_gate ? Wg_tiles : Wd_tiles;
    const Bf16P12Meta* W_meta  = is_gate ? Wg_meta  : Wd_meta;
    const __nv_bfloat16* W_raw_fb = is_gate ? Wg_raw_fb : Wd_raw_fb;

    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    __shared__ __nv_bfloat16 s_A[2][M_MAX][136];
    __shared__ __nv_bfloat16 s_W[2][BN][136];
    __shared__ uint8_t  s_base[BN];
    __shared__ uint8_t  s_nexc[BN];
    __shared__ uint32_t s_tmask[BN];

    if (tid < BN) {
        const Bf16P12Meta& m = W_meta[n_base + tid];
        s_base[tid]  = m.base_exp;
        s_nexc[tid]  = m.n_exc;
        s_tmask[tid] = m.exc_tile_mask;
    }

    const Bf16P12Tile* wbase = W_tiles + static_cast<size_t>(n_tile32) * NTILES;
    constexpr int A_U4 = M_MAX * 16, A_PT = (A_U4 + THREADS - 1) / THREADS;
    auto pref_a = [&](int k0, uint4 ra[A_PT]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) {
                ra[i] = ((idx >> 4) < M)
                    ? ld_ca_u4(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(idx >> 4) * K_CONST + k0) + (idx & 15))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto pref_w = [&](int ti, uint4 rm[2], uint2 re[2]) {
        const Bf16P12Tile& tb = wbase[ti];
        const uint4* mp = reinterpret_cast<const uint4*>(tb.ms) + half * 128;
        const uint2* ep = reinterpret_cast<const uint2*>(tb.e4) + half * 128;
        rm[0] = ld_cs_u4(mp + tid);
        rm[1] = ld_cs_u4(mp + tid + 64);
        re[0] = ld_cs_u2(ep + tid);
        re[1] = ld_cs_u2(ep + tid + 64);
    };
    auto store_aw = [&](int b, int ti, const uint4 ra[A_PT], const uint4 rm[2], const uint2 re[2]) {
        #pragma unroll
        for (int i = 0; i < A_PT; ++i) {
            int idx = tid + i * THREADS;
            if (idx < A_U4) *reinterpret_cast<uint4*>(&s_A[b][idx >> 4][(idx & 15) * 8]) = ra[i];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 64;
            int wr = idx >> 3, c16 = idx & 7;
            uint4 o0, o1;
            if (s_nexc[wr] == 255u) {
                const uint4* rp = reinterpret_cast<const uint4*>(W_raw_fb + static_cast<int64_t>(n_base + wr) * K_CONST + ti * 128);
                o0 = ld_cs_u4(rp + c16 * 2);
                o1 = ld_cs_u4(rp + c16 * 2 + 1);
            } else {
                dec16_p12_u4(rm[i], re[i], s_base[wr], o0, o1);
                if (s_tmask[wr] & (1u << ti)) {
                    const Bf16P12Meta& meta = W_meta[n_base + wr];
                    uint16_t* o16 = reinterpret_cast<uint16_t*>(&o0);
                    uint16_t* o17 = reinterpret_cast<uint16_t*>(&o1);
                    int col_lo = ti * 128 + c16 * 16;
                    for (int e = 0; e < meta.n_exc; ++e) {
                        int rel = static_cast<int>(meta.exc_pos[e]) - col_lo;
                        if (rel >= 0 && rel < 16) {
                            if (rel < 8) o16[rel] = meta.exc_val[e];
                            else         o17[rel - 8] = meta.exc_val[e];
                        }
                    }
                }
            }
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 0]) = o0;
            *reinterpret_cast<uint4*>(&s_W[b][wr][c16 * 16 + 8]) = o1;
        }
    };

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;

    uint4 ra[A_PT], rm[2]; uint2 re[2];
    pref_w(0, rm, re);
    __syncthreads();
    if constexpr (USE_PDL) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
    pref_a(0, ra);
    store_aw(0, 0, ra, rm, re);
    __syncthreads();

    int n_loc = warp * 8 + g;
    for (int ti = 0; ti < NTILES; ++ti) {
        int cur = ti & 1, nxt = cur ^ 1;
        if (ti + 1 < NTILES) { pref_a((ti + 1) * 128, ra); pref_w(ti + 1, rm, re); }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int ks = s * 16;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][n_loc][ks + 2 * t + 8]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int mb = mt * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g][ks + 2 * t + 8]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][mb + g + 8][ks + 2 * t + 8]);
                mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);
            }
        }
        if (ti + 1 < NTILES) { store_aw(nxt, ti + 1, ra, rm, re); __syncthreads(); }
    }

    int col = n_base + warp * 8 + 2 * t;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        if (is_gate) {
            if (r0 < M) *reinterpret_cast<float2*>(&Yg_f32[static_cast<int64_t>(r0) * Ng + col]) = make_float2(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<float2*>(&Yg_f32[static_cast<int64_t>(r1) * Ng + col]) = make_float2(d2[mt], d3[mt]);
        } else {
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&Yd_bf16[static_cast<int64_t>(r0) * Nd + col]) = __floats2bfloat162_rn(d0[mt], d1[mt]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&Yd_bf16[static_cast<int64_t>(r1) * Nd + col]) = __floats2bfloat162_rn(d2[mt], d3[mt]);
        }
    }
    if constexpr (USE_PDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
}

template <bool ACCUM, bool F32_OUT>
void dispatch_mxfp8_tc(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    void* Y,
    int M,
    cudaStream_t stream)
{
    const uint8_t* wd = static_cast<const uint8_t*>(W.data);
    const bool use_v2 = (M > 16) || env_mxfp8_tc_v2();
    if (!use_v2) {
        gemv_mxfp8_tc_kernel_cutlass<ACCUM, F32_OUT><<<(W.N + 31) / 32, 128, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        return;
    }
    const bool use_rebase = W.mx8_rebase_ok && env_mxfp8_rebase();
    const int bn_ov = env_mxfp8_bn_override();
    const bool use_bn64 = (bn_ov == 64); // BN=32 default: highest occupancy & 248 GB/s on GB10!
    // Flash R4: On large-K=5632 projections (gdp.wqkv_gate 7680, dense.w1 4608, smqa.wqkv 2560, shared.w1 1792),
    // BN=16 doubles CTA-level DRAM latency hiding (244-281 GB/s vs 190-249 GB/s; gdp.wqkv_gate 195->162 us)!
    // Strictly gated on Flash K==5632 so Nano-95B (K=3072) is 100% untouched!
    const bool flash_k5632_bn16 =
        (bn_ov == 0) && (M <= 16) && (W.K == 5632) && (W.N >= 1792 && W.N <= 8192);
    const bool use_bn16 = (bn_ov == 16) || flash_k5632_bn16;
    const bool can_sb = !ACCUM && use_mx8_sb() && use_rebase && !use_bn64 && !use_bn16 &&
                        (W.K == 3072) && ((W.N % 32) == 0) &&
                        (W.mx8_sb_tiles != nullptr) && (W.mx8_sb_meta != nullptr);
    if (can_sb) {
        int g = W.N / 32;
        if (use_mx8_sb_ln()) {
            const bool sc4 = use_mx8_sb_sc4();
            const bool ex4 = sc4 && use_mx8_sb_exc4();
            const bool pdl = use_nano_pdl();
            const SbTileK128* sbt = static_cast<const SbTileK128*>(W.mx8_sb_tiles);
            if (M <= 4 && use_mx8_sb_m24_tc()) {
                if (ex4)      launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 4, 5, false, true,  true>,  g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else if (sc4) launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 4, 5, false, true,  false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else          launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 4, 5, false, false, false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
            } else if (M <= 8) {
                if (ex4)      launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 8, 4, false, true,  true>,  g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else if (sc4) launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 8, 4, false, true,  false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else          launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 8, 4, false, false, false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
            } else if (M <= 16) {
                if (ex4)      launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 16, 4, false, true,  true>,  g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else if (sc4) launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 16, 4, false, true,  false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else          launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, F32_OUT, 16, 4, false, false, false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
            } else {
                if (ex4)      launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<2, F32_OUT, 32, 3, false, true,  true>,  g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else if (sc4) launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<2, F32_OUT, 32, 3, false, true,  false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
                else          launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<2, F32_OUT, 32, 3, false, false, false>, g, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, 16.0f, 1.0f / 16.0f);
            }
        } else if (M <= 16) {
            gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<1, ACCUM, F32_OUT><<<g, 128, 0, stream>>>(
                X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta,
                wd, W.scale, Y, M, W.N);
        } else {
            gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<2, ACCUM, F32_OUT><<<g, 128, 0, stream>>>(
                X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta,
                wd, W.scale, Y, M, W.N);
        }
        return;
    }
    if (M <= 16) {
        if (use_bn64) {
            int g = (W.N + 63) / 64;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel_cutlass<1, 64, true,  ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel_cutlass<1, 64, false, ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else if (use_bn16) {
            int g = (W.N + 15) / 16;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel_cutlass<1, 16, true,  ACCUM, F32_OUT><<<g, 64, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel_cutlass<1, 16, false, ACCUM, F32_OUT><<<g, 64, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else {
            int g = (W.N + 31) / 32;
            const bool pdl = use_nano_pdl();
            if (M <= 8) {
                if (use_rebase) launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true,  ACCUM, F32_OUT, 8>,  g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
                else            launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, false, ACCUM, F32_OUT, 8>,  g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
            } else {
                if (use_rebase) launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true,  ACCUM, F32_OUT, 16>, g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
                else            launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, false, ACCUM, F32_OUT, 16>, g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
            }
        }
    } else {
        if (use_bn64) {
            int g = (W.N + 63) / 64;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel_cutlass<2, 64, true,  ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel_cutlass<2, 64, false, ACCUM, F32_OUT><<<g, 256, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else if (use_bn16) {
            int g = (W.N + 15) / 16;
            if (use_rebase) gemv_mxfp8_tc_v2_kernel_cutlass<2, 16, true,  ACCUM, F32_OUT><<<g, 64, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
            else            gemv_mxfp8_tc_v2_kernel_cutlass<2, 16, false, ACCUM, F32_OUT><<<g, 64, 0, stream>>>(X, wd, W.scale, Y, M, W.N, W.K);
        } else {
            int g = (W.N + 31) / 32;
            const bool pdl = use_nano_pdl();
            if (use_rebase) launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, true,  ACCUM, F32_OUT>, g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
            else            launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, false, ACCUM, F32_OUT>, g, 128, 0, stream, pdl, X, wd, W.scale, Y, M, W.N, W.K);
        }
    }
}

} // namespace

void warmup_quant_gemm_kernels() {
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel_cutlass<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel_cutlass<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel_cutlass<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_kernel_cutlass<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<1, 16, true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<1, 16, false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, true,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, false, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, true,  false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_sb_soa_kernel_cutlass<1, false, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_sb_soa_kernel_cutlass<4, false, false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_sb_soa_kernel_cutlass<1, false, true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_sb_soa_kernel_cutlass<4, false, true,  1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_sb_soa_kernel_cutlass<6, false, true,  1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_soa_kernel_cutlass<2, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,   4, 5, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,  16, 4, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, true,  32, 3, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,   4, 5, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,  16, 4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, true,  32, 3, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false,  4, 5, true,  true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true,  true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true,  true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,   4, 5, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<1, true,  16, 4, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_mxfp8_tc_v2_sb_ln_k<2, true,  32, 3, false, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<1, 8,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<2, 8,  false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<1, 16, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<2, 16, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<1, 32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<1, 32, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<2, 32, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_kernel_cutlass<2, 32, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel_cutlass<1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel_cutlass<1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel_cutlass<2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_bf16_tc_smalln_kernel_cutlass<2, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<32, 1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<32, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<16, 1, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<16, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<16, 1, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(gemv_int4_tc_kernel_cutlass<16, 2, false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

void launch_linear(
    cublasLtHandle_t lt_handle,
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* scratch_w_bf16,
    size_t scratch_bytes,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;

    if (W.mode == WeightQuantMode::FITQ2) {
        launch_fitq_linear(X, W, Y, scratch_w_bf16, scratch_bytes, M, accumulate_y, stream);
        return;
    }

    // Low-batch decode / multi-stream speculative verify path:
    //   - M <= 32 for BF16 (K%16==0), MXFP8 (K%32==0), INT4_G32, INT4_G16
    //   - M <= 16 for MXFP4 and non-multiple-of-16 BF16 (K%8==0)
    const bool use_custom =
        (W.mode == WeightQuantMode::MXFP8 && M <= 32) ||
        (is_int4_quant(W.mode) && M <= 32) ||
        (W.mode == WeightQuantMode::BF16  && ((M <= 16 && (W.K % 8 == 0)) || (M <= 32 && (W.K % 16 == 0) && env_dense_bf16_tc()))) ||
        (W.mode == WeightQuantMode::MXFP4 && M <= 16);

    if (use_custom) {
        const int warps = (W.N <= 192) ? 1 : ((W.N <= 512) ? 2 : 4);
        int grid = (W.N + warps - 1) / warps;
        if (W.mode == WeightQuantMode::BF16) {
            const bool can_p12 = !accumulate_y && (get_bf16_p12_mode() >= 1) && (M <= 32) &&
                                 ((W.K == 3072) || (W.K == 768 && use_bf16_p12_up())) && ((W.N % 32) == 0) &&
                                 (W.bf16_p12_tiles != nullptr) && (W.bf16_p12_meta != nullptr);
            if (can_p12) {
                const auto* wt = static_cast<const Bf16P12Tile*>(W.bf16_p12_tiles);
                const auto* wm = reinterpret_cast<const Bf16P12Meta*>(W.bf16_p12_meta);
                const auto* wr = static_cast<const __nv_bfloat16*>(W.data);
                if (use_bf16_p12_bn16()) {
                    const bool pdl = use_nano_pdl();
                    int g = W.N / 16;
                    if (W.K == 3072) {
                        if (M <= 16) {
                            if (pdl) launch_maybe_pdl(bf16_p12_soa_tc_bn16_k<1, 3072, false, true>,  g, 64, 0, stream, true, X, wt, wm, wr, Y, M, W.N);
                            else     bf16_p12_soa_tc_bn16_k<1, 3072, false, false><<<g, 64, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        } else {
                            if (pdl) launch_maybe_pdl(bf16_p12_soa_tc_bn16_k<2, 3072, false, true>,  g, 64, 0, stream, true, X, wt, wm, wr, Y, M, W.N);
                            else     bf16_p12_soa_tc_bn16_k<2, 3072, false, false><<<g, 64, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        }
                    } else {
                        if (M <= 16) {
                            if (pdl) launch_maybe_pdl(bf16_p12_soa_tc_bn16_k<1, 768, false, true>,   g, 64, 0, stream, true, X, wt, wm, wr, Y, M, W.N);
                            else     bf16_p12_soa_tc_bn16_k<1, 768, false, false><<<g, 64, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        } else {
                            int g32 = W.N / 32;
                            bf16_p12_soa_tc_k<2, 768, false><<<g32, 128, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        }
                    }
                } else {
                    int g = W.N / 32;
                    if (W.K == 3072) {
                        if (M <= 16) bf16_p12_soa_tc_k<1, 3072, false><<<g, 128, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        else         bf16_p12_soa_tc_k<2, 3072, false><<<g, 128, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                    } else {
                        if (M <= 16) bf16_p12_soa_tc_k<1, 768, false><<<g, 128, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                        else         bf16_p12_soa_tc_k<2, 768, false><<<g, 128, 0, stream>>>(X, wt, wm, wr, Y, M, W.N);
                    }
                }
                return;
            }
            // Flash R4: K-cooperative multi-warp BF16 GEMV for Flash-422B (K=5632 / L=1536) small-N matrices!
            // Strictly gated on Flash dimensions (Nano-95B uses K=3072 / L=768 -> 100% untouched).
            static const bool env_nano_bf16_kcoop = []() {
                const char* e = std::getenv("NC_NANO_BF16_KCOOP");
                return e ? (std::atoi(e) != 0) : true;
            }();
            const bool is_flash_bf16_kcoop =
                (W.K == 5632 && W.N <= 1536 && M <= 16) ||
                (W.K == 1536 && (W.N == 1408 || W.N == 1024) && M <= 8);
            const bool is_nano_bf16_kcoop =
                env_nano_bf16_kcoop && (W.K == 3072) && (W.N <= 256) && (M <= 32);
            if (is_flash_bf16_kcoop || is_nano_bf16_kcoop) {
                if (accumulate_y) dispatch_bf16_kcoop<true,  false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
                else              dispatch_bf16_kcoop<false, false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
            } else if (M == 1) {
                if (accumulate_y) gemv_bf16_kernel_cutlass<1, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel_cutlass<1, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else if (M <= 4) {
                if (accumulate_y) gemv_bf16_kernel_cutlass<4, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel_cutlass<4, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else if ((W.K % 16 == 0) && env_dense_bf16_tc()) {
                if (accumulate_y) dispatch_bf16_tc<true,  false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
                else              dispatch_bf16_tc<false, false>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K, stream);
            } else if (M <= 8) {
                if (accumulate_y) gemv_bf16_kernel_cutlass<8, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel_cutlass<8, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            } else {
                if (accumulate_y) gemv_bf16_kernel_cutlass<16, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
                else              gemv_bf16_kernel_cutlass<16, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const __nv_bfloat16*>(W.data), Y, M, W.N, W.K);
            }
        } else if (W.mode == WeightQuantMode::MXFP8) {
            // Flash-422B (dim=5632) isolated M=3..4 TC v2 fast path: covers gdp.wo, smqa.wo, shared_w1/w2,
            // smqa.wqkv, dense.w1/w2 (25.9M), and gdp.wqkv_gate (43.3M, BN=16 -> 162 us vs 195 us scalar!),
            // while keeping lm_head (369M > 50M) on scalar (241 GB/s) and Nano-95B (dim=3072) 100% untouched!
            const bool is_flash_m34_tc =
                (M >= 3 && M <= 4) && W.mx8_rebase_ok &&
                (W.N == 5632 || W.K == 5632 || W.K == 11264) &&
                (static_cast<int64_t>(W.N) * static_cast<int64_t>(W.K) <= 50000000LL);
            static const bool env_nano_m34_tc = []() {
                const char* e = std::getenv("NC_NANO_M34_TC");
                return e ? (std::atoi(e) != 0) : true;
            }();
            const bool can_sb_sc = !accumulate_y && use_mx8_sb() && (W.K == 3072) && ((W.N % 32) == 0) &&
                                   (W.mx8_sb_tiles != nullptr) && (W.mx8_sb_meta != nullptr);
            const bool is_nano_m34_tc =
                env_nano_m34_tc && !can_sb_sc && (M >= 2 && M <= 4) && W.mx8_rebase_ok && (W.N == 3072);
            const bool sb_ln = use_mx8_sb_ln();
            if (M == 1) {
                if (can_sb_sc) {
                    if (sb_ln) gemv_mxfp8_sb_ln_sc_k<1, false, false, 2, false><<<W.N / 32, 128, 0, stream>>>(X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N);
                    else       gemv_mxfp8_sb_soa_kernel_cutlass<1, false, false, 2><<<W.N / 32, 128, 0, stream>>>(X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N);
                } else if (accumulate_y) gemv_mxfp8_kernel_cutlass<1, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else                     gemv_mxfp8_kernel_cutlass<1, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else if (M <= 4 && !is_flash_m34_tc && !is_nano_m34_tc) {
                if (can_sb_sc && sb_ln && use_mx8_sb_m24_tc() && W.mx8_rebase_ok && env_mxfp8_rebase()) {
                    const bool pdl = use_nano_pdl();
                    const SbTileK128* sbt = static_cast<const SbTileK128*>(W.mx8_sb_tiles);
                    const uint8_t* wd_fb = static_cast<const uint8_t*>(W.data);
                    if (use_mx8_sb_sc4() && use_mx8_sb_exc4()) {
                        launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, false, true, true>,
                            W.N / 32, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd_fb, W.scale, static_cast<void*>(Y), M, W.N, 16.0f, 1.0f / 16.0f);
                    } else if (use_mx8_sb_sc4()) {
                        launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, false, true, false>,
                            W.N / 32, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd_fb, W.scale, static_cast<void*>(Y), M, W.N, 16.0f, 1.0f / 16.0f);
                    } else {
                        launch_maybe_pdl(gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, false, false, false>,
                            W.N / 32, 128, 0, stream, pdl, X, sbt, W.mx8_sb_meta, wd_fb, W.scale, static_cast<void*>(Y), M, W.N, 16.0f, 1.0f / 16.0f);
                    }
                } else if (can_sb_sc) {
                    if (sb_ln) gemv_mxfp8_sb_ln_sc_k<4, false, false, 2, false><<<W.N / 32, 128, 0, stream>>>(X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N);
                    else       gemv_mxfp8_sb_soa_kernel_cutlass<4, false, false, 2><<<W.N / 32, 128, 0, stream>>>(X, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N);
                } else if (accumulate_y) gemv_mxfp8_kernel_cutlass<4, true, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else                     gemv_mxfp8_kernel_cutlass<4, false, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else {
                if (accumulate_y) dispatch_mxfp8_tc<true,  false>(X, W, Y, M, stream);
                else              dispatch_mxfp8_tc<false, false>(X, W, Y, M, stream);
            }
        } else if (is_int4_quant(W.mode)) {
            const uint8_t* wd = static_cast<const uint8_t*>(W.data);
            const auto* wm = reinterpret_cast<const __nv_bfloat162*>(W.scale);
            int tc_grid = (W.N + 31) / 32;
            if (W.mode == WeightQuantMode::INT4_G16) {
                if (M == 1) {
                    if (accumulate_y) gemv_int4_kernel_cutlass<16, 1, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel_cutlass<16, 1, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 4) {
                    if (accumulate_y) gemv_int4_kernel_cutlass<16, 4, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel_cutlass<16, 4, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 16) {
                    if (accumulate_y) gemv_int4_tc_kernel_cutlass<16, 1, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel_cutlass<16, 1, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else {
                    if (accumulate_y) gemv_int4_tc_kernel_cutlass<16, 2, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel_cutlass<16, 2, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                }
            } else {
                if (M == 1) {
                    if (accumulate_y) gemv_int4_kernel_cutlass<32, 1, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel_cutlass<32, 1, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 4) {
                    if (accumulate_y) gemv_int4_kernel_cutlass<32, 4, true,  false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_kernel_cutlass<32, 4, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else if (M <= 16) {
                    if (accumulate_y) gemv_int4_tc_kernel_cutlass<32, 1, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel_cutlass<32, 1, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                } else {
                    if (accumulate_y) gemv_int4_tc_kernel_cutlass<32, 2, true,  false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                    else              gemv_int4_tc_kernel_cutlass<32, 2, false, false><<<tc_grid, 128, 0, stream>>>(X, wd, wm, Y, M, W.N, W.K);
                }
            }
        } else {
            if (M == 1) {
                if (accumulate_y) gemv_mxfp4_kernel_cutlass<1, true><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_kernel_cutlass<1, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else if (M == 2) {
                if (accumulate_y) gemv_mxfp4_kernel_cutlass<4, true><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_kernel_cutlass<4, false><<<grid, warps * 32, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            } else {
                int tc_grid = (W.N + 31) / 32;
                if (accumulate_y) gemv_mxfp4_tc_kernel_cutlass<true, false><<<tc_grid, 128, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
                else              gemv_mxfp4_tc_kernel_cutlass<false, false><<<tc_grid, 128, 0, stream>>>(X, static_cast<const uint8_t*>(W.data), W.scale, Y, M, W.N, W.K);
            }
        }
        return;
    }

    // Prefill path (M > 16): saturate SM120 / SM121 Tensor Cores via cached cuBLAS GEMM!
    (void)lt_handle;
    if (W.mode == WeightQuantMode::BF16) {
        run_cublas_bf16_gemm_impl(X, static_cast<const __nv_bfloat16*>(W.data), Y,
                                  M, W.N, W.K, W.N, accumulate_y, stream);
        return;
    }
    // Round 3 Bet 1A: Bitwise-identical VRAM-gated BF16 shadow residency (eliminates 38.7 ms/4K dequant!)
    if (W.bf16_shadow != nullptr) {
        run_cublas_bf16_gemm_impl(X, W.bf16_shadow, Y,
                                  M, W.N, W.K, W.N, accumulate_y, stream);
        return;
    }

    // Tiled on-the-fly dequant -> cuBLAS Tensor Core GEMM!
    // CRITICAL: round tile rows DOWN to a multiple of 128 so every tile is 16-byte / Tensor-Core aligned!
    int raw_tile_rows = static_cast<int>(scratch_bytes / (static_cast<size_t>(W.K) * sizeof(__nv_bfloat16)));
    int aligned_tile_rows = (raw_tile_rows >= 128) ? ((raw_tile_rows / 128) * 128) : raw_tile_rows;
    int max_tile_rows = std::max(1, std::min(W.N, aligned_tile_rows));

    for (int n0 = 0; n0 < W.N; n0 += max_tile_rows) {
        int nr = std::min(max_tile_rows, W.N - n0);
        int64_t total_blks = static_cast<int64_t>(nr) * (W.K / 32);
        constexpr int BLKS_PER_CTA = 16; // 256 threads / 16 threads per MX block
        int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
        if (W.mode == WeightQuantMode::MXFP8) {
            dequant_mxfp8_to_bf16_kernel_cutlass<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * W.K,
                W.scale + static_cast<int64_t>(n0) * (W.K / 32),
                scratch_w_bf16, nr, W.K);
        } else if (is_int4_quant(W.mode)) {
            int gs = int4_group_size(W.mode);
            launch_dequant_int4_rows(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * (W.K / 2),
                W.scale + static_cast<int64_t>(n0) * (W.K / gs) * 4,
                scratch_w_bf16, nr, W.K, gs, stream);
        } else {
            dequant_mxfp4_to_bf16_kernel_cutlass<<<grid, 256, 0, stream>>>(
                static_cast<const uint8_t*>(W.data) + static_cast<int64_t>(n0) * (W.K / 2),
                W.scale + static_cast<int64_t>(n0) * (W.K / 32),
                scratch_w_bf16, nr, W.K);
        }
        run_cublas_bf16_gemm_impl(X, scratch_w_bf16, Y + n0,
                                  M, nr, W.K, W.N, accumulate_y, stream);
    }
}

void launch_linear_bf16_kslice_accum(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K_full, int k_offset, int K_slice,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K_slice <= 0) return;
    cublasHandle_t handle = get_cached_cublas_handle(stream);
    float alpha = 1.0f;
    float beta  = 1.0f;
    NC_CUBLAS_CHECK(cublasGemmEx(
        handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K_slice,
        &alpha,
        W + k_offset, CUDA_R_16BF, K_full,
        X + k_offset, CUDA_R_16BF, K_full,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void launch_linear_bf16_dual_kcoop(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float* Y_gate_f32,
    int N_gate,
    const __nv_bfloat16* W_down,
    __nv_bfloat16* Y_down_bf16,
    int N_down,
    int M, int K,
    cudaStream_t stream)
{
    if (M <= 0 || (N_gate + N_down) <= 0 || K <= 0) return;
    const int grid = N_gate + N_down;
    if (M == 1)      gemv_bf16_kcoop_dual_kernel_cutlass<8, 1> <<<grid, 256, 0, stream>>>(X, W_gate, Y_gate_f32, N_gate, W_down, Y_down_bf16, N_down, M, K);
    else if (M <= 4) gemv_bf16_kcoop_dual_kernel_cutlass<8, 4> <<<grid, 256, 0, stream>>>(X, W_gate, Y_gate_f32, N_gate, W_down, Y_down_bf16, N_down, M, K);
    else if (M <= 8) gemv_bf16_kcoop_dual_kernel_cutlass<8, 8> <<<grid, 256, 0, stream>>>(X, W_gate, Y_gate_f32, N_gate, W_down, Y_down_bf16, N_down, M, K);
    else             gemv_bf16_kcoop_dual_kernel_cutlass<4, 16><<<grid, 128, 0, stream>>>(X, W_gate, Y_gate_f32, N_gate, W_down, Y_down_bf16, N_down, M, K);
}

void launch_linear_bf16_nosplitk(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;
    const __nv_bfloat16* wd = static_cast<const __nv_bfloat16*>(W.data);
    const int warps = (W.N <= 192) ? 1 : ((W.N <= 512) ? 2 : 4);
    int grid = (W.N + warps - 1) / warps;
    if (W.K == 5632 && W.N <= 1536 && M <= 16) {
        // Flash R4: K-cooperative BF16 GEMV on routed_down_proj (N=384 sharded & N=1536 full -> bit-exact!)
        dispatch_bf16_kcoop<false, false>(X, wd, Y, M, W.N, W.K, stream);
    } else if (M == 1) {
        gemv_bf16_kernel_cutlass<1, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else if (M <= 4) {
        gemv_bf16_kernel_cutlass<4, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else if (M <= 16 && (W.K % 16 == 0) && env_dense_bf16_tc()) {
        // BN=8 (1 warp/CTA, 48 CTAs for N=384) saturates all 48 GB10 SMs with identical K-accumulation to N=1536!
        gemv_bf16_tc_kernel_cutlass<1, 8, false, false><<<(W.N + 7) / 8, 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else if (M <= 32 && (W.K % 16 == 0) && env_dense_bf16_tc()) {
        gemv_bf16_tc_kernel_cutlass<2, 8, false, false><<<(W.N + 7) / 8, 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else if (M <= 8) {
        gemv_bf16_kernel_cutlass<8, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else if (M <= 16) {
        gemv_bf16_kernel_cutlass<16, false, false><<<grid, warps * 32, 0, stream>>>(X, wd, Y, M, W.N, W.K);
    } else {
        run_cublas_bf16_gemm_impl(X, wd, Y, M, W.N, W.K, W.N, false, stream);
    }
}

void launch_dequant_mxfp8_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp8_to_bf16_kernel_cutlass<<<grid, 256, 0, stream>>>(
        W_data, W_scale, dst_bf16, rows, K);
}

void launch_pack_mxfp8_scales_lt(
    const uint8_t* src_flat_scale,
    uint8_t* dst_scale_lt,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((N + 127) / 128) * 128;
    int64_t total = static_cast<int64_t>(sf_rows) * (K / 32);
    int grid = static_cast<int>((total + 255) / 256);
    pack_mxfp8_scales_lt_kernel_cutlass<<<grid, 256, 0, stream>>>(
        src_flat_scale, dst_scale_lt, N, K, sf_rows);
}

void launch_quantize_bf16_to_mxfp8_lt(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int M, int K,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((M + 127) / 128) * 128;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 64; // 256 threads / 4 threads per 32-block
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    quantize_bf16_to_mxfp8_lt_kernel_cutlass<<<grid, 256, 0, stream>>>(
        src_bf16, dst_fp8, dst_scale_lt, M, K, sf_rows);
}

bool check_mxfp8_lt_plan(
    cublasLtHandle_t lt_handle,
    int M, int N, int K,
    bool accumulate_y)
{
    Mx8CachedPlan* p = get_or_create_mx8_plan(lt_handle, M, N, K, accumulate_y);
    return (p != nullptr && p->valid);
}

bool launch_cublaslt_mxfp8_gemm(
    cublasLtHandle_t lt_handle,
    const uint8_t* X_fp8,
    const uint8_t* X_scale_lt,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream)
{
    if (W.mode != WeightQuantMode::MXFP8 || W.scale_lt == nullptr) return false;
    Mx8CachedPlan* plan = get_or_create_mx8_plan(lt_handle, M, W.N, W.K, accumulate_y);
    if (plan == nullptr || !plan->valid) return false;

    size_t ws_bytes = 0;
    void* ws = get_cached_cublas_ws(&ws_bytes);

    std::lock_guard<std::mutex> lk(g_mx8_plan_mu);
    const void* a_sf_ptr = W.scale_lt;
    const void* b_sf_ptr = X_scale_lt;
    NC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf_ptr, sizeof(a_sf_ptr)));
    NC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf_ptr, sizeof(b_sf_ptr)));

    float alpha = 1.0f;
    float beta  = accumulate_y ? 1.0f : 0.0f;

    // Round 5 v5.5 + R3 Astra #4: Empirically select fastest Blackwell splitk==1,red==0 tile on canonical warmup M
    // (2048, 4096, 8192, 16384) and share winning algo across the M_bucket (zero live-prompt autotune overhead!).
    if (!plan->tuned && !accumulate_y && plan->num_cands > 1 &&
        (M == 2048 || M == 4096 || M == 8192 || M == 16384)) {
        float best_ms = 1e30f;
        int best_idx = 0;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int ci = 0; ci < plan->num_cands; ++ci) {
            cublasStatus_t wst = cublasLtMatmul(
                lt_handle, plan->desc, &alpha,
                W.data, plan->a_desc, X_fp8, plan->b_desc, &beta,
                Y, plan->c_desc, Y, plan->d_desc,
                &plan->cands[ci], ws, ws_bytes, stream);
            if (wst != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, stream);
            for (int rep = 0; rep < 3; ++rep) {
                cublasLtMatmul(
                    lt_handle, plan->desc, &alpha,
                    W.data, plan->a_desc, X_fp8, plan->b_desc, &beta,
                    Y, plan->c_desc, Y, plan->d_desc,
                    &plan->cands[ci], ws, ws_bytes, stream);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 1e30f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) {
                best_ms = ms;
                best_idx = ci;
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        plan->algo  = plan->cands[best_idx];
        plan->tuned = true;
        g_mx8_bucket_best[Mx8BucketKey{mx8_m_bucket(M), W.N, W.K}] = plan->algo;
    }

    cublasStatus_t st = cublasLtMatmul(
        lt_handle, plan->desc, &alpha,
        W.data, plan->a_desc,
        X_fp8,  plan->b_desc,
        &beta,
        Y, plan->c_desc,
        Y, plan->d_desc,
        &plan->algo, ws, ws_bytes, stream);
    return (st == CUBLAS_STATUS_SUCCESS);
}

void launch_dequant_mxfp4_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream)
{
    int64_t total_blks = static_cast<int64_t>(rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp4_to_bf16_kernel_cutlass<<<grid, 256, 0, stream>>>(
        W_data, W_scale, dst_bf16, rows, K);
}

void launch_dequant_mxfp4_experts_batch(
    const uint8_t* W_data_base,
    const uint8_t* W_scale_base,
    const int32_t* d_expert_ids,
    __nv_bfloat16* dst_bf16_base,
    int num_experts_batch, int rows, int K,
    cudaStream_t stream)
{
    if (num_experts_batch <= 0) return;
    int64_t total_blks = static_cast<int64_t>(num_experts_batch) * rows * (K / 32);
    constexpr int BLKS_PER_CTA = 16;
    int grid = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    dequant_mxfp4_experts_batch_kernel_cutlass<<<grid, 256, 0, stream>>>(
        W_data_base, W_scale_base, d_expert_ids, dst_bf16_base,
        num_experts_batch, rows, K);
}

void launch_cublas_bf16_gemm(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K, int ldy,
    bool accumulate_y,
    cudaStream_t stream)
{
    run_cublas_bf16_gemm_impl(X, W, Y, M, N, K, ldy, accumulate_y, stream);
}

void launch_linear_f32_out(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    float* Y_f32,
    int M,
    cudaStream_t stream)
{
    if (M <= 0 || W.N <= 0 || W.K <= 0) return;

    if (W.mode == WeightQuantMode::FITQ2) {
        launch_fitq_linear_f32_out(X, W, Y_f32, M, stream);
        return;
    }

    // Fast cuBLAS Tensor Core path for BF16 router gate during prefill (M > 32, or M > 16 if TC disabled)!
    const int bf16_tc_max = (env_dense_bf16_tc() && (W.K % 16 == 0)) ? 32 : 16;
    if (M > bf16_tc_max && W.mode == WeightQuantMode::BF16) {
        run_cublas_bf16_to_f32_gemm_impl(
            X, static_cast<const __nv_bfloat16*>(W.data), Y_f32, M, W.N, W.K, stream);
        return;
    }

    const int warps = (W.N <= 192) ? 1 : ((W.N <= 512) ? 2 : 4);
    int grid = (W.N + warps - 1) / warps;
    const int step_m = (W.mode == WeightQuantMode::MXFP8 || is_int4_quant(W.mode) || (W.mode == WeightQuantMode::BF16 && bf16_tc_max == 32)) ? 32 : 16;
    for (int m0 = 0; m0 < M; m0 += step_m) {
        int mb = std::min(step_m, M - m0);
        const __nv_bfloat16* xm = X + static_cast<int64_t>(m0) * W.K;
        float* ym = Y_f32 + static_cast<int64_t>(m0) * W.N;
        if (W.mode == WeightQuantMode::BF16) {
            if (W.K == 5632 && W.N <= 512 && mb <= 16) {
                // Flash R4: K-cooperative BF16 GEMV for sharded router_gate [128x5632] (2.5-2.9x faster, bit-exact!)
                dispatch_bf16_kcoop<false, true>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K, stream);
            } else if (mb == 1) gemv_bf16_kernel_cutlass<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else if (mb <= 4) gemv_bf16_kernel_cutlass<4, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else if ((W.K % 16 == 0) && env_dense_bf16_tc()) {
                dispatch_bf16_tc<false, true>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K, stream);
            } else if (mb <= 8) gemv_bf16_kernel_cutlass<8, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
            else              gemv_bf16_kernel_cutlass<16, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const __nv_bfloat16*>(W.data), ym, mb, W.N, W.K);
        } else if (W.mode == WeightQuantMode::MXFP8) {
            const bool can_sb_f32 = use_mx8_sb() && (W.K == 3072) && ((W.N % 32) == 0) &&
                                    (W.mx8_sb_tiles != nullptr) && (W.mx8_sb_meta != nullptr);
            const bool sb_ln_f = use_mx8_sb_ln();
            if (mb == 1) {
                if (can_sb_f32) {
                    if (sb_ln_f) gemv_mxfp8_sb_ln_sc_k<1, false, true, 2, false><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    else         gemv_mxfp8_sb_soa_kernel_cutlass<1, false, true, 2><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                } else gemv_mxfp8_kernel_cutlass<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            } else if (mb <= 4) {
                if (can_sb_f32 && sb_ln_f && use_mx8_sb_m24_tc() && W.mx8_rebase_ok && env_mxfp8_rebase()) {
                    if (use_mx8_sb_sc4() && use_mx8_sb_exc4()) {
                        gemv_mxfp8_tc_v2_sb_ln_k<1, true, 4, 5, false, true, true><<<W.N / 32, 128, 0, stream>>>(
                            xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta,
                            static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    } else if (use_mx8_sb_sc4()) {
                        gemv_mxfp8_tc_v2_sb_ln_k<1, true, 4, 5, false, true, false><<<W.N / 32, 128, 0, stream>>>(
                            xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta,
                            static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    } else {
                        gemv_mxfp8_tc_v2_sb_ln_k<1, true, 4, 5, false, false, false><<<W.N / 32, 128, 0, stream>>>(
                            xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta,
                            static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    }
                } else if (can_sb_f32) {
                    if (sb_ln_f) gemv_mxfp8_sb_ln_sc_k<4, false, true, 1, false><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    else         gemv_mxfp8_sb_soa_kernel_cutlass<4, false, true, 1><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                } else gemv_mxfp8_kernel_cutlass<4, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            } else if (mb <= 5 && !use_lm_m5_tc()) {
                if (can_sb_f32) {
                    if (sb_ln_f) gemv_mxfp8_sb_ln_sc_k<6, false, true, 1, false><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                    else         gemv_mxfp8_sb_soa_kernel_cutlass<6, false, true, 1><<<W.N / 32, 128, 0, stream>>>(xm, static_cast<const SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N);
                } else gemv_mxfp8_kernel_cutlass<6, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            } else {
                dispatch_mxfp8_tc<false, true>(xm, W, ym, mb, stream);
            }
        } else if (is_int4_quant(W.mode)) {
            const uint8_t* wd = static_cast<const uint8_t*>(W.data);
            const auto* wm = reinterpret_cast<const __nv_bfloat162*>(W.scale);
            int tc_grid = (W.N + 31) / 32;
            if (W.mode == WeightQuantMode::INT4_G16) {
                if (mb == 1)       gemv_int4_kernel_cutlass<16, 1, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 4)  gemv_int4_kernel_cutlass<16, 4, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 16) gemv_int4_tc_kernel_cutlass<16, 1, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else               gemv_int4_tc_kernel_cutlass<16, 2, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
            } else {
                if (mb == 1)       gemv_int4_kernel_cutlass<32, 1, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 4)  gemv_int4_kernel_cutlass<32, 4, false, true><<<grid, warps * 32, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else if (mb <= 16) gemv_int4_tc_kernel_cutlass<32, 1, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
                else               gemv_int4_tc_kernel_cutlass<32, 2, false, true><<<tc_grid, 128, 0, stream>>>(xm, wd, wm, ym, mb, W.N, W.K);
            }
        } else {
            if (mb == 1)      gemv_mxfp4_kernel_cutlass<1, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else if (mb == 2) gemv_mxfp4_kernel_cutlass<2, false, true><<<grid, warps * 32, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
            else              gemv_mxfp4_tc_kernel_cutlass<false, true><<<(W.N + 31) / 32, 128, 0, stream>>>(xm, static_cast<const uint8_t*>(W.data), W.scale, ym, mb, W.N, W.K);
        }
    }
}

void set_mx8_sb_override(int mode) { g_mx8_sb_ovr = mode; }
void set_mx8_sb_ln_override(int mode) { g_mx8_sb_ln_ovr = mode; }
void set_mx8_sb_sc4_override(int mode) { g_mx8_sb_sc4_ovr = mode; }
void set_mx8_sb_exc4_override(int mode) { g_mx8_sb_exc4_ovr = (mode != 0) ? 1 : 0; }
void set_mx8_sb_m24_tc_override(int mode) { g_mx8_sb_m24_tc_ovr = mode; }
void set_lm_m5_tc_override(int mode) { g_lm_m5_tc_ovr = mode; }
void set_bf16_p12_up_override(int mode) { g_bf16_p12_up_ovr = mode; }
void set_dense_w2_sp_override(int mode) { g_dense_w2_sp_ovr = mode; }

bool launch_linear_mx8_sb_relu2(
    const __nv_bfloat16* X, const LinearWeight& W, __nv_bfloat16* Y,
    int M, float clamp_scale, cudaStream_t stream)
{
    if (M <= 0 || M > 32 || !use_mx8_sb() || !use_mx8_sb_ln() ||
        W.mode != WeightQuantMode::MXFP8 || W.K != 3072 || (W.N % 32) != 0 ||
        !W.mx8_rebase_ok || !env_mxfp8_rebase() ||
        W.mx8_sb_tiles == nullptr || W.mx8_sb_meta == nullptr) return false;
    const auto* wt = static_cast<const SbTileK128*>(W.mx8_sb_tiles);
    const auto* wd = static_cast<const uint8_t*>(W.data);
    float inv_cs = 1.0f / clamp_scale;
    int g = W.N / 32;
    const bool sc4 = use_mx8_sb_sc4();
    const bool ex4 = sc4 && use_mx8_sb_exc4();
    if (M == 1) {
        gemv_mxfp8_sb_ln_sc_k<1, false, false, 2, true><<<g, 128, 0, stream>>>(
            X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    } else if (M <= 4 && use_mx8_sb_m24_tc()) {
        if (ex4)      gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, true, true,  true><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else if (sc4) gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, true, true,  false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else          gemv_mxfp8_tc_v2_sb_ln_k<1, false, 4, 5, true, false, false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    } else if (M <= 4) {
        gemv_mxfp8_sb_ln_sc_k<4, false, false, 2, true><<<g, 128, 0, stream>>>(
            X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    } else if (M <= 8) {
        if (ex4)      gemv_mxfp8_tc_v2_sb_ln_k<1, false, 8, 4, true, true,  true><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else if (sc4) gemv_mxfp8_tc_v2_sb_ln_k<1, false, 8, 4, true, true,  false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else          gemv_mxfp8_tc_v2_sb_ln_k<1, false, 8, 4, true, false, false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    } else if (M <= 16) {
        if (ex4)      gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true, true,  true><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else if (sc4) gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true, true,  false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else          gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, true, false, false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    } else {
        if (ex4)      gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true, true,  true><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else if (sc4) gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true, true,  false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
        else          gemv_mxfp8_tc_v2_sb_ln_k<2, false, 32, 3, true, false, false><<<g, 128, 0, stream>>>(X, wt, W.mx8_sb_meta, wd, W.scale, Y, M, W.N, clamp_scale, inv_cs);
    }
    return true;
}

size_t mx8_sb3072_tiles_bytes(int N) {
    return static_cast<size_t>(N / 32) * 24ULL * sizeof(SbTileK128);
}

size_t mx8_sb3072_meta_bytes(int N) {
    return static_cast<size_t>(N) * 128ULL;
}

void launch_build_mx8_sb3072(const LinearWeight& W, void* d_tiles, uint8_t* d_meta, cudaStream_t stream) {
    if (W.mode != WeightQuantMode::MXFP8 || W.K != 3072 || (W.N % 32) != 0 || !d_tiles || !d_meta) return;
    int grid = (W.N + 3) / 4;
    if (use_mx8_sb_ln()) {
        build_mx8_sb3072_ln_kernel_cutlass<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W.data), W.scale,
            static_cast<SbTileK128*>(d_tiles), d_meta, W.N, use_mx8_sb_254());
    } else {
        build_mx8_sb3072_kernel_cutlass<<<grid, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W.data), W.scale,
            static_cast<SbTileK128*>(d_tiles), d_meta, W.N);
    }
}

void launch_build_mx8_kmajor_w2(const LinearWeight& W, uint8_t* d_w_kmaj, uint8_t* d_s_kmaj, cudaStream_t stream) {
    if (W.mode != WeightQuantMode::MXFP8 || (W.K % 32) != 0 || !d_w_kmaj || !d_s_kmaj) return;
    dim3 g(W.K / 32, (W.N + 127) / 128);
    build_mx8_kmajor_w2_kernel_cutlass<<<g, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W.data), W.scale, d_w_kmaj, d_s_kmaj, W.N, W.K);
}

void launch_sparse_dense_w2_mxfp8(
    const __nv_bfloat16* X, const LinearWeight& W, __nv_bfloat16* Y,
    int M, uint32_t* d_mask, float* d_part, cudaStream_t stream)
{
    if (M <= 0 || M > 4 || !use_dense_w2_sp() || !W.mx8_kmaj_data || !W.mx8_kmaj_scale || !d_mask || !d_part) return;
    int nb = W.K >> 5;
    dense_w2_build_mask_kernel_cutlass<<<nb, 32, 0, stream>>>(X, d_mask, M, W.K);
    dim3 gp((W.N / 4 + 127) / 128, 32);
    if (M == 1)      dense_w2_sparse_part_v4_kernel_cutlass<1><<<gp, 128, 0, stream>>>(X, d_mask, W.mx8_kmaj_data, W.mx8_kmaj_scale, d_part, M, W.N, W.K);
    else             dense_w2_sparse_part_v4_kernel_cutlass<4><<<gp, 128, 0, stream>>>(X, d_mask, W.mx8_kmaj_data, W.mx8_kmaj_scale, d_part, M, W.N, W.K);
    dense_w2_sparse_red_kernel_cutlass<<<dim3((W.N + 127) / 128, M), 128, 0, stream>>>(d_part, Y, M, W.N);
}

int launch_test_r4_mx8_sb_parity(cudaStream_t stream) {
    constexpr int N = 512, K = 3072, NB = 96;
    std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
    uint32_t rng = 0xCAFEBABEu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int n = 0; n < N; ++n) {
        // Test normal (span<=3, ~36 exc), exact boundary (n_exc==68), span>3 fallback, and n_exc>68 fallback!
        uint8_t base = 114u;
        bool wide = (n >= 448 && n < 480);
        for (int b = 0; b < NB; ++b) hs[size_t(n) * NB + b] = static_cast<uint8_t>(base + (wide ? (nx() % 6u) : (nx() % 4u)));
        for (int k = 0; k < K; ++k) {
            uint8_t sgn = (nx() & 1u) << 7;
            uint8_t r = static_cast<uint8_t>(nx() & 0x3Fu);
            if (r == 0x3Fu) r = 0x3Eu; // avoid E4M3 NaN
            hw[size_t(n) * K + k] = sgn | 0x40u | r;
        }
        int n_exc_target = (n >= 480 && n < 496) ? 68 : ((n >= 496) ? 80 : int(nx() % 55u));
        for (int i = 0; i < n_exc_target; ++i) {
            int pos = (i * 37 + n * 13) % K;
            hw[size_t(n) * K + pos] &= ~0x40u;
        }
    }
    std::vector<__nv_bfloat16> hx(32 * K);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);

    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8; W.mx8_rebase_ok = true;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta, mx8_sb3072_meta_bytes(N)));
    NC_CUDA_CHECK(cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    launch_build_mx8_sb3072(W, W.mx8_sb_tiles, W.mx8_sb_meta, stream);

    __nv_bfloat16 *dx, *dyb0, *dyb1;
    float *dyf0, *dyf1;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dyb0, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyb1, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyf0, size_t(32) * N * 4));
    NC_CUDA_CHECK(cudaMalloc(&dyf1, size_t(32) * N * 4));

    int saved = g_mx8_sb_ovr;
    int diffs = 0;
    std::vector<uint16_t> hb_m4_r0;
    std::vector<uint32_t> hf_m4_r0;
    for (int M : {4, 1, 2, 3, 5, 6, 9, 16, 17, 24, 32}) {
        // Test BF16 launch_linear
        g_mx8_sb_ovr = 0;
        launch_linear(nullptr, dx, W, dyb0, nullptr, 0, M, false, stream);
        g_mx8_sb_ovr = 1;
        launch_linear(nullptr, dx, W, dyb1, nullptr, 0, M, false, stream);
        // Test F32 launch_linear_f32_out
        g_mx8_sb_ovr = 0;
        launch_linear_f32_out(dx, W, dyf0, M, stream);
        g_mx8_sb_ovr = 1;
        launch_linear_f32_out(dx, W, dyf1, M, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hb0(size_t(M) * N), hb1(size_t(M) * N);
        std::vector<uint32_t> hf0(size_t(M) * N), hf1(size_t(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(hb0.data(), dyb0, hb0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb1.data(), dyb1, hb1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf0.data(), dyf0, hf0.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf1.data(), dyf1, hf1.size() * 4, cudaMemcpyDeviceToHost));
        if (M >= 6) {
            for (size_t i = 0; i < hb0.size(); ++i) if (hb0[i] != hb1[i]) ++diffs;
            for (size_t i = 0; i < hf0.size(); ++i) if (hf0[i] != hf1[i]) ++diffs;
        } else {
            // M=1 scalar ln vs raw scalar (<=1e-5 rel, <=1 ULP); M=2..4 TC ln vs raw scalar
            // (MMA 3072-elem reduction order <=5e-5 rel, <=2 ULP) + exact 0-bit batch invariance across M=2..4!
            int ulp_lim = (M >= 2 && use_mx8_sb_ln() && use_mx8_sb_m24_tc()) ? 2 : 1;
            float rel_lim = (M >= 2 && use_mx8_sb_ln() && use_mx8_sb_m24_tc()) ? 5e-5f : 1e-5f;
            for (size_t i = 0; i < hb0.size(); ++i) {
                int ulp = std::abs(static_cast<int>(hb0[i]) - static_cast<int>(hb1[i]));
                if (ulp > ulp_lim) ++diffs;
            }
            for (size_t i = 0; i < hf0.size(); ++i) {
                float a, b;
                std::memcpy(&a, &hf0[i], 4);
                std::memcpy(&b, &hf1[i], 4);
                float rel = std::fabs(a - b) / std::max(1.0f, std::fabs(a));
                if (!(rel <= rel_lim)) ++diffs;
            }
            if (M == 4) {
                hb_m4_r0.assign(hb1.begin(), hb1.begin() + N);
                hf_m4_r0.assign(hf1.begin(), hf1.begin() + N);
            } else if (M >= 2 && M <= 3) {
                for (int i = 0; i < N; ++i) {
                    if (hb1[i] != hb_m4_r0[i]) ++diffs;
                    if (hf1[i] != hf_m4_r0[i]) ++diffs;
                }
            }
        }
    }
    g_mx8_sb_ovr = saved;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
    cudaFree(dx); cudaFree(dyb0); cudaFree(dyb1); cudaFree(dyf0); cudaFree(dyf1);
    return diffs;
}

int launch_test_r4_dense_w2_sp_parity(cudaStream_t stream) {
    constexpr int N = 3072, K = 12288, NB = K / 32;
    std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
    uint32_t rng = 0xDEADBEEFu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : hw) { uint8_t r = static_cast<uint8_t>(nx() & 0x7Eu); b = r; }
    for (auto& b : hs) b = static_cast<uint8_t>(114u + (nx() % 6u));
    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_kmaj_data, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_kmaj_scale, hs.size()));
    NC_CUDA_CHECK(cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    launch_build_mx8_kmajor_w2(W, W.mx8_kmaj_data, W.mx8_kmaj_scale, stream);

    __nv_bfloat16 *dx, *dy0, *dy1; uint32_t* dmask; float* dpart;
    NC_CUDA_CHECK(cudaMalloc(&dx, size_t(4) * K * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy0, size_t(4) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy1, size_t(4) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dmask, NB * 4));
    NC_CUDA_CHECK(cudaMalloc(&dpart, size_t(4) * 32 * N * 4));
    int saved = g_dense_w2_sp_ovr;
    g_dense_w2_sp_ovr = 1;
    int diffs = 0;
    for (int M : {1, 2, 3, 4}) {
        std::vector<__nv_bfloat16> hx(size_t(M) * K, __float2bfloat16(0.0f));
        for (size_t i = 0; i < hx.size(); ++i) {
            if ((nx() % 100u) < 28u) hx[i] = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);
        }
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        launch_linear(nullptr, dx, W, dy0, nullptr, 0, M, false, stream);
        launch_sparse_dense_w2_mxfp8(dx, W, dy1, M, dmask, dpart, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h0(size_t(M) * N), h1(size_t(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
    }
    g_dense_w2_sp_ovr = saved;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_kmaj_data); cudaFree(W.mx8_kmaj_scale);
    cudaFree(dx); cudaFree(dy0); cudaFree(dy1); cudaFree(dmask); cudaFree(dpart);
    return diffs;
}

void set_bf16_p12_override(int mode) { g_bf16_p12_ovr = mode; }

size_t bf16_p12_tiles_bytes(int N, int K) {
    return static_cast<size_t>(N / 32) * static_cast<size_t>(K / 128) * sizeof(Bf16P12Tile);
}

size_t bf16_p12_meta_bytes(int N) {
    return static_cast<size_t>(N) * sizeof(Bf16P12Meta);
}

void launch_build_bf16_p12(
    const __nv_bfloat16* W_bf16, void* d_tiles, uint8_t* d_meta, int N, int K, cudaStream_t stream)
{
    if (!W_bf16 || !d_tiles || !d_meta || (N % 32) != 0 || (K % 128) != 0) return;
    int grid = (N + 3) / 4;
    build_bf16_p12_kernel_cutlass<<<grid, 128, 0, stream>>>(
        W_bf16, static_cast<Bf16P12Tile*>(d_tiles), reinterpret_cast<Bf16P12Meta*>(d_meta), N, K);
}

bool launch_linear_bf16_p12_f32_out(
    const __nv_bfloat16* X, const void* W_tiles, const uint8_t* W_meta,
    const __nv_bfloat16* W_raw_fb, float* Y_f32, int M, int N, int K, cudaStream_t stream)
{
    if (get_bf16_p12_mode() < 1 || M <= 0 || M > 32 || !W_tiles || !W_meta || (N % 32) != 0) return false;
    int g = N / 32;
    const auto* wt = static_cast<const Bf16P12Tile*>(W_tiles);
    const auto* wm = reinterpret_cast<const Bf16P12Meta*>(W_meta);
    if (K == 3072) {
        if (M <= 16) bf16_p12_soa_tc_k<1, 3072, true><<<g, 128, 0, stream>>>(X, wt, wm, W_raw_fb, Y_f32, M, N);
        else         bf16_p12_soa_tc_k<2, 3072, true><<<g, 128, 0, stream>>>(X, wt, wm, W_raw_fb, Y_f32, M, N);
        return true;
    }
    if (K == 768) {
        if (!use_bf16_p12_up()) return false;
        if (M <= 16) bf16_p12_soa_tc_k<1, 768, true><<<g, 128, 0, stream>>>(X, wt, wm, W_raw_fb, Y_f32, M, N);
        else         bf16_p12_soa_tc_k<2, 768, true><<<g, 128, 0, stream>>>(X, wt, wm, W_raw_fb, Y_f32, M, N);
        return true;
    }
    return false;
}

bool launch_linear_bf16_p12_dual(
    const __nv_bfloat16* X,
    const void* Wg_tiles, const uint8_t* Wg_meta, const __nv_bfloat16* Wg_raw_fb, float* Yg_f32, int Ng,
    const void* Wd_tiles, const uint8_t* Wd_meta, const __nv_bfloat16* Wd_raw_fb, __nv_bfloat16* Yd_bf16, int Nd,
    int M, int K, cudaStream_t stream)
{
    if (get_bf16_p12_mode() < 2 || M <= 0 || M > 32 || K != 3072 ||
        !Wg_tiles || !Wg_meta || !Wd_tiles || !Wd_meta || (Ng % 32) != 0 || (Nd % 32) != 0) return false;
    if (use_bf16_p12_bn16()) {
        const bool pdl = use_nano_pdl();
        int grid = (Ng + Nd) / 16;
        const auto* wgt = static_cast<const Bf16P12Tile*>(Wg_tiles);
        const auto* wgm = reinterpret_cast<const Bf16P12Meta*>(Wg_meta);
        const auto* wdt = static_cast<const Bf16P12Tile*>(Wd_tiles);
        const auto* wdm = reinterpret_cast<const Bf16P12Meta*>(Wd_meta);
        if (M <= 16) {
            if (pdl) launch_maybe_pdl(bf16_p12_soa_tc_dual_bn16_k<1, true>, grid, 64, 0, stream, true, X, wgt, wgm, Wg_raw_fb, Yg_f32, Ng, wdt, wdm, Wd_raw_fb, Yd_bf16, Nd, M);
            else     bf16_p12_soa_tc_dual_bn16_k<1, false><<<grid, 64, 0, stream>>>(X, wgt, wgm, Wg_raw_fb, Yg_f32, Ng, wdt, wdm, Wd_raw_fb, Yd_bf16, Nd, M);
        } else {
            if (pdl) launch_maybe_pdl(bf16_p12_soa_tc_dual_bn16_k<2, true>, grid, 64, 0, stream, true, X, wgt, wgm, Wg_raw_fb, Yg_f32, Ng, wdt, wdm, Wd_raw_fb, Yd_bf16, Nd, M);
            else     bf16_p12_soa_tc_dual_bn16_k<2, false><<<grid, 64, 0, stream>>>(X, wgt, wgm, Wg_raw_fb, Yg_f32, Ng, wdt, wdm, Wd_raw_fb, Yd_bf16, Nd, M);
        }
    } else {
        int grid = (Ng + Nd) / 32;
        if (M <= 16) {
            bf16_p12_soa_tc_dual_k<1><<<grid, 128, 0, stream>>>(
                X, static_cast<const Bf16P12Tile*>(Wg_tiles), reinterpret_cast<const Bf16P12Meta*>(Wg_meta), Wg_raw_fb, Yg_f32, Ng,
                static_cast<const Bf16P12Tile*>(Wd_tiles), reinterpret_cast<const Bf16P12Meta*>(Wd_meta), Wd_raw_fb, Yd_bf16, Nd, M);
        } else {
            bf16_p12_soa_tc_dual_k<2><<<grid, 128, 0, stream>>>(
                X, static_cast<const Bf16P12Tile*>(Wg_tiles), reinterpret_cast<const Bf16P12Meta*>(Wg_meta), Wg_raw_fb, Yg_f32, Ng,
                static_cast<const Bf16P12Tile*>(Wd_tiles), reinterpret_cast<const Bf16P12Meta*>(Wd_meta), Wd_raw_fb, Yd_bf16, Nd, M);
        }
    }
    return true;
}

int launch_test_r5_bf16_p12_parity(cudaStream_t stream) {
    int diffs = 0;
    uint32_t rng = 0xB16F1255u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto make_w = [&](int N, int K, std::vector<__nv_bfloat16>& hw) {
        hw.resize(size_t(N) * K);
        for (int n = 0; n < N; ++n) {
            uint16_t base = 114u;
            for (int k = 0; k < K; ++k) {
                uint16_t s = static_cast<uint16_t>((nx() & 1u) << 15);
                uint16_t e = static_cast<uint16_t>(base + (nx() % 16u));
                uint16_t m = static_cast<uint16_t>(nx() & 0x7Fu);
                hw[size_t(n) * K + k] = __ushort_as_bfloat16(s | (e << 7) | m);
            }
            int ne = (n % 8 == 0) ? 0 : ((n % 8 == 6) ? 6 : ((n % 8 == 7) ? 8 : (n % 8)));
            for (int i = 0; i < ne; ++i) {
                int p = (i * 131 + n * 17) % K;
                hw[size_t(n) * K + p] = (i == 0 && (n & 1)) ? __ushort_as_bfloat16(0u) : __ushort_as_bfloat16(static_cast<uint16_t>((90u << 7) | (nx() & 0x7Fu)));
            }
        }
    };
    int saved = g_bf16_p12_ovr;
    g_bf16_p12_ovr = 2;

    for (int K : {3072, 768}) {
        int Ng = 256, Nd = 256;
        std::vector<__nv_bfloat16> hwg, hwd, hx(32 * K);
        make_w(Ng, K, hwg); make_w(Nd, K, hwd);
        for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 2001u) - 1000.0f) * 0.002f);
        __nv_bfloat16 *dwg, *dwd, *dx, *dyd0, *dyd1, *dyd2;
        float *dyg0, *dyg1, *dyg2;
        void *dtg, *dtd; uint8_t *dmg, *dmd;
        NC_CUDA_CHECK(cudaMalloc(&dwg, hwg.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&dwd, hwd.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dyg0, 32 * Ng * 4)); NC_CUDA_CHECK(cudaMalloc(&dyg1, 32 * Ng * 4)); NC_CUDA_CHECK(cudaMalloc(&dyg2, 32 * Ng * 4));
        NC_CUDA_CHECK(cudaMalloc(&dyd0, 32 * Nd * 2)); NC_CUDA_CHECK(cudaMalloc(&dyd1, 32 * Nd * 2)); NC_CUDA_CHECK(cudaMalloc(&dyd2, 32 * Nd * 2));
        NC_CUDA_CHECK(cudaMalloc(&dtg, bf16_p12_tiles_bytes(Ng, K))); NC_CUDA_CHECK(cudaMalloc(&dmg, bf16_p12_meta_bytes(Ng)));
        NC_CUDA_CHECK(cudaMalloc(&dtd, bf16_p12_tiles_bytes(Nd, K))); NC_CUDA_CHECK(cudaMalloc(&dmd, bf16_p12_meta_bytes(Nd)));
        NC_CUDA_CHECK(cudaMemcpy(dwg, hwg.data(), hwg.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dwd, hwd.data(), hwd.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        launch_build_bf16_p12(dwg, dtg, dmg, Ng, K, stream);
        launch_build_bf16_p12(dwd, dtd, dmd, Nd, K, stream);
        LinearWeight Wd{}; Wd.data = dwd; Wd.N = Nd; Wd.K = K; Wd.mode = WeightQuantMode::BF16;
        Wd.bf16_p12_tiles = dtd; Wd.bf16_p12_meta = dmd;

        for (int M : {1, 4, 5, 16, 17, 32}) {
            if (M <= 16) {
                gemv_bf16_tc_kernel_cutlass<1, 32, false, true ><<<Ng / 32, 128, 0, stream>>>(dx, dwg, dyg0, M, Ng, K);
                gemv_bf16_tc_kernel_cutlass<1, 32, false, false><<<Nd / 32, 128, 0, stream>>>(dx, dwd, dyd0, M, Nd, K);
            } else {
                gemv_bf16_tc_kernel_cutlass<2, 32, false, true ><<<Ng / 32, 128, 0, stream>>>(dx, dwg, dyg0, M, Ng, K);
                gemv_bf16_tc_kernel_cutlass<2, 32, false, false><<<Nd / 32, 128, 0, stream>>>(dx, dwd, dyd0, M, Nd, K);
            }
            launch_linear_bf16_p12_f32_out(dx, dtg, dmg, dwg, dyg1, M, Ng, K, stream);
            launch_linear(nullptr, dx, Wd, dyd1, nullptr, 0, M, false, stream);
            if (K == 3072) {
                launch_linear_bf16_p12_dual(dx, dtg, dmg, dwg, dyg2, Ng, dtd, dmd, dwd, dyd2, Nd, M, K, stream);
            }
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint32_t> g0(M * Ng), g1(M * Ng), g2(M * Ng);
            std::vector<uint16_t> d0(M * Nd), d1(M * Nd), d2(M * Nd);
            NC_CUDA_CHECK(cudaMemcpy(g0.data(), dyg0, g0.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(g1.data(), dyg1, g1.size() * 4, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(d0.data(), dyd0, d0.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(d1.data(), dyd1, d1.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < g0.size(); ++i) if (g0[i] != g1[i]) ++diffs;
            for (size_t i = 0; i < d0.size(); ++i) if (d0[i] != d1[i]) ++diffs;
            if (K == 3072) {
                NC_CUDA_CHECK(cudaMemcpy(g2.data(), dyg2, g2.size() * 4, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(d2.data(), dyd2, d2.size() * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < g0.size(); ++i) if (g0[i] != g2[i]) ++diffs;
                for (size_t i = 0; i < d0.size(); ++i) if (d0[i] != d2[i]) ++diffs;
            }
        }
        cudaFree(dwg); cudaFree(dwd); cudaFree(dx);
        cudaFree(dyg0); cudaFree(dyg1); cudaFree(dyg2);
        cudaFree(dyd0); cudaFree(dyd1); cudaFree(dyd2);
        cudaFree(dtg); cudaFree(dmg); cudaFree(dtd); cudaFree(dmd);
    }
    g_bf16_p12_ovr = saved;
    return diffs;
}

int launch_test_r5_mx8_sb_slice_parity(cudaStream_t stream) {
    constexpr int N = 4608, K = 3072, NB = 96, S0 = 4096, SN = 512;
    std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
    uint32_t rng = 0x51C34608u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int n = 0; n < N; ++n) {
        uint8_t base = 114u;
        for (int b = 0; b < NB; ++b) hs[size_t(n) * NB + b] = base + static_cast<uint8_t>(nx() & 3u);
        for (int k = 0; k < K; ++k) {
            uint8_t sgn = static_cast<uint8_t>((nx() & 1u) << 7);
            uint8_t r = static_cast<uint8_t>(nx() & 0x3Fu);
            if (r == 0x3Fu) r = 0x3Eu;
            hw[size_t(n) * K + k] = sgn | 0x40u | r;
        }
        if (n >= S0) {
            for (int i = 0; i < 40; ++i) hw[size_t(n) * K + ((i * 53 + n * 7) % K)] &= ~0x40u;
        }
    }
    std::vector<__nv_bfloat16> hx(32 * K);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);

    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8; W.mx8_rebase_ok = true;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta, mx8_sb3072_meta_bytes(N)));
    NC_CUDA_CHECK(cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    launch_build_mx8_sb3072(W, W.mx8_sb_tiles, W.mx8_sb_meta, stream);

    LinearWeight Ws = W;
    Ws.N = SN;
    Ws.data = static_cast<uint8_t*>(W.data) + size_t(S0) * K;
    Ws.scale = W.scale + size_t(S0) * NB;
    Ws.mx8_sb_tiles = static_cast<uint8_t*>(W.mx8_sb_tiles) + mx8_sb3072_tiles_bytes(S0);
    Ws.mx8_sb_meta = W.mx8_sb_meta + mx8_sb3072_meta_bytes(S0);

    __nv_bfloat16 *dx, *dy_full, *dy_sl;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dy_full, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy_sl, size_t(32) * SN * 2));

    int saved = g_mx8_sb_ovr;
    int saved_ln = g_mx8_sb_ln_ovr;
    g_mx8_sb_ovr = 1;
    g_mx8_sb_ln_ovr = 1;
    int diffs = 0;
    for (int M : {1, 4, 5, 16, 32}) {
        launch_linear(nullptr, dx, W, dy_full, nullptr, 0, M, false, stream);
        launch_linear(nullptr, dx, Ws, dy_sl, nullptr, 0, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hf(size_t(M) * N), hslice(size_t(M) * SN);
        NC_CUDA_CHECK(cudaMemcpy(hf.data(), dy_full, hf.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hslice.data(), dy_sl, hslice.size() * 2, cudaMemcpyDeviceToHost));
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < SN; ++c) {
                if (hf[size_t(m) * N + S0 + c] != hslice[size_t(m) * SN + c]) ++diffs;
            }
        }
    }
    g_mx8_sb_ovr = saved;
    g_mx8_sb_ln_ovr = saved_ln;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
    cudaFree(dx); cudaFree(dy_full); cudaFree(dy_sl);
    return diffs;
}

int launch_test_r6_mx8_sb_ln_parity(cudaStream_t stream) {
    constexpr int N = 4608, K = 3072, NB = 96, S0 = 4096, SN = 512;
    std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
    uint32_t rng = 0x6A09E667u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int n = 0; n < N; ++n) {
        uint8_t base = 114u;
        bool wide = (n >= 448 && n < 480);
        for (int b = 0; b < NB; ++b) hs[size_t(n) * NB + b] = static_cast<uint8_t>(base + (wide ? (nx() % 6u) : (nx() % 4u)));
        for (int k = 0; k < K; ++k) {
            uint8_t sgn = static_cast<uint8_t>((nx() & 1u) << 7);
            uint8_t r = static_cast<uint8_t>(nx() & 0x3Fu);
            if (r == 0x3Fu) r = 0x3Eu;
            hw[size_t(n) * K + k] = sgn | 0x40u | r;
        }
        int ne = (n >= 480 && n < 496) ? 68 : ((n >= 496 && n < 512) ? 80 : 38);
        for (int i = 0; i < ne; ++i) hw[size_t(n) * K + ((i * 53 + n * 17) % K)] &= ~0x40u;
    }
    std::vector<__nv_bfloat16> hx(32 * K);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);

    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8; W.mx8_rebase_ok = true;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta, mx8_sb3072_meta_bytes(N)));
    NC_CUDA_CHECK(cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice));

    int sv_sb = g_mx8_sb_ovr, sv_ln = g_mx8_sb_ln_ovr, sv_m24 = g_mx8_sb_m24_tc_ovr, sv_m5 = g_lm_m5_tc_ovr;
    g_mx8_sb_ln_ovr = 1;
    launch_build_mx8_sb3072(W, W.mx8_sb_tiles, W.mx8_sb_meta, stream);

    __nv_bfloat16 *dx, *dyb0, *dyb1, *dyr0, *dyr1, *dysl;
    float *dyf0, *dyf1;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dyb0, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyb1, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyr0, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyr1, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dysl, size_t(32) * SN * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyf0, size_t(32) * N * 4));
    NC_CUDA_CHECK(cudaMalloc(&dyf1, size_t(32) * N * 4));

    LinearWeight Ws = W; Ws.N = SN;
    Ws.data = static_cast<uint8_t*>(W.data) + size_t(S0) * K;
    Ws.scale = W.scale + size_t(S0) * NB;
    Ws.mx8_sb_tiles = static_cast<uint8_t*>(W.mx8_sb_tiles) + mx8_sb3072_tiles_bytes(S0);
    Ws.mx8_sb_meta = W.mx8_sb_meta + mx8_sb3072_meta_bytes(S0);

    int diffs = 0;
    const float cs = 16.0f;
    // 1) TC v2 exact 0 bit_diffs vs raw TC v2 for M=5..32 (F32 & BF16), plus M=2..4 TC batch invariance & ULP!
    for (int M : {1, 2, 4, 5, 6, 9, 16, 17, 24, 32}) {
        g_mx8_sb_ovr = 0; g_lm_m5_tc_ovr = 1;
        launch_linear(nullptr, dx, W, dyb0, nullptr, 0, M, false, stream);
        launch_linear_f32_out(dx, W, dyf0, M, stream);
        g_mx8_sb_ovr = 1; g_mx8_sb_m24_tc_ovr = 1; g_lm_m5_tc_ovr = 1;
        launch_linear(nullptr, dx, W, dyb1, nullptr, 0, M, false, stream);
        launch_linear_f32_out(dx, W, dyf1, M, stream);
        // 2) Fused ReLU2 exact 0 bit_diffs vs unfused ln linear + clamped_relu2 across ALL M=1..32!
        launch_clamped_relu2(dyb1, dyr0, static_cast<int64_t>(M) * N, cs, stream);
        bool ok_f = launch_linear_mx8_sb_relu2(dx, W, dyr1, M, cs, stream);
        if (!ok_f) ++diffs;
        // 3) slice_linear_rows [4096..4607] exact 0 bit_diffs!
        launch_linear(nullptr, dx, Ws, dysl, nullptr, 0, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hb0(size_t(M) * N), hb1(size_t(M) * N), hr0(size_t(M) * N), hr1(size_t(M) * N), hsl(size_t(M) * SN);
        std::vector<uint32_t> hf0(size_t(M) * N), hf1(size_t(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(hb0.data(), dyb0, hb0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb1.data(), dyb1, hb1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr0.data(), dyr0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), dyr1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hsl.data(), dysl, hsl.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf0.data(), dyf0, hf0.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf1.data(), dyf1, hf1.size() * 4, cudaMemcpyDeviceToHost));
        if (M >= 5) {
            for (size_t i = 0; i < hb0.size(); ++i) if (hb0[i] != hb1[i]) ++diffs;
            for (size_t i = 0; i < hf0.size(); ++i) if (hf0[i] != hf1[i]) ++diffs;
        } else {
            float rel_lim = (M >= 2) ? 5e-5f : 1e-5f;
            for (size_t i = 0; i < hb0.size(); ++i) {
                int ulp = std::abs(int(hb0[i]) - int(hb1[i]));
                if (M == 1) {
                    if (ulp > 1) ++diffs;
                } else if (ulp > 1) {
                    float a = __bfloat162float(__ushort_as_bfloat16(hb0[i]));
                    float b = __bfloat162float(__ushort_as_bfloat16(hb1[i]));
                    if (!(std::fabs(a - b) / std::max(1.0f, std::fabs(a)) <= rel_lim)) ++diffs;
                }
            }
            for (size_t i = 0; i < hf0.size(); ++i) {
                float a, b; std::memcpy(&a, &hf0[i], 4); std::memcpy(&b, &hf1[i], 4);
                if (!(std::fabs(a - b) / std::max(1.0f, std::fabs(a)) <= rel_lim)) ++diffs;
            }
        }
        for (size_t i = 0; i < hr0.size(); ++i) if (hr0[i] != hr1[i]) ++diffs;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < SN; ++c)
                if (hb1[size_t(m) * N + S0 + c] != hsl[size_t(m) * SN + c]) ++diffs;
    }
    // Also test fused ReLU2 scalar fallback path (sb_m24_tc=0) at M=2,4
    g_mx8_sb_ovr = 1; g_mx8_sb_m24_tc_ovr = 0;
    for (int M : {2, 4}) {
        launch_linear(nullptr, dx, W, dyb1, nullptr, 0, M, false, stream);
        launch_clamped_relu2(dyb1, dyr0, static_cast<int64_t>(M) * N, cs, stream);
        if (!launch_linear_mx8_sb_relu2(dx, W, dyr1, M, cs, stream)) ++diffs;
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hr0(size_t(M) * N), hr1(size_t(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(hr0.data(), dyr0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), dyr1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hr0.size(); ++i) if (hr0[i] != hr1[i]) ++diffs;
    }
    g_mx8_sb_ovr = sv_sb; g_mx8_sb_ln_ovr = sv_ln; g_mx8_sb_m24_tc_ovr = sv_m24; g_lm_m5_tc_ovr = sv_m5;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
    cudaFree(dx); cudaFree(dyb0); cudaFree(dyb1); cudaFree(dyr0); cudaFree(dyr1); cudaFree(dysl); cudaFree(dyf0); cudaFree(dyf1);
    return diffs;
}

// Round 7 Suite 68A: Verify mb[25]=254 scale-overflow packing (incl. forced n_exc=67,68 & 69 fallback),
// UNIFORM_SC4=true vs false, M=1..32 BF16+F32+RELU2+slice, AND target row-batch invariance across M=2,3,4,5,16,17,32!
int launch_test_r7_mx8_sb_254_parity(cudaStream_t stream) {
    constexpr int N = 4608, K = 3072, NB = 96, S0 = 4096, SN = 512;
    int sv_sb = g_mx8_sb_ovr, sv_ln = g_mx8_sb_ln_ovr, sv_sc4 = g_mx8_sb_sc4_ovr, sv_m24 = g_mx8_sb_m24_tc_ovr, sv_m5 = g_lm_m5_tc_ovr;
    g_mx8_sb_ln_ovr = 1;

    std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
    std::vector<uint16_t> hx(size_t(32) * K);
    uint32_t rng = 0x7254CAFEu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int n = 0; n < N; ++n) {
        bool ovf = (n % 19 == 0) || (n >= 32 && n <= 35) || (n >= S0 && n < S0 + 4);
        uint8_t base = 118 + (nx() & 3u);
        for (int b = 0; b < NB; ++b) hs[size_t(n) * NB + b] = static_cast<uint8_t>(base + (nx() % (ovf ? 7u : 4u)));
        for (int k = 0; k < K; ++k) {
            uint8_t sgn = (nx() & 1u) << 7;
            uint8_t mag = ((nx() & 0xFFu) < 3u) ? (nx() & 0x3Fu) : (0x40u | (nx() & 0x3Fu));
            hw[size_t(n) * K + k] = static_cast<uint8_t>(sgn | mag);
        }
    }
    // Force exact boundary rows inside tile 1 (rows 32..35) with scale span=6 (ovf!) and n_exc = 67, 68, 69!
    auto force_exc = [&](int row, int n_exc_tgt) {
        hs[size_t(row) * NB + 0] = 118;
        hs[size_t(row) * NB + 1] = 124; // span = 6 -> forces tag 254 (<=68) or 255 (>68)
        for (int k = 0; k < K; ++k) hw[size_t(row) * K + k] = static_cast<uint8_t>(((nx() & 1u) << 7) | 0x40u | (nx() & 0x3Fu));
        for (int e = 0; e < n_exc_tgt; ++e) hw[size_t(row) * K + e * 37] = static_cast<uint8_t>(((nx() & 1u) << 7) | (nx() & 0x3Fu));
    };
    force_exc(32, 67);
    force_exc(33, 68); // tests mb[127] byte safety!
    force_exc(34, 69); // tests raw fallback tile (any_fb=1) mixed with 254 rows!
    force_exc(35, 0);
    // Also force a pure-254 tile (rows 64..67) with no 255 row (any_fb=0!)
    for (int r = 64; r < 68; ++r) {
        hs[size_t(r) * NB + 0] = 118;
        hs[size_t(r) * NB + 1] = 124;
        for (int k = 0; k < K; ++k) hw[size_t(r) * K + k] = static_cast<uint8_t>(0x40u | (nx() & 0x3Fu));
        for (int e = 0; e < (r == 64 ? 68 : 67); ++e) hw[size_t(r) * K + e * 41] = static_cast<uint8_t>(nx() & 0x3Fu);
    }
    for (auto& v : hx) {
        float fv = (float(int(nx() % 201) - 100)) * 0.01f;
        v = __bfloat16_as_ushort(__float2bfloat16(fv));
    }

    LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8; W.mx8_rebase_ok = true;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size()));
    NC_CUDA_CHECK(cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
    NC_CUDA_CHECK(cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta, mx8_sb3072_meta_bytes(N)));
    build_mx8_sb3072_ln_kernel_cutlass<<<(N + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W.data), W.scale,
        static_cast<SbTileK128*>(W.mx8_sb_tiles), W.mx8_sb_meta, N, true);

    __nv_bfloat16 *dx, *dyb0, *dyb1, *dyr0, *dyr1, *dysl;
    float *dyf0, *dyf1;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dyb0, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyb1, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyr0, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyr1, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dysl, size_t(32) * SN * 2));
    NC_CUDA_CHECK(cudaMalloc(&dyf0, size_t(32) * N * 4));
    NC_CUDA_CHECK(cudaMalloc(&dyf1, size_t(32) * N * 4));

    LinearWeight Ws = W; Ws.N = SN;
    Ws.data = static_cast<uint8_t*>(W.data) + size_t(S0) * K;
    Ws.scale = W.scale + size_t(S0) * NB;
    Ws.mx8_sb_tiles = static_cast<uint8_t*>(W.mx8_sb_tiles) + mx8_sb3072_tiles_bytes(S0);
    Ws.mx8_sb_meta = W.mx8_sb_meta + mx8_sb3072_meta_bytes(S0);

    // Check metadata tags for forced rows 32..34 and 64..65
    std::vector<uint8_t> hmeta(size_t(N) * 128);
    NC_CUDA_CHECK(cudaMemcpy(hmeta.data(), W.mx8_sb_meta, hmeta.size(), cudaMemcpyDeviceToHost));
    int diffs = 0;
    if (hmeta[32 * 128 + 25] != 254u || hmeta[32 * 128 + 0] != 67u) ++diffs;
    if (hmeta[33 * 128 + 25] != 254u || hmeta[33 * 128 + 0] != 68u) ++diffs;
    if (hmeta[34 * 128 + 25] != 255u) ++diffs;
    if (hmeta[64 * 128 + 25] != 254u || hmeta[64 * 128 + 0] != 68u) ++diffs;
    if (hmeta[65 * 128 + 25] != 254u || hmeta[65 * 128 + 0] != 67u) ++diffs;

    std::vector<uint16_t> ref_row_bf16;
    std::vector<uint32_t> ref_row_f32;
    const float cs = 16.0f;
    for (int M : {1, 2, 3, 4, 5, 6, 9, 16, 17, 24, 32}) {
        // sc4=0 vs sc4=1 exact 0 bit_diffs across ALL M!
        g_mx8_sb_ovr = 1; g_mx8_sb_m24_tc_ovr = 1; g_lm_m5_tc_ovr = 1;
        g_mx8_sb_sc4_ovr = 0;
        launch_linear(nullptr, dx, W, dyb0, nullptr, 0, M, false, stream);
        launch_linear_f32_out(dx, W, dyf0, M, stream);
        g_mx8_sb_sc4_ovr = 1;
        launch_linear(nullptr, dx, W, dyb1, nullptr, 0, M, false, stream);
        launch_linear_f32_out(dx, W, dyf1, M, stream);
        launch_clamped_relu2(dyb1, dyr0, static_cast<int64_t>(M) * N, cs, stream);
        if (!launch_linear_mx8_sb_relu2(dx, W, dyr1, M, cs, stream)) ++diffs;
        launch_linear(nullptr, dx, Ws, dysl, nullptr, 0, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> hb0(size_t(M) * N), hb1(size_t(M) * N), hr0(size_t(M) * N), hr1(size_t(M) * N), hsl(size_t(M) * SN);
        std::vector<uint32_t> hf0(size_t(M) * N), hf1(size_t(M) * N);
        NC_CUDA_CHECK(cudaMemcpy(hb0.data(), dyb0, hb0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb1.data(), dyb1, hb1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr0.data(), dyr0, hr0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hr1.data(), dyr1, hr1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hsl.data(), dysl, hsl.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf0.data(), dyf0, hf0.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hf1.data(), dyf1, hf1.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hb0.size(); ++i) if (hb0[i] != hb1[i]) ++diffs;
        for (size_t i = 0; i < hf0.size(); ++i) if (hf0[i] != hf1[i]) ++diffs;
        for (size_t i = 0; i < hr0.size(); ++i) if (hr0[i] != hr1[i]) ++diffs;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < SN; ++c)
                if (hb1[size_t(m) * N + S0 + c] != hsl[size_t(m) * SN + c]) ++diffs;
        // Row-0 target batch-invariance across M = 2, 3, 4, 5, 6, 9, 16, 17, 24, 32 (0 bit_diffs!)
        if (M == 2) {
            ref_row_bf16.assign(hb1.begin(), hb1.begin() + N);
            ref_row_f32.assign(hf1.begin(), hf1.begin() + N);
        } else if (M > 2) {
            for (int c = 0; c < N; ++c) if (hb1[c] != ref_row_bf16[c]) ++diffs;
            for (int c = 0; c < N; ++c) if (hf1[c] != ref_row_f32[c]) ++diffs;
        }
        // Raw TC v2 exact 0 bit_diffs for M >= 5 (proves 254 + sc4 matches raw MXFP8 bitwise!)
        if (M >= 5) {
            g_mx8_sb_ovr = 0; g_lm_m5_tc_ovr = 1;
            launch_linear(nullptr, dx, W, dyb0, nullptr, 0, M, false, stream);
            launch_linear_f32_out(dx, W, dyf0, M, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(hb0.data(), dyb0, hb0.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hf0.data(), dyf0, hf0.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hb0.size(); ++i) if (hb0[i] != hb1[i]) ++diffs;
            for (size_t i = 0; i < hf0.size(); ++i) if (hf0[i] != hf1[i]) ++diffs;
        }
    }
    // Also verify M=1 vs raw scalar (<= 1 ULP BF16) to ensure 254 works in scalar path too
    g_mx8_sb_ovr = 0;
    launch_linear(nullptr, dx, W, dyb0, nullptr, 0, 1, false, stream);
    g_mx8_sb_ovr = 1; g_mx8_sb_sc4_ovr = 1;
    launch_linear(nullptr, dx, W, dyb1, nullptr, 0, 1, false, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    {
        std::vector<uint16_t> hb0(N), hb1(N);
        NC_CUDA_CHECK(cudaMemcpy(hb0.data(), dyb0, N * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hb1.data(), dyb1, N * 2, cudaMemcpyDeviceToHost));
        for (int c = 0; c < N; ++c) if (std::abs(int(hb0[c]) - int(hb1[c])) > 1) ++diffs;
    }

    g_mx8_sb_ovr = sv_sb; g_mx8_sb_ln_ovr = sv_ln; g_mx8_sb_sc4_ovr = sv_sc4; g_mx8_sb_m24_tc_ovr = sv_m24; g_lm_m5_tc_ovr = sv_m5;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
    cudaFree(dx); cudaFree(dyb0); cudaFree(dyb1); cudaFree(dyr0); cudaFree(dyr1); cudaFree(dysl); cudaFree(dyf0); cudaFree(dyf1);
    return diffs;
}

int launch_test_r9_sb_exc4_parity(cudaStream_t stream) {
    constexpr int N = 128, K = 3072, NB = 96; // 4 tiles covering tag=norm, exc=0/1/67/68, tag=254, tag=255!
    int diffs = 0;
    uint32_t rng = 0x99E4C401u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    std::vector<uint8_t> hwd(size_t(N) * K), hws(size_t(N) * NB);
    for (int n = 0; n < N; ++n) {
        int want_exc = (n % 32 == 0) ? 0 : ((n % 32 == 1) ? 1 : ((n % 32 == 2) ? 67 : ((n % 32 == 3) ? 68 : ((n % 32 == 4) ? 80 : 6))));
        for (int k = 0; k < K; ++k) hwd[size_t(n) * K + k] = static_cast<uint8_t>(0x40u | (nx() & 0xBFu));
        for (int e = 0; e < want_exc; ++e) hwd[size_t(n) * K + (e * 37) % K] = 0x13u; // exception (bit6 == 0)
        uint8_t bs = 124;
        bool ovf = (n % 32 == 5 || n % 32 == 2); // force tag=254 including at n_exc=67!
        for (int bk = 0; bk < NB; ++bk) hws[size_t(n) * NB + bk] = static_cast<uint8_t>(bs + (ovf ? (bk % 7) : (nx() & 3u)));
    }
    LinearWeight W{}; W.mode = WeightQuantMode::MXFP8; W.N = N; W.K = K; W.mx8_rebase_ok = true;
    NC_CUDA_CHECK(cudaMalloc(&W.data, hwd.size())); NC_CUDA_CHECK(cudaMemcpy(W.data, hwd.data(), hwd.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&W.scale, hws.size())); NC_CUDA_CHECK(cudaMemcpy(W.scale, hws.data(), hws.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
    NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta, mx8_sb3072_meta_bytes(N)));
    launch_build_mx8_sb3072(W, W.mx8_sb_tiles, W.mx8_sb_meta, stream);

    std::vector<__nv_bfloat16> hx(32 * K);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 2001u) - 1000.0f) * 0.001f);
    __nv_bfloat16 *dx, *dy0, *dy1; float *df0, *df1;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dy0, 32 * N * 2)); NC_CUDA_CHECK(cudaMalloc(&dy1, 32 * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&df0, 32 * N * 4)); NC_CUDA_CHECK(cudaMalloc(&df1, 32 * N * 4));

    int sv_sb = g_mx8_sb_ovr, sv_ln = g_mx8_sb_ln_ovr, sv_sc4 = g_mx8_sb_sc4_ovr, sv_ex4 = g_mx8_sb_exc4_ovr;
    int sv_m24 = g_mx8_sb_m24_tc_ovr, sv_m5 = g_lm_m5_tc_ovr;
    g_mx8_sb_ovr = 1; g_mx8_sb_ln_ovr = 1; g_mx8_sb_sc4_ovr = 1; g_mx8_sb_m24_tc_ovr = 1; g_lm_m5_tc_ovr = 1;
    for (int M : {2, 3, 4, 5, 8, 16, 32}) {
        g_mx8_sb_exc4_ovr = 0; launch_linear(nullptr, dx, W, dy0, nullptr, 0, M, false, stream);
        g_mx8_sb_exc4_ovr = 1; launch_linear(nullptr, dx, W, dy1, nullptr, 0, M, false, stream);
        g_mx8_sb_exc4_ovr = 0; launch_linear_f32_out(dx, W, df0, M, stream);
        g_mx8_sb_exc4_ovr = 1; launch_linear_f32_out(dx, W, df1, M, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h0(M * N), h1(M * N);
        std::vector<uint32_t> f0(M * N), f1(M * N);
        NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(f0.data(), df0, f0.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(f1.data(), df1, f1.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
        for (size_t i = 0; i < f0.size(); ++i) if (f0[i] != f1[i]) ++diffs;
    }
    // Also fused relu2 path at M=2, 8, 17
    for (int M : {2, 8, 17}) {
        g_mx8_sb_exc4_ovr = 0; launch_linear_mx8_sb_relu2(dx, W, dy0, M, 16.0f, stream);
        g_mx8_sb_exc4_ovr = 1; launch_linear_mx8_sb_relu2(dx, W, dy1, M, 16.0f, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h0(M * N), h1(M * N);
        NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
    }
    g_mx8_sb_ovr = sv_sb; g_mx8_sb_ln_ovr = sv_ln; g_mx8_sb_sc4_ovr = sv_sc4;
    g_mx8_sb_exc4_ovr = sv_ex4; g_mx8_sb_m24_tc_ovr = sv_m24; g_lm_m5_tc_ovr = sv_m5;
    cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
    cudaFree(dx); cudaFree(dy0); cudaFree(dy1); cudaFree(df0); cudaFree(df1);
    return diffs;
}


int launch_test_wave2_bf16_kcoop_nano(cudaStream_t stream) {
    int bad = 0;
    uint32_t rng = 0xB16C0001u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto rf = [&]() { return (static_cast<float>(nx() % 2001u) - 1000.0f) * 0.001f; };
    constexpr int K = 3072;
    std::vector<__nv_bfloat16> hx(size_t(32) * K);
    for (auto& v : hx) v = __float2bfloat16(rf());
    __nv_bfloat16* dx = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    for (int N : {96, 132, 512}) {
        std::vector<__nv_bfloat16> hw(size_t(N) * K);
        for (auto& v : hw) v = __float2bfloat16(rf());
        __nv_bfloat16 *dw = nullptr, *dy0 = nullptr, *dy1 = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
        NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMalloc(&dy0, size_t(32) * N * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy1, size_t(32) * N * 2));

        for (int M : {1, 2, 4, 8, 16, 24, 32}) {
            int warps = (N <= 192) ? 1 : 2;
            int grid = (N + warps - 1) / warps;
            if (M == 1)      gemv_bf16_kernel_cutlass<1, false, false><<<grid, warps * 32, 0, stream>>>(dx, dw, dy0, M, N, K);
            else if (M <= 4) gemv_bf16_kernel_cutlass<4, false, false><<<grid, warps * 32, 0, stream>>>(dx, dw, dy0, M, N, K);
            else             dispatch_bf16_tc<false, false>(dx, dw, dy0, M, N, K, stream);
            dispatch_bf16_kcoop<false, false>(dx, dw, dy1, M, N, K, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h0(size_t(M) * N), h1(size_t(M) * N);
            NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h0.size(); ++i) {
                float f0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h0[i]));
                float f1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h1[i]));
                if (std::fabs(f0 - f1) > 1e-2f + 1e-2f * std::fabs(f0)) ++bad;
            }
        }

        // DRAM-bound ring benchmark (64 copies > 36 MiB > 24 MiB L2)
        constexpr int RING = 64;
        __nv_bfloat16* dw_ring = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dw_ring, size_t(RING) * N * K * 2));
        for (int r = 0; r < RING; ++r)
            NC_CUDA_CHECK(cudaMemcpy(dw_ring + size_t(r) * N * K, dw, size_t(N) * K * 2, cudaMemcpyDeviceToDevice));
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
        for (int M : {2, 3, 4, 16}) {
            auto run_old = [&](int r) {
                const __nv_bfloat16* wr = dw_ring + size_t(r) * N * K;
                if (M <= 4) {
                    int warps = (N <= 192) ? 1 : 2;
                    gemv_bf16_kernel_cutlass<4, false, false><<<(N + warps - 1) / warps, warps * 32, 0, stream>>>(dx, wr, dy0, M, N, K);
                } else {
                    dispatch_bf16_tc<false, false>(dx, wr, dy0, M, N, K, stream);
                }
            };
            auto run_new = [&](int r) {
                const __nv_bfloat16* wr = dw_ring + size_t(r) * N * K;
                dispatch_bf16_kcoop<false, false>(dx, wr, dy1, M, N, K, stream);
            };
            for (int r = 0; r < RING; ++r) run_old(r);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int r = 0; r < RING; ++r) run_old(r);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_old = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms_old, e0, e1));

            for (int r = 0; r < RING; ++r) run_new(r);
            NC_CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int r = 0; r < RING; ++r) run_new(r);
            NC_CUDA_CHECK(cudaEventRecord(e1, stream));
            NC_CUDA_CHECK(cudaEventSynchronize(e1));
            float ms_new = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms_new, e0, e1));
            std::printf("    [71A BF16 kcoop N=%3d K=3072 M=%2d] old=%5.1f us  kcoop=%5.1f us  (%.2fx)\n",
                        N, M, ms_old / RING * 1000.0f, ms_new / RING * 1000.0f, ms_old / std::max(ms_new, 1e-4f));
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dw_ring); cudaFree(dw); cudaFree(dy0); cudaFree(dy1);
    }
    cudaFree(dx);
    return bad;
}

int launch_test_wave2_mxfp8_bn16_ring_bench(cudaStream_t stream) {
    // Pure 8-matrix ring DRAM benchmark (> 48-300 MiB > 24 MiB L2, ZERO cudaMemset noise!)
    constexpr int N = 3072;
    cudaEvent_t e0, e1;
    NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
    __nv_bfloat16 *dx = nullptr, *dy = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&dx, size_t(32) * 12288 * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy, size_t(32) * N * 2));
    NC_CUDA_CHECK(cudaMemsetAsync(dx, 0x3C, size_t(32) * 12288 * 2, stream));

    for (int K : {1536, 4096, 6144, 12288}) {
        int ring = (K <= 1536) ? 16 : ((K <= 4096) ? 8 : 4);
        int NB = K / 32;
        uint8_t *dw = nullptr, *ds = nullptr;
        NC_CUDA_CHECK(cudaMalloc(&dw, size_t(ring) * N * K));
        NC_CUDA_CHECK(cudaMalloc(&ds, size_t(ring) * N * NB));
        NC_CUDA_CHECK(cudaMemsetAsync(dw, 0x44, size_t(ring) * N * K, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(ds, 125, size_t(ring) * N * NB, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int M : {4, 16, 28}) {
            auto run = [&](int mode) {
                auto exec = [&](int r) {
                    const uint8_t* w = dw + size_t(r) * N * K;
                    const uint8_t* s = ds + size_t(r) * N * NB;
                    if (mode == 0) { // scalar M=4 or TC BN=32
                        if (M <= 4) gemv_mxfp8_kernel_cutlass<4, false, false><<<N / 4, 128, 0, stream>>>(dx, w, s, dy, M, N, K);
                        else if (M <= 16) gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false><<<N / 32, 128, 0, stream>>>(dx, w, s, dy, M, N, K);
                        else              gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, true, false, false><<<N / 32, 128, 0, stream>>>(dx, w, s, dy, M, N, K);
                    } else if (mode == 1) { // TC BN=32 (incl M=4)
                        if (M <= 16) gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false><<<N / 32, 128, 0, stream>>>(dx, w, s, dy, M, N, K);
                        else         gemv_mxfp8_tc_v2_kernel_cutlass<2, 32, true, false, false><<<N / 32, 128, 0, stream>>>(dx, w, s, dy, M, N, K);
                    } else { // TC BN=16 (192 CTAs = 4 CTAs/SM!)
                        if (M <= 16) gemv_mxfp8_tc_v2_kernel_cutlass<1, 16, true, false, false><<<N / 16, 64, 0, stream>>>(dx, w, s, dy, M, N, K);
                        else         gemv_mxfp8_tc_v2_kernel_cutlass<2, 16, true, false, false><<<N / 16, 64, 0, stream>>>(dx, w, s, dy, M, N, K);
                    }
                };
                for (int r = 0; r < ring; ++r) exec(r);
                NC_CUDA_CHECK(cudaEventRecord(e0, stream));
                for (int it = 0; it < 3; ++it)
                    for (int r = 0; r < ring; ++r) exec(r);
                NC_CUDA_CHECK(cudaEventRecord(e1, stream));
                NC_CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return ms / (3.0f * ring) * 1000.0f;
            };
            float u0 = run(0), u1 = run(1), u2 = run(2);
            double gb = double(N) * K * 1.03125 / 1e9;
            std::printf("    [71D Ring K=%5d N=3072 M=%2d] cur=%5.1f us (%.0f GB/s) | tc32=%5.1f us (%.0f) | tc16=%5.1f us (%.0f GB/s, %.2fx)\n",
                        K, M, u0, gb / (u0 * 1e-6), u1, gb / (u1 * 1e-6), u2, gb / (u2 * 1e-6), u0 / std::max(u2, 0.1f));
        }
        cudaFree(dw); cudaFree(ds);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dx); cudaFree(dy);
    return 0;
}


int launch_test_wave6_sm121_pdl_graph(cudaStream_t stream) {
    constexpr int M = 16, N = 3072, K = 1536, NB = K / 32;
    int diffs = 0;
    uint32_t rng = 0x73A00006u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto rf = [&]() { return (static_cast<float>(nx() % 2001u) - 1000.0f) * 0.002f; };

    std::vector<__nv_bfloat16> hx(size_t(M) * K);
    std::vector<uint8_t> hw(size_t(N) * K), hsc(size_t(N) * NB);
    for (auto& v : hx)  v = __float2bfloat16(rf());
    for (auto& b : hw)  b = static_cast<uint8_t>(0x30 + (nx() % 32u));
    for (auto& b : hsc) b = 125u;

    __nv_bfloat16 *dx, *dtmp, *dy0, *dy1;
    uint8_t *dw, *dsc;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size()));     NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dsc, hsc.size()));   NC_CUDA_CHECK(cudaMemcpy(dsc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dtmp, size_t(M) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy0,  size_t(M) * N * 2));
    NC_CUDA_CHECK(cudaMalloc(&dy1,  size_t(M) * N * 2));

    auto run_graph = [&](bool pdl, __nv_bfloat16* dy) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        NC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 32; ++i) {
            const __nv_bfloat16* in_p = (i == 0) ? dx : ((i & 1) ? dtmp : dy);
            __nv_bfloat16* out_p      = (i & 1) ? dy : dtmp;
            launch_maybe_pdl(gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false>,
                             N / 32, 128, 0, stream, pdl,
                             in_p, dw, dsc, static_cast<void*>(out_p), M, N, K);
        }
        NC_CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        NC_CUDA_CHECK(cudaGraphInstantiate(&exec, g, cudaGraphInstantiateFlagUseNodePriority));
        // Warmup + time 10 replays
        for (int w = 0; w < 3; ++w) NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        cudaEvent_t e0, e1;
        NC_CUDA_CHECK(cudaEventCreate(&e0)); NC_CUDA_CHECK(cudaEventCreate(&e1));
        NC_CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < 10; ++it) NC_CUDA_CHECK(cudaGraphLaunch(exec, stream));
        NC_CUDA_CHECK(cudaEventRecord(e1, stream));
        NC_CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f; NC_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaGraphExecDestroy(exec); cudaGraphDestroy(g);
        return ms / 10.0f;
    };

    float ms0 = run_graph(false, dy0);
    float ms1 = run_graph(true,  dy1);
    std::vector<uint16_t> h0(size_t(M) * N), h1(size_t(M) * N);
    NC_CUDA_CHECK(cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
    std::printf("    [73A SM121a PDL 32-node Graph M=16] off=%.3f ms | pdl=%.3f ms (%.2fx, %+.3f ms)\n",
                ms0, ms1, ms0 / std::max(ms1, 1e-4f), ms1 - ms0);

    cudaFree(dx); cudaFree(dw); cudaFree(dsc); cudaFree(dtmp); cudaFree(dy0); cudaFree(dy1);
    return diffs;
}


int launch_test_wave7_p12_bn16(cudaStream_t stream) {
    int diffs = 0;
    const int Ng = 512, Nd = 768, K = 3072, Nup = 3072, Kup = 768;
    const int maxM = 32;
    std::vector<__nv_bfloat16> hX(maxM * K), hWg(Ng * K), hWd(Nd * K), hXu(maxM * Kup), hWu(Nup * Kup);
    uint32_t rng = 0x7A120001u;
    auto rf = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    };
    for (auto& v : hX) v = __float2bfloat16(rf());
    for (auto& v : hWg) v = __float2bfloat16(rf());
    for (auto& v : hWd) v = __float2bfloat16(rf());
    for (auto& v : hXu) v = __float2bfloat16(rf());
    for (auto& v : hWu) v = __float2bfloat16(rf());

    __nv_bfloat16 *dX, *dWg, *dWd, *dXu, *dWu, *dYd0, *dYd1, *dYu0, *dYu1;
    float *dYg0, *dYg1;
    void *dWgt, *dWdt, *dWut;
    uint8_t *dWgm, *dWdm, *dWum;
    NC_CUDA_CHECK(cudaMalloc(&dX, hX.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dWg, hWg.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dWd, hWd.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dXu, hXu.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dWu, hWu.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dYg0, maxM * Ng * 4));
    NC_CUDA_CHECK(cudaMalloc(&dYg1, maxM * Ng * 4));
    NC_CUDA_CHECK(cudaMalloc(&dYd0, maxM * Nd * 2));
    NC_CUDA_CHECK(cudaMalloc(&dYd1, maxM * Nd * 2));
    NC_CUDA_CHECK(cudaMalloc(&dYu0, maxM * Nup * 2));
    NC_CUDA_CHECK(cudaMalloc(&dYu1, maxM * Nup * 2));
    NC_CUDA_CHECK(cudaMalloc(&dWgt, bf16_p12_tiles_bytes(Ng, K)));
    NC_CUDA_CHECK(cudaMalloc(&dWgm, bf16_p12_meta_bytes(Ng)));
    NC_CUDA_CHECK(cudaMalloc(&dWdt, bf16_p12_tiles_bytes(Nd, K)));
    NC_CUDA_CHECK(cudaMalloc(&dWdm, bf16_p12_meta_bytes(Nd)));
    NC_CUDA_CHECK(cudaMalloc(&dWut, bf16_p12_tiles_bytes(Nup, Kup)));
    NC_CUDA_CHECK(cudaMalloc(&dWum, bf16_p12_meta_bytes(Nup)));
    NC_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dWg, hWg.data(), hWg.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dWd, hWd.data(), hWd.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dXu, hXu.data(), hXu.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dWu, hWu.data(), hWu.size() * 2, cudaMemcpyHostToDevice));
    launch_build_bf16_p12(dWg, dWgt, dWgm, Ng, K, stream);
    launch_build_bf16_p12(dWd, dWdt, dWdm, Nd, K, stream);
    launch_build_bf16_p12(dWu, dWut, dWum, Nup, Kup, stream);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    LinearWeight wu_lw{};
    wu_lw.data = dWu; wu_lw.N = Nup; wu_lw.K = Kup; wu_lw.mode = WeightQuantMode::BF16;
    wu_lw.bf16_p12_tiles = dWut; wu_lw.bf16_p12_meta = dWum;

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int M : {4, 16, 32}) {
        g_bf16_p12_bn16_ovr = 0;
        launch_linear_bf16_p12_dual(dX, dWgt, dWgm, dWg, dYg0, Ng, dWdt, dWdm, dWd, dYd0, Nd, M, K, stream);
        launch_linear(nullptr, dXu, wu_lw, dYu0, nullptr, 0, M, false, stream);
        g_bf16_p12_bn16_ovr = 1;
        launch_linear_bf16_p12_dual(dX, dWgt, dWgm, dWg, dYg1, Ng, dWdt, dWdm, dWd, dYd1, Nd, M, K, stream);
        launch_linear(nullptr, dXu, wu_lw, dYu1, nullptr, 0, M, false, stream);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint32_t> hg0(M * Ng), hg1(M * Ng);
        std::vector<uint16_t> hd0(M * Nd), hd1(M * Nd), hu0(M * Nup), hu1(M * Nup);
        cudaMemcpy(hg0.data(), dYg0, M * Ng * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hg1.data(), dYg1, M * Ng * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hd0.data(), dYd0, M * Nd * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hd1.data(), dYd1, M * Nd * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hu0.data(), dYu0, M * Nup * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hu1.data(), dYu1, M * Nup * 2, cudaMemcpyDeviceToHost);
        int ld = 0;
        for (size_t i = 0; i < hg0.size(); ++i) if (hg0[i] != hg1[i]) ++ld;
        for (size_t i = 0; i < hd0.size(); ++i) if (hd0[i] != hd1[i]) ++ld;
        for (size_t i = 0; i < hu0.size(); ++i) if (hu0[i] != hu1[i]) ++ld;
        diffs += ld;

        // Microbench solo GB/s: dual (4.72 MB) & up (3.54 MB)
        const int ITERS = 200;
        auto bench = [&](int mode, bool is_dual) -> float {
            g_bf16_p12_bn16_ovr = mode;
            for (int i = 0; i < 20; ++i) {
                if (is_dual) launch_linear_bf16_p12_dual(dX, dWgt, dWgm, dWg, dYg1, Ng, dWdt, dWdm, dWd, dYd1, Nd, M, K, stream);
                else         launch_linear(nullptr, dXu, wu_lw, dYu1, nullptr, 0, M, false, stream);
            }
            cudaEventRecord(e0, stream);
            for (int i = 0; i < ITERS; ++i) {
                if (is_dual) launch_linear_bf16_p12_dual(dX, dWgt, dWgm, dWg, dYg1, Ng, dWdt, dWdm, dWd, dYd1, Nd, M, K, stream);
                else         launch_linear(nullptr, dXu, wu_lw, dYu1, nullptr, 0, M, false, stream);
            }
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            return ms * 1000.0f / ITERS;
        };
        float d32 = bench(0, true), d16 = bench(1, true);
        float u32 = bench(0, false), u16 = bench(1, false);
        std::printf("  [74A p12 M=%2d] dual: BN32=%.1f us (%.0f GB/s) vs BN16=%.1f us (%.0f GB/s, %.2fx) | up: BN32=%.1f vs BN16=%.1f us (%.2fx) | diffs=%d\n",
                    M, d32, 4718.6f / d32, d16, 4718.6f / d16, d32 / d16, u32, u16, u32 / u16, ld);
    }
    g_bf16_p12_bn16_ovr = -1;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dX); cudaFree(dWg); cudaFree(dWd); cudaFree(dXu); cudaFree(dWu);
    cudaFree(dYg0); cudaFree(dYg1); cudaFree(dYd0); cudaFree(dYd1); cudaFree(dYu0); cudaFree(dYu1);
    cudaFree(dWgt); cudaFree(dWgm); cudaFree(dWdt); cudaFree(dWdm); cudaFree(dWut); cudaFree(dWum);
    return diffs;
}


int launch_test_wave9_mxfp8_mcap_bf16_sk(cudaStream_t stream) {
    int errs = 0;
    uint32_t rng = 0x9A080001u;
    auto rf = [&]() { rng = rng * 1664525u + 1013904223u; return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f; };
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    // 1. tc_v2 M_CAP=8 vs M_CAP=16 (0 bit_diffs!) on 4-matrix rotating cold DRAM [3072, 4096] (50.3 MB total > 24MB L2!)
    {
        constexpr int N = 3072, K = 4096, NB = K / 32, ROTS = 4;
        std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
        for (auto& b : hw) { __nv_fp8_e4m3 f(rf()); b = f.__x; }
        for (auto& b : hs) b = static_cast<uint8_t>(124 + (rng & 3u));
        std::vector<__nv_bfloat16> hx(16ULL * K);
        for (auto& v : hx) v = __float2bfloat16(rf());

        uint8_t *dw[ROTS], *ds[ROTS]; __nv_bfloat16 *dx, *dy0, *dy1;
        for (int r = 0; r < ROTS; ++r) {
            NC_CUDA_CHECK(cudaMalloc(&dw[r], hw.size())); NC_CUDA_CHECK(cudaMalloc(&ds[r], hs.size()));
            cudaMemcpy(dw[r], hw.data(), hw.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(ds[r], hs.data(), hs.size(), cudaMemcpyHostToDevice);
        }
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy0, 16ULL * N * 2)); NC_CUDA_CHECK(cudaMalloc(&dy1, 16ULL * N * 2));
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);

        for (int M : {4, 6, 8}) {
            int g = N / 32;
            gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false, 16><<<g, 128, 0, stream>>>(dx, dw[0], ds[0], dy0, M, N, K);
            gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false,  8><<<g, 128, 0, stream>>>(dx, dw[0], ds[0], dy1, M, N, K);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h0(M * N), h1(M * N);
            cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost);
            int ld = 0;
            for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++ld;
            errs += ld;

            const int IT = 80;
            auto bm = [&](int cap) -> float {
                for (int i = 0; i < 8; ++i) {
                    int r = i & (ROTS - 1);
                    if (cap == 8) gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false, 8><<<g, 128, 0, stream>>>(dx, dw[r], ds[r], dy1, M, N, K);
                    else          gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false, 16><<<g, 128, 0, stream>>>(dx, dw[r], ds[r], dy1, M, N, K);
                }
                cudaEventRecord(e0, stream);
                for (int i = 0; i < IT; ++i) {
                    int r = i & (ROTS - 1);
                    if (cap == 8) gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false, 8><<<g, 128, 0, stream>>>(dx, dw[r], ds[r], dy1, M, N, K);
                    else          gemv_mxfp8_tc_v2_kernel_cutlass<1, 32, true, false, false, 16><<<g, 128, 0, stream>>>(dx, dw[r], ds[r], dy1, M, N, K);
                }
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                return ms * 1000.0f / IT;
            };
            float t16 = bm(16), t8 = bm(8);
            std::printf("  [76A cold-DRAM tc_v2 [3072,4096] M=%d] cap16=%.1f (%.0f GB/s) vs cap8=%.1f us (%.0f GB/s, %.2fx) | diffs=%d\n",
                        M, t16, 12976.1f / t16, t8, 12976.1f / t8, t16 / t8, ld);
        }
        for (int r = 0; r < ROTS; ++r) { cudaFree(dw[r]); cudaFree(ds[r]); }
        cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
    }

    // 2. sb_ln production SC4=true, EXC4=false: cap16(LB4) vs cap8(LB5) vs cap8(LB4) on [18432, 3072] (56.6 MB cold DRAM!)
    {
        constexpr int N = 18432, K = 3072, NB = K / 32;
        std::vector<uint8_t> hw(size_t(N) * K), hs(size_t(N) * NB);
        for (auto& b : hw) { __nv_fp8_e4m3 f(rf()); b = f.__x; }
        for (int n = 0; n < N; ++n) {
            for (int b = 0; b < NB; ++b) { rng = rng * 1664525u + 1013904223u; hs[size_t(n) * NB + b] = static_cast<uint8_t>(122 + (rng & 1u)); }
        }
        std::vector<__nv_bfloat16> hx(8ULL * K);
        for (auto& v : hx) v = __float2bfloat16(rf());

        LinearWeight W{}; W.N = N; W.K = K; W.mode = WeightQuantMode::MXFP8; W.mx8_rebase_ok = true;
        NC_CUDA_CHECK(cudaMalloc(&W.data, hw.size())); NC_CUDA_CHECK(cudaMalloc(&W.scale, hs.size()));
        NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_tiles, mx8_sb3072_tiles_bytes(N)));
        NC_CUDA_CHECK(cudaMalloc(&W.mx8_sb_meta,  mx8_sb3072_meta_bytes(N)));
        cudaMemcpy(W.data, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(W.scale, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        launch_build_mx8_sb3072(W, W.mx8_sb_tiles, W.mx8_sb_meta, stream);

        __nv_bfloat16 *dx, *dy0, *dy1;
        NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dy0, 8ULL * N * 2)); NC_CUDA_CHECK(cudaMalloc(&dy1, 8ULL * N * 2));
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        const auto* sbt = static_cast<const SbTileK128*>(W.mx8_sb_tiles);
        const auto* wd  = static_cast<const uint8_t*>(W.data);
        int g = N / 32;
        for (int M : {6, 8}) {
            gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy0, M, N, 16.0f, 1.0f/16.0f);
            gemv_mxfp8_tc_v2_sb_ln_k<1, false,  8, 5, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint16_t> h0(M * N), h1(M * N);
            cudaMemcpy(h0.data(), dy0, h0.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(h1.data(), dy1, h1.size() * 2, cudaMemcpyDeviceToHost);
            int ld = 0;
            for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++ld;
            errs += ld;
            const int IT = 60;
            auto bm = [&](int mode) -> float {
                for (int i = 0; i < 8; ++i) {
                    if (mode == 0)      gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                    else if (mode == 1) gemv_mxfp8_tc_v2_sb_ln_k<1, false,  8, 5, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                    else                gemv_mxfp8_tc_v2_sb_ln_k<1, false,  8, 4, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                }
                cudaEventRecord(e0, stream);
                for (int i = 0; i < IT; ++i) {
                    if (mode == 0)      gemv_mxfp8_tc_v2_sb_ln_k<1, false, 16, 4, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                    else if (mode == 1) gemv_mxfp8_tc_v2_sb_ln_k<1, false,  8, 5, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                    else                gemv_mxfp8_tc_v2_sb_ln_k<1, false,  8, 4, false, true, false><<<g, 128, 0, stream>>>(dx, sbt, W.mx8_sb_meta, wd, W.scale, dy1, M, N, 16.0f, 1.0f/16.0f);
                }
                cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
                return ms * 1000.0f / IT;
            };
            float t16 = bm(0), t85 = bm(1), t84 = bm(2);
            std::printf("  [76A cold-DRAM sb_ln [18432,3072] M=%d] cap16(LB4)=%.1f (%.0f) | cap8(LB5)=%.1f (%.0f, %.2fx) | cap8(LB4)=%.1f (%.0f, %.2fx) | diffs=%d\n",
                        M, t16, 51904.5f/t16, t85, 51904.5f/t85, t16/t85, t84, 51904.5f/t84, t16/t84, ld);
        }
        cudaFree(W.data); cudaFree(W.scale); cudaFree(W.mx8_sb_tiles); cudaFree(W.mx8_sb_meta);
        cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return errs;
}

} // namespace nc
