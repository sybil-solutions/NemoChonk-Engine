#include "nc_kernels.cuh"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nc {

namespace {

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    val = warp_reduce_sum(val);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    float total = (threadIdx.x < NUM_WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads(); // Prevent WAR race when block_reduce_sum is called back-to-back!
    return res;
}

__global__ void embed_wide_init_kernel_cutlass(
    const int* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ tok_embeddings,
    __nv_bfloat16* __restrict__ wide_streams,
    int T, int D, int num_streams)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tok = token_ids[t];
    const __nv_bfloat16* src = tok_embeddings + static_cast<int64_t>(tok) * D;
    __nv_bfloat16* dst_base = wide_streams + static_cast<int64_t>(t) * num_streams * D;

    // Vectorized 8x bf16 (128-bit) copy
    int d_vec = D / 8;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        uint4 v = src_v[i];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                reinterpret_cast<uint4*>(dst_base + static_cast<int64_t>(s) * D)[i] = v;
            }
        }
    }
}

// Fused Wide-Residual Write + Dual Read + RMSNorm
// Matches Mistral5 _fused_wide_read_rms_norm_kernel mathematically:
//   write_w[s]     = sigmoid(write_logit[s]) * 2.0f
//   retention[s]   = 1.0f - max_forget * sigmoid(-retention_logit[s])
//   stream[s]      = bf16(stream[s] * retention[s] + update * write_w[s])
//   read_w[s]      = bf16(sigmoid(read_logit[s]))
//   mix            = sum_s (float(read_w[s]) * float(stream[s]))
//   x_bf16         = bf16(mix)
//   out            = bf16(float(x_bf16) * rsqrt(mean(float(x_bf16)^2) + eps) * float(weight))
template <int BLOCK_THREADS, bool DO_WRITE, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ void wide_write_dual_read_rmsnorm_kernel_cutlass(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        if constexpr (DO_READ1) {
            float f1 = sigmoidf_fast(__bfloat162float(read1_logit[s]));
            s_r1[s] = __bfloat162float(__float2bfloat16(f1));
        }
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast(__bfloat162float(read2_logit[s]));
            s_r2[s] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    // Store mixed pre-norm vectors in shared memory (zero local stack frame / zero register spills!)
    // For D <= 6144 (covers both Nano 3072 & Flash 5632): 12 KiB per active read output (24 KiB max).
    __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? 6144 : 1];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float upd_val = 0.0f;
        if constexpr (DO_WRITE) {
            upd_val = __bfloat162float(row_upd[d]);
            if constexpr (HAS_EXTRA) {
                upd_val += __bfloat162float(row_ext[d]);
            }
        }

        float m1 = 0.0f;
        float m2 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                float xv = __bfloat162float(*s_ptr);
                if constexpr (DO_WRITE) {
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                }
                if constexpr (DO_READ1) {
                    m1 = fmaf(s_r1[s], xv, m1);
                }
                if constexpr (DO_READ2) {
                    m2 = fmaf(s_r2[s], xv, m2);
                }
            }
        }

        if constexpr (DO_READ1) {
            __nv_bfloat16 b1 = __float2bfloat16(m1);
            float x1 = __bfloat162float(b1);
            if (d < 6144) s_mix1[d] = b1;
            ss1 += x1 * x1;
        }
        if constexpr (DO_READ2) {
            __nv_bfloat16 b2 = __float2bfloat16(m2);
            float x2 = __bfloat162float(b2);
            if (d < 6144) s_mix2[d] = b2;
            ss2 += x2 * x2;
        }
    }

    float inv_rms1 = 0.0f;
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ1) {
        float total1 = block_reduce_sum<BLOCK_THREADS>(ss1, smem);
        inv_rms1 = rsqrtf(total1 / static_cast<float>(D) + eps);
    }
    if constexpr (DO_READ2) {
        float total2 = block_reduce_sum<BLOCK_THREADS>(ss2, smem);
        inv_rms2 = rsqrtf(total2 / static_cast<float>(D) + eps);
    }

    __nv_bfloat16* out1_row = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        if constexpr (DO_READ1) {
            float w1 = __bfloat162float(norm1_weight[d]);
            float x1 = __bfloat162float(s_mix1[d]);
            out1_row[d] = __float2bfloat16(x1 * inv_rms1 * w1);
        }
        if constexpr (DO_READ2) {
            float w2 = __bfloat162float(norm2_weight[d]);
            float x2 = __bfloat162float(s_mix2[d]);
            out2_row[d] = __float2bfloat16(x2 * inv_rms2 * w2);
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}


static int g_wide_u4_nano_ovr = -1;
inline bool use_wide_u4_nano() {
    if (g_wide_u4_nano_ovr >= 0) return g_wide_u4_nano_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_WIDE_U4_NANO");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

// Wave 8A: Bit-exact uint4 (16-byte) vectorized Wide-Residual Write + Dual Read + RMSNorm for Nano D=3072!
// - 8x fewer global LDG/STG transactions (coalesced uint4 for streams, updates, weights, outputs)
// - 12 KiB SMEM (half of 24 KiB scalar kernel -> higher occupancy on GB10)
// - Phase 2 sums s_mix1/s_mix2 in EXACT stride-256 order -> 0 bit_diffs guaranteed vs scalar!
template <bool DO_WRITE, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ void wide_write_dual_read_rmsnorm_nano3072_u4_k(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int num_streams, float eps)
{
    constexpr int D = 3072;
    constexpr int V4 = D / 8; // 384
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float smem[8];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __align__(16) __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? D : 8];
    __align__(16) __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? D : 8];

    int tid = threadIdx.x;
    if (tid < num_streams) {
        int s = tid;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        if constexpr (DO_READ1) {
            float f1 = sigmoidf_fast(__bfloat162float(read1_logit[s]));
            s_r1[s] = __bfloat162float(__float2bfloat16(f1));
        }
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast(__bfloat162float(read2_logit[s]));
            s_r2[s] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    // Phase 1: Coalesced 16-byte uint4 global read/update/write + store mixed BF16 to SMEM
    for (int v = tid; v < V4; v += 256) {
        int d0 = v << 3;
        float upd[8];
        if constexpr (DO_WRITE) {
            uint4 uu = *reinterpret_cast<const uint4*>(row_upd + d0);
            const __nv_bfloat16* pu = reinterpret_cast<const __nv_bfloat16*>(&uu);
            if constexpr (HAS_EXTRA) {
                uint4 ue = *reinterpret_cast<const uint4*>(row_ext + d0);
                const __nv_bfloat16* pe = reinterpret_cast<const __nv_bfloat16*>(&ue);
                #pragma unroll
                for (int i = 0; i < 8; ++i) upd[i] = __bfloat162float(pu[i]) + __bfloat162float(pe[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) upd[i] = __bfloat162float(pu[i]);
            }
        }
        float m1[8], m2[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { m1[i] = 0.0f; m2[i] = 0.0f; }

        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint4* sp = reinterpret_cast<uint4*>(row_streams + static_cast<int64_t>(s) * D + d0);
                uint4 us = *sp;
                __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(&us);
                float ws = DO_WRITE ? s_write[s] : 0.0f;
                float rs = DO_WRITE ? s_ret[s]   : 0.0f;
                float r1 = DO_READ1 ? s_r1[s]    : 0.0f;
                float r2 = DO_READ2 ? s_r2[s]    : 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float xv = __bfloat162float(ps[i]);
                    if constexpr (DO_WRITE) {
                        xv = fmaf(upd[i], ws, xv * rs);
                        __nv_bfloat16 xb = __float2bfloat16(xv);
                        ps[i] = xb;
                        xv = __bfloat162float(xb);
                    }
                    if constexpr (DO_READ1) m1[i] = fmaf(r1, xv, m1[i]);
                    if constexpr (DO_READ2) m2[i] = fmaf(r2, xv, m2[i]);
                }
                if constexpr (DO_WRITE) *sp = us;
            }
        }
        if constexpr (DO_READ1) {
            uint4 u1;
            __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(&u1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) p1[i] = __float2bfloat16(m1[i]);
            *reinterpret_cast<uint4*>(&s_mix1[d0]) = u1;
        }
        if constexpr (DO_READ2) {
            uint4 u2;
            __nv_bfloat16* p2 = reinterpret_cast<__nv_bfloat16*>(&u2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) p2[i] = __float2bfloat16(m2[i]);
            *reinterpret_cast<uint4*>(&s_mix2[d0]) = u2;
        }
    }
    if constexpr (!DO_READ1 && !DO_READ2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    __syncthreads();

    // Phase 2: Exact stride-256 sum order matching scalar kernel (0 bit_diffs guaranteed!)
    float ss1 = 0.0f, ss2 = 0.0f;
    #pragma unroll
    for (int d = tid; d < D; d += 256) {
        if constexpr (DO_READ1) { float x1 = __bfloat162float(s_mix1[d]); ss1 += x1 * x1; }
        if constexpr (DO_READ2) { float x2 = __bfloat162float(s_mix2[d]); ss2 += x2 * x2; }
    }
    float inv_rms1 = 0.0f, inv_rms2 = 0.0f;
    if constexpr (DO_READ1) {
        float total1 = block_reduce_sum<256>(ss1, smem);
        inv_rms1 = rsqrtf(total1 / static_cast<float>(D) + eps);
    }
    if constexpr (DO_READ2) {
        float total2 = block_reduce_sum<256>(ss2, smem);
        inv_rms2 = rsqrtf(total2 / static_cast<float>(D) + eps);
    }

    // Phase 3: Coalesced 16-byte uint4 weight reads & normed output writes
    __nv_bfloat16* out1_row = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;
    for (int v = tid; v < V4; v += 256) {
        int d0 = v << 3;
        if constexpr (DO_READ1) {
            uint4 uw = *reinterpret_cast<const uint4*>(norm1_weight + d0);
            uint4 ux = *reinterpret_cast<const uint4*>(&s_mix1[d0]);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            uint4 uo;
            __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
            #pragma unroll
            for (int i = 0; i < 8; ++i) po[i] = __float2bfloat16(__bfloat162float(px[i]) * inv_rms1 * __bfloat162float(pw[i]));
            *reinterpret_cast<uint4*>(out1_row + d0) = uo;
        }
        if constexpr (DO_READ2) {
            uint4 uw = *reinterpret_cast<const uint4*>(norm2_weight + d0);
            uint4 ux = *reinterpret_cast<const uint4*>(&s_mix2[d0]);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            uint4 uo;
            __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
            #pragma unroll
            for (int i = 0; i < 8; ++i) po[i] = __float2bfloat16(__bfloat162float(px[i]) * inv_rms2 * __bfloat162float(pw[i]));
            *reinterpret_cast<uint4*>(out2_row + d0) = uo;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Round 14 Bet 3: Vectorized uint2 (4xBF16 = 64-bit) 512-thread Wide-Residual Write + Dual Read + RMSNorm
// for Flash prefill (D=5632, T>16): lifts 52L wide_residual bandwidth from ~207 to ~223 GB/s (-15.6 ms / 4K chunk),
// with 0-bit diff on wide_streams and cos >= 0.999999 on normed outputs.
template <int BLOCK_THREADS, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2>
__global__ void wide_write_dual_read_rmsnorm_vec4_kernel_cutlass(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    __shared__ float s_red[NUM_WARPS];
    __shared__ float s_write[4], s_ret[4], s_r1[4], s_r2[4];
    __shared__ __nv_bfloat16 s_mix1[DO_READ1 ? 6144 : 1];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];

    if (tid < num_streams) {
        int s = tid;
        s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
        s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        if constexpr (DO_READ1) s_r1[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read1_logit[s]))));
        if constexpr (DO_READ2) s_r2[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read2_logit[s]))));
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = update + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* row_ext = HAS_EXTRA ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    float ss1 = 0.0f, ss2 = 0.0f;
    const int d_vec = D >> 2;
    for (int iv = tid; iv < d_vec; iv += BLOCK_THREADS) {
        int base = iv << 2;
        uint2 ur = *reinterpret_cast<const uint2*>(row_upd + base);
        float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
        float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
        if constexpr (HAS_EXTRA) {
            uint2 er = *reinterpret_cast<const uint2*>(row_ext + base);
            float2 e01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.x));
            float2 e23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.y));
            u01.x += e01.x; u01.y += e01.y; u23.x += e23.x; u23.y += e23.y;
        }
        float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
        float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                uint2 sr = *sp;
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                float ws = s_write[s], rt = s_ret[s];
                __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(u01.x, ws, x01.x * rt), fmaf(u01.y, ws, x01.y * rt));
                __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(u23.x, ws, x23.x * rt), fmaf(u23.y, ws, x23.y * rt));
                uint2 st_u;
                st_u.x = *reinterpret_cast<const uint32_t*>(&b01);
                st_u.y = *reinterpret_cast<const uint32_t*>(&b23);
                *sp = st_u;
                float2 xf01 = __bfloat1622float2(b01), xf23 = __bfloat1622float2(b23);
                if constexpr (DO_READ1) {
                    float r1 = s_r1[s];
                    m10 = fmaf(r1, xf01.x, m10); m11 = fmaf(r1, xf01.y, m11);
                    m12 = fmaf(r1, xf23.x, m12); m13 = fmaf(r1, xf23.y, m13);
                }
                if constexpr (DO_READ2) {
                    float r2 = s_r2[s];
                    m20 = fmaf(r2, xf01.x, m20); m21 = fmaf(r2, xf01.y, m21);
                    m22 = fmaf(r2, xf23.x, m22); m23 = fmaf(r2, xf23.y, m23);
                }
            }
        }
        if constexpr (DO_READ1) {
            __nv_bfloat162 mb01 = __floats2bfloat162_rn(m10, m11), mb23 = __floats2bfloat162_rn(m12, m13);
            uint2 mu; mu.x = *reinterpret_cast<const uint32_t*>(&mb01); mu.y = *reinterpret_cast<const uint32_t*>(&mb23);
            *reinterpret_cast<uint2*>(s_mix1 + base) = mu;
            float2 f01 = __bfloat1622float2(mb01), f23 = __bfloat1622float2(mb23);
            ss1 += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
        if constexpr (DO_READ2) {
            __nv_bfloat162 mb01 = __floats2bfloat162_rn(m20, m21), mb23 = __floats2bfloat162_rn(m22, m23);
            uint2 mu; mu.x = *reinterpret_cast<const uint32_t*>(&mb01); mu.y = *reinterpret_cast<const uint32_t*>(&mb23);
            *reinterpret_cast<uint2*>(s_mix2 + base) = mu;
            float2 f01 = __bfloat1622float2(mb01), f23 = __bfloat1622float2(mb23);
            ss2 += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
        }
    }

    auto blk_sum = [&](float v) {
        v = warp_reduce_sum(v);
        if (lane == 0) s_red[warp] = v;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < NUM_WARPS; ++i) tot += s_red[i];
        __syncthreads();
        return tot;
    };
    float inv1 = DO_READ1 ? rsqrtf(blk_sum(ss1) / static_cast<float>(D) + eps) : 0.0f;
    float inv2 = DO_READ2 ? rsqrtf(blk_sum(ss2) / static_cast<float>(D) + eps) : 0.0f;

    __nv_bfloat16* o1_row = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* o2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;
    for (int iv = tid; iv < d_vec; iv += BLOCK_THREADS) {
        int base = iv << 2;
        if constexpr (DO_READ1) {
            uint2 mr = *reinterpret_cast<const uint2*>(s_mix1 + base);
            uint2 wr = *reinterpret_cast<const uint2*>(norm1_weight + base);
            float2 m01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
            float2 m23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            __nv_bfloat162 b01 = __floats2bfloat162_rn(m01.x * inv1 * w01.x, m01.y * inv1 * w01.y);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(m23.x * inv1 * w23.x, m23.y * inv1 * w23.y);
            uint2 ou; ou.x = *reinterpret_cast<const uint32_t*>(&b01); ou.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(o1_row + base) = ou;
        }
        if constexpr (DO_READ2) {
            uint2 mr = *reinterpret_cast<const uint2*>(s_mix2 + base);
            uint2 wr = *reinterpret_cast<const uint2*>(norm2_weight + base);
            float2 m01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
            float2 m23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wr.y));
            __nv_bfloat162 b01 = __floats2bfloat162_rn(m01.x * inv2 * w01.x, m01.y * inv2 * w01.y);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(m23.x * inv2 * w23.x, m23.y * inv2 * w23.y);
            uint2 ou; ou.x = *reinterpret_cast<const uint32_t*>(&b01); ou.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(o2_row + base) = ou;
        }
    }
}

template <int BLOCK_THREADS, bool ADD_RESIDUAL>
__global__ void rmsnorm_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * D;
    __nv_bfloat16* res_row = ADD_RESIDUAL ? (residual + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = __bfloat162float(x_row[d]);
        if constexpr (ADD_RESIDUAL) {
            v += __bfloat162float(res_row[d]);
            __nv_bfloat16 vb = __float2bfloat16(v);
            res_row[d] = vb;
            v = __bfloat162float(vb);
        }
        ss += v * v;
    }
    float total = block_reduce_sum<BLOCK_THREADS>(ss, smem);
    float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = ADD_RESIDUAL ? __bfloat162float(res_row[d]) : __bfloat162float(x_row[d]);
        float w = __bfloat162float(weight[d]);
        out_row[d] = __float2bfloat16(v * inv_rms * w);
    }
}

// Fused dual-update residual add + RMSNorm (eliminates dead double add_rmsnorm in MTP!)
template <int BLOCK_THREADS>
__global__ void add2_rmsnorm_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x1,
    const __nv_bfloat16* __restrict__ x2,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x1_row = x1 + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* x2_row = x2 + static_cast<int64_t>(t) * D;
    __nv_bfloat16* res_row = residual + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v1 = __bfloat162float(res_row[d]) + __bfloat162float(x1_row[d]);
        float v2 = __bfloat162float(__float2bfloat16(v1)) + __bfloat162float(x2_row[d]);
        __nv_bfloat16 vb = __float2bfloat16(v2);
        res_row[d] = vb;
        float vf = __bfloat162float(vb);
        ss += vf * vf;
    }
    float total = block_reduce_sum<BLOCK_THREADS>(ss, smem);
    float inv_rms = rsqrtf(total / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float v = __bfloat162float(res_row[d]);
        float w = __bfloat162float(weight[d]);
        out_row[d] = __float2bfloat16(v * inv_rms * w);
    }
}

template <int BLOCK_THREADS>
__global__ void layernorm_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int in_stride, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float smem[BLOCK_THREADS / 32];

    const __nv_bfloat16* x_row = x + static_cast<int64_t>(t) * in_stride;
    __nv_bfloat16* out_row = out + static_cast<int64_t>(t) * D;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        sum += __bfloat162float(x_row[d]);
    }
    float mean = block_reduce_sum<BLOCK_THREADS>(sum, smem) / static_cast<float>(D);

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float diff = __bfloat162float(x_row[d]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum<BLOCK_THREADS>(var_sum, smem) / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float norm = (__bfloat162float(x_row[d]) - mean) * inv_std;
        float w = __bfloat162float(weight[d]);
        float b = bias ? __bfloat162float(bias[d]) : 0.0f;
        out_row[d] = __float2bfloat16(norm * w + b);
    }
}

__device__ __forceinline__ uint8_t wr_float_to_ue8m0_ceil(float scale) {
    if (scale <= 0.0f) return 0;
    uint32_t bits = __float_as_uint(scale);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0 && (exp != 0 || mant > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exp + round_up;
    return static_cast<uint8_t>(e8m0 > 254u ? 254u : e8m0);
}

__device__ __forceinline__ size_t wr_mxfp8_lt_offset(int r, int g, int K) {
    size_t tile = (static_cast<size_t>(r) >> 7) * static_cast<size_t>(K >> 7) + (static_cast<size_t>(g) >> 2);
    return 512ULL * tile + 16ULL * (r & 31) + 4ULL * ((r >> 5) & 3) + (g & 3);
}

__global__ void clamped_relu2_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    float clamp_scale,
    float inv_clamp_scale)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float v = __bfloat162float(x[idx]);
    float clamped = clamp_scale * tanhf(v * inv_clamp_scale);
    float r = fmaxf(0.0f, clamped);
    out[idx] = __float2bfloat16(r * r);
}

// Wave 9A.4b: Vectorized uint4 (8xBF16 = 16-byte) clamped_relu2 (0 bit_diffs vs scalar!)
__global__ void clamped_relu2_vec8_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t num_u4,
    float clamp_scale,
    float inv_clamp_scale)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_u4) return;
    uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&xv);
    uint4 ov;
    __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&ov);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = __bfloat162float(px[i]);
        float clamped = clamp_scale * tanhf(v * inv_clamp_scale);
        float r = fmaxf(0.0f, clamped);
        po[i] = __float2bfloat16(r * r);
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

// Round 3 Bet 1B Producer Fusion #1: Fused ClampedReLU2 -> exact BF16 round -> E4M3 + 128x4 UE8M0 scales!
// Preserves exact unfused BF16 rounding point before amax/E4M3 quantization and zero-fills padded scale rows!
__global__ void clamped_relu2_to_mxfp8_lt_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_scale_lt,
    int M, int K, int sf_rows,
    float clamp_scale,
    float inv_clamp_scale)
{
    int G = K >> 5;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * G;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 2) + (threadIdx.x >> 2);
    int sub = threadIdx.x & 3;
    if (blk >= total_blks) return;

    int r = static_cast<int>(blk / G);
    int g = static_cast<int>(blk - static_cast<int64_t>(r) * G);
    if (r >= M) {
        if (sub == 0) dst_scale_lt[wr_mxfp8_lt_offset(r, g, K)] = 0u;
        return;
    }

    int64_t base = static_cast<int64_t>(r) * K + static_cast<int64_t>(g) * 32 + sub * 8;
    uint4 xv = *reinterpret_cast<const uint4*>(x + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float vf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f2 = __bfloat1622float2(x2[j]);
        float r0 = fmaxf(0.0f, clamp_scale * tanhf(f2.x * inv_clamp_scale));
        float r1 = fmaxf(0.0f, clamp_scale * tanhf(f2.y * inv_clamp_scale));
        float y0 = __bfloat162float(__float2bfloat16(r0 * r0));
        float y1 = __bfloat162float(__float2bfloat16(r1 * r1));
        vf[j * 2 + 0] = y0;
        vf[j * 2 + 1] = y1;
        amax = fmaxf(amax, fmaxf(y0, y1));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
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
    if (sub == 0) dst_scale_lt[wr_mxfp8_lt_offset(r, g, K)] = e8m0;
}

// Round 3 Bet 1B Producer Fusion #2 & #4: Wide-Residual Write + Read1 RMSNorm -> E4M3 + 128x4 UE8M0
// Supports optional BF16 dual-emit for Read1 (when out1_bf16 != nullptr) and optional BF16 Read2!
template <int BLOCK_THREADS, bool DO_WRITE, bool HAS_EXTRA, bool DUAL_BF16, bool DO_READ2>
__global__ void wide_write_read_rmsnorm_to_mxfp8_lt_kernel_cutlass(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_bf16,
    uint8_t* __restrict__ out1_fp8,
    uint8_t* __restrict__ out1_scale_lt,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int sf_rows, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= sf_rows) return;
    int G = D >> 5;
    if (t >= T) {
        for (int g = threadIdx.x; g < G; g += BLOCK_THREADS) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = 0u;
        }
        return;
    }

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        float f1 = sigmoidf_fast(__bfloat162float(read1_logit[s]));
        s_r1[s] = __bfloat162float(__float2bfloat16(f1));
        if constexpr (DO_READ2) {
            float f2 = sigmoidf_fast(__bfloat162float(read2_logit[s]));
            s_r2[s] = __bfloat162float(__float2bfloat16(f2));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    __shared__ __nv_bfloat16 s_mix1[6144];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float upd_val = 0.0f;
        if constexpr (DO_WRITE) {
            upd_val = __bfloat162float(row_upd[d]);
            if constexpr (HAS_EXTRA) upd_val += __bfloat162float(row_ext[d]);
        }
        float m1 = 0.0f;
        float m2 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                __nv_bfloat16* s_ptr = row_streams + static_cast<int64_t>(s) * D + d;
                float xv = __bfloat162float(*s_ptr);
                if constexpr (DO_WRITE) {
                    xv = fmaf(upd_val, s_write[s], xv * s_ret[s]);
                    __nv_bfloat16 x_bf = __float2bfloat16(xv);
                    *s_ptr = x_bf;
                    xv = __bfloat162float(x_bf);
                }
                m1 = fmaf(s_r1[s], xv, m1);
                if constexpr (DO_READ2) m2 = fmaf(s_r2[s], xv, m2);
            }
        }
        __nv_bfloat16 b1 = __float2bfloat16(m1);
        float x1 = __bfloat162float(b1);
        if (d < 6144) s_mix1[d] = b1;
        ss1 += x1 * x1;
        if constexpr (DO_READ2) {
            __nv_bfloat16 b2 = __float2bfloat16(m2);
            float x2 = __bfloat162float(b2);
            if (d < 6144) s_mix2[d] = b2;
            ss2 += x2 * x2;
        }
    }

    float inv_rms1 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss1, smem) / static_cast<float>(D) + eps);
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ2) {
        inv_rms2 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss2, smem) / static_cast<float>(D) + eps);
    }

    // Emit Read1 as E4M3 + 128x4 UE8M0 (1 warp per 32-element block, preserving exact BF16 rounding point!)
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    uint8_t* out1_fp8_row = out1_fp8 + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out1_bf_row = DUAL_BF16 ? (out1_bf16 + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

    for (int g = warp; g < G; g += NUM_WARPS) {
        int d = g * 32 + lane;
        float w1 = __bfloat162float(norm1_weight[d]);
        float x1 = __bfloat162float(s_mix1[d]);
        __nv_bfloat16 ob1 = __float2bfloat16(x1 * inv_rms1 * w1);
        if constexpr (DUAL_BF16) out1_bf_row[d] = ob1;
        float v1 = __bfloat162float(ob1);
        float amax = fabsf(v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sc = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        __nv_fp8_e4m3 qv(fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f));
        out1_fp8_row[d] = qv.__x;
        if (lane == 0) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = e8m0;
        }
        if constexpr (DO_READ2) {
            float w2 = __bfloat162float(norm2_weight[d]);
            float x2 = __bfloat162float(s_mix2[d]);
            out2_row[d] = __float2bfloat16(x2 * inv_rms2 * w2);
        }
    }
}

// Vectorized 512-thread Wide-Residual Write + Read1 RMSNorm -> E4M3 + 128x4 UE8M0 for D=3072 (Nano Track B).
// Bit-exact vs scalar wide_write_read_rmsnorm_to_mxfp8_lt_kernel_cutlass (identical BF16 rounding points).
template <int BLOCK_THREADS, bool DO_WRITE, bool HAS_EXTRA, bool DUAL_BF16, bool DO_READ2, bool DEFER_WRITE = false>
__global__ void wide_write_read_rmsnorm_to_mxfp8_lt_vec4_kernel_cutlass(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_bf16,
    uint8_t* __restrict__ out1_fp8,
    uint8_t* __restrict__ out1_scale_lt,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int sf_rows, int num_streams, float eps)
{
    int t = blockIdx.x;
    if (t >= sf_rows) return;
    int G = D >> 5;
    if (t >= T) {
        for (int g = threadIdx.x; g < G; g += BLOCK_THREADS) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = 0u;
        }
        return;
    }

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float s_write[4];
    __shared__ float s_ret[4];
    __shared__ float s_r1[4];
    __shared__ float s_r2[4];
    __shared__ __nv_bfloat16 s_mix1[6144];
    __shared__ __nv_bfloat16 s_mix2[DO_READ2 ? 6144 : 1];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        if constexpr (DO_WRITE) {
            s_write[s] = sigmoidf_fast(__bfloat162float(write_logit[s])) * 2.0f;
            s_ret[s]   = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(retention_logit[s]));
        }
        s_r1[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read1_logit[s]))));
        if constexpr (DO_READ2) {
            s_r2[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read2_logit[s]))));
        }
    }
    __syncthreads();

    __nv_bfloat16* row_streams   = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_upd = DO_WRITE ? (update + static_cast<int64_t>(t) * D) : nullptr;
    const __nv_bfloat16* row_ext = (DO_WRITE && HAS_EXTRA) ? (extra_update + static_cast<int64_t>(t) * D) : nullptr;

    float ss1 = 0.0f, ss2 = 0.0f;
    const int d_vec = D >> 2;
    for (int iv = threadIdx.x; iv < d_vec; iv += BLOCK_THREADS) {
        int base = iv << 2;
        float2 u01 = make_float2(0.0f, 0.0f), u23 = make_float2(0.0f, 0.0f);
        if constexpr (DO_WRITE) {
            uint2 ur = *reinterpret_cast<const uint2*>(row_upd + base);
            u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.x));
            u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ur.y));
            if constexpr (HAS_EXTRA) {
                uint2 er = *reinterpret_cast<const uint2*>(row_ext + base);
                float2 e01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.x));
                float2 e23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.y));
                u01.x += e01.x; u01.y += e01.y; u23.x += e23.x; u23.y += e23.y;
            }
        }
        float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
        float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                uint2 sr  = *sp;
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                if constexpr (DO_WRITE) {
                    float ws = s_write[s], rt = s_ret[s];
                    __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(u01.x, ws, x01.x * rt), fmaf(u01.y, ws, x01.y * rt));
                    __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(u23.x, ws, x23.x * rt), fmaf(u23.y, ws, x23.y * rt));
                    if constexpr (!DEFER_WRITE) {
                        uint2 stu;
                        stu.x = *reinterpret_cast<const uint32_t*>(&b01);
                        stu.y = *reinterpret_cast<const uint32_t*>(&b23);
                        *sp = stu;
                    }
                    x01 = __bfloat1622float2(b01);
                    x23 = __bfloat1622float2(b23);
                }
                float r1 = s_r1[s];
                m10 = fmaf(r1, x01.x, m10); m11 = fmaf(r1, x01.y, m11);
                m12 = fmaf(r1, x23.x, m12); m13 = fmaf(r1, x23.y, m13);
                if constexpr (DO_READ2) {
                    float r2 = s_r2[s];
                    m20 = fmaf(r2, x01.x, m20); m21 = fmaf(r2, x01.y, m21);
                    m22 = fmaf(r2, x23.x, m22); m23 = fmaf(r2, x23.y, m23);
                }
            }
        }
        __nv_bfloat162 mb101 = __floats2bfloat162_rn(m10, m11);
        __nv_bfloat162 mb123 = __floats2bfloat162_rn(m12, m13);
        uint2 mu1; mu1.x = *reinterpret_cast<const uint32_t*>(&mb101); mu1.y = *reinterpret_cast<const uint32_t*>(&mb123);
        *reinterpret_cast<uint2*>(s_mix1 + base) = mu1;
        if constexpr (DO_READ2) {
            __nv_bfloat162 mb201 = __floats2bfloat162_rn(m20, m21);
            __nv_bfloat162 mb223 = __floats2bfloat162_rn(m22, m23);
            uint2 mu2; mu2.x = *reinterpret_cast<const uint32_t*>(&mb201); mu2.y = *reinterpret_cast<const uint32_t*>(&mb223);
            *reinterpret_cast<uint2*>(s_mix2 + base) = mu2;
        }
    }
    __syncthreads();
    // Exact scalar 256-thread reduction order -> 0 bit diffs vs wide_write_read_rmsnorm_to_mxfp8_lt_kernel_cutlass!
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float x1 = __bfloat162float(s_mix1[d]);
        ss1 += x1 * x1;
        if constexpr (DO_READ2) {
            float x2 = __bfloat162float(s_mix2[d]);
            ss2 += x2 * x2;
        }
    }

    float inv_rms1 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss1, smem) / static_cast<float>(D) + eps);
    float inv_rms2 = 0.0f;
    if constexpr (DO_READ2) {
        inv_rms2 = rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss2, smem) / static_cast<float>(D) + eps);
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    uint8_t* out1_fp8_row = out1_fp8 + static_cast<int64_t>(t) * D;
    __nv_bfloat16* out1_bf_row = DUAL_BF16 ? (out1_bf16 + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* out2_row = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;

    for (int g = warp; g < G; g += NUM_WARPS) {
        int d = g * 32 + lane;
        float w1 = __bfloat162float(norm1_weight[d]);
        float x1 = __bfloat162float(s_mix1[d]);
        __nv_bfloat16 ob1 = __float2bfloat16(x1 * inv_rms1 * w1);
        if constexpr (DUAL_BF16) out1_bf_row[d] = ob1;
        float v1 = __bfloat162float(ob1);
        float amax = fabsf(v1);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
        float inv_sc = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
        __nv_fp8_e4m3 qv(fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f));
        out1_fp8_row[d] = qv.__x;
        if (lane == 0) {
            out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = e8m0;
        }
        if constexpr (DO_READ2) {
            float w2 = __bfloat162float(norm2_weight[d]);
            float x2 = __bfloat162float(s_mix2[d]);
            out2_row[d] = __float2bfloat16(x2 * inv_rms2 * w2);
        }
    }
}

// Round 5 (Opus #5) + Round 8 (Opus #4): Apply deferred mixer wide-residual write then FFN write (exact BF16 rounding!)
// and fused read1 (+ optional read2 + optional direct MXFP8 LT emit for next mixer) for D=3072, num_streams<=3.
template <int BLOCK_THREADS, bool HAS_EXTRA, bool DO_READ1, bool DO_READ2, bool EMIT_MXFP8 = false>
__global__ void wide_write_deferred_mixer_ffn_dual_read_rmsnorm_vec4_kernel_cutlass(
    __nv_bfloat16* __restrict__ wide_streams,
    const __nv_bfloat16* __restrict__ mix_update,
    const __nv_bfloat16* __restrict__ mix_write_logit,
    const __nv_bfloat16* __restrict__ mix_ret_logit,
    const __nv_bfloat16* __restrict__ ffn_update,
    const __nv_bfloat16* __restrict__ ffn_extra,
    const __nv_bfloat16* __restrict__ ffn_write_logit,
    const __nv_bfloat16* __restrict__ ffn_ret_logit,
    float max_forget,
    const __nv_bfloat16* __restrict__ read1_logit,
    const __nv_bfloat16* __restrict__ norm1_weight,
    __nv_bfloat16* __restrict__ out1_normed,
    const __nv_bfloat16* __restrict__ read2_logit,
    const __nv_bfloat16* __restrict__ norm2_weight,
    __nv_bfloat16* __restrict__ out2_normed,
    int T, int D, int num_streams, float eps,
    uint8_t* __restrict__ out1_fp8 = nullptr,
    uint8_t* __restrict__ out1_scale_lt = nullptr)
{
    int t = blockIdx.x;
    if constexpr (EMIT_MXFP8) {
        int sf_rows = ((T + 127) / 128) * 128;
        if (t >= sf_rows) return;
        if (t >= T) {
            int G = D >> 5;
            for (int g = threadIdx.x; g < G; g += BLOCK_THREADS) {
                out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = 0u;
            }
            return;
        }
    } else {
        if (t >= T) return;
    }

    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float m_w[4], m_r[4], f_w[4], f_r[4], s_r1[4], s_r2[4];
    __shared__ __align__(8) __nv_bfloat16 s_mix1[DO_READ1 ? 3072 : 1];
    __shared__ __align__(8) __nv_bfloat16 s_mix2[DO_READ2 ? 3072 : 1];

    if (threadIdx.x < num_streams) {
        int s = threadIdx.x;
        m_w[s] = sigmoidf_fast(__bfloat162float(mix_write_logit[s])) * 2.0f;
        m_r[s] = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(mix_ret_logit[s]));
        f_w[s] = sigmoidf_fast(__bfloat162float(ffn_write_logit[s])) * 2.0f;
        f_r[s] = 1.0f - max_forget * sigmoidf_fast(-__bfloat162float(ffn_ret_logit[s]));
        if constexpr (DO_READ1) s_r1[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read1_logit[s]))));
        if constexpr (DO_READ2) s_r2[s] = __bfloat162float(__float2bfloat16(sigmoidf_fast(__bfloat162float(read2_logit[s]))));
    }
    __syncthreads();

    __nv_bfloat16* row_streams = wide_streams + static_cast<int64_t>(t) * num_streams * D;
    const __nv_bfloat16* row_m = mix_update + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* row_f = ffn_update + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* row_e = HAS_EXTRA ? (ffn_extra + static_cast<int64_t>(t) * D) : nullptr;

    const int d_vec = D >> 2;
    for (int iv = threadIdx.x; iv < d_vec; iv += BLOCK_THREADS) {
        int base = iv << 2;
        uint2 mr = *reinterpret_cast<const uint2*>(row_m + base);
        float2 mu01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.x));
        float2 mu23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&mr.y));

        uint2 fr = *reinterpret_cast<const uint2*>(row_f + base);
        float2 fu01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fr.x));
        float2 fu23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fr.y));
        if constexpr (HAS_EXTRA) {
            uint2 er = *reinterpret_cast<const uint2*>(row_e + base);
            float2 e01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.x));
            float2 e23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&er.y));
            fu01.x += e01.x; fu01.y += e01.y; fu23.x += e23.x; fu23.y += e23.y;
        }

        float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f, m13 = 0.0f;
        float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f, m23 = 0.0f;
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < num_streams) {
                uint2* sp = reinterpret_cast<uint2*>(row_streams + static_cast<int64_t>(s) * D + base);
                uint2 sr = *sp;
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
                // Step 1: exact mixer BF16 update
                __nv_bfloat162 t01 = __floats2bfloat162_rn(fmaf(mu01.x, m_w[s], x01.x * m_r[s]), fmaf(mu01.y, m_w[s], x01.y * m_r[s]));
                __nv_bfloat162 t23 = __floats2bfloat162_rn(fmaf(mu23.x, m_w[s], x23.x * m_r[s]), fmaf(mu23.y, m_w[s], x23.y * m_r[s]));
                x01 = __bfloat1622float2(t01);
                x23 = __bfloat1622float2(t23);
                // Step 2: exact FFN BF16 update + single global store!
                __nv_bfloat162 b01 = __floats2bfloat162_rn(fmaf(fu01.x, f_w[s], x01.x * f_r[s]), fmaf(fu01.y, f_w[s], x01.y * f_r[s]));
                __nv_bfloat162 b23 = __floats2bfloat162_rn(fmaf(fu23.x, f_w[s], x23.x * f_r[s]), fmaf(fu23.y, f_w[s], x23.y * f_r[s]));
                uint2 stu;
                stu.x = *reinterpret_cast<const uint32_t*>(&b01);
                stu.y = *reinterpret_cast<const uint32_t*>(&b23);
                *sp = stu;
                x01 = __bfloat1622float2(b01);
                x23 = __bfloat1622float2(b23);
                if constexpr (DO_READ1) {
                    float r1 = s_r1[s];
                    m10 = fmaf(r1, x01.x, m10); m11 = fmaf(r1, x01.y, m11);
                    m12 = fmaf(r1, x23.x, m12); m13 = fmaf(r1, x23.y, m13);
                }
                if constexpr (DO_READ2) {
                    float r2 = s_r2[s];
                    m20 = fmaf(r2, x01.x, m20); m21 = fmaf(r2, x01.y, m21);
                    m22 = fmaf(r2, x23.x, m22); m23 = fmaf(r2, x23.y, m23);
                }
            }
        }
        if constexpr (DO_READ1) {
            __nv_bfloat162 mb101 = __floats2bfloat162_rn(m10, m11);
            __nv_bfloat162 mb123 = __floats2bfloat162_rn(m12, m13);
            uint2 mu1; mu1.x = *reinterpret_cast<const uint32_t*>(&mb101); mu1.y = *reinterpret_cast<const uint32_t*>(&mb123);
            *reinterpret_cast<uint2*>(s_mix1 + base) = mu1;
        }
        if constexpr (DO_READ2) {
            __nv_bfloat162 mb201 = __floats2bfloat162_rn(m20, m21);
            __nv_bfloat162 mb223 = __floats2bfloat162_rn(m22, m23);
            uint2 mu2; mu2.x = *reinterpret_cast<const uint32_t*>(&mb201); mu2.y = *reinterpret_cast<const uint32_t*>(&mb223);
            *reinterpret_cast<uint2*>(s_mix2 + base) = mu2;
        }
    }
    if constexpr (!DO_READ1 && !DO_READ2) return;
    __syncthreads();

    float ss1 = 0.0f, ss2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        if constexpr (DO_READ1) { float x1 = __bfloat162float(s_mix1[d]); ss1 += x1 * x1; }
        if constexpr (DO_READ2) { float x2 = __bfloat162float(s_mix2[d]); ss2 += x2 * x2; }
    }
    float inv_rms1 = DO_READ1 ? rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss1, smem) / static_cast<float>(D) + eps) : 0.0f;
    float inv_rms2 = DO_READ2 ? rsqrtf(block_reduce_sum<BLOCK_THREADS>(ss2, smem) / static_cast<float>(D) + eps) : 0.0f;
    __nv_bfloat16* o1 = DO_READ1 ? (out1_normed + static_cast<int64_t>(t) * D) : nullptr;
    __nv_bfloat16* o2 = DO_READ2 ? (out2_normed + static_cast<int64_t>(t) * D) : nullptr;
    if constexpr (EMIT_MXFP8 && DO_READ1) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        constexpr int NUM_WARPS = BLOCK_THREADS / 32;
        int G = D >> 5;
        uint8_t* o1_fp8 = out1_fp8 + static_cast<int64_t>(t) * D;
        for (int g = warp; g < G; g += NUM_WARPS) {
            int d = g * 32 + lane;
            __nv_bfloat16 ob1 = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * __bfloat162float(norm1_weight[d]));
            o1[d] = ob1;
            float v1 = __bfloat162float(ob1);
            float amax = fabsf(v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            uint8_t e8m0 = wr_float_to_ue8m0_ceil(amax * (1.0f / 448.0f));
            float inv_sc = (e8m0 == 0) ? 0.0f : __uint_as_float((254u - static_cast<uint32_t>(e8m0)) << 23);
            __nv_fp8_e4m3 qv(fminf(fmaxf(v1 * inv_sc, -448.0f), 448.0f));
            o1_fp8[d] = qv.__x;
            if (lane == 0) out1_scale_lt[wr_mxfp8_lt_offset(t, g, D)] = e8m0;
            if constexpr (DO_READ2) {
                o2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * __bfloat162float(norm2_weight[d]));
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += BLOCK_THREADS) {
            if constexpr (DO_READ1) o1[d] = __float2bfloat16(__bfloat162float(s_mix1[d]) * inv_rms1 * __bfloat162float(norm1_weight[d]));
            if constexpr (DO_READ2) o2[d] = __float2bfloat16(__bfloat162float(s_mix2[d]) * inv_rms2 * __bfloat162float(norm2_weight[d]));
        }
    }
}

} // namespace

void launch_embed_wide_init(
    const int* token_ids,
    const __nv_bfloat16* tok_embeddings,
    __nv_bfloat16* wide_streams,
    int T, int D, int num_streams,
    cudaStream_t stream)
{
    if (T <= 0) return;
    embed_wide_init_kernel_cutlass<<<T, 256, 0, stream>>>(
        token_ids, tok_embeddings, wide_streams, T, D, num_streams);
}

void launch_wide_read_rmsnorm(
    const __nv_bfloat16* wide_streams,
    const __nv_bfloat16* read_logit,
    const __nv_bfloat16* norm_weight,
    __nv_bfloat16* out_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    wide_write_dual_read_rmsnorm_kernel_cutlass<256, false, false, true, false><<<T, 256, 0, stream>>>(
        const_cast<__nv_bfloat16*>(wide_streams),
        nullptr, nullptr, nullptr, nullptr, 0.0f,
        read_logit, norm_weight, out_normed,
        nullptr, nullptr, nullptr,
        T, D, num_streams, eps);
}

static bool g_wide_vec4_fitq2_opt = false;
static int  g_wide_vec4_nano_ovr  = -1;

void set_wide_residual_vec4_opt(bool enable) {
    g_wide_vec4_fitq2_opt = enable;
}

void set_wide_residual_vec4_nano_override(int mode) {
    g_wide_vec4_nano_ovr = mode;
}

static bool use_wide_vec4_nano() {
    if (g_wide_vec4_nano_ovr >= 0) return g_wide_vec4_nano_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_WIDE_VEC4_NANO");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

void launch_wide_write_dual_read_rmsnorm(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    bool has_extra = (extra_update != nullptr);
    bool has_r1    = (read1_logit != nullptr);
    bool has_r2    = (read2_logit != nullptr);

    const bool use_vec4 = (g_wide_vec4_fitq2_opt && T > 16 && D == 5632 && num_streams <= 3);
    if (use_vec4) {
        if (!has_extra && !has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, false, false, false><<<T, 512, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
        } else if (!has_extra && has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, false, true, false><<<T, 512, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
        } else if (!has_extra && has_r1 && has_r2) {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, false, true, true><<<T, 512, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
        } else if (has_extra && !has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, true, false, false><<<T, 512, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
        } else if (has_extra && has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, true, true, false><<<T, 512, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
        } else {
            wide_write_dual_read_rmsnorm_vec4_kernel_cutlass<512, true, true, true><<<T, 512, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
        }
        return;
    }

    if (D == 3072 && num_streams <= 3 && use_wide_u4_nano()) {
        if (!has_extra && !has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, false, false, false><<<T, 256, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, num_streams, eps);
        } else if (!has_extra && has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, false, true, false><<<T, 256, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, num_streams, eps);
        } else if (!has_extra && has_r1 && has_r2) {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, false, true, true><<<T, 256, 0, stream>>>(
                wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, num_streams, eps);
        } else if (has_extra && !has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, true, false, false><<<T, 256, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, num_streams, eps);
        } else if (has_extra && has_r1 && !has_r2) {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, true, true, false><<<T, 256, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, num_streams, eps);
        } else {
            wide_write_dual_read_rmsnorm_nano3072_u4_k<true, true, true, true><<<T, 256, 0, stream>>>(
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
                read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, num_streams, eps);
        }
        return;
    }

    if (!has_extra && !has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, false, false, false><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (!has_extra && has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, false, true, false><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (!has_extra && has_r1 && has_r2) {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, false, true, true><<<T, 256, 0, stream>>>(
            wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
    } else if (has_extra && !has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, true, false, false><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else if (has_extra && has_r1 && !has_r2) {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, true, true, false><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, nullptr, nullptr, nullptr, T, D, num_streams, eps);
    } else {
        wide_write_dual_read_rmsnorm_kernel_cutlass<256, true, true, true, true><<<T, 256, 0, stream>>>(
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, T, D, num_streams, eps);
    }
}

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    if (D <= 1024) {
        rmsnorm_kernel_cutlass<128, false><<<T, 128, 0, stream>>>(x, nullptr, weight, out, T, D, eps);
    } else {
        rmsnorm_kernel_cutlass<256, false><<<T, 256, 0, stream>>>(x, nullptr, weight, out, T, D, eps);
    }
}

void launch_add_rmsnorm(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    rmsnorm_kernel_cutlass<256, true><<<T, 256, 0, stream>>>(x, residual, weight, out, T, D, eps);
}

void launch_add2_rmsnorm(
    const __nv_bfloat16* x1,
    const __nv_bfloat16* x2,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream)
{
    if (T <= 0) return;
    add2_rmsnorm_kernel_cutlass<256><<<T, 256, 0, stream>>>(x1, x2, residual, weight, out, T, D, eps);
}

void launch_layernorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream,
    int in_stride)
{
    if (T <= 0) return;
    int eff_stride = (in_stride > 0) ? in_stride : D;
    if (D <= 256) {
        layernorm_kernel_cutlass<128><<<T, 128, 0, stream>>>(x, weight, bias, out, T, D, eff_stride, eps);
    } else {
        layernorm_kernel_cutlass<256><<<T, 256, 0, stream>>>(x, weight, bias, out, T, D, eff_stride, eps);
    }
}

void launch_clamped_relu2(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t numel,
    float clamp_scale,
    cudaStream_t stream)
{
    if (numel <= 0) return;
    int threads = 256;
    if ((numel & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0) {
        int64_t n4 = numel >> 3;
        int blocks = static_cast<int>((n4 + threads - 1) / threads);
        clamped_relu2_vec8_kernel_cutlass<<<blocks, threads, 0, stream>>>(
            x, out, n4, clamp_scale, 1.0f / clamp_scale);
    } else {
        int blocks = static_cast<int>((numel + threads - 1) / threads);
        clamped_relu2_kernel_cutlass<<<blocks, threads, 0, stream>>>(
            x, out, numel, clamp_scale, 1.0f / clamp_scale);
    }
}

// Round 3 Opus #1 diagnostic: count live union columns & per-row nonzeros after clamped_relu2
//   d_stats4: [union_nz_sum, total_cols_sum, per_row_nz_sum, calls]
__global__ void count_relu2_union_nz_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x,
    int T, int K,
    unsigned long long* __restrict__ d_stats4)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long local_u = 0, local_r = 0;
    if (col < K) {
        int any = 0;
        for (int t = 0; t < T; ++t) {
            uint16_t bits = __bfloat16_as_ushort(x[static_cast<int64_t>(t) * K + col]);
            if ((bits & 0x7FFFu) != 0u) {
                any = 1;
                local_r++;
            }
        }
        local_u = static_cast<unsigned long long>(any);
    }
    // Warp reduce then block reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_u += __shfl_xor_sync(0xffffffffu, local_u, off);
        local_r += __shfl_xor_sync(0xffffffffu, local_r, off);
    }
    __shared__ unsigned long long s_u[8];
    __shared__ unsigned long long s_r[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) { s_u[warp] = local_u; s_r[warp] = local_r; }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long tu = 0, tr = 0;
        for (int w = 0; w < 8; ++w) { tu += s_u[w]; tr += s_r[w]; }
        if (tu) atomicAdd(&d_stats4[0], tu);
        if (tr) atomicAdd(&d_stats4[2], tr);
        if (blockIdx.x == 0) {
            atomicAdd(&d_stats4[1], static_cast<unsigned long long>(K));
            atomicAdd(&d_stats4[3], 1ULL);
        }
    }
}

void launch_count_relu2_union_nz(
    const __nv_bfloat16* x,
    int T, int K,
    unsigned long long* d_stats4,
    cudaStream_t stream)
{
    if (T <= 0 || K <= 0 || d_stats4 == nullptr) return;
    int blocks = (K + 255) / 256;
    count_relu2_union_nz_kernel_cutlass<<<blocks, 256, 0, stream>>>(x, T, K, d_stats4);
}

void launch_clamped_relu2_to_mxfp8_lt(
    const __nv_bfloat16* x,
    uint8_t* dst_fp8,
    uint8_t* dst_scale_lt,
    int M, int K,
    float clamp_scale,
    cudaStream_t stream)
{
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    int sf_rows = ((M + 127) / 128) * 128;
    int64_t total_blks = static_cast<int64_t>(sf_rows) * (K / 32);
    constexpr int BLKS_PER_CTA = 64;
    int blocks = static_cast<int>((total_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA);
    clamped_relu2_to_mxfp8_lt_kernel_cutlass<<<blocks, 256, 0, stream>>>(
        x, dst_fp8, dst_scale_lt, M, K, sf_rows, clamp_scale, 1.0f / clamp_scale);
}

void launch_wide_write_read_rmsnorm_to_mxfp8_lt(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_bf16,
    uint8_t* out1_fp8,
    uint8_t* out1_scale_lt,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    bool defer_write)
{
    if (T <= 0 || D <= 0 || (D % 128) != 0) return;
    int sf_rows = ((T + 127) / 128) * 128;
    const bool do_write  = (update != nullptr && write_logit != nullptr);
    const bool has_extra = (extra_update != nullptr);
    const bool dual_bf16 = (out1_bf16 != nullptr);
    const bool do_read2  = (read2_logit != nullptr && out2_normed != nullptr);

    if (T > 16 && D == 3072 && num_streams <= 3 && (defer_write || use_wide_vec4_nano())) {
        if (defer_write && do_write && !has_extra && !dual_bf16) {
            if (do_read2) {
                wide_write_read_rmsnorm_to_mxfp8_lt_vec4_kernel_cutlass<256, true, false, false, true, true><<<sf_rows, 256, 0, stream>>>(
                    wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, nullptr, out1_fp8, out1_scale_lt,
                    read2_logit, norm2_weight, out2_normed, T, D, sf_rows, num_streams, eps);
            } else {
                wide_write_read_rmsnorm_to_mxfp8_lt_vec4_kernel_cutlass<256, true, false, false, false, true><<<sf_rows, 256, 0, stream>>>(
                    wide_streams, update, nullptr, write_logit, retention_logit, max_forget,
                    read1_logit, norm1_weight, nullptr, out1_fp8, out1_scale_lt,
                    nullptr, nullptr, nullptr, T, D, sf_rows, num_streams, eps);
            }
            return;
        }
        #define LAUNCH_WWR_MX8(DW, HE, DB, R2) \
            wide_write_read_rmsnorm_to_mxfp8_lt_vec4_kernel_cutlass<256, DW, HE, DB, R2><<<sf_rows, 256, 0, stream>>>( \
                wide_streams, update, extra_update, write_logit, retention_logit, max_forget, \
                read1_logit, norm1_weight, out1_bf16, out1_fp8, out1_scale_lt, \
                read2_logit, norm2_weight, out2_normed, T, D, sf_rows, num_streams, eps)
        if (!do_write) {
            if (dual_bf16) { if (do_read2) LAUNCH_WWR_MX8(false, false, true, true);  else LAUNCH_WWR_MX8(false, false, true, false); }
            else           { if (do_read2) LAUNCH_WWR_MX8(false, false, false, true); else LAUNCH_WWR_MX8(false, false, false, false); }
        } else if (!has_extra) {
            if (dual_bf16) { if (do_read2) LAUNCH_WWR_MX8(true, false, true, true);  else LAUNCH_WWR_MX8(true, false, true, false); }
            else           { if (do_read2) LAUNCH_WWR_MX8(true, false, false, true); else LAUNCH_WWR_MX8(true, false, false, false); }
        } else {
            if (dual_bf16) { if (do_read2) LAUNCH_WWR_MX8(true, true, true, true);  else LAUNCH_WWR_MX8(true, true, true, false); }
            else           { if (do_read2) LAUNCH_WWR_MX8(true, true, false, true); else LAUNCH_WWR_MX8(true, true, false, false); }
        }
        #undef LAUNCH_WWR_MX8
        return;
    }

    #define LAUNCH_WWR_MX8(DW, HE, DB, R2) \
        wide_write_read_rmsnorm_to_mxfp8_lt_kernel_cutlass<256, DW, HE, DB, R2><<<sf_rows, 256, 0, stream>>>( \
            wide_streams, update, extra_update, write_logit, retention_logit, max_forget, \
            read1_logit, norm1_weight, out1_bf16, out1_fp8, out1_scale_lt, \
            read2_logit, norm2_weight, out2_normed, T, D, sf_rows, num_streams, eps)

    if (!do_write) {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(false, false, true, true);
            else          LAUNCH_WWR_MX8(false, false, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(false, false, false, true);
            else          LAUNCH_WWR_MX8(false, false, false, false);
        }
    } else if (!has_extra) {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(true, false, true, true);
            else          LAUNCH_WWR_MX8(true, false, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(true, false, false, true);
            else          LAUNCH_WWR_MX8(true, false, false, false);
        }
    } else {
        if (dual_bf16) {
            if (do_read2) LAUNCH_WWR_MX8(true, true, true, true);
            else          LAUNCH_WWR_MX8(true, true, true, false);
        } else {
            if (do_read2) LAUNCH_WWR_MX8(true, true, false, true);
            else          LAUNCH_WWR_MX8(true, true, false, false);
        }
    }
    #undef LAUNCH_WWR_MX8
}

void launch_wide_write_deferred_mixer_ffn_dual_read_rmsnorm(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* mixer_update,
    const __nv_bfloat16* mixer_write_logit,
    const __nv_bfloat16* mixer_retention_logit,
    const __nv_bfloat16* ffn_update,
    const __nv_bfloat16* ffn_extra_update,
    const __nv_bfloat16* ffn_write_logit,
    const __nv_bfloat16* ffn_retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    uint8_t* out1_fp8,
    uint8_t* out1_scale_lt)
{
    if (T <= 0 || D <= 0) return;
    const bool has_extra = (ffn_extra_update != nullptr);
    const bool do_r1 = (read1_logit != nullptr && out1_normed != nullptr);
    const bool do_r2 = (read2_logit != nullptr && out2_normed != nullptr);
    const bool emit_mx8 = do_r1 && (out1_fp8 != nullptr && out1_scale_lt != nullptr) && ((D % 128) == 0);
    if (emit_mx8) {
        int sf_rows = ((T + 127) / 128) * 128;
        #define LAUNCH_WDM(HE, R2) \
            wide_write_deferred_mixer_ffn_dual_read_rmsnorm_vec4_kernel_cutlass<256, HE, true, R2, true><<<sf_rows, 256, 0, stream>>>( \
                wide_streams, mixer_update, mixer_write_logit, mixer_retention_logit, \
                ffn_update, ffn_extra_update, ffn_write_logit, ffn_retention_logit, max_forget, \
                read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, \
                T, D, num_streams, eps, out1_fp8, out1_scale_lt)
        if (!has_extra) { if (!do_r2) LAUNCH_WDM(false, false); else LAUNCH_WDM(false, true); }
        else            { if (!do_r2) LAUNCH_WDM(true,  false); else LAUNCH_WDM(true,  true); }
        #undef LAUNCH_WDM
        return;
    }
    #define LAUNCH_WD(HE, R1, R2) \
        wide_write_deferred_mixer_ffn_dual_read_rmsnorm_vec4_kernel_cutlass<256, HE, R1, R2, false><<<T, 256, 0, stream>>>( \
            wide_streams, mixer_update, mixer_write_logit, mixer_retention_logit, \
            ffn_update, ffn_extra_update, ffn_write_logit, ffn_retention_logit, max_forget, \
            read1_logit, norm1_weight, out1_normed, read2_logit, norm2_weight, out2_normed, \
            T, D, num_streams, eps)
    if (!has_extra) {
        if (!do_r1 && !do_r2)      LAUNCH_WD(false, false, false);
        else if (do_r1 && !do_r2)  LAUNCH_WD(false, true, false);
        else                       LAUNCH_WD(false, true, true);
    } else {
        if (!do_r1 && !do_r2)      LAUNCH_WD(true, false, false);
        else if (do_r1 && !do_r2)  LAUNCH_WD(true, true, false);
        else                       LAUNCH_WD(true, true, true);
    }
    #undef LAUNCH_WD
}

int launch_test_r5_wide_defer_parity(cudaStream_t stream) {
    constexpr int D = 3072, NS = 3;
    int diffs = 0;
    uint32_t rng = 0x55AA1234u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto rf = [&]() { return (static_cast<float>(nx() % 2001u) - 1000.0f) * 0.002f; };
    for (int T : {33, 257}) {
        int sf = ((T + 127) / 128) * 128;
        std::vector<__nv_bfloat16> hw(size_t(T) * NS * D), hm(size_t(T) * D), hf(size_t(T) * D), he(size_t(T) * D);
        std::vector<__nv_bfloat16> hl(6 * NS), hn(3 * D);
        for (auto& v : hw) v = __float2bfloat16(rf());
        for (auto& v : hm) v = __float2bfloat16(rf());
        for (auto& v : hf) v = __float2bfloat16(rf());
        for (auto& v : he) v = __float2bfloat16(rf());
        for (auto& v : hl) v = __float2bfloat16(rf() * 2.0f);
        for (auto& v : hn) v = __float2bfloat16(0.5f + rf() * 0.5f);

        __nv_bfloat16 *dw0, *dw1, *dm, *df, *de, *dl, *dn, *do2a, *do2b, *dn1a, *dn1b, *dn2a, *dn2b;
        uint8_t *dfp0, *dfp1, *dsc0, *dsc1;
        NC_CUDA_CHECK(cudaMalloc(&dw0, hw.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&dw1, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dm, hm.size() * 2));  NC_CUDA_CHECK(cudaMalloc(&df, hf.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&de, he.size() * 2));  NC_CUDA_CHECK(cudaMalloc(&dl, hl.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn, hn.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&do2a, size_t(T) * D * 2)); NC_CUDA_CHECK(cudaMalloc(&do2b, size_t(T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn1a, size_t(T) * D * 2)); NC_CUDA_CHECK(cudaMalloc(&dn1b, size_t(T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn2a, size_t(T) * D * 2)); NC_CUDA_CHECK(cudaMalloc(&dn2b, size_t(T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dfp0, size_t(T) * D));     NC_CUDA_CHECK(cudaMalloc(&dfp1, size_t(T) * D));
        NC_CUDA_CHECK(cudaMalloc(&dsc0, size_t(sf) * (D / 32))); NC_CUDA_CHECK(cudaMalloc(&dsc1, size_t(sf) * (D / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dm, hm.data(), hm.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(df, hf.data(), hf.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(de, he.data(), he.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dn, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));

        for (int is_moe = 0; is_moe <= 1; ++is_moe) {
            NC_CUDA_CHECK(cudaMemcpy(dw0, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dw1, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            const __nv_bfloat16* ext = is_moe ? de : nullptr;
            const __nv_bfloat16* r2l = is_moe ? (dl + 3) : nullptr;
            const __nv_bfloat16* n2w = is_moe ? (dn + D) : nullptr;
            // Reference (non-deferred)
            launch_wide_write_read_rmsnorm_to_mxfp8_lt(
                dw0, dm, nullptr, dl, dl + 3, 0.9f, dl + 6, dn, nullptr, dfp0, dsc0, r2l, n2w, do2a, T, D, NS, 1e-5f, stream, false);
            launch_wide_write_dual_read_rmsnorm(
                dw0, df, ext, dl + 9, dl + 12, 0.9f, dl + 15, dn + 2 * D, dn1a, dl + 6, dn, dn2a, T, D, NS, 1e-5f, stream);
            // Deferred
            launch_wide_write_read_rmsnorm_to_mxfp8_lt(
                dw1, dm, nullptr, dl, dl + 3, 0.9f, dl + 6, dn, nullptr, dfp1, dsc1, r2l, n2w, do2b, T, D, NS, 1e-5f, stream, true);
            launch_wide_write_deferred_mixer_ffn_dual_read_rmsnorm(
                dw1, dm, dl, dl + 3, df, ext, dl + 9, dl + 12, 0.9f, dl + 15, dn + 2 * D, dn1b, dl + 6, dn, dn2b, T, D, NS, 1e-5f, stream);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            auto cmp_u16 = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
                std::vector<uint16_t> ha(n), hb(n);
                NC_CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
            };
            auto cmp_u8 = [&](const uint8_t* a, const uint8_t* b, size_t n) {
                std::vector<uint8_t> ha(n), hb(n);
                NC_CUDA_CHECK(cudaMemcpy(ha.data(), a, n, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hb.data(), b, n, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
            };
            cmp_u16(dw0, dw1, hw.size());
            cmp_u8(dfp0, dfp1, size_t(T) * D);
            cmp_u8(dsc0, dsc1, size_t(sf) * (D / 32));
            if (is_moe) cmp_u16(do2a, do2b, size_t(T) * D);
            cmp_u16(dn1a, dn1b, size_t(T) * D);
            cmp_u16(dn2a, dn2b, size_t(T) * D);
        }
        cudaFree(dw0); cudaFree(dw1); cudaFree(dm); cudaFree(df); cudaFree(de); cudaFree(dl); cudaFree(dn);
        cudaFree(do2a); cudaFree(do2b); cudaFree(dn1a); cudaFree(dn1b); cudaFree(dn2a); cudaFree(dn2b);
        cudaFree(dfp0); cudaFree(dfp1); cudaFree(dsc0); cudaFree(dsc1);
    }
    return diffs;
}

int launch_test_r8_wide_mx8_parity(cudaStream_t stream) {
    constexpr int D = 3072, NS = 3;
    int diffs = 0;
    uint32_t rng = 0x88BEEF11u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    auto rf = [&]() { return (static_cast<float>(nx() % 2001u) - 1000.0f) * 0.003f; };
    for (int T : {33, 128, 257}) {
        int sf = ((T + 127) / 128) * 128;
        std::vector<__nv_bfloat16> hw(size_t(T) * NS * D), hm(size_t(T) * D), hf(size_t(T) * D), he(size_t(T) * D);
        std::vector<__nv_bfloat16> hl(6 * NS), hn(2 * D);
        for (auto& v : hw) v = __float2bfloat16(rf());
        for (auto& v : hm) v = __float2bfloat16(rf());
        for (auto& v : hf) v = __float2bfloat16(rf());
        for (auto& v : he) v = __float2bfloat16(rf());
        for (auto& v : hl) v = __float2bfloat16(rf() * 2.0f);
        for (auto& v : hn) v = __float2bfloat16(0.5f + rf() * 0.5f);

        __nv_bfloat16 *dw0, *dw1, *dm, *df, *de, *dl, *dn, *dn1a, *dn1b, *dn2a, *dn2b;
        uint8_t *dfp0, *dfp1, *dsc0, *dsc1;
        NC_CUDA_CHECK(cudaMalloc(&dw0, hw.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&dw1, hw.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dm, hm.size() * 2));  NC_CUDA_CHECK(cudaMalloc(&df, hf.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&de, he.size() * 2));  NC_CUDA_CHECK(cudaMalloc(&dl, hl.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn, hn.size() * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn1a, size_t(T) * D * 2)); NC_CUDA_CHECK(cudaMalloc(&dn1b, size_t(T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dn2a, size_t(T) * D * 2)); NC_CUDA_CHECK(cudaMalloc(&dn2b, size_t(T) * D * 2));
        NC_CUDA_CHECK(cudaMalloc(&dfp0, size_t(T) * D));     NC_CUDA_CHECK(cudaMalloc(&dfp1, size_t(T) * D));
        NC_CUDA_CHECK(cudaMalloc(&dsc0, size_t(sf) * (D / 32))); NC_CUDA_CHECK(cudaMalloc(&dsc1, size_t(sf) * (D / 32)));
        NC_CUDA_CHECK(cudaMemcpy(dm, hm.data(), hm.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(df, hf.data(), hf.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(de, he.data(), he.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dl, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dn, hn.data(), hn.size() * 2, cudaMemcpyHostToDevice));

        for (int is_moe = 0; is_moe <= 1; ++is_moe) {
            NC_CUDA_CHECK(cudaMemcpy(dw0, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(dw1, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemset(dsc0, 0xA5, size_t(sf) * (D / 32)));
            NC_CUDA_CHECK(cudaMemset(dsc1, 0x5A, size_t(sf) * (D / 32)));
            const __nv_bfloat16* ext = is_moe ? de : nullptr;
            const __nv_bfloat16* r2l = is_moe ? (dl + 15) : nullptr;
            const __nv_bfloat16* n2w = is_moe ? (dn + D) : nullptr;
            __nv_bfloat16* o2a = is_moe ? dn2a : nullptr;
            __nv_bfloat16* o2b = is_moe ? dn2b : nullptr;
            // Reference: unfused deferred BF16 + quantize_bf16_to_mxfp8_lt
            launch_wide_write_deferred_mixer_ffn_dual_read_rmsnorm(
                dw0, dm, dl, dl + 3, df, ext, dl + 6, dl + 9, 0.9f, dl + 12, dn, dn1a, r2l, n2w, o2a, T, D, NS, 1e-5f, stream);
            launch_quantize_bf16_to_mxfp8_lt(dn1a, dfp0, dsc0, T, D, stream);
            // Fused: emit direct MXFP8 + LT scales
            launch_wide_write_deferred_mixer_ffn_dual_read_rmsnorm(
                dw1, dm, dl, dl + 3, df, ext, dl + 6, dl + 9, 0.9f, dl + 12, dn, dn1b, r2l, n2w, o2b, T, D, NS, 1e-5f, stream, dfp1, dsc1);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));

            auto cmp_u16 = [&](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
                std::vector<uint16_t> ha(n), hb(n);
                NC_CUDA_CHECK(cudaMemcpy(ha.data(), a, n * 2, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hb.data(), b, n * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
            };
            auto cmp_u8 = [&](const uint8_t* a, const uint8_t* b, size_t n) {
                std::vector<uint8_t> ha(n), hb(n);
                NC_CUDA_CHECK(cudaMemcpy(ha.data(), a, n, cudaMemcpyDeviceToHost));
                NC_CUDA_CHECK(cudaMemcpy(hb.data(), b, n, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) if (ha[i] != hb[i]) ++diffs;
            };
            cmp_u16(dw0, dw1, hw.size());
            cmp_u16(dn1a, dn1b, size_t(T) * D);
            if (is_moe) cmp_u16(dn2a, dn2b, size_t(T) * D);
            cmp_u8(dfp0, dfp1, size_t(T) * D);
            cmp_u8(dsc0, dsc1, size_t(sf) * (D / 32));
        }
        cudaFree(dw0); cudaFree(dw1); cudaFree(dm); cudaFree(df); cudaFree(de); cudaFree(dl); cudaFree(dn);
        cudaFree(dn1a); cudaFree(dn1b); cudaFree(dn2a); cudaFree(dn2b);
        cudaFree(dfp0); cudaFree(dfp1); cudaFree(dsc0); cudaFree(dsc1);
    }
    return diffs;
}


int launch_test_wave8_wide_u4_nano(cudaStream_t stream) {
    int diffs = 0;
    constexpr int D = 3072, NS = 3, MAX_T = 32;
    uint32_t rng = 0x8A307201u;
    auto rf = [&]() { rng = rng * 1664525u + 1013904223u; return (static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.6f; };

    std::vector<__nv_bfloat16> hw(MAX_T * NS * D), hu(MAX_T * D), he(MAX_T * D), hn1(D), hn2(D), hl(12);
    for (auto& v : hw)  v = __float2bfloat16(rf());
    for (auto& v : hu)  v = __float2bfloat16(rf());
    for (auto& v : he)  v = __float2bfloat16(rf());
    for (auto& v : hn1) v = __float2bfloat16(1.0f + rf() * 0.2f);
    for (auto& v : hn2) v = __float2bfloat16(1.0f + rf() * 0.2f);
    for (auto& v : hl)  v = __float2bfloat16(rf());

    __nv_bfloat16 *dw0, *dw1, *du, *de, *dn1, *dn2, *dl, *o1a, *o1b, *o2a, *o2b;
    NC_CUDA_CHECK(cudaMalloc(&dw0, hw.size() * 2)); NC_CUDA_CHECK(cudaMalloc(&dw1, hw.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&du, hu.size() * 2));  NC_CUDA_CHECK(cudaMalloc(&de, he.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dn1, D * 2));         NC_CUDA_CHECK(cudaMalloc(&dn2, D * 2));
    NC_CUDA_CHECK(cudaMalloc(&dl, 12 * 2));
    NC_CUDA_CHECK(cudaMalloc(&o1a, MAX_T * D * 2)); NC_CUDA_CHECK(cudaMalloc(&o1b, MAX_T * D * 2));
    NC_CUDA_CHECK(cudaMalloc(&o2a, MAX_T * D * 2)); NC_CUDA_CHECK(cudaMalloc(&o2b, MAX_T * D * 2));
    cudaMemcpy(du, hu.data(), hu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(de, he.data(), he.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dn1, hn1.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dn2, hn2.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dl, hl.data(), 12 * 2, cudaMemcpyHostToDevice);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int T : {4, 16, 32}) {
        int ld = 0;
        for (int extra = 0; extra <= 1; ++extra) {
            for (int r2 = 0; r2 <= 1; ++r2) {
                cudaMemcpy(dw0, hw.data(), size_t(T) * NS * D * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(dw1, hw.data(), size_t(T) * NS * D * 2, cudaMemcpyHostToDevice);
                const __nv_bfloat16* ep = extra ? de : nullptr;
                const __nv_bfloat16* r2l = r2 ? (dl + 9) : nullptr;
                const __nv_bfloat16* n2w = r2 ? dn2 : nullptr;
                __nv_bfloat16* o2pa = r2 ? o2a : nullptr;
                __nv_bfloat16* o2pb = r2 ? o2b : nullptr;
                g_wide_u4_nano_ovr = 0;
                launch_wide_write_dual_read_rmsnorm(dw0, du, ep, dl, dl + 3, 0.9f, dl + 6, dn1, o1a, r2l, n2w, o2pa, T, D, NS, 1e-5f, stream);
                g_wide_u4_nano_ovr = 1;
                launch_wide_write_dual_read_rmsnorm(dw1, du, ep, dl, dl + 3, 0.9f, dl + 6, dn1, o1b, r2l, n2w, o2pb, T, D, NS, 1e-5f, stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<uint16_t> a(T * NS * D), b(T * NS * D);
                cudaMemcpy(a.data(), dw0, a.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), dw1, b.size() * 2, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++ld;
                a.resize(T * D); b.resize(T * D);
                cudaMemcpy(a.data(), o1a, a.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), o1b, b.size() * 2, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++ld;
                if (r2) {
                    cudaMemcpy(a.data(), o2a, a.size() * 2, cudaMemcpyDeviceToHost);
                    cudaMemcpy(b.data(), o2b, b.size() * 2, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) ++ld;
                }
            }
        }
        diffs += ld;
        auto bm = [&](int ovr) -> float {
            g_wide_u4_nano_ovr = ovr;
            const int IT = 200;
            for (int i = 0; i < 20; ++i) launch_wide_write_dual_read_rmsnorm(dw1, du, de, dl, dl + 3, 0.9f, dl + 6, dn1, o1b, dl + 9, dn2, o2b, T, D, NS, 1e-5f, stream);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < IT; ++i) launch_wide_write_dual_read_rmsnorm(dw1, du, de, dl, dl + 3, 0.9f, dl + 6, dn1, o1b, dl + 9, dn2, o2b, T, D, NS, 1e-5f, stream);
            cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            return ms * 1000.0f / IT;
        };
        float ts = bm(0), tu = bm(1);
        std::printf("  [75A WideU4 T=%2d] scalar=%.2f us vs u4=%.2f us (%.2fx, 73L: %.2f->%.2f ms) | diffs=%d\n",
                    T, ts, tu, ts / tu, ts * 73.0f / 1000.0f, tu * 73.0f / 1000.0f, ld);
    }
    g_wide_u4_nano_ovr = -1;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dw0); cudaFree(dw1); cudaFree(du); cudaFree(de); cudaFree(dn1); cudaFree(dn2);
    cudaFree(dl); cudaFree(o1a); cudaFree(o1b); cudaFree(o2a); cudaFree(o2b);
    return diffs;
}


int launch_test_wave9_relu2_vec8(cudaStream_t stream) {
    int diffs = 0;
    constexpr int64_t N = 10240LL * 4096;
    std::vector<__nv_bfloat16> hx(4096 * 64);
    uint32_t rng = 0x9A4B0001u;
    for (auto& v : hx) { rng = rng * 1664525u + 1013904223u; v = __float2bfloat16((static_cast<float>(rng & 0xFFFFu) / 32768.0f - 1.0f) * 20.0f); }
    __nv_bfloat16 *dx, *do0, *do1;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&do0, hx.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&do1, hx.size() * 2));
    cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
    int64_t n = static_cast<int64_t>(hx.size());
    clamped_relu2_kernel_cutlass<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(dx, do0, n, 16.0f, 1.0f / 16.0f);
    clamped_relu2_vec8_kernel_cutlass<<<static_cast<int>((n / 8 + 255) / 256), 256, 0, stream>>>(dx, do1, n / 8, 16.0f, 1.0f / 16.0f);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> h0(n), h1(n);
    cudaMemcpy(h0.data(), do0, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1.data(), do1, n * 2, cudaMemcpyDeviceToHost);
    for (int64_t i = 0; i < n; ++i) if (h0[i] != h1[i]) ++diffs;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 100; ++i) clamped_relu2_kernel_cutlass<<<static_cast<int>((n + 255) / 256), 256, 0, stream>>>(dx, do0, n, 16.0f, 1.0f / 16.0f);
    cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
    float m0 = 0.0f; cudaEventElapsedTime(&m0, e0, e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 100; ++i) clamped_relu2_vec8_kernel_cutlass<<<static_cast<int>((n / 8 + 255) / 256), 256, 0, stream>>>(dx, do1, n / 8, 16.0f, 1.0f / 16.0f);
    cudaEventRecord(e1, stream); cudaEventSynchronize(e1);
    float m1 = 0.0f; cudaEventElapsedTime(&m1, e0, e1);
    std::printf("  [76C clamped_relu2_vec8] scalar=%.1f us vs vec8=%.1f us (%.2fx) | diffs=%d\n", m0 * 10.0f, m1 * 10.0f, m0 / m1, diffs);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dx); cudaFree(do0); cudaFree(do1);
    (void)N;
    return diffs;
}

} // namespace nc
