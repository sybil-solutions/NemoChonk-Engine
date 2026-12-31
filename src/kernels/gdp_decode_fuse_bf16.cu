#include "nc_gdp_fuse_bf16.cuh"

#include <cstdlib>
#include <cuda_bf16.h>

namespace nc {
namespace {

constexpr int K_DIM = 128, V_DIM = 64, HS = 3, TILES = 4;
constexpr int V_ROWS = V_DIM / TILES;          // 16 V rows per CTA
constexpr int CHUNK = 8;
constexpr int QK = (1 + HS) * K_DIM;           // 512
constexpr int CH = QK + HS * V_ROWS;           // 560
constexpr int HEAD_CH = QK + HS * V_DIM;       // 704
constexpr int PASSES = (CH + 255) / 256;       // 3
constexpr int MAX_ARRIVE = 1024;               // >= MAX_LANES(16) * max_heads(32) = 512

struct GdpFuseBf16Args {
    const __nv_bfloat16* qkvg;
    const __nv_bfloat16* conv_w;
    const __nv_bfloat16* beta;
    const __nv_bfloat16* A_log;
    const __nv_bfloat16* dt_bias;
    const __nv_bfloat16* norm_w;
    const GdpRingLaneBatch* batch;
    __nv_bfloat16* attn_out;
    __nv_bfloat16* norm_out;
    int32_t* arrive;
    int stride, heads, layer;
    float eps;
};

__device__ __forceinline__ float siluf_fast(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoidf_fast(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint16_t raw_bf16(float x) {
    const __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float2 lo2(const uint2& u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x)); }
__device__ __forceinline__ float2 hi2(const uint2& u) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y)); }

__device__ __forceinline__ uint16_t ld_cg_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int channel_idx(int idx, int head, int heads, int v0, int v_rows) {
    if (idx < K_DIM) return head * K_DIM + idx;
    if (idx < QK) return heads * K_DIM + head * HS * K_DIM + (idx - K_DIM);
    const int v = idx - QK, r = v / v_rows;
    return heads * QK + (head * HS + r) * V_DIM + v0 + (v - r * v_rows);
}

__device__ __forceinline__ bool last_head_block(int32_t* counter, int blocks, int& s_last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        s_last = (atomicAdd(counter, 1) + 1 == blocks) ? 1 : 0;
        if (s_last) *counter = 0;
        __threadfence();
    }
    __syncthreads();
    return s_last != 0;
}

template <bool EARLY_WO>
__global__ void __launch_bounds__(256, 4) gdp_decode_fuse_bf16_kernel(GdpFuseBf16Args a) {
#if __CUDA_ARCH__ >= 900
    if constexpr (EARLY_WO) cudaTriggerProgrammaticLaunchCompletion();
#endif
    const GdpRingLaneBatch& batch = *a.batch;
    const int head = blockIdx.x, v_tile = blockIdx.y, l = blockIdx.z;
    if (l >= batch.num_lanes) return;
    const int n_heads = a.heads;
    const int conv_dim = n_heads * HEAD_CH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_layers = batch.n_gdp_layers;

    const int row0 = batch.row0[l], T = batch.rows[l], wr = batch.write_ring[l], cbuf = batch.committed_buf[l];
    const int p_tau = batch.pending_tau[l], rb = batch.read_bank[l];
    const float d_lb = batch.decay_lower_bound;

    alignas(8) __shared__ uint16_t s_c[CHUNK][CH];
    __shared__ int s_last;

    const size_t conv_layer = static_cast<size_t>(conv_dim) * SequenceState::CONV_HIST;
    const size_t slab = static_cast<size_t>(n_layers) * conv_layer;
    __nv_bfloat16* ring_layer = batch.conv_ring[l] + static_cast<size_t>(a.layer) * conv_layer;
    const __nv_bfloat16* hist = ring_layer + static_cast<size_t>(cbuf) * slab;

    const bool fast_single = (T <= CHUNK) && wr;
    if (fast_single) {
        // Fast decode path (T <= 8): scalar w/h (zero register arrays -> <=64 regs, 4 CTAs/SM!)
        // AND inline conv_ring update (eliminates redundant hist+qkvg re-reads in last_head_block!).
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int idx = p * 256 + tid;
            if (idx >= CH) continue;
            const int c = channel_idx(idx, head, n_heads, v_tile * V_ROWS, V_ROWS);
            const uint2 wv = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<int64_t>(c) * 4);
            const float2 w01 = lo2(wv), w23 = hi2(wv);
            const size_t at = static_cast<size_t>(c) * 3;
            float h0 = __bfloat162float(hist[at]);
            float h1 = __bfloat162float(hist[at + 1]);
            float h2 = __bfloat162float(hist[at + 2]);
            const __nv_bfloat16* in = a.qkvg + static_cast<int64_t>(row0) * a.stride + c;
            const bool owns_conv = (idx >= QK) || (v_tile == 0);
            #pragma unroll 1
            for (int i = 0; i < T; ++i) {
                float x = __bfloat162float(in[static_cast<int64_t>(i) * a.stride]);
                float y = fmaf(h0, w01.x, fmaf(h1, w01.y, fmaf(h2, w23.x, x * w23.y)));
                s_c[i][idx] = raw_bf16(siluf_fast(y));
                h0 = h1;
                h1 = h2;
                h2 = x;
                if (wr && owns_conv) {
                    __nv_bfloat16* dst = ring_layer + static_cast<size_t>((cbuf + 1 + i) % SequenceState::GDP_RING_SLOTS) * slab + at;
                    dst[0] = __float2bfloat16(h0);
                    dst[1] = __float2bfloat16(h1);
                    dst[2] = __float2bfloat16(h2);
                }
            }
            if (!wr && owns_conv) {
                __nv_bfloat16* dst = ring_layer + static_cast<size_t>(cbuf) * slab + at;
                dst[0] = __float2bfloat16(h0);
                dst[1] = __float2bfloat16(h1);
                dst[2] = __float2bfloat16(h2);
            }
        }
        __syncthreads();
    }

    constexpr float Q_SCALE = 0.08838834764831845f;
    constexpr float L2_EPS  = 1e-6f;
    const size_t g_pad        = (static_cast<size_t>(n_heads) + 3ULL) & ~3ULL;
    const size_t replay_layer = g_pad + static_cast<size_t>(n_heads) * (3ULL * K_DIM + 3ULL * V_DIM);
    const size_t replay_bank  = static_cast<size_t>(SequenceState::GDP_SPEC_MAX) * static_cast<size_t>(n_layers) * replay_layer;
    const size_t dv_off       = g_pad + static_cast<size_t>(n_heads) * 3ULL * K_DIM;
    const size_t ssm_layer_el = static_cast<size_t>(n_heads) * V_DIM * K_DIM;

    const int v0 = v_tile * V_ROWS + warp * 2, v1 = v0 + 1, k_base = lane * 4;
    const float a_neg_exp = -expf(__bfloat162float(a.A_log[head]));
    const float dt_b      = __bfloat162float(a.dt_bias[head]);
    float* replay = batch.ssm_replay[l];
    float* state  = batch.ssm_anchor[l] + static_cast<size_t>(a.layer) * ssm_layer_el;
    float4* s_ptr0 = reinterpret_cast<float4*>(state + static_cast<size_t>((head * V_DIM + v0) * K_DIM + k_base));
    float4* s_ptr1 = reinterpret_cast<float4*>(state + static_cast<size_t>((head * V_DIM + v1) * K_DIM + k_base));
    float4 st0 = *s_ptr0;
    float4 st1 = *s_ptr1;

    if (p_tau > 0 && replay != nullptr) {
        const float* rbank = replay + static_cast<size_t>(rb) * replay_bank;
        for (int p = 0; p < p_tau; ++p) {
            const float* rec = rbank + (static_cast<size_t>(p) * static_cast<size_t>(n_layers) + a.layer) * replay_layer;
            float g_exp = rec[head];
            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;
            #pragma unroll
            for (int r = 0; r < HS; ++r) {
                float4 kv = *reinterpret_cast<const float4*>(rec + g_pad + static_cast<size_t>(head * HS + r) * K_DIM + k_base);
                float2 dv = *reinterpret_cast<const float2*>(rec + dv_off + static_cast<size_t>(head * HS + r) * V_DIM + v0);
                st0.x = fmaf(dv.x, kv.x, st0.x);
                st0.y = fmaf(dv.x, kv.y, st0.y);
                st0.z = fmaf(dv.x, kv.z, st0.z);
                st0.w = fmaf(dv.x, kv.w, st0.w);
                st1.x = fmaf(dv.y, kv.x, st1.x);
                st1.y = fmaf(dv.y, kv.y, st1.y);
                st1.z = fmaf(dv.y, kv.z, st1.z);
                st1.w = fmaf(dv.y, kv.w, st1.w);
            }
        }
    }

    const bool write_k_owner = (v_tile == 0 && warp == 0);
    float* wbank = (wr && replay != nullptr) ? (replay + static_cast<size_t>(rb ^ 1) * replay_bank) : nullptr;

    for (int t0 = 0; t0 < T; t0 += CHUNK) {
        const int n = min(CHUNK, T - t0);
        if (!fast_single) {
            #pragma unroll 1
            for (int p = 0; p < PASSES; ++p) {
                const int idx = p * 256 + tid;
                if (idx >= CH) continue;
                const int c = channel_idx(idx, head, n_heads, v_tile * V_ROWS, V_ROWS);
                const uint2 wv = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<int64_t>(c) * 4);
                const float2 w01 = lo2(wv), w23 = hi2(wv);
                const size_t at = static_cast<size_t>(c) * 3;
                float h0, h1, h2;
                if (t0 == 0) {
                    h0 = __bfloat162float(hist[at]);
                    h1 = __bfloat162float(hist[at + 1]);
                    h2 = __bfloat162float(hist[at + 2]);
                } else {
                    const __nv_bfloat16* in0 = a.qkvg + static_cast<int64_t>(row0 + t0) * a.stride + c;
                    h0 = __bfloat162float(in0[static_cast<int64_t>(-3) * a.stride]);
                    h1 = __bfloat162float(in0[static_cast<int64_t>(-2) * a.stride]);
                    h2 = __bfloat162float(in0[static_cast<int64_t>(-1) * a.stride]);
                }
                const __nv_bfloat16* in = a.qkvg + static_cast<int64_t>(row0 + t0) * a.stride + c;
                #pragma unroll 1
                for (int i = 0; i < n; ++i) {
                    float x = __bfloat162float(in[static_cast<int64_t>(i) * a.stride]);
                    float y = fmaf(h0, w01.x, fmaf(h1, w01.y, fmaf(h2, w23.x, x * w23.y)));
                    s_c[i][idx] = raw_bf16(siluf_fast(y));
                    h0 = h1; h1 = h2; h2 = x;
                }
            }
            __syncthreads();
        }

        for (int i = 0; i < n; ++i) {
            const int t = t0 + i, r_abs = row0 + t;
            const uint16_t* tok = s_c[i];
            const __nv_bfloat16* tok_db = a.beta + static_cast<int64_t>(r_abs) * (n_heads * (1 + HS));

            float decay_raw = __bfloat162float(tok_db[head]) + dt_b;
            float sp = (decay_raw <= 20.0f) ? log1pf(expf(decay_raw)) : decay_raw;
            float g_log = a_neg_exp * sp;
            if (d_lb > -1e8f) g_log = fmaxf(g_log, d_lb);
            float g_exp = expf(g_log);

            st0.x *= g_exp; st0.y *= g_exp; st0.z *= g_exp; st0.w *= g_exp;
            st1.x *= g_exp; st1.y *= g_exp; st1.z *= g_exp; st1.w *= g_exp;

            float* wrec = (wbank != nullptr && t >= 1)
                ? (wbank + (static_cast<size_t>(t - 1) * static_cast<size_t>(n_layers) + a.layer) * replay_layer)
                : nullptr;
            if (wrec != nullptr && write_k_owner && lane == 0) wrec[head] = g_exp;

            #pragma unroll
            for (int r = 0; r < HS; ++r) {
                uint2 kv_raw = *reinterpret_cast<const uint2*>(tok + (1 + r) * K_DIM + k_base);
                float2 kf01 = lo2(kv_raw);
                float2 kf23 = hi2(kv_raw);
                float k0 = kf01.x, k1 = kf01.y, k2 = kf23.x, k3 = kf23.y;

                float k_ss = warp_reduce_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                float k_inv = rsqrtf(k_ss + L2_EPS);
                k0 *= k_inv; k1 *= k_inv; k2 *= k_inv; k3 *= k_inv;

                float beta_r = sigmoidf_fast(__bfloat162float(tok_db[n_heads + head * HS + r]));
                const __nv_bfloat16* v_ptr = reinterpret_cast<const __nv_bfloat16*>(tok + QK + r * V_ROWS + warp * 2);
                float target_v0 = __bfloat162float(v_ptr[0]);
                float target_v1 = __bfloat162float(v_ptr[1]);

                float pred0 = warp_reduce_sum(fmaf(st0.x, k0, fmaf(st0.y, k1, fmaf(st0.z, k2, st0.w * k3))));
                float pred1 = warp_reduce_sum(fmaf(st1.x, k0, fmaf(st1.y, k1, fmaf(st1.z, k2, st1.w * k3))));

                float d0 = beta_r * (target_v0 - pred0);
                float d1 = beta_r * (target_v1 - pred1);

                st0.x = fmaf(d0, k0, st0.x);
                st0.y = fmaf(d0, k1, st0.y);
                st0.z = fmaf(d0, k2, st0.z);
                st0.w = fmaf(d0, k3, st0.w);

                st1.x = fmaf(d1, k0, st1.x);
                st1.y = fmaf(d1, k1, st1.y);
                st1.z = fmaf(d1, k2, st1.z);
                st1.w = fmaf(d1, k3, st1.w);

                if (wrec != nullptr) {
                    if (write_k_owner) {
                        *reinterpret_cast<float4*>(wrec + g_pad + static_cast<size_t>(head * HS + r) * K_DIM + k_base) =
                            make_float4(k0, k1, k2, k3);
                    }
                    if (lane == 0) {
                        *reinterpret_cast<float2*>(wrec + dv_off + static_cast<size_t>(head * HS + r) * V_DIM + v0) =
                            make_float2(d0, d1);
                    }
                }
            }

            uint2 qv_raw = *reinterpret_cast<const uint2*>(tok + k_base);
            float2 qf01 = lo2(qv_raw);
            float2 qf23 = hi2(qv_raw);
            float q0 = qf01.x, q1 = qf01.y, q2 = qf23.x, q3 = qf23.y;

            float q_ss = warp_reduce_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float q_inv = rsqrtf(q_ss + L2_EPS) * Q_SCALE;
            q0 *= q_inv; q1 *= q_inv; q2 *= q_inv; q3 *= q_inv;

            float o0 = warp_reduce_sum(fmaf(st0.x, q0, fmaf(st0.y, q1, fmaf(st0.z, q2, st0.w * q3))));
            float o1 = warp_reduce_sum(fmaf(st1.x, q0, fmaf(st1.y, q1, fmaf(st1.z, q2, st1.w * q3))));

            if (lane == 0) {
                __nv_bfloat16* o_row = a.attn_out + static_cast<int64_t>(r_abs) * (n_heads * V_DIM) + head * V_DIM;
                o_row[v0] = __float2bfloat16(o0);
                o_row[v1] = __float2bfloat16(o1);
            }

            if (wr && t == 0) {
                *s_ptr0 = st0;
                *s_ptr1 = st1;
            }
        }
        if (t0 + CHUNK < T) __syncthreads();
    }
    if (!wr) {
        *s_ptr0 = st0;
        *s_ptr1 = st1;
    }

    // Last of the 4 V-tiles of this single head: run exact per-head gdp_gated_rmsnorm!
    int32_t* cnt = a.arrive + l * n_heads + head;
    if (!last_head_block(cnt, TILES, s_last)) return;

    if (!fast_single) {
        #pragma unroll 1
        for (int i = tid; i < HEAD_CH; i += 256) {
            const int c = channel_idx(i, head, n_heads, 0, V_DIM);
            const __nv_bfloat16* in = a.qkvg + static_cast<int64_t>(row0) * a.stride + c;
            const size_t at = static_cast<size_t>(c) * 3;
            float s0 = __bfloat162float(hist[at]), s1 = __bfloat162float(hist[at + 1]), s2 = __bfloat162float(hist[at + 2]);
            #pragma unroll 1
            for (int t = wr ? 0 : max(0, T - 3); t < T; ++t) {
                s0 = s1; s1 = s2; s2 = __bfloat162float(in[static_cast<int64_t>(t) * a.stride]);
                if (wr) {
                    __nv_bfloat16* dst = ring_layer + static_cast<size_t>((cbuf + 1 + t) % SequenceState::GDP_RING_SLOTS) * slab + at;
                    dst[0] = __float2bfloat16(s0);
                    dst[1] = __float2bfloat16(s1);
                    dst[2] = __float2bfloat16(s2);
                }
            }
            if (!wr) {
                __nv_bfloat16* dst = ring_layer + static_cast<size_t>(cbuf) * slab + at;
                dst[0] = __float2bfloat16(s0);
                dst[1] = __float2bfloat16(s1);
                dst[2] = __float2bfloat16(s2);
            }
        }
    }

    // Exact per-head gated RMSNorm (matches gdp_gated_rmsnorm_kernel_cutlass bit for bit!)
    const int K = n_heads * V_DIM;
    const __nv_bfloat16* w_ptr = a.norm_w + head * V_DIM;
    const float w0 = __bfloat162float(w_ptr[lane]);
    const float w1 = __bfloat162float(w_ptr[lane + 32]);
    #pragma unroll 1
    for (int t = warp; t < T; t += 8) {
        const int64_t m = row0 + t;
        const __nv_bfloat16* x_ptr = a.attn_out + m * K + head * V_DIM;
        const __nv_bfloat16* g_ptr = a.qkvg + m * a.stride + conv_dim + head * V_DIM;
        __nv_bfloat16* o_ptr       = a.norm_out + m * K + head * V_DIM;

        uint16_t rx0 = ld_cg_u16(x_ptr + lane);
        uint16_t rx1 = ld_cg_u16(x_ptr + lane + 32);
        float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&rx0));
        float x1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&rx1));
        float z0 = x0 * siluf_fast(__bfloat162float(g_ptr[lane]));
        float z1 = x1 * siluf_fast(__bfloat162float(g_ptr[lane + 32]));
        float ss = warp_reduce_sum(z0 * z0 + z1 * z1);
        float inv_rms = rsqrtf(ss / static_cast<float>(V_DIM) + a.eps);
        o_ptr[lane]      = __float2bfloat16(z0 * inv_rms * w0);
        o_ptr[lane + 32] = __float2bfloat16(z1 * inv_rms * w1);
    }
}

struct GdpFuseArriveBuf {
    int32_t* d_arrive = nullptr;
    void ensure() {
        if (!d_arrive) {
            NC_CUDA_CHECK(cudaMalloc(&d_arrive, MAX_ARRIVE * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMemset(d_arrive, 0, MAX_ARRIVE * sizeof(int32_t)));
        }
    }
};
static GdpFuseArriveBuf g_gdp_fuse_buf;

} // namespace

bool launch_gdp_decode_fuse_bf16(
    const __nv_bfloat16* qkvg, int stride, const __nv_bfloat16* conv_w, const __nv_bfloat16* beta,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, const __nv_bfloat16* norm_w, float eps,
    const GdpRingLaneBatch* d_batch, int lanes, int layer, int heads, int conv_dim,
    __nv_bfloat16* attn_out, __nv_bfloat16* norm_out, cudaStream_t stream)
{
    static const bool env_on = []() {
        const char* e = std::getenv("NC_GDP_DECODE_FUSE");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (!env_on || lanes < 1 || lanes > GdpRingLaneBatch::MAX_LANES ||
        heads < 1 || heads > 32 || conv_dim != heads * HEAD_CH ||
        lanes * heads > MAX_ARRIVE) {
        return false;
    }
    g_gdp_fuse_buf.ensure();
    GdpFuseBf16Args a{};
    a.qkvg = qkvg; a.conv_w = conv_w; a.beta = beta; a.A_log = A_log; a.dt_bias = dt_bias;
    a.norm_w = norm_w; a.batch = d_batch; a.attn_out = attn_out; a.norm_out = norm_out;
    a.arrive = g_gdp_fuse_buf.d_arrive; a.stride = stride; a.heads = heads; a.layer = layer; a.eps = eps;
    static const bool env_pdl = []() {
        const char* e = std::getenv("NC_MX8_PDL");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (env_pdl) {
        gdp_decode_fuse_bf16_kernel<true><<<dim3(heads, TILES, lanes), 256, 0, stream>>>(a);
    } else {
        gdp_decode_fuse_bf16_kernel<false><<<dim3(heads, TILES, lanes), 256, 0, stream>>>(a);
    }
    return true;
}

} // namespace nc
