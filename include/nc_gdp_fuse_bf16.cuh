#pragma once
#include "nc_kernels.cuh"

namespace nc {

// Bit-exact fused GDP decode for BF16/MXFP8 models (Nano TP=2 H=12, etc.):
// Fuses launch_gdp_causal_conv1d_silu_lanes_dev + launch_gdp_householder3_recurrent_lanes_dev
// + launch_gdp_gated_rmsnorm into ONE kernel launch per GDP layer (-64 launches/step, zero
// gdp_qkv_conv global write/read, zero cross-head synchronization).
bool launch_gdp_decode_fuse_bf16(
    const __nv_bfloat16* qkvg,       // [rows, stride] output of wqkv_gate (q, k, v, then gate)
    int stride,
    const __nv_bfloat16* conv_w,     // [conv_dim, 4]
    const __nv_bfloat16* beta,       // [rows, heads * 4]
    const __nv_bfloat16* A_log,      // [heads]
    const __nv_bfloat16* dt_bias,    // [heads]
    const __nv_bfloat16* norm_w,     // [heads * 64]
    float eps,
    const GdpRingLaneBatch* d_batch,
    int lanes,
    int layer,
    int heads,
    int conv_dim,
    __nv_bfloat16* attn_out,         // [rows, heads * 64]
    __nv_bfloat16* norm_out,         // [rows, heads * 64]
    cudaStream_t stream);

} // namespace nc
