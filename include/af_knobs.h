#pragma once
// Lightweight env-driven knob shim for bit-exact (SAME_BITS) ArcFlash SM121 prefill kernels.
// Every knob defaults to its GB10-proven bit-exact value and can be toggled at runtime via env.
#include <cstdlib>

namespace nc {

enum AfKnobId : int {
    AF_MOE_PF_TURBO = 0,
    AF_OPTC_TILE,
    AF_DENSE_PF_TURBO,
    AF_GDP_WY3,
    AF_GDP_WY3_RING,
    AF_GDP_WY3_SEG,
    AF_GDP_WY3_FREE,
    AF_GDP_WY3_V32,
    AF_WY3_PF_TURBO,
    AF_DSA_KHOIST,
    AF_DSA_LDSM,
    AF_DSA_PIPE,
    AF_SMQA_V3,
    AF_SMQA_SEG,
    AF_SMQA_SEG_ROWS,
    AF_SMQA_PF,
    AF_QP_SMQA_TURBO,
    AF_MOE_COMBINE,
    AF_KNOB_COUNT
};

inline long long af_env_read(const char* name, long long def_val) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def_val;
    char* endp = nullptr;
    long long v = std::strtoll(e, &endp, 10);
    return (endp != e && *endp == '\0') ? v : def_val;
}

inline long long af(AfKnobId id) {
    static const long long vals[AF_KNOB_COUNT] = {
        af_env_read("NC_FITQ2_MOE_PF_TURBO",   15), // bitmask: 1|2=M128 turbo, 4=og10 turbo, 8=rot+hist+lpt+scatter
        af_env_read("NC_FITQ2_OPTC_TILE",       8), // 8 = EPI2 (bit-exact 256x128 tile schedule)
        af_env_read("NC_FITQ2_DENSE_PF_TURBO",  1), // specialized full 256-row tiles (K=5632/3584/1792)
        af_env_read("NC_FITQ2_GDP_WY3",         3), // 2nd-gen GDP WY3 prefill (bit-exact)
        af_env_read("NC_FITQ2_GDP_WY3_RING",    4), // proven ring=4
        af_env_read("NC_FITQ2_GDP_WY3_SEG",     0),
        af_env_read("NC_FITQ2_GDP_WY3_FREE",    0),
        af_env_read("NC_FITQ2_GDP_WY3_V32",     0),
        af_env_read("NC_FITQ2_WY3_PF_TURBO",    1), // spill-free 40L GDP WY3 prefill
        af_env_read("NC_FITQ2_DSA_KHOIST",      1), // hoist FP8 K tile across 8 DSA heads
        af_env_read("NC_FITQ2_DSA_LDSM",        1), // ldmatrix.m8n8.x4 for s_Q & s_K
        af_env_read("NC_FITQ2_DSA_PIPE",        3), // pipelined 8-head FP8 DSA scorer + register certify
        af_env_read("NC_FITQ2_SMQA_V3",         2), // faster sparse attention prefill
        af_env_read("NC_FITQ2_SMQA_SEG",       16), // 16 tiles per attention segment
        af_env_read("NC_FITQ2_SMQA_SEG_ROWS",   0),
        af_env_read("NC_FITQ2_SMQA_PF",         0),
        af_env_read("NC_FITQ2_QP_SMQA_TURBO",   1),
        af_env_read("NC_FITQ2_MOE_COMBINE",     1),
    };
    return (id >= 0 && id < AF_KNOB_COUNT) ? vals[id] : 0;
}

} // namespace nc
