#pragma once
#include <cstdint>
#include "gguf.h"
#include "blocks.h"
#include "dequant_tables.h"

// Dequantization for the 13 ggml types present in the Qwen4 GGUF.
// CPU reference implementations mirror ggml-quants.c; CUDA device versions
// are used by the GEMV/GEMM kernels.

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#define QK_K 256

__device__ static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1f);
    uint32_t man = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) { f = sign; }
        else {
            exp = -14;
            while (man && !(man & 0x400)) { man <<= 1; exp--; }
            man &= 0x3ff;
            f = sign | ((uint32_t)(exp + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000 | (man << 13);
    } else {
        f = sign | ((uint32_t)(exp + 112) << 23) | (man << 13);
    }
    float out; memcpy(&out, &f, 4); return out;
}

__device__ static inline float bf16_to_fp32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out; memcpy(&out, &f, 4); return out;
}

__device__ static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4); *m = (q[j+4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- scalar / simple types ----
__device__ static inline void dequant_f32(const uint8_t* x, float* y, int64_t k) {
    memcpy(y, x, k * 4);
}
__device__ static inline void dequant_f16(const uint8_t* x, float* y, int64_t k) {
    const uint16_t* h = (const uint16_t*)x;
    for (int64_t i = 0; i < k; i++) y[i] = fp16_to_fp32(h[i]);
}
__device__ static inline void dequant_bf16(const uint8_t* x, float* y, int64_t k) {
    const uint16_t* b = (const uint16_t*)x;
    for (int64_t i = 0; i < k; i++) y[i] = bf16_to_fp32(b[i]);
}
__device__ static inline void dequant_q8_0(const uint8_t* x, float* y, int64_t k) {
    const block_q8_0* b = (const block_q8_0*)x;
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        for (int j = 0; j < 32; j++) y[i*32 + j] = d * b[i].qs[j];
    }
}

// ---- K-quants ----
__device__ static inline void dequant_q4_K(const uint8_t* x, float* y, int64_t k) {
    const block_q4_K* b = (const block_q4_K*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* q = b[i].qs;
        float d = fp16_to_fp32(b[i].d), min = fp16_to_fp32(b[i].dmin);
        int is = 0; uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is, b[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) y[i*QK_K + j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[i*QK_K + j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
    }
}

__device__ static inline void dequant_q5_K(const uint8_t* x, float* y, int64_t k) {
    const block_q5_K* b = (const block_q5_K*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* ql = b[i].qs; const uint8_t* qh = b[i].qh;
        float d = fp16_to_fp32(b[i].d), min = fp16_to_fp32(b[i].dmin);
        int is = 0; uint8_t sc, m; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is, b[i].scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) y[i*QK_K + j + l] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) y[i*QK_K + j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

__device__ static inline void dequant_q6_K(const uint8_t* x, float* y, int64_t k) {
    const block_q6_K* b = (const block_q6_K*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* ql = b[i].ql; const uint8_t* qh = b[i].qh; const int8_t* sc = b[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[i*QK_K + n + l]      = d * sc[is] * q1;
                y[i*QK_K + n + 32 + l] = d * sc[is+2] * q2;
                y[i*QK_K + n + 64 + l] = d * sc[is+4] * q3;
                y[i*QK_K + n + 96 + l] = d * sc[is+6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

// ---- IQ quants ----
__device__ static inline void dequant_iq2_xxs(const uint8_t* x, float* y, int64_t k) {
    const block_iq2_xxs* b = (const block_iq2_xxs*)x;
    int64_t nb = k / QK_K;
    uint32_t aux32[2]; const uint8_t* aux8 = (const uint8_t*)aux32;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        for (int ib32 = 0; ib32 < QK_K/32; ib32++) {
            memcpy(aux32, b[i].qs + 4*ib32, 8);
            float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; j++)
                    y[i*QK_K + ib32*32 + l*8 + j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
        }
    }
}

__device__ static inline void dequant_iq2_xs(const uint8_t* x, float* y, int64_t k) {
    const block_iq2_xs* b = (const block_iq2_xs*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        float db[2];
        for (int ib32 = 0; ib32 < QK_K/32; ib32++) {
            db[0] = d * (0.5f + (b[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (b[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (b[i].qs[4*ib32 + l] & 511));
                uint8_t signs = ksigns_iq2xs[b[i].qs[4*ib32 + l] >> 9];
                for (int j = 0; j < 8; j++)
                    y[i*QK_K + ib32*32 + l*8 + j] = db[l/2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
        }
    }
}

__device__ static inline void dequant_iq2_s(const uint8_t* x, float* y, int64_t k) {
    const block_iq2_s* b = (const block_iq2_s*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* qs = b[i].qs; const uint8_t* qh = b[i].qh;
        const uint8_t* signs = qs + QK_K/8;
        float db[2];
        for (int ib32 = 0; ib32 < QK_K/32; ib32++) {
            db[0] = d * (0.5f + (b[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (b[i].scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                float dl = db[l/2];
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | ((qh[ib32] << (8-2*l)) & 0x300)));
                for (int j = 0; j < 8; j++)
                    y[i*QK_K + ib32*32 + l*8 + j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            qs += 4; signs += 4;
        }
    }
}

__device__ static inline void dequant_iq3_xxs(const uint8_t* x, float* y, int64_t k) {
    const block_iq3_xxs* b = (const block_iq3_xxs*)x;
    int64_t nb = k / QK_K;
    uint32_t aux32;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* qs = b[i].qs;
        const uint8_t* ss = qs + QK_K/4;
        for (int ib32 = 0; ib32 < QK_K/32; ib32++) {
            memcpy(&aux32, ss + 4*ib32, 4);
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                uint8_t signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2*l]);
                const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2*l+1]);
                for (int j = 0; j < 4; j++) {
                    y[i*QK_K + ib32*32 + l*8 + j]     = db * g1[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    y[i*QK_K + ib32*32 + l*8 + 4 + j] = db * g2[j] * (signs & kmask_iq2xs[4+j] ? -1.f : 1.f);
                }
            }
            qs += 8;
        }
    }
}

__device__ static inline void dequant_iq3_s(const uint8_t* x, float* y, int64_t k) {
    const block_iq3_s* b = (const block_iq3_s*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float d = fp16_to_fp32(b[i].d);
        const uint8_t* qs = b[i].qs; const uint8_t* qh = b[i].qh; const uint8_t* signs = b[i].signs;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            float db1 = d * (1 + 2*(b[i].scales[ib32/2] & 0xf));
            float db2 = d * (1 + 2*(b[i].scales[ib32/2] >> 4));
            for (int l = 0; l < 4; l++) {
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2*l] | ((qh[0] << (8-2*l)) & 256)));
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; j++) {
                    y[i*QK_K + ib32*32 + l*8 + j]     = db1 * g1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                    y[i*QK_K + ib32*32 + l*8 + 4 + j] = db1 * g2[j] * (signs[l] & kmask_iq2xs[4+j] ? -1.f : 1.f);
                }
            }
            qs += 8; signs += 4;
            for (int l = 0; l < 4; l++) {
                const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2*l] | ((qh[1] << (8-2*l)) & 256)));
                const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; j++) {
                    y[i*QK_K + ib32*32 + 32 + l*8 + j]     = db2 * g1[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                    y[i*QK_K + ib32*32 + 32 + l*8 + 4 + j] = db2 * g2[j] * (signs[l] & kmask_iq2xs[4+j] ? -1.f : 1.f);
                }
            }
            qh += 2; qs += 8; signs += 4;
        }
    }
}

__device__ static inline void dequant_iq4_xs(const uint8_t* x, float* y, int64_t k) {
    const block_iq4_xs* b = (const block_iq4_xs*)x;
    int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t* qs = b[i].qs;
        float d = fp16_to_fp32(b[i].d);
        for (int ib = 0; ib < QK_K/32; ib++) {
            int ls = ((b[i].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((b[i].scales_h >> 2*ib) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; j++) {
                y[i*QK_K + ib*32 + j]    = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[i*QK_K + ib*32 + 16 + j] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

__device__ static inline void dequant_iq1_m(const uint8_t* x, float* y, int64_t k) {
    const block_iq1_m* b = (const block_iq1_m*)x;
    int64_t nb = k / QK_K;
    float delta[4]; uint16_t idx[4];
    for (int64_t i = 0; i < nb; i++) {
        const uint16_t* sc = (const uint16_t*)b[i].scales;
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        float d = fp16_to_fp32(scale.f16);
        const uint8_t* qs = b[i].qs; const uint8_t* qh = b[i].qh;
        for (int ib = 0; ib < QK_K/32; ib++) {
            float dl1 = d * (2*((sc[ib/2] >> (6*(ib%2))) & 0x7) + 1);
            float dl2 = d * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);
            idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
            idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
            idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
            idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; l++) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; j++) y[i*QK_K + ib*32 + l*8 + j] = dl1 * (grid[j] + delta[l]);
            }
            for (int l = 2; l < 4; l++) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; j++) y[i*QK_K + ib*32 + l*8 + j] = dl2 * (grid[j] + delta[l]);
            }
            qs += 4; qh += 2;
        }
    }
}

// Device-only dequant functions above are complete; kernels use __dp4a vec_dot or dequant_dispatch.