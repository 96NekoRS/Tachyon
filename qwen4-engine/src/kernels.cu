#include "kernels.cuh"
#include "dequant.cuh"
#include <cstdio>
#include <cfloat>
#include <type_traits>

#define CK_CU(x) do { cudaError_t e = (x); if (e) { fprintf(stderr, "cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); } } while(0)

// Constant cache copy of kvalues_iq4nl for single-cycle __byte_perm lookups
__constant__ alignas(16) int8_t c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ==================== Warp & Memory Helpers ====================

__device__ __forceinline__ int get_int_b2(const void* ptr, int i32) {
    const uint16_t* p = (const uint16_t*)ptr;
    return (int)p[2 * i32] | ((int)p[2 * i32 + 1] << 16);
}

__device__ __forceinline__ int2 get_int2_b2(const void* ptr, int i32) {
    uintptr_t addr = (uintptr_t)ptr + (uintptr_t)i32 * 4ULL;
    uint32_t shift = (uint32_t)((addr & 2U) << 3); // 0 if 4B-aligned, 16 if 2B-aligned
    const uint32_t* p = (const uint32_t*)(addr & ~3ULL);
    uint32_t a = __ldg(p);
    uint32_t b = __ldg(p + 1);
    uint32_t c = __ldg(p + (shift ? 2 : 1));
    return make_int2((int)__funnelshift_r(a, b, shift),
                     (int)__funnelshift_r(b, c, shift));
}

__device__ __forceinline__ int get_int_b4(const void* ptr, int i32) {
    return ((const int*)ptr)[i32];
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

template <int width>
__device__ __forceinline__ float warp_reduce_sum_w(float v) {
    #pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ int warp_reduce_sum_i(int v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t unpack_ksigns(uint8_t v) {
    const uint32_t p = __popc((uint32_t)v) & 1U;
    const uint32_t s = (uint32_t)v ^ (p << 7);
    return s * 0x01010101U;
}

__device__ __forceinline__ int2 get_int_from_table_16(int q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*)table;
    uint32_t tmp[2];
    const uint32_t sel_hi = (0x32103210U | (((uint32_t)q4 & 0x88888888U) >> 1));
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low  = __byte_perm(table32[0], table32[1], (uint32_t)q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], (uint32_t)q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel_hi >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Quantize 32 floats across 1 warp into 1 BlockQ8_1
__device__ __forceinline__ void quantize_warp_q8_1(float v, BlockQ8_1* dst_blk, int lane) {
    float amax = warp_reduce_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = (d != 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    int sum_q = warp_reduce_sum_i(q);
    dst_blk->qs[lane] = (int8_t)q;
    if (lane == 0) {
        half2 ds = __floats2half2_rn(d, d * (float)sum_q);
        dst_blk->ds = *(const uint32_t*)&ds;
    }
}

// ==================== Reference Dequant & BF16 Convert ====================

__device__ inline void dequant_dispatch(const uint8_t* x, float* y, int64_t k, GgmlType t) {
    switch (t) {
    case GGML_TYPE_F32: dequant_f32(x, y, k); break;
    case GGML_TYPE_F16: dequant_f16(x, y, k); break;
    case GGML_TYPE_BF16: dequant_bf16(x, y, k); break;
    case GGML_TYPE_Q8_0: dequant_q8_0(x, y, k); break;
    case GGML_TYPE_Q4_K: dequant_q4_K(x, y, k); break;
    case GGML_TYPE_Q5_K: dequant_q5_K(x, y, k); break;
    case GGML_TYPE_Q6_K: dequant_q6_K(x, y, k); break;
    case GGML_TYPE_IQ2_XXS: dequant_iq2_xxs(x, y, k); break;
    case GGML_TYPE_IQ2_XS: dequant_iq2_xs(x, y, k); break;
    case GGML_TYPE_IQ2_S: dequant_iq2_s(x, y, k); break;
    case GGML_TYPE_IQ3_XXS: dequant_iq3_xxs(x, y, k); break;
    case GGML_TYPE_IQ3_S: dequant_iq3_s(x, y, k); break;
    case GGML_TYPE_IQ4_XS: dequant_iq4_xs(x, y, k); break;
    case GGML_TYPE_IQ1_M: dequant_iq1_m(x, y, k); break;
    default: for (int64_t i = 0; i < k; i++) y[i] = 0.f; break;
    }
}

__global__ void k_dequant_row(const uint8_t* src, float* dst, int64_t n, GgmlType t, int64_t blk_bytes, int64_t blk_elems) {
    int64_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t nb = n / blk_elems;
    if (blk >= nb) return;
    dequant_dispatch(src + blk * blk_bytes, dst + blk * blk_elems, blk_elems, t);
}

void dequant_row_cuda(const uint8_t* src, float* dst, int64_t n, GgmlType t, cudaStream_t s) {
    auto ti = ggml_type_info(t);
    int64_t nb = n / ti.block_elems;
    k_dequant_row<<<(nb + 127) / 128, 128, 0, s>>>(src, dst, n, t, ti.block_bytes, ti.block_elems);
}

__global__ void k_bf16_to_f32(const uint16_t* src, float* dst, int64_t n) {
    int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t bits = (uint32_t)src[i] << 16;
        dst[i] = __uint_as_float(bits);
    }
}

void bf16_to_f32_cuda(const void* src, float* dst, int64_t n, cudaStream_t s) {
    k_bf16_to_f32<<<(n + 255) / 256, 256, 0, s>>>((const uint16_t*)src, dst, n);
}

// ==================== Activation Q8_1 Quantizer ====================

__global__ void k_quantize_q8_1(const float* __restrict__ x, BlockQ8_1* __restrict__ y, int64_t n_blocks) {
    int64_t blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks) return;
    int lane = threadIdx.x;
    float v = x[blk * 32 + lane];
    quantize_warp_q8_1(v, y + blk, lane);
}

void quantize_q8_1_cuda(const float* x, BlockQ8_1* y, int64_t n, cudaStream_t s) {
    int64_t n_blocks = n / 32;
    dim3 block(32, 4);
    dim3 grid((n_blocks + 3) / 4);
    k_quantize_q8_1<<<grid, block, 0, s>>>(x, y, n_blocks);
}

// ==================== Per-Quant __dp4a Vec-Dot Traits ====================

template <GgmlType T> struct QTraits;

template <> struct QTraits<GGML_TYPE_Q8_0> {
    static constexpr int qk = 32, qi = 8, vdr = 2, bs = sizeof(block_q8_0);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*)vbq + kbx;
        int2 vp = get_int2_b2(b->qs, iqs);
        int u0 = get_int_b4(bq8_1->qs, iqs + 0);
        int u1 = get_int_b4(bq8_1->qs, iqs + 1);
        int sumi = __dp4a(vp.y, u1, __dp4a(vp.x, u0, 0));
        float d0 = __half2float(__ushort_as_half(b->d));
        float d8 = __low2float(*(const half2*)&bq8_1->ds);
        return d0 * d8 * (float)sumi;
    }
    template <int B>
    static __device__ __forceinline__ void vec_dot_batch(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_base, int x_stride_blks, int kbx, int iqs, float acc[B]) {
        const block_q8_0* b = (const block_q8_0*)vbq + kbx;
        const int2 vp = get_int2_b2(b->qs, iqs);
        const float d0 = __half2float(__ushort_as_half(__ldg(&b->d)));
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1* bx = bq8_base + t * x_stride_blks;
            const int u0 = get_int_b4(bx->qs, iqs + 0);
            const int u1 = get_int_b4(bx->qs, iqs + 1);
            const int sumi = __dp4a(vp.y, u1, __dp4a(vp.x, u0, 0));
            const float d8 = __low2float(*(const half2*)&bx->ds);
            const float val = d0 * d8 * (float)sumi;
            acc[t] = __fadd_rn(acc[t], val);
        }
    }
};

template <> struct QTraits<GGML_TYPE_Q4_K> {
    static constexpr int qk = 256, qi = 32, vdr = 2, bs = sizeof(block_q4_K);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*)vbq + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int* q4 = (const int*)(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int v0 = q4[0];
        const int v1 = q4[4];

        const uint16_t* scales = (const uint16_t*)b->scales;
        const int j = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*)aux;
        const uint8_t* m = sc + 2;

        float sumf_d = 0.f, sumf_m = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* bq8i = bq8_1 + bq8_offset + i;
            float d8 = __low2float(*(const half2*)&bq8i->ds);
            const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
            int u0 = q8[0], u1 = q8[4];
            int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
            int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
            int dot1 = __dp4a(v1i, u1, __dp4a(v0i, u0, 0));
            int dot2 = __dp4a(0x01010101, u1, __dp4a(0x01010101, u0, 0));
            sumf_d = __fadd_rn(sumf_d, d8 * (float)(dot1 * sc[i]));
            sumf_m = __fadd_rn(sumf_m, d8 * (float)(dot2 * m[i]));
        }
        float d = __half2float(__ushort_as_half(b->d));
        float min = __half2float(__ushort_as_half(b->dmin));
        return __fsub_rn(d * sumf_d, min * sumf_m);
    }
    template <int B>
    static __device__ __forceinline__ void vec_dot_batch(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_base, int x_stride_blks, int kbx, int iqs, float acc[B]) {
        const block_q4_K* b = (const block_q4_K*)vbq + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int q8_off = (iqs / 2) % 4;
        const int* q4 = (const int*)(b->qs + 16 * bq8_offset + 4 * q8_off);
        const int v0 = __ldg(q4);
        const int v1 = __ldg(q4 + 4);

        const uint16_t* scales = (const uint16_t*)b->scales;
        const int j = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = __ldg(scales + jm + 0), s2 = __ldg(scales + jm + 2), s4 = __ldg(scales + jm + 4);
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*)aux;
        const uint8_t* m = sc + 2;

        const float d = __half2float(__ushort_as_half(__ldg(&b->d)));
        const float min = __half2float(__ushort_as_half(__ldg(&b->dmin)));

        const int v00 = v0 & 0x0F0F0F0F, v10 = v1 & 0x0F0F0F0F;
        const int v01 = (v0 >> 4) & 0x0F0F0F0F, v11 = (v1 >> 4) & 0x0F0F0F0F;
        const int sc0 = (int)sc[0], sc1 = (int)sc[1], m0 = (int)m[0], m1 = (int)m[1];

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1* bq8_t = bq8_base + t * x_stride_blks;
            const BlockQ8_1* bq8i0 = bq8_t + bq8_offset;
            const BlockQ8_1* bq8i1 = bq8_t + bq8_offset + 1;
            const float d8_0 = __low2float(*(const half2*)&bq8i0->ds);
            const float d8_1 = __low2float(*(const half2*)&bq8i1->ds);
            const int* q8_0 = (const int*)bq8i0->qs + q8_off;
            const int* q8_1 = (const int*)bq8i1->qs + q8_off;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const int dot10 = __dp4a(v10, u10, __dp4a(v00, u00, 0));
            const int dot20 = __dp4a(0x01010101, u10, __dp4a(0x01010101, u00, 0));
            const int dot11 = __dp4a(v11, u11, __dp4a(v01, u01, 0));
            const int dot21 = __dp4a(0x01010101, u11, __dp4a(0x01010101, u01, 0));
            const float sumf_d = __fadd_rn(d8_0 * (float)(dot10 * sc0), d8_1 * (float)(dot11 * sc1));
            const float sumf_m = __fadd_rn(d8_0 * (float)(dot20 * m0), d8_1 * (float)(dot21 * m1));
            const float val = __fsub_rn(d * sumf_d, min * sumf_m);
            acc[t] = __fadd_rn(acc[t], val);
        }
    }
};

template <> struct QTraits<GGML_TYPE_Q5_K> {
    static constexpr int qk = 256, qi = 32, vdr = 2, bs = sizeof(block_q5_K);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*)vbq + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = (const int*)(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*)(b->qh + 4 * ((iqs / 2) % 4));
        const int vl0 = ql[0], vl1 = ql[4];
        const int vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;

        const uint16_t* scales = (const uint16_t*)b->scales;
        const int j = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*)aux;
        const uint8_t* m = sc + 2;

        float sumf_d = 0.f, sumf_m = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* bq8i = bq8_1 + bq8_offset + i;
            float d8 = __low2float(*(const half2*)&bq8i->ds);
            const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
            int u0 = q8[0], u1 = q8[4];
            int v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            int v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
            int dot1 = __dp4a(v0i, u0, __dp4a(v1i, u1, 0));
            int dot2 = __dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0));
            sumf_d = __fadd_rn(sumf_d, d8 * (float)(dot1 * sc[i]));
            sumf_m = __fadd_rn(sumf_m, d8 * (float)(dot2 * m[i]));
        }
        float d = __half2float(__ushort_as_half(b->d));
        float min = __half2float(__ushort_as_half(b->dmin));
        return __fsub_rn(d * sumf_d, min * sumf_m);
    }
    template <int B>
    static __device__ __forceinline__ void vec_dot_batch(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_base, int x_stride_blks, int kbx, int iqs, float acc[B]) {
        const block_q5_K* b = (const block_q5_K*)vbq + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int q8_off = (iqs / 2) % 4;
        const int* ql = (const int*)(b->qs + 16 * bq8_offset + 4 * q8_off);
        const int* qh = (const int*)(b->qh + 4 * q8_off);
        const int vl0 = __ldg(ql), vl1 = __ldg(ql + 4);
        const int vh0 = __ldg(qh) >> bq8_offset, vh1 = __ldg(qh + 4) >> bq8_offset;

        const uint16_t* scales = (const uint16_t*)b->scales;
        const int j = bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = __ldg(scales + jm + 0), s2 = __ldg(scales + jm + 2), s4 = __ldg(scales + jm + 4);
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = (const uint8_t*)aux;
        const uint8_t* m = sc + 2;

        const float d = __half2float(__ushort_as_half(__ldg(&b->d)));
        const float min = __half2float(__ushort_as_half(__ldg(&b->dmin)));

        const int v00 = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        const int v10 = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        const int v01 = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
        const int v11 = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
        const int sc0 = (int)sc[0], sc1 = (int)sc[1], m0 = (int)m[0], m1 = (int)m[1];

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1* bq8_t = bq8_base + t * x_stride_blks;
            const BlockQ8_1* bq8i0 = bq8_t + bq8_offset;
            const BlockQ8_1* bq8i1 = bq8_t + bq8_offset + 1;
            const float d8_0 = __low2float(*(const half2*)&bq8i0->ds);
            const float d8_1 = __low2float(*(const half2*)&bq8i1->ds);
            const int* q8_0 = (const int*)bq8i0->qs + q8_off;
            const int* q8_1 = (const int*)bq8i1->qs + q8_off;
            const int u00 = q8_0[0], u10 = q8_0[4];
            const int u01 = q8_1[0], u11 = q8_1[4];
            const int dot10 = __dp4a(v00, u00, __dp4a(v10, u10, 0));
            const int dot20 = __dp4a(0x01010101, u00, __dp4a(0x01010101, u10, 0));
            const int dot11 = __dp4a(v01, u01, __dp4a(v11, u11, 0));
            const int dot21 = __dp4a(0x01010101, u01, __dp4a(0x01010101, u11, 0));
            const float sumf_d = __fadd_rn(d8_0 * (float)(dot10 * sc0), d8_1 * (float)(dot11 * sc1));
            const float sumf_m = __fadd_rn(d8_0 * (float)(dot20 * m0), d8_1 * (float)(dot21 * m1));
            const float val = __fsub_rn(d * sumf_d, min * sumf_m);
            acc[t] = __fadd_rn(acc[t], val);
        }
    }
};

template <> struct QTraits<GGML_TYPE_Q6_K> {
    static constexpr int qk = 256, qi = 32, vdr = 2, bs = sizeof(block_q6_K);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_q6_K* b = (const block_q6_K*)vbq + kbx;
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);

        int2 vl = get_int2_b2(b->ql, iqs);
        int2 vh_p = get_int2_b2(b->qh, 8 * (iqs / 16) + (iqs % 8));
        int vl0 = vl.x, vl1 = vl.y;
        int vh0 = vh_p.x >> vh_shift;
        int vh1 = vh_p.y >> vh_shift;

        const int8_t* scales = b->scales + scale_offset;
        float sumf = 0.f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* bq8i = bq8_1 + bq8_offset + 2 * i;
            float d8 = __low2float(*(const half2*)&bq8i->ds);
            const int u0 = get_int_b4(bq8i->qs, (iqs % 8) + 0);
            const int u1 = get_int_b4(bq8i->qs, (iqs % 8) + 1);
            int vil0 = (vl0 >> (4 * i)) & 0x0F0F0F0F;
            int vih0 = ((vh0 >> (4 * i)) << 4) & 0x30303030;
            int vil1 = (vl1 >> (4 * i)) & 0x0F0F0F0F;
            int vih1 = ((vh1 >> (4 * i)) << 4) & 0x30303030;
            int sumi = __dp4a(vil0 | vih0, u0, __dp4a(vil1 | vih1, u1, 0));
            sumi = __dp4a((int)0xE0E0E0E0, u0, __dp4a((int)0xE0E0E0E0, u1, sumi));
            sumf = __fadd_rn(sumf, d8 * (float)(sumi * scales[4 * i]));
        }
        float d = __half2float(__ushort_as_half(b->d));
        return d * sumf;
    }
    template <int B>
    static __device__ __forceinline__ void vec_dot_batch(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_base, int x_stride_blks, int kbx, int iqs, float acc[B]) {
        const block_q6_K* b = (const block_q6_K*)vbq + kbx;
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);

        const int2 vl = get_int2_b2(b->ql, iqs);
        const int2 vh_p = get_int2_b2(b->qh, 8 * (iqs / 16) + (iqs % 8));
        const int vl0 = vl.x, vl1 = vl.y;
        const int vh0 = vh_p.x >> vh_shift;
        const int vh1 = vh_p.y >> vh_shift;

        const int8_t* scales = b->scales + scale_offset;
        const int sc0 = (int)__ldg(scales + 0);
        const int sc1 = (int)__ldg(scales + 4);
        const float d = __half2float(__ushort_as_half(__ldg(&b->d)));

        const int w0_0 = (vl0 & 0x0F0F0F0F) | ((vh0 << 4) & 0x30303030);
        const int w1_0 = (vl1 & 0x0F0F0F0F) | ((vh1 << 4) & 0x30303030);
        const int w0_1 = ((vl0 >> 4) & 0x0F0F0F0F) | (vh0 & 0x30303030);
        const int w1_1 = ((vl1 >> 4) & 0x0F0F0F0F) | (vh1 & 0x30303030);
        const int u_off = iqs % 8;

        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1* bq8_t = bq8_base + t * x_stride_blks;
            const BlockQ8_1* bq8i0 = bq8_t + bq8_offset;
            const BlockQ8_1* bq8i1 = bq8_t + bq8_offset + 2;
            const float d8_0 = __low2float(*(const half2*)&bq8i0->ds);
            const float d8_1 = __low2float(*(const half2*)&bq8i1->ds);
            const int u00 = get_int_b4(bq8i0->qs, u_off + 0);
            const int u10 = get_int_b4(bq8i0->qs, u_off + 1);
            const int u01 = get_int_b4(bq8i1->qs, u_off + 0);
            const int u11 = get_int_b4(bq8i1->qs, u_off + 1);

            int sumi0 = __dp4a(w0_0, u00, __dp4a(w1_0, u10, 0));
            sumi0 = __dp4a((int)0xE0E0E0E0, u00, __dp4a((int)0xE0E0E0E0, u10, sumi0));
            int sumi1 = __dp4a(w0_1, u01, __dp4a(w1_1, u11, 0));
            sumi1 = __dp4a((int)0xE0E0E0E0, u01, __dp4a((int)0xE0E0E0E0, u11, sumi1));

            const float sumf = __fadd_rn(d8_0 * (float)(sumi0 * sc0), d8_1 * (float)(sumi1 * sc1));
            const float val = d * sumf;
            acc[t] = __fadd_rn(acc[t], val);
        }
    }
};

template <> struct QTraits<GGML_TYPE_IQ2_XXS> {
    static constexpr int qk = 256, qi = 16, vdr = 2, bs = sizeof(block_iq2_xxs);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq2_xxs* b = (const block_iq2_xxs*)vbq + kbx;
        const int2 qp = get_int2_b2(b->qs, iqs);
        const int q2 = qp.x;
        const uint8_t* aux8 = (const uint8_t*)&q2;
        const uint32_t aux32 = (uint32_t)qp.y;
        const BlockQ8_1* bq8i = bq8_1 + iqs / 2;

        int sumi = 0;
        #pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint64_t g64 = __ldg(&iq2xxs_grid[aux8[k0 / 2]]);
            const uint32_t signs = unpack_ksigns((uint8_t)((aux32 >> (7 * k0 / 2)) & 0x7F));
            const int s0 = __vcmpne4(signs & 0x08040201U, 0);
            const int s1 = __vcmpne4(signs & 0x80402010U, 0);
            const int g0 = __vsub4((int)g64 ^ s0, s0);
            const int g1 = __vsub4((int)(g64 >> 32) ^ s1, s1);
            sumi = __dp4a(g0, get_int_b4(bq8i->qs, k0 + 0), sumi);
            sumi = __dp4a(g1, get_int_b4(bq8i->qs, k0 + 1), sumi);
        }
        const int ls = (int)(aux32 >> 28);
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * ((float)ls + 0.5f) * 0.25f * (float)sumi;
    }
};

template <> struct QTraits<GGML_TYPE_IQ2_XS> {
    static constexpr int qk = 256, qi = 16, vdr = 2, bs = sizeof(block_iq2_xs);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq2_xs* b = (const block_iq2_xs*)vbq + kbx;
        const int2 q2p = get_int2_b2(b->qs, iqs);
        const uint16_t* q2 = (const uint16_t*)&q2p;
        const BlockQ8_1* bq8i = bq8_1 + iqs / 2;
        const int ls0 = b->scales[iqs / 2] & 0x0F;
        const int ls1 = b->scales[iqs / 2] >> 4;

        int sumi0 = 0, sumi1 = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint64_t g64 = __ldg(&iq2xs_grid[q2[l0 / 2] & 0x1FF]);
            const uint32_t signs = unpack_ksigns((uint8_t)(q2[l0 / 2] >> 9));
            const int s0 = __vcmpne4(signs & 0x08040201U, 0);
            const int s1 = __vcmpne4(signs & 0x80402010U, 0);
            const int gl = __vsub4((int)g64 ^ s0, s0);
            const int gh = __vsub4((int)(g64 >> 32) ^ s1, s1);
            const int u0 = get_int_b4(bq8i->qs, l0 + 0);
            const int u1 = get_int_b4(bq8i->qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = __dp4a(gl, u0, sumi0);
                sumi0 = __dp4a(gh, u1, sumi0);
            } else {
                sumi1 = __dp4a(gl, u0, sumi1);
                sumi1 = __dp4a(gh, u1, sumi1);
            }
        }
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * (((float)ls0 + 0.5f) * (float)sumi0 + ((float)ls1 + 0.5f) * (float)sumi1) * 0.25f;
    }
};

template <> struct QTraits<GGML_TYPE_IQ2_S> {
    static constexpr int qk = 256, qi = 16, vdr = 2, bs = sizeof(block_iq2_s);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq2_s* b = (const block_iq2_s*)vbq + kbx;
        const int qs_p = get_int_b2(b->qs, iqs / 2);
        const uint8_t* qs = (const uint8_t*)&qs_p;
        const int qh = b->qh[iqs / 2];
        const int sg_p = get_int_b2(b->qs, 8 + iqs / 2);
        const uint8_t* sg = (const uint8_t*)&sg_p;
        const BlockQ8_1* bq8i = bq8_1 + iqs / 2;
        const int ls0 = b->scales[iqs / 2] & 0x0F;
        const int ls1 = b->scales[iqs / 2] >> 4;

        int sumi0 = 0, sumi1 = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint64_t g64 = __ldg(&iq2s_grid[qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)]);
            const uint32_t sb = sg[l0 / 2];
            const int s0 = __vcmpne4(((sb & 0x03U) << 7) | ((sb & 0x0CU) << 21), 0);
            const int s1 = __vcmpne4(((sb & 0x30U) << 3) | ((sb & 0xC0U) << 17), 0);
            const int gl = __vsub4((int)g64 ^ s0, s0);
            const int gh = __vsub4((int)(g64 >> 32) ^ s1, s1);
            const int u0 = get_int_b4(bq8i->qs, l0 + 0);
            const int u1 = get_int_b4(bq8i->qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = __dp4a(gl, u0, sumi0);
                sumi0 = __dp4a(gh, u1, sumi0);
            } else {
                sumi1 = __dp4a(gl, u0, sumi1);
                sumi1 = __dp4a(gh, u1, sumi1);
            }
        }
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * (((float)ls0 + 0.5f) * (float)sumi0 + ((float)ls1 + 0.5f) * (float)sumi1) * 0.25f;
    }
};

template <> struct QTraits<GGML_TYPE_IQ3_XXS> {
    static constexpr int qk = 256, qi = 16, vdr = 2, bs = sizeof(block_iq3_xxs);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq3_xxs* b = (const block_iq3_xxs*)vbq + kbx;
        const int2 q3p = get_int2_b2(b->qs, iqs);
        const uint8_t* q3 = (const uint8_t*)&q3p;
        const uint32_t aux32 = (uint32_t)get_int_b2(b->qs, 16 + iqs / 2);
        const BlockQ8_1* bq8i = bq8_1 + iqs / 2;

        int sumi = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int g_l_raw = (int)__ldg(&iq3xxs_grid[q3[l0 + 0]]);
            const int g_h_raw = (int)__ldg(&iq3xxs_grid[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns((uint8_t)((aux32 >> (7 * l0 / 2)) & 0x7F));
            const int s0 = __vcmpne4(signs & 0x08040201U, 0);
            const int s1 = __vcmpne4(signs & 0x80402010U, 0);
            const int gl = __vsub4(g_l_raw ^ s0, s0);
            const int gh = __vsub4(g_h_raw ^ s1, s1);
            sumi = __dp4a(gl, get_int_b4(bq8i->qs, l0 + 0), sumi);
            sumi = __dp4a(gh, get_int_b4(bq8i->qs, l0 + 1), sumi);
        }
        const int ls = (int)(aux32 >> 28);
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * ((float)ls + 0.5f) * 0.5f * (float)sumi;
    }
};

template <> struct QTraits<GGML_TYPE_IQ3_S> {
    static constexpr int qk = 256, qi = 16, vdr = 2, bs = sizeof(block_iq3_s);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq3_s* b = (const block_iq3_s*)vbq + kbx;
        const int2 q3p = get_int2_b2(b->qs, iqs);
        const uint8_t* q3 = (const uint8_t*)&q3p;
        const int qh = b->qh[iqs / 2];
        const int sg_p = get_int_b2(b->signs, iqs / 2);
        const uint8_t* sg = (const uint8_t*)&sg_p;
        const BlockQ8_1* bq8i = bq8_1 + iqs / 2;

        int sumi = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int g_l_raw = (int)__ldg(&iq3s_grid[q3[l0 + 0] | ((qh << (8 - l0)) & 0x100)]);
            const int g_h_raw = (int)__ldg(&iq3s_grid[q3[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const uint32_t sb = sg[l0 / 2];
            const int s0 = __vcmpne4(((sb & 0x03U) << 7) | ((sb & 0x0CU) << 21), 0);
            const int s1 = __vcmpne4(((sb & 0x30U) << 3) | ((sb & 0xC0U) << 17), 0);
            const int gl = __vsub4(g_l_raw ^ s0, s0);
            const int gh = __vsub4(g_h_raw ^ s1, s1);
            sumi = __dp4a(gl, get_int_b4(bq8i->qs, l0 + 0), sumi);
            sumi = __dp4a(gh, get_int_b4(bq8i->qs, l0 + 1), sumi);
        }
        sumi *= 1 + 2 * ((b->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * (float)sumi;
    }
};

template <> struct QTraits<GGML_TYPE_IQ4_XS> {
    static constexpr int qk = 256, qi = 32, vdr = 4, bs = sizeof(block_iq4_xs);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq4_xs* b = (const block_iq4_xs*)vbq + kbx;
        const BlockQ8_1* bq8i = bq8_1 + iqs / 4;
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int aux_q4 = get_int_b4(b->qs, iqs + j);
            const int2 v = get_int_from_table_16(aux_q4, c_iq4nl);
            sumi = __dp4a(v.x, get_int_b4(bq8i->qs, j + 0), sumi);
            sumi = __dp4a(v.y, get_int_b4(bq8i->qs, j + 4), sumi);
        }
        const int ls = ((b->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((b->scales_h >> (iqs / 2)) & 0x03) << 4);
        const float d = __half2float(__ushort_as_half(b->d)) * __low2float(*(const half2*)&bq8i->ds);
        return d * (float)((ls - 32) * sumi);
    }
    template <int B>
    static __device__ __forceinline__ void vec_dot_batch(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_base, int x_stride_blks, int kbx, int iqs, float acc[B]) {
        const block_iq4_xs* b = (const block_iq4_xs*)vbq + kbx;
        int2 v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int aux_q4 = __ldg((const int*)b->qs + iqs + j);
            v[j] = get_int_from_table_16(aux_q4, c_iq4nl);
        }
        const int ls = ((__ldg(&b->scales_l[iqs / 8]) >> (iqs & 0x04)) & 0x0F) |
                       (((__ldg(&b->scales_h) >> (iqs / 2)) & 0x03) << 4);
        const float dw = __half2float(__ushort_as_half(__ldg(&b->d)));
        const int bq_off = iqs / 4;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const BlockQ8_1* bq8i = bq8_base + t * x_stride_blks + bq_off;
            int sumi = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = __dp4a(v[j].x, get_int_b4(bq8i->qs, j + 0), sumi);
                sumi = __dp4a(v[j].y, get_int_b4(bq8i->qs, j + 4), sumi);
            }
            const float d = dw * __low2float(*(const half2*)&bq8i->ds);
            const float val = d * (float)((ls - 32) * sumi);
            acc[t] = __fadd_rn(acc[t], val);
        }
    }
};

template <> struct QTraits<GGML_TYPE_IQ1_M> {
    static constexpr int qk = 256, qi = 8, vdr = 1, bs = sizeof(block_iq1_m);
    static __device__ __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1, int kbx, int iqs) {
        const block_iq1_m* b = (const block_iq1_m*)vbq + kbx;
        const int qs_p = get_int_b2(b->qs, iqs);
        const uint8_t* qs = (const uint8_t*)&qs_p;
        const BlockQ8_1* bq8i = bq8_1 + iqs;

        int sumi[2] = {0, 0};
        float sumf[2] = {0.f, 0.f};
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int qhl = b->qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
            const uint64_t g64 = __ldg(&iq1s_grid[qs[l0 / 2] | ((qhl & 0x07) << 8)]);
            const int u0 = get_int_b4(bq8i->qs, l0 + 0);
            const int u1 = get_int_b4(bq8i->qs, l0 + 1);
            sumi[l0 / 4] = __dp4a((int)g64, u0, sumi[l0 / 4]);
            sumi[l0 / 4] = __dp4a((int)(g64 >> 32), u1, sumi[l0 / 4]);
            const float delta = (qhl & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA;
            const int sumy = __dp4a(0x01010101, u0, __dp4a(0x01010101, u1, 0));
            sumf[l0 / 4] += delta * (float)sumy;
        }

        const uint16_t* sc = (const uint16_t*)b->scales;
        const uint16_t su16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        const float d = __half2float(__ushort_as_half(su16)) * __low2float(*(const half2*)&bq8i->ds);
        const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
        const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
        const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
        return d * (((float)sumi[0] + sumf[0]) * (float)sc0 + ((float)sumi[1] + sumf[1]) * (float)sc1);
    }
};

// ==================== Warp-Parallel Quantized GEMV ====================

// N_WARPS warps cooperate on ROWS_PER_WARP rows? Specifically:
// - When ROWS_PER_CTA == 4 (large out): 4 warps/CTA, warp w handles row0 + w (1 warp/row).
// - When ROWS_PER_CTA == 1 (small out): 4 warps/CTA all collaborate on 1 row, block-reduced in SMEM.
template <GgmlType T, int N_WARPS, int ROWS_PER_CTA, bool USE_SHMEM>
__global__ void k_gemv_q8(const void* __restrict__ w, const BlockQ8_1* __restrict__ x_q8,
                          float* __restrict__ y, int64_t out, int64_t in) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;

    const int n_w_blks = (int)(in / qk);

    extern __shared__ BlockQ8_1 sh_x[];
    if constexpr (USE_SHMEM) {
        const int n_q8_blks = (int)(in / 32);
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int* x_i32 = (const int*)x_q8;
        int* sh_i32 = (int*)sh_x;
        const int total_i32 = n_q8_blks * (sizeof(BlockQ8_1) / 4);
        for (int i = tid_flat; i < total_i32; i += n_threads) {
            sh_i32[i] = x_i32[i];
        }
        __syncthreads();
    }
    const BlockQ8_1* x_src = USE_SHMEM ? sh_x : x_q8;

    const uint8_t* w8 = (const uint8_t*)w;
    const int row_bytes = n_w_blks * QTraits<T>::bs;

    if constexpr (ROWS_PER_CTA > 1) {
        constexpr int blks_per_warp_iter = 32 / lanes_per_blk;
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const uint8_t* wrow = w8 + row * (int64_t)row_bytes;
        const int lane = threadIdx.x;
        const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);
        float acc = 0.f;
        for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
            acc = __fadd_rn(acc, QTraits<T>::vec_dot(wrow, x_src + kbx * (qk / 32), kbx, iqs));
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) y[row] = acc;
    } else {
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const uint8_t* wrow = w8 + row * (int64_t)row_bytes;
        const int tid = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int iqs = QTraits<T>::vdr * (tid % lanes_per_blk);
        const int blks_per_cta_iter = n_threads / lanes_per_blk;
        float acc = 0.f;
        for (int kbx = tid / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_cta_iter) {
            acc = __fadd_rn(acc, QTraits<T>::vec_dot(wrow, x_src + kbx * (qk / 32), kbx, iqs));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sh_red[N_WARPS];
        if (threadIdx.x == 0) sh_red[threadIdx.y] = acc;
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            float total = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i];
            y[row] = total;
        }
    }
}

// ==================== F32 & BF16 Vectorized GEMVs (Zero SMEM via L1 __ldg) ====================

template <int N_WARPS, int ROWS_PER_CTA>
__global__ void k_gemv_f32(const float* __restrict__ w, const float* __restrict__ x,
                           float* __restrict__ y, int64_t out, int64_t in) {
    const int in4 = (int)(in / 4);
    const float4* x4 = (const float4*)x;

    if constexpr (ROWS_PER_CTA > 1) {
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const float4* w4 = (const float4*)(w + row * in);
        float acc = 0.f;
        for (int i = threadIdx.x; i < in4; i += 32) {
            float4 wv = __ldg(w4 + i);
            float4 xv = __ldg(x4 + i);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        if (threadIdx.x == 0) y[row] = acc;
    } else {
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const float4* w4 = (const float4*)(w + row * in);
        float acc = 0.f;
        for (int i = tid_flat; i < in4; i += n_threads) {
            float4 wv = __ldg(w4 + i);
            float4 xv = __ldg(x4 + i);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sh_red[N_WARPS];
        if (threadIdx.x == 0) sh_red[threadIdx.y] = acc;
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            float total = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i];
            y[row] = total;
        }
    }
}

template <int N_WARPS, int ROWS_PER_CTA>
__global__ void k_gemv_bf16(const uint16_t* __restrict__ w, const float* __restrict__ x,
                            float* __restrict__ y, int64_t out, int64_t in) {
    const int in8 = (int)(in / 8);
    const float4* x4 = (const float4*)x;

    auto dot8 = [&](const uint4& wv, const float4& a, const float4& b) -> float {
        const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
        float2 p0 = __bfloat1622float2(bf[0]);
        float2 p1 = __bfloat1622float2(bf[1]);
        float2 p2 = __bfloat1622float2(bf[2]);
        float2 p3 = __bfloat1622float2(bf[3]);
        return p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
               p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
    };

    if constexpr (ROWS_PER_CTA > 1) {
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const uint4* w8 = (const uint4*)(w + row * in);
        float acc = 0.f;
        for (int i = threadIdx.x; i < in8; i += 32) {
            acc += dot8(__ldg(w8 + i), __ldg(x4 + 2 * i), __ldg(x4 + 2 * i + 1));
        }
        acc = warp_reduce_sum(acc);
        if (threadIdx.x == 0) y[row] = acc;
    } else {
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const uint4* w8 = (const uint4*)(w + row * in);
        float acc = 0.f;
        for (int i = tid_flat; i < in8; i += n_threads) {
            acc += dot8(__ldg(w8 + i), __ldg(x4 + 2 * i), __ldg(x4 + 2 * i + 1));
        }
        acc = warp_reduce_sum(acc);
        __shared__ float sh_red[N_WARPS];
        if (threadIdx.x == 0) sh_red[threadIdx.y] = acc;
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            float total = 0.f;
            #pragma unroll
            for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i];
            y[row] = total;
        }
    }
}

template <GgmlType T>
static void launch_gemv_q8(const void* w, const BlockQ8_1* x_q8, float* y, int64_t out, int64_t in, cudaStream_t s) {
    dim3 block(32, 4);
    if (out < 512) {
        k_gemv_q8<T, 4, 1, false><<<(unsigned)out, block, 0, s>>>(w, x_q8, y, out, in);
    } else if (out >= 16384 && in < 4096) {
        size_t shmem = (size_t)(in / 32) * sizeof(BlockQ8_1);
        dim3 grid((unsigned)((out + 3) / 4));
        k_gemv_q8<T, 4, 4, true><<<grid, block, shmem, s>>>(w, x_q8, y, out, in);
    } else {
        dim3 grid((unsigned)((out + 3) / 4));
        k_gemv_q8<T, 4, 4, false><<<grid, block, 0, s>>>(w, x_q8, y, out, in);
    }
}

void gemv_cuda(const void* w, GgmlType wt, const float* x_f32, const BlockQ8_1* x_q8,
               float* y, int64_t out, int64_t in, cudaStream_t s) {
    if (wt == GGML_TYPE_F32) {
        dim3 block(32, 4);
        if (out < 512) k_gemv_f32<4, 1><<<(unsigned)out, block, 0, s>>>((const float*)w, x_f32, y, out, in);
        else k_gemv_f32<4, 4><<<(unsigned)((out + 3) / 4), block, 0, s>>>((const float*)w, x_f32, y, out, in);
        return;
    }
    if (wt == GGML_TYPE_BF16) {
        dim3 block(32, 4);
        if (out < 512) k_gemv_bf16<4, 1><<<(unsigned)out, block, 0, s>>>((const uint16_t*)w, x_f32, y, out, in);
        else k_gemv_bf16<4, 4><<<(unsigned)((out + 3) / 4), block, 0, s>>>((const uint16_t*)w, x_f32, y, out, in);
        return;
    }
    switch (wt) {
    case GGML_TYPE_Q8_0:    launch_gemv_q8<GGML_TYPE_Q8_0>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q4_K:    launch_gemv_q8<GGML_TYPE_Q4_K>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q5_K:    launch_gemv_q8<GGML_TYPE_Q5_K>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q6_K:    launch_gemv_q8<GGML_TYPE_Q6_K>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ2_XXS: launch_gemv_q8<GGML_TYPE_IQ2_XXS>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ2_XS:  launch_gemv_q8<GGML_TYPE_IQ2_XS>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ2_S:   launch_gemv_q8<GGML_TYPE_IQ2_S>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ3_XXS: launch_gemv_q8<GGML_TYPE_IQ3_XXS>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ3_S:   launch_gemv_q8<GGML_TYPE_IQ3_S>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ4_XS:  launch_gemv_q8<GGML_TYPE_IQ4_XS>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ1_M:   launch_gemv_q8<GGML_TYPE_IQ1_M>(w, x_q8, y, out, in, s); break;
    default: fprintf(stderr, "gemv_cuda: unsupported type %d\n", (int)wt); break;
    }
}

// ==================== Weight-Reusing Batched GEMM (B = 2, 3, 4) ====================

template <GgmlType T, int N_WARPS, int ROWS_PER_CTA, bool USE_SHMEM, int B>
__global__ void k_gemm_q8_batch(const void* __restrict__ w, const BlockQ8_1* __restrict__ x_q8,
                                float* __restrict__ y, int64_t out, int64_t in) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;
    const int n_w_blks = (int)(in / qk);
    const int n_q8_blks = (int)(in / 32);

    extern __shared__ BlockQ8_1 sh_x[];
    if constexpr (USE_SHMEM) {
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int* x_i32 = (const int*)x_q8;
        int* sh_i32 = (int*)sh_x;
        const int total_i32 = B * n_q8_blks * (sizeof(BlockQ8_1) / 4);
        for (int i = tid_flat; i < total_i32; i += n_threads) {
            sh_i32[i] = x_i32[i];
        }
        __syncthreads();
    }
    const BlockQ8_1* x_src = USE_SHMEM ? sh_x : x_q8;
    const uint8_t* w8 = (const uint8_t*)w;
    const int row_bytes = n_w_blks * QTraits<T>::bs;

    if constexpr (ROWS_PER_CTA > 1) {
        constexpr int blks_per_warp_iter = 32 / lanes_per_blk;
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const uint8_t* wrow = w8 + row * (int64_t)row_bytes;
        const int lane = threadIdx.x;
        const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);
        float acc[B] = {};
        for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
            QTraits<T>::template vec_dot_batch<B>(wrow, x_src + kbx * (qk / 32), n_q8_blks, kbx, iqs, acc);
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (lane == 0) y[(int64_t)t * out + row] = acc[t];
        }
    } else {
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const uint8_t* wrow = w8 + row * (int64_t)row_bytes;
        const int tid = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int iqs = QTraits<T>::vdr * (tid % lanes_per_blk);
        const int blks_per_cta_iter = n_threads / lanes_per_blk;
        float acc[B] = {};
        for (int kbx = tid / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_cta_iter) {
            QTraits<T>::template vec_dot_batch<B>(wrow, x_src + kbx * (qk / 32), n_q8_blks, kbx, iqs, acc);
        }
        __shared__ float sh_red[N_WARPS][B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) sh_red[threadIdx.y][t] = acc[t];
        }
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float total = 0.f;
                #pragma unroll
                for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i][t];
                y[(int64_t)t * out + row] = total;
            }
        }
    }
}

template <int N_WARPS, int ROWS_PER_CTA, int B>
__global__ void k_gemm_f32_batch(const float* __restrict__ w, const float* __restrict__ x,
                                 float* __restrict__ y, int64_t out, int64_t in) {
    const int in4 = (int)(in / 4);
    const float4* x4 = (const float4*)x;
    if constexpr (ROWS_PER_CTA > 1) {
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const float4* w4 = (const float4*)(w + row * in);
        float acc[B] = {};
        for (int i = threadIdx.x; i < in4; i += 32) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float4 xv = __ldg(x4 + (int64_t)t * in4 + i);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) y[(int64_t)t * out + row] = acc[t];
        }
    } else {
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const float4* w4 = (const float4*)(w + row * in);
        float acc[B] = {};
        for (int i = tid_flat; i < in4; i += n_threads) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float4 xv = __ldg(x4 + (int64_t)t * in4 + i);
                acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        __shared__ float sh_red[N_WARPS][B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) sh_red[threadIdx.y][t] = acc[t];
        }
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float total = 0.f;
                #pragma unroll
                for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i][t];
                y[(int64_t)t * out + row] = total;
            }
        }
    }
}

template <int N_WARPS, int ROWS_PER_CTA, int B>
__global__ void k_gemm_bf16_batch(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                  float* __restrict__ y, int64_t out, int64_t in) {
    const int in8 = (int)(in / 8);
    const int in4 = (int)(in / 4);
    const float4* x4 = (const float4*)x;

    auto dot8 = [&](const float2& p0, const float2& p1, const float2& p2, const float2& p3,
                    const float4& a, const float4& b) -> float {
        return p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
               p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
    };

    if constexpr (ROWS_PER_CTA > 1) {
        const int64_t row = (int64_t)blockIdx.x * N_WARPS + threadIdx.y;
        if (row >= out) return;
        const uint4* w8 = (const uint4*)(w + row * in);
        float acc[B] = {};
        for (int i = threadIdx.x; i < in8; i += 32) {
            uint4 wv = __ldg(w8 + i);
            const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
            float2 p0 = __bfloat1622float2(bf[0]);
            float2 p1 = __bfloat1622float2(bf[1]);
            float2 p2 = __bfloat1622float2(bf[2]);
            float2 p3 = __bfloat1622float2(bf[3]);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* xt = x4 + (int64_t)t * in4;
                acc[t] += dot8(p0, p1, p2, p3, __ldg(xt + 2 * i), __ldg(xt + 2 * i + 1));
            }
        }
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) y[(int64_t)t * out + row] = acc[t];
        }
    } else {
        const int tid_flat = threadIdx.y * 32 + threadIdx.x;
        const int n_threads = N_WARPS * 32;
        const int64_t row = blockIdx.x;
        if (row >= out) return;
        const uint4* w8 = (const uint4*)(w + row * in);
        float acc[B] = {};
        for (int i = tid_flat; i < in8; i += n_threads) {
            uint4 wv = __ldg(w8 + i);
            const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
            float2 p0 = __bfloat1622float2(bf[0]);
            float2 p1 = __bfloat1622float2(bf[1]);
            float2 p2 = __bfloat1622float2(bf[2]);
            float2 p3 = __bfloat1622float2(bf[3]);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                const float4* xt = x4 + (int64_t)t * in4;
                acc[t] += dot8(p0, p1, p2, p3, __ldg(xt + 2 * i), __ldg(xt + 2 * i + 1));
            }
        }
        __shared__ float sh_red[N_WARPS][B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            acc[t] = warp_reduce_sum(acc[t]);
            if (threadIdx.x == 0) sh_red[threadIdx.y][t] = acc[t];
        }
        __syncthreads();
        if (threadIdx.y == 0 && threadIdx.x == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float total = 0.f;
                #pragma unroll
                for (int w_i = 0; w_i < N_WARPS; ++w_i) total += sh_red[w_i][t];
                y[(int64_t)t * out + row] = total;
            }
        }
    }
}

template <GgmlType T, int B>
static void launch_gemm_q8_b(const void* w, const BlockQ8_1* x_q8, float* y, int64_t out, int64_t in, cudaStream_t s) {
    dim3 block(32, 4);
    if (out < 512) {
        k_gemm_q8_batch<T, 4, 1, false, B><<<(unsigned)out, block, 0, s>>>(w, x_q8, y, out, in);
    } else if (out >= 16384 && in < 4096) {
        size_t shmem = (size_t)B * (size_t)(in / 32) * sizeof(BlockQ8_1);
        dim3 grid((unsigned)((out + 3) / 4));
        k_gemm_q8_batch<T, 4, 4, true, B><<<grid, block, shmem, s>>>(w, x_q8, y, out, in);
    } else {
        dim3 grid((unsigned)((out + 3) / 4));
        k_gemm_q8_batch<T, 4, 4, false, B><<<grid, block, 0, s>>>(w, x_q8, y, out, in);
    }
}

template <int B>
static void dispatch_gemm_batch_b(const void* w, GgmlType wt, const float* x_f32, const BlockQ8_1* x_q8,
                                  float* y, int64_t out, int64_t in, cudaStream_t s) {
    if (wt == GGML_TYPE_F32) {
        dim3 block(32, 4);
        if (out < 512) k_gemm_f32_batch<4, 1, B><<<(unsigned)out, block, 0, s>>>((const float*)w, x_f32, y, out, in);
        else k_gemm_f32_batch<4, 4, B><<<(unsigned)((out + 3) / 4), block, 0, s>>>((const float*)w, x_f32, y, out, in);
        return;
    }
    if (wt == GGML_TYPE_BF16) {
        dim3 block(32, 4);
        if (out < 512) k_gemm_bf16_batch<4, 1, B><<<(unsigned)out, block, 0, s>>>((const uint16_t*)w, x_f32, y, out, in);
        else k_gemm_bf16_batch<4, 4, B><<<(unsigned)((out + 3) / 4), block, 0, s>>>((const uint16_t*)w, x_f32, y, out, in);
        return;
    }
    switch (wt) {
    case GGML_TYPE_Q8_0:   launch_gemm_q8_b<GGML_TYPE_Q8_0, B>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q4_K:   launch_gemm_q8_b<GGML_TYPE_Q4_K, B>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q5_K:   launch_gemm_q8_b<GGML_TYPE_Q5_K, B>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_Q6_K:   launch_gemm_q8_b<GGML_TYPE_Q6_K, B>(w, x_q8, y, out, in, s); break;
    case GGML_TYPE_IQ4_XS: launch_gemm_q8_b<GGML_TYPE_IQ4_XS, B>(w, x_q8, y, out, in, s); break;
    default:
        for (int t = 0; t < B; ++t) {
            gemv_cuda(w, wt, x_f32 ? (x_f32 + (int64_t)t * in) : nullptr,
                      x_q8 ? (x_q8 + (int64_t)t * (in / 32)) : nullptr,
                      y + (int64_t)t * out, out, in, s);
        }
        break;
    }
}

void gemm_batch_cuda(const void* w, GgmlType wt, const float* x_f32, const BlockQ8_1* x_q8,
                     float* y, int64_t out, int64_t in, int B, cudaStream_t s) {
    if (B <= 1) {
        gemv_cuda(w, wt, x_f32, x_q8, y, out, in, s);
        return;
    }
    if (B == 2)      dispatch_gemm_batch_b<2>(w, wt, x_f32, x_q8, y, out, in, s);
    else if (B == 3) dispatch_gemm_batch_b<3>(w, wt, x_f32, x_q8, y, out, in, s);
    else if (B == 4) dispatch_gemm_batch_b<4>(w, wt, x_f32, x_q8, y, out, in, s);
    else {
        for (int t = 0; t < B; ++t) {
            gemv_cuda(w, wt, x_f32 ? (x_f32 + (int64_t)t * in) : nullptr,
                      x_q8 ? (x_q8 + (int64_t)t * (in / 32)) : nullptr,
                      y + (int64_t)t * out, out, in, s);
        }
    }
}

// ==================== Hyper-Connection Kernels ====================

__global__ void k_broadcast_hc(const float* __restrict__ x, float* __restrict__ hc, int64_t hc_count, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hc_count * n) hc[i] = x[i % n];
}

void broadcast_hc_cuda(const float* x, float* hc, int64_t hc_count, int64_t n, cudaStream_t s) {
    k_broadcast_hc<<<(hc_count * n + 255) / 256, 256, 0, s>>>(x, hc, hc_count, n);
}

__global__ void k_broadcast_hc_batch(const float* __restrict__ x, float* __restrict__ hc,
                                     int64_t hc_count, int64_t n, int B) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t hc_dim = hc_count * n;
    if (i >= (int64_t)B * hc_dim) return;
    int64_t b = i / hc_dim;
    int64_t rem = i - b * hc_dim;
    hc[i] = x[b * n + (rem % n)];
}

void broadcast_hc_batch_cuda(const float* x, float* hc, int64_t hc_count, int64_t n, int B, cudaStream_t s) {
    if (B <= 1) {
        broadcast_hc_cuda(x, hc, hc_count, n, s);
        return;
    }
    int64_t total = (int64_t)B * hc_count * n;
    k_broadcast_hc_batch<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(x, hc, hc_count, n, B);
}

// Grouped RMSNorm (hc blocks, 512 threads/block = 16 warps)
// Optional fused post-add: when block_out != nullptr, updates x += block_out * inj_w[g] in-place first.
// Register-caches hidden==2048 values (4 floats/thread) so global d_hc is read only ONCE.
__global__ void k_hc_norm_q8(float* __restrict__ x,
                             const float* __restrict__ block_out,
                             const float* __restrict__ inj_w,
                             const float* __restrict__ w_norm,
                             float* __restrict__ normed,
                             BlockQ8_1* __restrict__ normed_q8,
                             int64_t hidden, float eps) {
    int64_t g = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int warp = tid >> 5;   // 0..15
    int lane = tid & 31;

    float* xg = x + g * hidden;
    const float* wg = w_norm + g * hidden;
    float* yg = normed + g * hidden;
    BlockQ8_1* yg_q8 = normed_q8 + g * (hidden / 32);
    const float inj = (block_out != nullptr) ? inj_w[g] : 0.f;

    __shared__ float sh_warp[16];

    if (hidden == 2048) {
        float vals[4];
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = (k * 16 + warp) * 32 + lane;
            float v = xg[idx];
            if (block_out != nullptr) {
                v += __ldg(&block_out[idx]) * inj;
                xg[idx] = v;
            }
            vals[k] = v;
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float sum_sq = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int b = k * 16 + warp;
            int idx = b * 32 + lane;
            float val = vals[k] * inv * __ldg(&wg[idx]);
            yg[idx] = val;
            quantize_warp_q8_1(val, yg_q8 + b, lane);
        }
    } else {
        float acc = 0.f;
        for (int64_t i = tid; i < hidden; i += 512) {
            float v = xg[i];
            if (block_out != nullptr) {
                v += block_out[i] * inj;
                xg[i] = v;
            }
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float sum_sq = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(sum_sq / (float)hidden + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];

        int64_t n_blk = hidden / 32;
        for (int64_t b = warp; b < n_blk; b += 16) {
            int64_t idx = b * 32 + lane;
            float val = xg[idx] * inv * wg[idx];
            yg[idx] = val;
            quantize_warp_q8_1(val, yg_q8 + b, lane);
        }
    }
}

// Fused HC down_inject GEMV (Q8_0, zero SMEM, 8 warps) + epilogue (/hc, SiLU on [0..low), 2*sigmoid on [low..low+hc))
__global__ void k_hc_down_inject_act_q80(const void* __restrict__ w,
                                         const BlockQ8_1* __restrict__ x_q8,
                                         float* __restrict__ out_down,
                                         float* __restrict__ out_inj,
                                         int64_t out_rows, int64_t in,
                                         int64_t low, int64_t hc, bool has_inject) {
    const int64_t row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255 (8 warps)
    const int n_w_blks = (int)(in / 32);
    const int row_bytes = n_w_blks * (int)sizeof(block_q8_0);
    const uint8_t* wrow = (const uint8_t*)w + row * (int64_t)row_bytes;

    const int iqs = 2 * (tid & 3);
    float acc = 0.f;
    if (n_w_blks == 256) {
        const int base = tid >> 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int kbx = base + k * 64;
            acc = __fadd_rn(acc, QTraits<GGML_TYPE_Q8_0>::vec_dot(wrow, x_q8 + kbx, kbx, iqs));
        }
    } else {
        for (int kbx = tid >> 2; kbx < n_w_blks; kbx += 64) {
            acc = __fadd_rn(acc, QTraits<GGML_TYPE_Q8_0>::vec_dot(wrow, x_q8 + kbx, kbx, iqs));
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sh_red[8];
    if (threadIdx.x == 0) sh_red[threadIdx.y] = acc;
    __syncthreads();
    if (threadIdx.y == 0) {
        const float inv_hc = 1.0f / (float)hc;
        float total = warp_reduce_sum((threadIdx.x < 8) ? sh_red[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) {
            float v = total * inv_hc;
            if (row < low) {
                out_down[row] = v / (1.0f + expf(-v));
            } else if (has_inject) {
                out_inj[row - low] = 2.0f / (1.0f + expf(-v));
            }
        }
    }
}

// Fused HC down GEMV (BF16, zero SMEM, 8 warps) + epilogue (/hc, SiLU)
__global__ void k_hc_down_inject_act_bf16(const uint16_t* __restrict__ w,
                                          const float* __restrict__ x_f32,
                                          float* __restrict__ out_down,
                                          float* __restrict__ out_inj,
                                          int64_t out_rows, int64_t in,
                                          int64_t low, int64_t hc, bool has_inject) {
    const int64_t row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255
    const int in8 = (int)(in / 8);
    const uint4* w8 = (const uint4*)(w + row * in);
    const float4* x4 = (const float4*)x_f32;

    float acc = 0.f;
    for (int i = tid; i < in8; i += 256) {
        uint4 wv = __ldg(w8 + i);
        const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
        float4 a = __ldg(x4 + 2 * i);
        float4 b = __ldg(x4 + 2 * i + 1);
        float2 p0 = __bfloat1622float2(bf[0]);
        float2 p1 = __bfloat1622float2(bf[1]);
        float2 p2 = __bfloat1622float2(bf[2]);
        float2 p3 = __bfloat1622float2(bf[3]);
        acc += p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
               p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sh_red[8];
    if (threadIdx.x == 0) sh_red[threadIdx.y] = acc;
    __syncthreads();
    if (threadIdx.y == 0) {
        const float inv_hc = 1.0f / (float)hc;
        float total = warp_reduce_sum((threadIdx.x < 8) ? sh_red[threadIdx.x] : 0.f);
        if (threadIdx.x == 0) {
            float v = total * inv_hc;
            if (row < low) {
                out_down[row] = v / (1.0f + expf(-v));
            } else if (has_inject) {
                out_inj[row - low] = 2.0f / (1.0f + expf(-v));
            }
        }
    }
}

__global__ void k_hc_down_act_f32(float* __restrict__ down_raw, float* __restrict__ inj_w,
                                  int64_t low, int64_t hc, bool has_inject) {
    int tid = threadIdx.x;
    float inv_hc = 1.0f / (float)hc;
    for (int64_t i = tid; i < low; i += 256) {
        float v = down_raw[i] * inv_hc;
        down_raw[i] = v / (1.0f + expf(-v));
    }
    if (has_inject && tid < hc) {
        float v = down_raw[low + tid] * inv_hc;
        inj_w[tid] = 2.0f / (1.0f + expf(-v));
    }
}

// Upgraded hc_up + sigmoid + mean(4 streams) -> writes d_x (FP32) AND d_x_q8 (Q8_1)
// Grid: hidden/32 = 64 CTAs, Block: (32, 32) = 1024 threads (32 warps/CTA, 1 feature/warp)
// Warps 0..7 quantize FP32 d_hc_down directly into sh_lo in SMEM; warps compute 4-stream coalesced ILP!
__global__ void k_hc_up_combine_pre_q8_q80(const void* __restrict__ w_up,
                                           const float* __restrict__ d_hc_down,
                                           const float* __restrict__ normed,
                                           float* __restrict__ d_x,
                                           BlockQ8_1* __restrict__ d_x_q8,
                                           int64_t hc, int64_t hidden, int64_t low) {
    __shared__ BlockQ8_1 sh_lo[16];
    __shared__ float sh_out[32];

    const int warp = threadIdx.y; // 0..31
    const int lane = threadIdx.x; // 0..31
    const int n_w_blks = (int)(low / 32);

    if (warp < n_w_blks) {
        float v = d_hc_down[warp * 32 + lane];
        quantize_warp_q8_1(v, sh_lo + warp, lane);
    }
    __syncthreads();

    const int64_t d_base = (int64_t)blockIdx.x * 32;
    const int64_t d = d_base + warp;
    const int row_bytes = n_w_blks * (int)sizeof(block_q8_0);
    const uint8_t* w8 = (const uint8_t*)w_up;
    const float inv_hc = 1.0f / (float)hc;

    if (d < hidden) {
        if (n_w_blks == 8 && hc == 4) {
            const int kbx = lane >> 2;      // 0..7 (coalesced 4 lanes/block across 8 blocks = 272B)
            const int iqs = 2 * (lane & 3); // 0, 2, 4, 6
            const BlockQ8_1* xblk = sh_lo + kbx;
            const int u0 = get_int_b4(xblk->qs, iqs + 0);
            const int u1 = get_int_b4(xblk->qs, iqs + 1);
            const float d8 = __low2float(*(const half2*)&xblk->ds);

            const int64_t stream_stride = hidden * (int64_t)row_bytes;
            const uint8_t* w0 = w8 + d * (int64_t)row_bytes;
            const block_q8_0* b0 = (const block_q8_0*)(w0 + 0 * stream_stride) + kbx;
            const block_q8_0* b1 = (const block_q8_0*)(w0 + 1 * stream_stride) + kbx;
            const block_q8_0* b2 = (const block_q8_0*)(w0 + 2 * stream_stride) + kbx;
            const block_q8_0* b3 = (const block_q8_0*)(w0 + 3 * stream_stride) + kbx;

            const int2 q0 = get_int2_b2(b0->qs, iqs);
            const int2 q1 = get_int2_b2(b1->qs, iqs);
            const int2 q2 = get_int2_b2(b2->qs, iqs);
            const int2 q3 = get_int2_b2(b3->qs, iqs);

            const uint16_t d0 = __ldg(&b0->d);
            const uint16_t d1 = __ldg(&b1->d);
            const uint16_t d2 = __ldg(&b2->d);
            const uint16_t d3 = __ldg(&b3->d);

            float g0 = __half2float(__ushort_as_half(d0)) * d8 * (float)__dp4a(q0.y, u1, __dp4a(q0.x, u0, 0));
            float g1 = __half2float(__ushort_as_half(d1)) * d8 * (float)__dp4a(q1.y, u1, __dp4a(q1.x, u0, 0));
            float g2 = __half2float(__ushort_as_half(d2)) * d8 * (float)__dp4a(q2.y, u1, __dp4a(q2.x, u0, 0));
            float g3 = __half2float(__ushort_as_half(d3)) * d8 * (float)__dp4a(q3.y, u1, __dp4a(q3.x, u0, 0));

            g0 = warp_reduce_sum(g0);
            g1 = warp_reduce_sum(g1);
            g2 = warp_reduce_sum(g2);
            g3 = warp_reduce_sum(g3);

            if (lane == 0) {
                float sum_c = (1.0f / (1.0f + expf(-g0))) * __ldg(&normed[0 * hidden + d]) +
                              (1.0f / (1.0f + expf(-g1))) * __ldg(&normed[1 * hidden + d]) +
                              (1.0f / (1.0f + expf(-g2))) * __ldg(&normed[2 * hidden + d]) +
                              (1.0f / (1.0f + expf(-g3))) * __ldg(&normed[3 * hidden + d]);
                sh_out[warp] = sum_c * inv_hc;
            }
        } else {
            const int lanes_per_blk = 4;
            const int iqs = 2 * (lane % lanes_per_blk);
            float sum_c = 0.f;
            for (int c = 0; c < (int)hc; ++c) {
                const uint8_t* wrow = w8 + (c * hidden + d) * (int64_t)row_bytes;
                float g = 0.f;
                for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += 8) {
                    g = __fadd_rn(g, QTraits<GGML_TYPE_Q8_0>::vec_dot(wrow, sh_lo + kbx, kbx, iqs));
                }
                g = warp_reduce_sum(g);
                if (lane == 0) sum_c += (1.0f / (1.0f + expf(-g))) * __ldg(&normed[c * hidden + d]);
            }
            if (lane == 0) sh_out[warp] = sum_c * inv_hc;
        }
    }
    __syncthreads();
    if (warp == 0 && (d_base + lane) < hidden) {
        float val = sh_out[lane];
        d_x[d_base + lane] = val;
        quantize_warp_q8_1(val, d_x_q8 + blockIdx.x, lane);
    }
}

__global__ void k_hc_up_combine_pre_bf16(const uint16_t* __restrict__ w_up,
                                          const float* __restrict__ lo,
                                          const float* __restrict__ normed,
                                          float* __restrict__ d_x,
                                          BlockQ8_1* __restrict__ d_x_q8,
                                          int64_t hc, int64_t hidden, int64_t low) {
    extern __shared__ float sh_lo_f[];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    for (int i = tid; i < (int)low; i += 1024) sh_lo_f[i] = lo[i];
    __syncthreads();

    const int64_t d_base = (int64_t)blockIdx.x * 32;
    const int warp = threadIdx.y; // 0..31
    const int lane = threadIdx.x;
    const int64_t d = d_base + warp;
    __shared__ float sh_out[32];
    const float inv_hc = 1.0f / (float)hc;
    const int low8 = (int)(low / 8);

    if (d < hidden) {
        float sum_c = 0.f;
        const float4* x4 = (const float4*)sh_lo_f;
        for (int c = 0; c < (int)hc; ++c) {
            const uint4* w8 = (const uint4*)(w_up + (c * hidden + d) * low);
            float g = 0.f;
            for (int i = lane; i < low8; i += 32) {
                uint4 wv = __ldg(w8 + i);
                const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
                float4 a = x4[2 * i], b = x4[2 * i + 1];
                float2 p0 = __bfloat1622float2(bf[0]);
                float2 p1 = __bfloat1622float2(bf[1]);
                float2 p2 = __bfloat1622float2(bf[2]);
                float2 p3 = __bfloat1622float2(bf[3]);
                g += p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
                     p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
            }
            g = warp_reduce_sum(g);
            if (lane == 0) sum_c += (1.0f / (1.0f + expf(-g))) * __ldg(&normed[c * hidden + d]);
        }
        if (lane == 0) sh_out[warp] = sum_c * inv_hc;
    }
    __syncthreads();
    if (warp == 0 && (d_base + lane) < hidden) {
        float val = sh_out[lane];
        d_x[d_base + lane] = val;
        quantize_warp_q8_1(val, d_x_q8 + blockIdx.x, lane);
    }
}

// Q4_K hc_up + sigmoid + mean(4 streams) -> writes d_x + d_x_q8 (used by blk.40 MTP)
__global__ void k_hc_up_combine_pre_q8_q4k(const void* __restrict__ w_up,
                                           const float* __restrict__ d_hc_down,
                                           const float* __restrict__ normed,
                                           float* __restrict__ d_x,
                                           BlockQ8_1* __restrict__ d_x_q8,
                                           int64_t hc, int64_t hidden, int64_t low) {
    __shared__ BlockQ8_1 sh_lo[16];
    __shared__ float sh_out[32];

    const int warp = threadIdx.y; // 0..31
    const int lane = threadIdx.x; // 0..31
    const int n_q8 = (int)(low / 32);

    if (warp < n_q8) {
        float v = d_hc_down[warp * 32 + lane];
        quantize_warp_q8_1(v, sh_lo + warp, lane);
    }
    __syncthreads();

    const int64_t d_base = (int64_t)blockIdx.x * 32;
    const int64_t d = d_base + warp;
    const int n_w_blks = (int)(low / 256);
    const int row_bytes = n_w_blks * (int)sizeof(block_q4_K);
    const uint8_t* w8 = (const uint8_t*)w_up;
    const float inv_hc = 1.0f / (float)hc;
    const int iqs = 2 * (lane & 15);

    if (d < hidden) {
        float sum_c = 0.f;
        for (int c = 0; c < (int)hc; ++c) {
            const uint8_t* wrow = w8 + (c * hidden + d) * (int64_t)row_bytes;
            float g = 0.f;
            for (int kbx = lane >> 4; kbx < n_w_blks; kbx += 2) {
                g += QTraits<GGML_TYPE_Q4_K>::vec_dot(wrow, sh_lo + kbx * 8, kbx, iqs);
            }
            g = warp_reduce_sum(g);
            if (lane == 0) sum_c += (1.0f / (1.0f + expf(-g))) * __ldg(&normed[c * hidden + d]);
        }
        if (lane == 0) sh_out[warp] = sum_c * inv_hc;
    }
    __syncthreads();
    if (warp == 0 && (d_base + lane) < hidden) {
        float val = sh_out[lane];
        d_x[d_base + lane] = val;
        quantize_warp_q8_1(val, d_x_q8 + blockIdx.x, lane);
    }
}

void hc_pre_cuda(float* d_hc, const float* w_norm,
                 const void* w_down_inject, GgmlType di_t,
                 const void* w_up, GgmlType up_t,
                 float* d_hc_normed, BlockQ8_1* d_hc_normed_q8,
                 float* d_hc_down, BlockQ8_1* d_hc_down_q8,
                 float* d_hc_inj_w,
                 float* d_x, BlockQ8_1* d_x_q8,
                 int64_t hc, int64_t hidden, int64_t low_rank,
                 bool has_inject, float eps, cudaStream_t s,
                 const float* post_block_out) {
    (void)d_hc_down_q8;
    int64_t n = hc * hidden;
    int64_t out_rows = has_inject ? (low_rank + hc) : low_rank;
    k_hc_norm_q8<<<(unsigned)hc, 512, 0, s>>>(
        d_hc, post_block_out, d_hc_inj_w, w_norm, d_hc_normed, d_hc_normed_q8, hidden, eps);

    if (di_t == GGML_TYPE_Q8_0) {
        dim3 block_d(32, 8);
        k_hc_down_inject_act_q80<<<(unsigned)out_rows, block_d, 0, s>>>(
            w_down_inject, d_hc_normed_q8, d_hc_down, d_hc_inj_w, out_rows, n, low_rank, hc, has_inject);
    } else if (di_t == GGML_TYPE_BF16) {
        dim3 block_d(32, 8);
        k_hc_down_inject_act_bf16<<<(unsigned)out_rows, block_d, 0, s>>>(
            (const uint16_t*)w_down_inject, d_hc_normed, d_hc_down, d_hc_inj_w, out_rows, n, low_rank, hc, has_inject);
    } else {
        gemv_cuda(w_down_inject, di_t, d_hc_normed, d_hc_normed_q8, d_hc_down, out_rows, n, s);
        k_hc_down_act_f32<<<1, 256, 0, s>>>(d_hc_down, d_hc_inj_w, low_rank, hc, has_inject);
    }

    if (up_t == GGML_TYPE_Q8_0) {
        dim3 block(32, 32);
        k_hc_up_combine_pre_q8_q80<<<(unsigned)((hidden + 31) / 32), block, 0, s>>>(
            w_up, d_hc_down, d_hc_normed, d_x, d_x_q8, hc, hidden, low_rank);
    } else if (up_t == GGML_TYPE_Q4_K) {
        dim3 block(32, 32);
        k_hc_up_combine_pre_q8_q4k<<<(unsigned)((hidden + 31) / 32), block, 0, s>>>(
            w_up, d_hc_down, d_hc_normed, d_x, d_x_q8, hc, hidden, low_rank);
    } else if (up_t == GGML_TYPE_BF16) {
        dim3 block(32, 32);
        k_hc_up_combine_pre_bf16<<<(unsigned)((hidden + 31) / 32), block, (size_t)low_rank * sizeof(float), s>>>(
            (const uint16_t*)w_up, d_hc_down, d_hc_normed, d_x, d_x_q8, hc, hidden, low_rank);
    } else {
        fprintf(stderr, "hc_pre_cuda: unsupported up_t=%d\n", (int)up_t);
    }
}

__global__ void k_hc_post(float* __restrict__ d_hc, const float* __restrict__ block_out,
                          const float* __restrict__ inj_w, int64_t hc, int64_t hidden) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float b = block_out[i];
    for (int64_t c = 0; c < hc; ++c) {
        d_hc[c * hidden + i] += b * inj_w[c];
    }
}

void hc_post_cuda(float* d_hc, const float* block_out, const float* d_hc_inj_w,
                  int64_t hc, int64_t hidden, cudaStream_t s) {
    k_hc_post<<<(unsigned)((hidden + 255) / 256), 256, 0, s>>>(d_hc, block_out, d_hc_inj_w, hc, hidden);
}

// Batched HC Norm (grid: hc, B) with optional fused post-add per token
__global__ void k_hc_norm_q8_batch(float* __restrict__ x,
                                   const float* __restrict__ block_out,
                                   const float* __restrict__ inj_w,
                                   const float* __restrict__ w_norm,
                                   float* __restrict__ normed,
                                   BlockQ8_1* __restrict__ normed_q8,
                                   int64_t hc, int64_t hidden, float eps) {
    const int64_t g = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;

    const int64_t hc_dim = hc * hidden;
    float* xg = x + b * hc_dim + g * hidden;
    const float* wg = w_norm + g * hidden;
    float* yg = normed + b * hc_dim + g * hidden;
    BlockQ8_1* yg_q8 = normed_q8 + (b * hc + g) * (hidden / 32);
    const float* pbo = (block_out != nullptr) ? (block_out + b * hidden) : nullptr;
    const float inj = (pbo != nullptr) ? inj_w[b * hc + g] : 0.f;

    __shared__ float sh_warp[16];
    if (hidden == 2048) {
        float vals[4];
        float acc = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = (k * 16 + warp) * 32 + lane;
            float v = xg[idx];
            if (pbo != nullptr) {
                v += __ldg(&pbo[idx]) * inj;
                xg[idx] = v;
            }
            vals[k] = v;
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float sum_sq = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int bk = k * 16 + warp;
            int idx = bk * 32 + lane;
            float val = vals[k] * inv * __ldg(&wg[idx]);
            yg[idx] = val;
            quantize_warp_q8_1(val, yg_q8 + bk, lane);
        }
    } else {
        float acc = 0.f;
        for (int64_t i = tid; i < hidden; i += 512) {
            float v = xg[i];
            if (pbo != nullptr) {
                v += pbo[i] * inj;
                xg[i] = v;
            }
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float sum_sq = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(sum_sq / (float)hidden + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        int64_t n_blk = hidden / 32;
        for (int64_t bk = warp; bk < n_blk; bk += 16) {
            int64_t idx = bk * 32 + lane;
            float val = xg[idx] * inv * wg[idx];
            yg[idx] = val;
            quantize_warp_q8_1(val, yg_q8 + bk, lane);
        }
    }
}

template <int B>
__global__ void k_hc_down_inject_act_q80_batch(const void* __restrict__ w,
                                               const BlockQ8_1* __restrict__ x_q8,
                                               float* __restrict__ out_down,
                                               float* __restrict__ out_inj,
                                               int64_t out_rows, int64_t in,
                                               int64_t low, int64_t hc, bool has_inject) {
    const int64_t row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255
    const int n_w_blks = (int)(in / 32);
    const int row_bytes = n_w_blks * (int)sizeof(block_q8_0);
    const uint8_t* wrow = (const uint8_t*)w + row * (int64_t)row_bytes;
    const int iqs = 2 * (tid & 3);

    float acc[B] = {};
    if (n_w_blks == 256) {
        const int base = tid >> 2;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int kbx = base + k * 64;
            QTraits<GGML_TYPE_Q8_0>::template vec_dot_batch<B>(wrow, x_q8 + kbx, n_w_blks, kbx, iqs, acc);
        }
    } else {
        for (int kbx = tid >> 2; kbx < n_w_blks; kbx += 64) {
            QTraits<GGML_TYPE_Q8_0>::template vec_dot_batch<B>(wrow, x_q8 + kbx, n_w_blks, kbx, iqs, acc);
        }
    }
    __shared__ float sh_red[8][B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (threadIdx.x == 0) sh_red[threadIdx.y][t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        const float inv_hc = 1.0f / (float)hc;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float total = warp_reduce_sum((threadIdx.x < 8) ? sh_red[threadIdx.x][t] : 0.f);
            if (threadIdx.x == 0) {
                float v = total * inv_hc;
                if (row < low) {
                    out_down[(int64_t)t * low + row] = v / (1.0f + expf(-v));
                } else if (has_inject) {
                    out_inj[(int64_t)t * hc + (row - low)] = 2.0f / (1.0f + expf(-v));
                }
            }
        }
    }
}

template <int B>
__global__ void k_hc_down_inject_act_bf16_batch(const uint16_t* __restrict__ w,
                                                const float* __restrict__ x_f32,
                                                float* __restrict__ out_down,
                                                float* __restrict__ out_inj,
                                                int64_t out_rows, int64_t in,
                                                int64_t low, int64_t hc, bool has_inject) {
    const int64_t row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.y * 32 + threadIdx.x; // 0..255
    const int in8 = (int)(in / 8);
    const int in4 = (int)(in / 4);
    const uint4* w8 = (const uint4*)(w + row * in);
    const float4* x4 = (const float4*)x_f32;

    float acc[B] = {};
    for (int i = tid; i < in8; i += 256) {
        uint4 wv = __ldg(w8 + i);
        const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
        float2 p0 = __bfloat1622float2(bf[0]);
        float2 p1 = __bfloat1622float2(bf[1]);
        float2 p2 = __bfloat1622float2(bf[2]);
        float2 p3 = __bfloat1622float2(bf[3]);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4* xt = x4 + (int64_t)t * in4;
            float4 a = __ldg(xt + 2 * i);
            float4 b = __ldg(xt + 2 * i + 1);
            acc[t] += p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
                      p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
        }
    }
    __shared__ float sh_red[8][B];
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (threadIdx.x == 0) sh_red[threadIdx.y][t] = acc[t];
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        const float inv_hc = 1.0f / (float)hc;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            float total = warp_reduce_sum((threadIdx.x < 8) ? sh_red[threadIdx.x][t] : 0.f);
            if (threadIdx.x == 0) {
                float v = total * inv_hc;
                if (row < low) {
                    out_down[(int64_t)t * low + row] = v / (1.0f + expf(-v));
                } else if (has_inject) {
                    out_inj[(int64_t)t * hc + (row - low)] = 2.0f / (1.0f + expf(-v));
                }
            }
        }
    }
}

__global__ void k_hc_down_act_f32_batch(float* __restrict__ down_raw, float* __restrict__ inj_w,
                                        int64_t low, int64_t hc, bool has_inject, int B) {
    // Handles general fallback safely in-place (low <= 256)
    const int tid = threadIdx.x;
    const int64_t out_rows = has_inject ? (low + hc) : low;
    const float inv_hc = 1.0f / (float)hc;
    __shared__ float sh_buf[4][264];
    for (int b = 0; b < B; ++b) {
        for (int idx = tid; idx < (int)out_rows && idx < 264; idx += 256) {
            sh_buf[b][idx] = down_raw[(int64_t)b * out_rows + idx] * inv_hc;
        }
    }
    __syncthreads();
    for (int b = 0; b < B; ++b) {
        if (tid < low) {
            float v = sh_buf[b][tid];
            down_raw[(int64_t)b * low + tid] = v / (1.0f + expf(-v));
        }
        if (has_inject && tid < hc) {
            float v = sh_buf[b][low + tid];
            inj_w[(int64_t)b * hc + tid] = 2.0f / (1.0f + expf(-v));
        }
    }
}

template <int B>
__global__ void __launch_bounds__(1024, 1)
k_hc_up_combine_pre_q8_q80_batch(const void* __restrict__ w_up,
                                                  const float* __restrict__ d_hc_down,
                                                  const float* __restrict__ normed,
                                                  float* __restrict__ d_x,
                                                  BlockQ8_1* __restrict__ d_x_q8,
                                                  int64_t hc, int64_t hidden, int64_t low) {
    __shared__ BlockQ8_1 sh_lo[B * 16];
    __shared__ float sh_out[B][32];

    const int warp = threadIdx.y; // 0..31
    const int lane = threadIdx.x; // 0..31
    const int n_w_blks = (int)(low / 32);
    const int total_blks = B * n_w_blks;

    for (int w = warp; w < total_blks; w += 32) {
        int t = w / n_w_blks;
        int kb = w % n_w_blks;
        float v = d_hc_down[(int64_t)t * low + kb * 32 + lane];
        quantize_warp_q8_1(v, sh_lo + w, lane);
    }
    __syncthreads();

    const int64_t d_base = (int64_t)blockIdx.x * 32;
    const int64_t d = d_base + warp;
    const int row_bytes = n_w_blks * (int)sizeof(block_q8_0);
    const uint8_t* w8 = (const uint8_t*)w_up;
    const float inv_hc = 1.0f / (float)hc;
    const int64_t hc_dim = hc * hidden;

    if (d < hidden) {
        if (n_w_blks == 8 && hc == 4) {
            const int kbx = lane >> 2;      // 0..7
            const int iqs = 2 * (lane & 3); // 0, 2, 4, 6
            const int64_t stream_stride = hidden * (int64_t)row_bytes;
            const uint8_t* w0 = w8 + d * (int64_t)row_bytes;
            const block_q8_0* b0 = (const block_q8_0*)(w0 + 0 * stream_stride) + kbx;
            const block_q8_0* b1 = (const block_q8_0*)(w0 + 1 * stream_stride) + kbx;
            const block_q8_0* b2 = (const block_q8_0*)(w0 + 2 * stream_stride) + kbx;
            const block_q8_0* b3 = (const block_q8_0*)(w0 + 3 * stream_stride) + kbx;

            const int2 q0 = get_int2_b2(b0->qs, iqs);
            const int2 q1 = get_int2_b2(b1->qs, iqs);
            const int2 q2 = get_int2_b2(b2->qs, iqs);
            const int2 q3 = get_int2_b2(b3->qs, iqs);

            const float wd0 = __half2float(__ushort_as_half(__ldg(&b0->d)));
            const float wd1 = __half2float(__ushort_as_half(__ldg(&b1->d)));
            const float wd2 = __half2float(__ushort_as_half(__ldg(&b2->d)));
            const float wd3 = __half2float(__ushort_as_half(__ldg(&b3->d)));

            #pragma unroll 1
            for (int t = 0; t < B; ++t) {
                const BlockQ8_1* xblk = sh_lo + t * 8 + kbx;
                const int u0 = get_int_b4(xblk->qs, iqs + 0);
                const int u1 = get_int_b4(xblk->qs, iqs + 1);
                const float d8 = __low2float(*(const half2*)&xblk->ds);

                float g0 = wd0 * d8 * (float)__dp4a(q0.y, u1, __dp4a(q0.x, u0, 0));
                float g1 = wd1 * d8 * (float)__dp4a(q1.y, u1, __dp4a(q1.x, u0, 0));
                float g2 = wd2 * d8 * (float)__dp4a(q2.y, u1, __dp4a(q2.x, u0, 0));
                float g3 = wd3 * d8 * (float)__dp4a(q3.y, u1, __dp4a(q3.x, u0, 0));

                g0 = warp_reduce_sum(g0);
                g1 = warp_reduce_sum(g1);
                g2 = warp_reduce_sum(g2);
                g3 = warp_reduce_sum(g3);

                if (lane == 0) {
                    const float* nt = normed + (int64_t)t * hc_dim + d;
                    float sum_c = (1.0f / (1.0f + expf(-g0))) * __ldg(nt + 0 * hidden) +
                                  (1.0f / (1.0f + expf(-g1))) * __ldg(nt + 1 * hidden) +
                                  (1.0f / (1.0f + expf(-g2))) * __ldg(nt + 2 * hidden) +
                                  (1.0f / (1.0f + expf(-g3))) * __ldg(nt + 3 * hidden);
                    sh_out[t][warp] = sum_c * inv_hc;
                }
            }
        } else {
            const int lanes_per_blk = 4;
            const int iqs = 2 * (lane % lanes_per_blk);
            float sum_c[B] = {};
            for (int c = 0; c < (int)hc; ++c) {
                const uint8_t* wrow = w8 + (c * hidden + d) * (int64_t)row_bytes;
                float g[B] = {};
                for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += 8) {
                    QTraits<GGML_TYPE_Q8_0>::template vec_dot_batch<B>(wrow, sh_lo + kbx, n_w_blks, kbx, iqs, g);
                }
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    g[t] = warp_reduce_sum(g[t]);
                    if (lane == 0) sum_c[t] += (1.0f / (1.0f + expf(-g[t]))) * __ldg(&normed[(int64_t)t * hc_dim + c * hidden + d]);
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < B; ++t) sh_out[t][warp] = sum_c[t] * inv_hc;
            }
        }
    }
    __syncthreads();
    if (warp < B && (d_base + lane) < hidden) {
        float val = sh_out[warp][lane];
        d_x[(int64_t)warp * hidden + d_base + lane] = val;
        quantize_warp_q8_1(val, d_x_q8 + (int64_t)warp * (hidden / 32) + blockIdx.x, lane);
    }
}

template <int B>
__global__ void __launch_bounds__(1024, 1)
k_hc_up_combine_pre_bf16_batch(const uint16_t* __restrict__ w_up,
                                                 const float* __restrict__ lo,
                                                 const float* __restrict__ normed,
                                                 float* __restrict__ d_x,
                                                 BlockQ8_1* __restrict__ d_x_q8,
                                                 int64_t hc, int64_t hidden, int64_t low) {
    extern __shared__ float sh_lo_f[];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int total_lo = B * (int)low;
    for (int i = tid; i < total_lo; i += 1024) sh_lo_f[i] = lo[i];
    __syncthreads();

    const int64_t d_base = (int64_t)blockIdx.x * 32;
    const int warp = threadIdx.y; // 0..31
    const int lane = threadIdx.x;
    const int64_t d = d_base + warp;
    __shared__ float sh_out[B][32];
    const float inv_hc = 1.0f / (float)hc;
    const int low8 = (int)(low / 8);
    const int low4 = (int)(low / 4);
    const int64_t hc_dim = hc * hidden;

    if (d < hidden) {
        float sum_c[B] = {};
        const float4* x4 = (const float4*)sh_lo_f;
        for (int c = 0; c < (int)hc; ++c) {
            const uint4* w8 = (const uint4*)(w_up + (c * hidden + d) * low);
            float g[B] = {};
            for (int i = lane; i < low8; i += 32) {
                uint4 wv = __ldg(w8 + i);
                const __nv_bfloat162* bf = (const __nv_bfloat162*)&wv;
                float2 p0 = __bfloat1622float2(bf[0]);
                float2 p1 = __bfloat1622float2(bf[1]);
                float2 p2 = __bfloat1622float2(bf[2]);
                float2 p3 = __bfloat1622float2(bf[3]);
                #pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4* xt = x4 + t * low4;
                    float4 a = xt[2 * i], b = xt[2 * i + 1];
                    g[t] += p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w +
                            p2.x * b.x + p2.y * b.y + p3.x * b.z + p3.y * b.w;
                }
            }
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                g[t] = warp_reduce_sum(g[t]);
                if (lane == 0) sum_c[t] += (1.0f / (1.0f + expf(-g[t]))) * __ldg(&normed[(int64_t)t * hc_dim + c * hidden + d]);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) sh_out[t][warp] = sum_c[t] * inv_hc;
        }
    }
    __syncthreads();
    if (warp < B && (d_base + lane) < hidden) {
        float val = sh_out[warp][lane];
        d_x[(int64_t)warp * hidden + d_base + lane] = val;
        quantize_warp_q8_1(val, d_x_q8 + (int64_t)warp * (hidden / 32) + blockIdx.x, lane);
    }
}

template <int B>
static void dispatch_hc_pre_batch_b(float* d_hc, const float* w_norm,
                                    const void* w_down_inject, GgmlType di_t,
                                    const void* w_up, GgmlType up_t,
                                    float* d_hc_normed, BlockQ8_1* d_hc_normed_q8,
                                    float* d_hc_down, BlockQ8_1* d_hc_down_q8,
                                    float* d_hc_inj_w,
                                    float* d_x, BlockQ8_1* d_x_q8,
                                    int64_t hc, int64_t hidden, int64_t low_rank,
                                    bool has_inject, float eps, cudaStream_t s,
                                    const float* post_block_out) {
    (void)d_hc_down_q8;
    int64_t n = hc * hidden;
    int64_t out_rows = has_inject ? (low_rank + hc) : low_rank;
    k_hc_norm_q8_batch<<<dim3((unsigned)hc, (unsigned)B), 512, 0, s>>>(
        d_hc, post_block_out, d_hc_inj_w, w_norm, d_hc_normed, d_hc_normed_q8, hc, hidden, eps);

    if (di_t == GGML_TYPE_Q8_0) {
        dim3 block_d(32, 8);
        k_hc_down_inject_act_q80_batch<B><<<(unsigned)out_rows, block_d, 0, s>>>(
            w_down_inject, d_hc_normed_q8, d_hc_down, d_hc_inj_w, out_rows, n, low_rank, hc, has_inject);
    } else if (di_t == GGML_TYPE_BF16) {
        dim3 block_d(32, 8);
        k_hc_down_inject_act_bf16_batch<B><<<(unsigned)out_rows, block_d, 0, s>>>(
            (const uint16_t*)w_down_inject, d_hc_normed, d_hc_down, d_hc_inj_w, out_rows, n, low_rank, hc, has_inject);
    } else {
        gemm_batch_cuda(w_down_inject, di_t, d_hc_normed, d_hc_normed_q8, d_hc_down, out_rows, n, B, s);
        k_hc_down_act_f32_batch<<<1, 256, 0, s>>>(d_hc_down, d_hc_inj_w, low_rank, hc, has_inject, B);
    }

    if (up_t == GGML_TYPE_Q8_0) {
        dim3 block(32, 32);
        k_hc_up_combine_pre_q8_q80_batch<B><<<(unsigned)((hidden + 31) / 32), block, 0, s>>>(
            w_up, d_hc_down, d_hc_normed, d_x, d_x_q8, hc, hidden, low_rank);
    } else if (up_t == GGML_TYPE_BF16) {
        dim3 block(32, 32);
        k_hc_up_combine_pre_bf16_batch<B><<<(unsigned)((hidden + 31) / 32), block, (size_t)B * (size_t)low_rank * sizeof(float), s>>>(
            (const uint16_t*)w_up, d_hc_down, d_hc_normed, d_x, d_x_q8, hc, hidden, low_rank);
    } else {
        for (int t = 0; t < B; ++t) {
            if (up_t == GGML_TYPE_Q4_K) {
                dim3 block(32, 32);
                k_hc_up_combine_pre_q8_q4k<<<(unsigned)((hidden + 31) / 32), block, 0, s>>>(
                    w_up, d_hc_down + (int64_t)t * low_rank, d_hc_normed + (int64_t)t * n,
                    d_x + (int64_t)t * hidden, d_x_q8 + (int64_t)t * (hidden / 32), hc, hidden, low_rank);
            } else {
                fprintf(stderr, "hc_pre_batch_cuda: unsupported up_t=%d\n", (int)up_t);
            }
        }
    }
}

void hc_pre_batch_cuda(float* d_hc, const float* w_norm,
                       const void* w_down_inject, GgmlType di_t,
                       const void* w_up, GgmlType up_t,
                       float* d_hc_normed, BlockQ8_1* d_hc_normed_q8,
                       float* d_hc_down, BlockQ8_1* d_hc_down_q8,
                       float* d_hc_inj_w,
                       float* d_x, BlockQ8_1* d_x_q8,
                       int64_t hc, int64_t hidden, int64_t low_rank,
                       bool has_inject, float eps, int B, cudaStream_t s,
                       const float* post_block_out) {
    if (B <= 1) {
        hc_pre_cuda(d_hc, w_norm, w_down_inject, di_t, w_up, up_t,
                    d_hc_normed, d_hc_normed_q8, d_hc_down, d_hc_down_q8, d_hc_inj_w,
                    d_x, d_x_q8, hc, hidden, low_rank, has_inject, eps, s, post_block_out);
        return;
    }
    if (B == 2)      dispatch_hc_pre_batch_b<2>(d_hc, w_norm, w_down_inject, di_t, w_up, up_t, d_hc_normed, d_hc_normed_q8, d_hc_down, d_hc_down_q8, d_hc_inj_w, d_x, d_x_q8, hc, hidden, low_rank, has_inject, eps, s, post_block_out);
    else if (B == 3) dispatch_hc_pre_batch_b<3>(d_hc, w_norm, w_down_inject, di_t, w_up, up_t, d_hc_normed, d_hc_normed_q8, d_hc_down, d_hc_down_q8, d_hc_inj_w, d_x, d_x_q8, hc, hidden, low_rank, has_inject, eps, s, post_block_out);
    else if (B == 4) dispatch_hc_pre_batch_b<4>(d_hc, w_norm, w_down_inject, di_t, w_up, up_t, d_hc_normed, d_hc_normed_q8, d_hc_down, d_hc_down_q8, d_hc_inj_w, d_x, d_x_q8, hc, hidden, low_rank, has_inject, eps, s, post_block_out);
}

// ==================== MTP blk.40 [e_norm(hidden); h_norm(hc*hidden)] -> Q8_1 ====================

__global__ void k_mtp_eh_norm_concat_q8(const float* __restrict__ d_emb,
                                        const float* __restrict__ d_h,
                                        const float* __restrict__ w_enorm,
                                        const float* __restrict__ w_hnorm,
                                        BlockQ8_1* __restrict__ d_eh_q8,
                                        int64_t hc, int64_t hidden, float eps) {
    const int tid = threadIdx.x; // 0..511
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int n_q8 = (int)(hidden / 32);
    const int eh_stride_q8 = 2 * n_q8;

    __shared__ float sh_warp[16];

    if (blockIdx.x == 0) {
        // RMSNorm over hidden (e_norm), quantize once, replicate into all hc streams [0..n_q8-1]
        float acc = 0.f;
        for (int64_t i = tid; i < hidden; i += 512) {
            float v = __ldg(&d_emb[i]);
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(s / (float)hidden + eps);
        }
        __syncthreads();
        const float inv = sh_warp[0];

        for (int b = warp; b < n_q8; b += 16) {
            int idx = b * 32 + lane;
            float val = __ldg(&d_emb[idx]) * inv * __ldg(&w_enorm[idx]);
            quantize_warp_q8_1(val, d_eh_q8 + b, lane);
        }
        __syncthreads();
        const int* src_i = (const int*)d_eh_q8;
        const int total_i = n_q8 * (int)(sizeof(BlockQ8_1) / 4);
        for (int c = 1; c < (int)hc; ++c) {
            int* dst_i = (int*)(d_eh_q8 + c * eh_stride_q8);
            for (int i = tid; i < total_i; i += 512) dst_i[i] = src_i[i];
        }
    } else {
        // SINGLE RMSNorm over ALL hc * hidden (8192 elements!) -> write second half per stream
        const int64_t total = hc * hidden;
        float acc = 0.f;
        for (int64_t i = tid; i < total; i += 512) {
            float v = __ldg(&d_h[i]);
            acc += v * v;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) sh_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            float s = warp_reduce_sum((lane < 16) ? sh_warp[lane] : 0.f);
            if (lane == 0) sh_warp[0] = rsqrtf(s / (float)total + eps);
        }
        __syncthreads();
        const float inv = sh_warp[0];

        for (int c = 0; c < (int)hc; ++c) {
            for (int b = warp; b < n_q8; b += 16) {
                int64_t idx = (int64_t)c * hidden + b * 32 + lane;
                float val = __ldg(&d_h[idx]) * inv * __ldg(&w_hnorm[idx]);
                quantize_warp_q8_1(val, d_eh_q8 + (int64_t)c * eh_stride_q8 + n_q8 + b, lane);
            }
        }
    }
}

void mtp_eh_proj_cuda(const float* d_emb, const float* d_h,
                      const float* w_enorm, const float* w_hnorm,
                      const void* w_eh_proj, GgmlType eh_t,
                      BlockQ8_1* d_eh_q8, float* d_hc_out,
                      int64_t hc, int64_t hidden, float eps, cudaStream_t s) {
    k_mtp_eh_norm_concat_q8<<<2, 512, 0, s>>>(d_emb, d_h, w_enorm, w_hnorm, d_eh_q8, hc, hidden, eps);
    gemm_batch_cuda(w_eh_proj, eh_t, nullptr, d_eh_q8, d_hc_out, hidden, 2 * hidden, (int)hc, s);
}

// ==================== Full Attention Kernels ====================

__global__ void k_qk_norm_rope_kvstore(const float* __restrict__ qbuf,
                                       const float* __restrict__ kbuf,
                                       const float* __restrict__ vbuf,
                                       const float* __restrict__ q_norm_w,
                                       const float* __restrict__ k_norm_w,
                                       float* __restrict__ d_q,
                                       float* __restrict__ d_gate,
                                       int8_t* const* __restrict__ d_k_pages,
                                       int8_t* const* __restrict__ d_v_pages,
                                       __half* const* __restrict__ d_k_scales,
                                       __half* const* __restrict__ d_v_scales,
                                       const int* __restrict__ d_pos,
                                       int64_t full_i,
                                       int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                       int64_t rope_dim, float rope_base, float eps) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x; // head_dim == 256
    const int pos = *d_pos;

    __shared__ float sh_vec[256];
    __shared__ float sh_warp[8];
    __shared__ float sh_warp_v[8];

    if (blk < n_head) {
        const float* q_src = qbuf + blk * (2 * head_dim);
        const float* g_src = q_src + head_dim;
        float v = q_src[tid];
        float g_val = g_src[tid];
        float acc = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) sh_warp[tid >> 5] = acc;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 8) ? sh_warp[tid] : 0.f;
            s = warp_reduce_sum(s);
            if (tid == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        float qn = v * inv * q_norm_w[tid];
        sh_vec[tid] = qn;
        __syncthreads();

        float q_rot = qn;
        const int half_rot = (int)(rope_dim / 2);
        if (tid < rope_dim) {
            int pair = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / powf(rope_base, (float)(2 * pair) / (float)rope_dim);
            float angle = (float)pos * freq;
            float c, sn;
            sincosf(angle, &sn, &c);
            float x0 = sh_vec[pair];
            float x1 = sh_vec[pair + half_rot];
            q_rot = (tid < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        d_q[blk * head_dim + tid] = q_rot;
        d_gate[blk * head_dim + tid] = g_val;
    } else {
        int kv_h = blk - (int)n_head;
        if (kv_h >= n_head_kv) return;
        const float* k_src = kbuf + kv_h * head_dim;
        const float* v_src = vbuf + kv_h * head_dim;
        float kv = k_src[tid];
        float vv = v_src[tid];
        float acc = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) sh_warp[tid >> 5] = acc;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 8) ? sh_warp[tid] : 0.f;
            s = warp_reduce_sum(s);
            if (tid == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        float kn = kv * inv * k_norm_w[tid];
        sh_vec[tid] = kn;
        __syncthreads();

        float k_rot = kn;
        const int half_rot = (int)(rope_dim / 2);
        if (tid < rope_dim) {
            int pair = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / powf(rope_base, (float)(2 * pair) / (float)rope_dim);
            float angle = (float)pos * freq;
            float c, sn;
            sincosf(angle, &sn, &c);
            float x0 = sh_vec[pair];
            float x1 = sh_vec[pair + half_rot];
            k_rot = (tid < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        // Quantize K and V per head into paged INT8 + FP16 scale
        float ak = warp_reduce_max(fabsf(k_rot));
        float av = warp_reduce_max(fabsf(vv));
        if ((tid & 31) == 0) {
            sh_warp[tid >> 5] = ak;
            sh_warp_v[tid >> 5] = av;
        }
        __syncthreads();
        const int pg = pos >> KV_PAGE_SHIFT;
        const int in_pg = pos & KV_PAGE_MASK;
        const int64_t sc_off = (full_i * n_head_kv + kv_h) * (int64_t)KV_PAGE_TOKENS + in_pg;
        if (tid < 32) {
            float mk = warp_reduce_max((tid < 8) ? sh_warp[tid] : 0.0f);
            float mv = warp_reduce_max((tid < 8) ? sh_warp_v[tid] : 0.0f);
            if (tid == 0) {
                float k_sc_f = (mk > 0.0f) ? fmaxf(mk / 127.0f, 1e-6f) : 1.0f;
                float v_sc_f = (mv > 0.0f) ? fmaxf(mv / 127.0f, 1e-6f) : 1.0f;
                __half k_sc_h = __float2half(k_sc_f);
                __half v_sc_h = __float2half(v_sc_f);
                float hk = __half2float(k_sc_h);
                float hv = __half2float(v_sc_h);
                sh_warp[0]   = (hk > 0.0f) ? (1.0f / hk) : 0.0f;
                sh_warp_v[0] = (hv > 0.0f) ? (1.0f / hv) : 0.0f;
                d_k_scales[pg][sc_off] = k_sc_h;
                d_v_scales[pg][sc_off] = v_sc_h;
            }
        }
        __syncthreads();
        const float inv_k = sh_warp[0];
        const float inv_v = sh_warp_v[0];
        const int8_t k_q = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, k_rot * inv_k)));
        const int8_t v_q = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, vv * inv_v)));
        const int64_t d_off = sc_off * head_dim + tid;
        d_k_pages[pg][d_off] = k_q;
        d_v_pages[pg][d_off] = v_q;
    }
}

void qk_norm_rope_kvstore_cuda(const float* qbuf, const float* kbuf, const float* vbuf,
                               const float* q_norm_w, const float* k_norm_w,
                               float* d_q, float* d_gate,
                               int8_t* const* d_k_pages, int8_t* const* d_v_pages,
                               __half* const* d_k_scales, __half* const* d_v_scales,
                               const int* d_pos, int64_t full_i,
                               int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                               int64_t rope_dim, float rope_base, float eps, cudaStream_t s) {
    k_qk_norm_rope_kvstore<<<(unsigned)(n_head + n_head_kv), (unsigned)head_dim, 0, s>>>(
        qbuf, kbuf, vbuf, q_norm_w, k_norm_w, d_q, d_gate,
        d_k_pages, d_v_pages, d_k_scales, d_v_scales,
        d_pos, full_i, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps);
}

__global__ void k_qk_norm_rope_kvstore_batch(const float* __restrict__ qbuf,
                                             const float* __restrict__ kbuf,
                                             const float* __restrict__ vbuf,
                                             const float* __restrict__ q_norm_w,
                                             const float* __restrict__ k_norm_w,
                                             float* __restrict__ d_q,
                                             float* __restrict__ d_gate,
                                             int8_t* const* __restrict__ d_k_pages,
                                             int8_t* const* __restrict__ d_v_pages,
                                             __half* const* __restrict__ d_k_scales,
                                             __half* const* __restrict__ d_v_scales,
                                             const int* __restrict__ d_pos,
                                             int64_t full_i,
                                             int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                             int64_t rope_dim, float rope_base, float eps) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // head_dim == 256
    const int pos = (*d_pos) + b;

    __shared__ float sh_vec[256];
    __shared__ float sh_warp[8];
    __shared__ float sh_warp_v[8];

    const int64_t qdim = n_head * head_dim;
    const int64_t kvdim = n_head_kv * head_dim;

    if (blk < n_head) {
        const float* q_src = qbuf + b * (qdim * 2) + blk * (2 * head_dim);
        const float* g_src = q_src + head_dim;
        float v = q_src[tid];
        float g_val = g_src[tid];
        float acc = warp_reduce_sum(v * v);
        if ((tid & 31) == 0) sh_warp[tid >> 5] = acc;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 8) ? sh_warp[tid] : 0.f;
            s = warp_reduce_sum(s);
            if (tid == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        float qn = v * inv * q_norm_w[tid];
        sh_vec[tid] = qn;
        __syncthreads();

        float q_rot = qn;
        const int half_rot = (int)(rope_dim / 2);
        if (tid < rope_dim) {
            int pair = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / powf(rope_base, (float)(2 * pair) / (float)rope_dim);
            float angle = (float)pos * freq;
            float c, sn;
            sincosf(angle, &sn, &c);
            float x0 = sh_vec[pair];
            float x1 = sh_vec[pair + half_rot];
            q_rot = (tid < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }
        d_q[b * qdim + blk * head_dim + tid] = q_rot;
        d_gate[b * qdim + blk * head_dim + tid] = g_val;
    } else {
        int kv_h = blk - (int)n_head;
        if (kv_h >= n_head_kv) return;
        const float* k_src = kbuf + b * kvdim + kv_h * head_dim;
        const float* v_src = vbuf + b * kvdim + kv_h * head_dim;
        float kv = k_src[tid];
        float vv = v_src[tid];
        float acc = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) sh_warp[tid >> 5] = acc;
        __syncthreads();
        if (tid < 32) {
            float s = (tid < 8) ? sh_warp[tid] : 0.f;
            s = warp_reduce_sum(s);
            if (tid == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
        }
        __syncthreads();
        float inv = sh_warp[0];
        float kn = kv * inv * k_norm_w[tid];
        sh_vec[tid] = kn;
        __syncthreads();

        float k_rot = kn;
        const int half_rot = (int)(rope_dim / 2);
        if (tid < rope_dim) {
            int pair = (tid < half_rot) ? tid : (tid - half_rot);
            float freq = 1.0f / powf(rope_base, (float)(2 * pair) / (float)rope_dim);
            float angle = (float)pos * freq;
            float c, sn;
            sincosf(angle, &sn, &c);
            float x0 = sh_vec[pair];
            float x1 = sh_vec[pair + half_rot];
            k_rot = (tid < half_rot) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
        }

        float ak = warp_reduce_max(fabsf(k_rot));
        float av = warp_reduce_max(fabsf(vv));
        if ((tid & 31) == 0) {
            sh_warp[tid >> 5] = ak;
            sh_warp_v[tid >> 5] = av;
        }
        __syncthreads();
        const int pg = pos >> KV_PAGE_SHIFT;
        const int in_pg = pos & KV_PAGE_MASK;
        const int64_t sc_off = (full_i * n_head_kv + kv_h) * (int64_t)KV_PAGE_TOKENS + in_pg;
        if (tid < 32) {
            float mk = warp_reduce_max((tid < 8) ? sh_warp[tid] : 0.0f);
            float mv = warp_reduce_max((tid < 8) ? sh_warp_v[tid] : 0.0f);
            if (tid == 0) {
                float k_sc_f = (mk > 0.0f) ? fmaxf(mk / 127.0f, 1e-6f) : 1.0f;
                float v_sc_f = (mv > 0.0f) ? fmaxf(mv / 127.0f, 1e-6f) : 1.0f;
                __half k_sc_h = __float2half(k_sc_f);
                __half v_sc_h = __float2half(v_sc_f);
                float hk = __half2float(k_sc_h);
                float hv = __half2float(v_sc_h);
                sh_warp[0]   = (hk > 0.0f) ? (1.0f / hk) : 0.0f;
                sh_warp_v[0] = (hv > 0.0f) ? (1.0f / hv) : 0.0f;
                d_k_scales[pg][sc_off] = k_sc_h;
                d_v_scales[pg][sc_off] = v_sc_h;
            }
        }
        __syncthreads();
        const float inv_k = sh_warp[0];
        const float inv_v = sh_warp_v[0];
        const int8_t k_q = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, k_rot * inv_k)));
        const int8_t v_q = (int8_t)__float2int_rn(fmaxf(-127.0f, fminf(127.0f, vv * inv_v)));
        const int64_t d_off = sc_off * head_dim + tid;
        d_k_pages[pg][d_off] = k_q;
        d_v_pages[pg][d_off] = v_q;
    }
}

void qk_norm_rope_kvstore_batch_cuda(const float* qbuf, const float* kbuf, const float* vbuf,
                                     const float* q_norm_w, const float* k_norm_w,
                                     float* d_q, float* d_gate,
                                     int8_t* const* d_k_pages, int8_t* const* d_v_pages,
                                     __half* const* d_k_scales, __half* const* d_v_scales,
                                     const int* d_pos, int64_t full_i,
                                     int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                     int64_t rope_dim, float rope_base, float eps, int B, cudaStream_t s) {
    if (B <= 1) {
        qk_norm_rope_kvstore_cuda(qbuf, kbuf, vbuf, q_norm_w, k_norm_w, d_q, d_gate,
                                  d_k_pages, d_v_pages, d_k_scales, d_v_scales,
                                  d_pos, full_i, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps, s);
        return;
    }
    k_qk_norm_rope_kvstore_batch<<<dim3((unsigned)(n_head + n_head_kv), (unsigned)B), (unsigned)head_dim, 0, s>>>(
        qbuf, kbuf, vbuf, q_norm_w, k_norm_w, d_q, d_gate,
        d_k_pages, d_v_pages, d_k_scales, d_v_scales,
        d_pos, full_i, n_head, n_head_kv, head_dim, rope_dim, rope_base, eps);
}

// 2-Stage Split-K Paged INT8 FlashDecoding + Sigmoid Gate + Q8_1 Quantization
// Stage 1 Grid: (n_head, ATTN_SPLITS, B), Block: 256 (8 warps, head_dim = 256, 8 dims/lane)
__global__ void k_attn_splitk_stage1(const float* __restrict__ d_q,
                                     const int8_t* const* __restrict__ d_k_pages,
                                     const int8_t* const* __restrict__ d_v_pages,
                                     const __half* const* __restrict__ d_k_scales,
                                     const __half* const* __restrict__ d_v_scales,
                                     float* __restrict__ d_split_m,
                                     float* __restrict__ d_split_l,
                                     float* __restrict__ d_split_o,
                                     const int* __restrict__ d_pos,
                                     int64_t full_i,
                                     int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                     float scale) {
    const int head = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31

    const int seq_len = (*d_pos) + b + 1;
    const int chunk = (seq_len + ATTN_SPLITS - 1) / ATTN_SPLITS;
    const int t_beg = split * chunk;
    const int t_end = min(seq_len, t_beg + chunk);
    const int64_t split_idx = ((int64_t)b * n_head + head) * ATTN_SPLITS + split;

    if (t_beg >= t_end) {
        if (tid == 0) {
            d_split_m[split_idx] = -1e30f;
            d_split_l[split_idx] = 0.0f;
        }
        return;
    }

    const int kv_group = (int)(n_head / n_head_kv);
    const int kv_h = head / kv_group;
    const int64_t lh_scale_base = (full_i * n_head_kv + kv_h) * (int64_t)KV_PAGE_TOKENS;
    const int64_t qdim = n_head * head_dim;

    const float4* q4 = (const float4*)(d_q + (int64_t)b * qdim + head * head_dim);
    float4 q_lo = q4[lane * 2 + 0];
    float4 q_hi = q4[lane * 2 + 1];

    float m = -1e30f;
    float l = 0.0f;
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int t = t_beg + warp; t < t_end; t += 8) {
        const int pg = t >> KV_PAGE_SHIFT;
        const int in_pg = t & KV_PAGE_MASK;
        const int64_t sc_off = lh_scale_base + in_pg;
        const int64_t d_off = sc_off * head_dim + lane * 8;

        const int2 raw_k = *reinterpret_cast<const int2*>(d_k_pages[pg] + d_off);
        const char4 k0 = *reinterpret_cast<const char4*>(&raw_k.x);
        const char4 k1 = *reinterpret_cast<const char4*>(&raw_k.y);

        float dot = q_lo.x * (float)k0.x + q_lo.y * (float)k0.y + q_lo.z * (float)k0.z + q_lo.w * (float)k0.w +
                    q_hi.x * (float)k1.x + q_hi.y * (float)k1.y + q_hi.z * (float)k1.z + q_hi.w * (float)k1.w;
        float k_sc = __half2float(__ldg(&d_k_scales[pg][sc_off]));
        float score = warp_reduce_sum(dot) * (scale * k_sc);

        float m_new = fmaxf(m, score);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const int2 raw_v = *reinterpret_cast<const int2*>(d_v_pages[pg] + d_off);
        const char4 v0 = *reinterpret_cast<const char4*>(&raw_v.x);
        const char4 v1 = *reinterpret_cast<const char4*>(&raw_v.y);
        float pv = p * __half2float(__ldg(&d_v_scales[pg][sc_off]));
        o[0] = o[0] * alpha + pv * (float)v0.x;
        o[1] = o[1] * alpha + pv * (float)v0.y;
        o[2] = o[2] * alpha + pv * (float)v0.z;
        o[3] = o[3] * alpha + pv * (float)v0.w;
        o[4] = o[4] * alpha + pv * (float)v1.x;
        o[5] = o[5] * alpha + pv * (float)v1.y;
        o[6] = o[6] * alpha + pv * (float)v1.z;
        o[7] = o[7] * alpha + pv * (float)v1.w;
    }

    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];

    if (lane == 0) {
        sh_m[warp] = m;
        sh_l[warp] = l;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) sh_o[warp][lane * 8 + k] = o[k];
    __syncthreads();

    float m_blk = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) m_blk = fmaxf(m_blk, sh_m[w]);
    }
    float l_blk = 0.0f;
    float o_blk = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (sh_l[w] > 0.0f) {
            float ws = expf(sh_m[w] - m_blk);
            l_blk += sh_l[w] * ws;
            o_blk += sh_o[w][tid] * ws;
        }
    }
    if (tid == 0) {
        d_split_m[split_idx] = m_blk;
        d_split_l[split_idx] = l_blk;
    }
    d_split_o[split_idx * head_dim + tid] = o_blk;
}

__global__ void k_attn_splitk_stage2(const float* __restrict__ d_split_m,
                                     const float* __restrict__ d_split_l,
                                     const float* __restrict__ d_split_o,
                                     const float* __restrict__ d_gate,
                                     float* __restrict__ d_out,
                                     BlockQ8_1* __restrict__ d_out_q8,
                                     int64_t n_head, int64_t head_dim) {
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t base_split = ((int64_t)b * n_head + head) * ATTN_SPLITS;
    const int64_t qdim = n_head * head_dim;

    __shared__ float sh_m[ATTN_SPLITS];
    __shared__ float sh_l[ATTN_SPLITS];
    if (tid < ATTN_SPLITS) {
        sh_m[tid] = d_split_m[base_split + tid];
        sh_l[tid] = d_split_l[base_split + tid];
    }
    __syncthreads();

    float m_all = -1e30f;
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        if (sh_l[s] > 0.0f) m_all = fmaxf(m_all, sh_m[s]);
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < ATTN_SPLITS; ++s) {
        if (sh_l[s] > 0.0f) {
            float ws = expf(sh_m[s] - m_all);
            l_all += sh_l[s] * ws;
            acc += d_split_o[(base_split + s) * head_dim + tid] * ws;
        }
    }
    float out_val = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    float g = d_gate[(int64_t)b * qdim + head * head_dim + tid];
    out_val *= 1.0f / (1.0f + expf(-g));

    d_out[(int64_t)b * qdim + head * head_dim + tid] = out_val;
    quantize_warp_q8_1(out_val, d_out_q8 + (int64_t)b * (qdim / 32) + head * 8 + warp, lane);
}

void attn_decode_gqa_gated_q8_cuda(const float* d_q, const float* d_gate,
                                   const int8_t* const* d_k_pages, const int8_t* const* d_v_pages,
                                   const __half* const* d_k_scales, const __half* const* d_v_scales,
                                   float* d_out, BlockQ8_1* d_out_q8,
                                   float* d_split_m, float* d_split_l, float* d_split_o,
                                   const int* d_pos, int64_t full_i,
                                   int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                   float scale, cudaStream_t s) {
    attn_decode_gqa_gated_q8_batch_cuda(d_q, d_gate, d_k_pages, d_v_pages, d_k_scales, d_v_scales,
                                        d_out, d_out_q8, d_split_m, d_split_l, d_split_o,
                                        d_pos, full_i, n_head, n_head_kv, head_dim, scale, 1, s);
}

void attn_decode_gqa_gated_q8_batch_cuda(const float* d_q, const float* d_gate,
                                         const int8_t* const* d_k_pages, const int8_t* const* d_v_pages,
                                         const __half* const* d_k_scales, const __half* const* d_v_scales,
                                         float* d_out, BlockQ8_1* d_out_q8,
                                         float* d_split_m, float* d_split_l, float* d_split_o,
                                         const int* d_pos, int64_t full_i,
                                         int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                         float scale, int B, cudaStream_t s) {
    k_attn_splitk_stage1<<<dim3((unsigned)n_head, (unsigned)ATTN_SPLITS, (unsigned)B), (unsigned)head_dim, 0, s>>>(
        d_q, d_k_pages, d_v_pages, d_k_scales, d_v_scales,
        d_split_m, d_split_l, d_split_o, d_pos, full_i, n_head, n_head_kv, head_dim, scale);
    k_attn_splitk_stage2<<<dim3((unsigned)n_head, (unsigned)B), (unsigned)head_dim, 0, s>>>(
        d_split_m, d_split_l, d_split_o, d_gate, d_out, d_out_q8, n_head, head_dim);
}

// ==================== GatedDeltaNet Linear Attention ====================

// conv_state: [kernel_size - 1, channels] = [3, 8192] coalesced along channels (float4)
// conv_w: [channels, kernel_size] = [8192, 4] F32
__global__ void k_ssm_conv1d_silu(const float* __restrict__ qkv_in,
                                  const float* __restrict__ conv_w,
                                  float* __restrict__ conv_state,
                                  float* __restrict__ qkv_out,
                                  int64_t channels) {
    int64_t ci = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t ch4 = channels / 4;
    if (ci >= ch4) return;

    const float4 s0 = ((const float4*)conv_state)[0 * ch4 + ci];
    const float4 s1 = ((const float4*)conv_state)[1 * ch4 + ci];
    const float4 s2 = ((const float4*)conv_state)[2 * ch4 + ci];
    const float4 cur = ((const float4*)qkv_in)[ci];

    const float4* cw4 = (const float4*)conv_w + ci * 4;
    const float4 w0 = cw4[0];
    const float4 w1 = cw4[1];
    const float4 w2 = cw4[2];
    const float4 w3 = cw4[3];

    float4 v;
    v.x = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + cur.x * w0.w;
    v.y = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + cur.y * w1.w;
    v.z = s0.z * w2.x + s1.z * w2.y + s2.z * w2.z + cur.z * w2.w;
    v.w = s0.w * w3.x + s1.w * w3.y + s2.w * w3.z + cur.w * w3.w;

    ((float4*)conv_state)[0 * ch4 + ci] = s1;
    ((float4*)conv_state)[1 * ch4 + ci] = s2;
    ((float4*)conv_state)[2 * ch4 + ci] = cur;

    v.x = v.x / (1.0f + expf(-v.x));
    v.y = v.y / (1.0f + expf(-v.y));
    v.z = v.z / (1.0f + expf(-v.z));
    v.w = v.w / (1.0f + expf(-v.w));
    ((float4*)qkv_out)[ci] = v;
}

void ssm_conv1d_silu_cuda(const float* qkv_in, const float* conv_w,
                          float* conv_state, float* qkv_out,
                          int64_t channels, int64_t kernel_size, cudaStream_t s) {
    (void)kernel_size;
    int64_t ch4 = channels / 4;
    k_ssm_conv1d_silu<<<(unsigned)((ch4 + 255) / 256), 256, 0, s>>>(qkv_in, conv_w, conv_state, qkv_out, channels);
}

// Ring-buffered sequential B-step conv1d + silu (reads state once from cur_slot, writes (cur_slot+1+b)&3)
__global__ void k_ssm_conv1d_silu_ring_batch(const float* __restrict__ qkv_in,
                                             const float* __restrict__ conv_w,
                                             float* __restrict__ conv_state_base,
                                             int64_t conv_slot_stride,
                                             int64_t lin_offset,
                                             const int* __restrict__ d_ring_slot,
                                             float* __restrict__ qkv_out,
                                             int64_t channels, int64_t qkv_in_stride, int B) {
    int64_t ci = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t ch4 = channels / 4;
    if (ci >= ch4) return;

    const int cur_slot = *d_ring_slot;
    const float4* src_st = (const float4*)(conv_state_base + (int64_t)cur_slot * conv_slot_stride + lin_offset);
    float4 s0 = src_st[0 * ch4 + ci];
    float4 s1 = src_st[1 * ch4 + ci];
    float4 s2 = src_st[2 * ch4 + ci];

    const float4* cw4 = (const float4*)conv_w + ci * 4;
    const float4 w0 = __ldg(cw4 + 0);
    const float4 w1 = __ldg(cw4 + 1);
    const float4 w2 = __ldg(cw4 + 2);
    const float4 w3 = __ldg(cw4 + 3);

    for (int b = 0; b < B; ++b) {
        const float4 cur = ((const float4*)(qkv_in + (int64_t)b * qkv_in_stride))[ci];
        float4 v;
        v.x = s0.x * w0.x + s1.x * w0.y + s2.x * w0.z + cur.x * w0.w;
        v.y = s0.y * w1.x + s1.y * w1.y + s2.y * w1.z + cur.y * w1.w;
        v.z = s0.z * w2.x + s1.z * w2.y + s2.z * w2.z + cur.z * w2.w;
        v.w = s0.w * w3.x + s1.w * w3.y + s2.w * w3.z + cur.w * w3.w;

        v.x = v.x / (1.0f + expf(-v.x));
        v.y = v.y / (1.0f + expf(-v.y));
        v.z = v.z / (1.0f + expf(-v.z));
        v.w = v.w / (1.0f + expf(-v.w));
        ((float4*)(qkv_out + (int64_t)b * channels))[ci] = v;

        s0 = s1;
        s1 = s2;
        s2 = cur;
        int dst_slot = (cur_slot + 1 + b) & 3;
        float4* dst_st = (float4*)(conv_state_base + (int64_t)dst_slot * conv_slot_stride + lin_offset);
        dst_st[0 * ch4 + ci] = s0;
        dst_st[1 * ch4 + ci] = s1;
        dst_st[2 * ch4 + ci] = s2;
    }
}

void ssm_conv1d_silu_ring_batch_cuda(const float* qkv_in, const float* conv_w,
                                     float* conv_state_base, int64_t conv_slot_stride,
                                     int64_t lin_offset, const int* d_ring_slot,
                                     float* qkv_out, int64_t channels, int64_t qkv_in_stride,
                                     int B, cudaStream_t s) {
    int64_t ch4 = channels / 4;
    k_ssm_conv1d_silu_ring_batch<<<(unsigned)((ch4 + 255) / 256), 256, 0, s>>>(
        qkv_in, conv_w, conv_state_base, conv_slot_stride, lin_offset, d_ring_slot,
        qkv_out, channels, qkv_in_stride, B);
}

// Exact match to ggml-cuda/gated_delta_net.cu:
// Grid: (n_v_heads=32, 8), Block: (32, 4) = 128 threads (4 cols/warp * 4 warps = 16 cols/CTA).
// S_v = 128, lanes_per_col = 8, rows_per_lane = 16.
// CRITICAL: kh = vh % n_k_heads (NOT vh / 2!).
__global__ void k_gdn_decode(const float* __restrict__ qkv_conv,
                             const float* __restrict__ ba,
                             const float* __restrict__ ssm_a,
                             const float* __restrict__ dt_bias,
                             float* __restrict__ state,
                             float* __restrict__ out,
                             int64_t n_k_heads, int64_t n_v_heads,
                             int64_t state_size, float eps) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp; // 8
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16

    const int vh = blockIdx.x;
    const int kh = vh % (int)n_k_heads;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.y * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const float* q_t = qkv_conv + kh * S_v;
    const float* k_t = qkv_conv + n_k_heads * S_v + kh * S_v;
    const float* v_t = qkv_conv + 2 * n_k_heads * S_v + vh * S_v;

    // L2 normalize q and k in FP32 across warp (each lane holds 4 elements via float4)
    const float4 q4 = ((const float4*)q_t)[lane];
    const float4 k4 = ((const float4*)k_t)[lane];
    float q_sq = warp_reduce_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
    float k_sq = warp_reduce_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
    const float q_inv = rsqrtf(q_sq + eps) * (1.0f / sqrtf((float)S_v));
    const float k_inv = rsqrtf(k_sq + eps);

    // Store normalized q and k in shared memory so each lane gathers its strided 16 elements cleanly
    __shared__ float sh_q[S_v];
    __shared__ float sh_k[S_v];
    if (threadIdx.y == 0) {
        ((float4*)sh_q)[lane] = make_float4(q4.x * q_inv, q4.y * q_inv, q4.z * q_inv, q4.w * q_inv);
        ((float4*)sh_k)[lane] = make_float4(k4.x * k_inv, k4.y * k_inv, k4.z * k_inv, k4.w * k_inv);
    }
    __syncthreads();

    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        k_reg[r] = sh_k[i];
        q_reg[r] = sh_q[i];
    }

    float* S_col = state + ((int64_t)vh * S_v + col) * S_v;
    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = S_col[r * lanes_per_col + lane_in_col];
    }

    const float beta = 1.0f / (1.0f + expf(-ba[vh]));
    const float alpha_biased = ba[n_v_heads + vh] + dt_bias[vh];
    const float softplus = (alpha_biased > 20.0f) ? alpha_biased : log1pf(expf(alpha_biased));
    const float g_val = expf(softplus * ssm_a[vh]); // ssm_a already stores -exp(A_log)

    float kv_shard = 0.0f;
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) kv_shard += s_shard[r] * k_reg[r];
    float kv_col = warp_reduce_sum_w<lanes_per_col>(kv_shard);

    float delta_col = (v_t[col] - g_val * kv_col) * beta;

    float attn_shard = 0.0f;
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
        attn_shard += s_shard[r] * q_reg[r];
        S_col[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
    float attn_col = warp_reduce_sum_w<lanes_per_col>(attn_shard);
    if (lane_in_col == 0) {
        out[vh * S_v + col] = attn_col;
    }
}

void gdn_decode_cuda(const float* qkv_conv, const float* ba,
                     const float* ssm_a, const float* dt_bias,
                     float* state, float* out,
                     int64_t n_k_heads, int64_t n_v_heads,
                     int64_t state_size, float eps, cudaStream_t s) {
    dim3 block(32, 4);
    dim3 grid((unsigned)n_v_heads, (unsigned)(state_size / 16));
    k_gdn_decode<<<grid, block, 0, s>>>(qkv_conv, ba, ssm_a, dt_bias, state, out,
                                        n_k_heads, n_v_heads, state_size, eps);
}

// Ring-buffered GDN decode over B steps: loads state ONCE into s_shard[16], writes post-b state into slot (cur+1+b)&3
__global__ void k_gdn_decode_ring_batch(const float* __restrict__ qkv_conv,
                                        const float* __restrict__ ba,
                                        const float* __restrict__ ssm_a,
                                        const float* __restrict__ dt_bias,
                                        float* __restrict__ ssm_base,
                                        int64_t ssm_slot_stride,
                                        int64_t lin_offset,
                                        const int* __restrict__ d_ring_slot,
                                        float* __restrict__ out,
                                        int64_t n_k_heads, int64_t n_v_heads,
                                        float eps, int B) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp; // 8
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16

    const int vh = blockIdx.x;
    const int kh = vh % (int)n_k_heads;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.y * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const int cur_slot = *d_ring_slot;
    const int64_t col_off = lin_offset + ((int64_t)vh * S_v + col) * S_v;
    const float* S_src = ssm_base + (int64_t)cur_slot * ssm_slot_stride + col_off;

    float s_shard[rows_per_lane];
    #pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = S_src[r * lanes_per_col + lane_in_col];
    }

    const float ssm_a_v = __ldg(&ssm_a[vh]);
    const float dt_b_v = __ldg(&dt_bias[vh]);
    const int64_t conv_ch = (2 * n_k_heads + n_v_heads) * S_v;
    const int64_t ba_stride = 2 * n_v_heads;
    const int64_t out_stride = n_v_heads * S_v;
    const float inv_sqrt_sv = 1.0f / sqrtf((float)S_v);

    __shared__ float sh_q[S_v];
    __shared__ float sh_k[S_v];

    for (int b = 0; b < B; ++b) {
        if (b > 0) __syncthreads();
        const float* qkv_b = qkv_conv + (int64_t)b * conv_ch;
        const float* q_t = qkv_b + kh * S_v;
        const float* k_t = qkv_b + n_k_heads * S_v + kh * S_v;
        const float* v_t = qkv_b + 2 * n_k_heads * S_v + vh * S_v;
        const float* ba_b = ba + (int64_t)b * ba_stride;

        const float4 q4 = ((const float4*)q_t)[lane];
        const float4 k4 = ((const float4*)k_t)[lane];
        float q_sq = warp_reduce_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        float k_sq = warp_reduce_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
        const float q_inv = rsqrtf(q_sq + eps) * inv_sqrt_sv;
        const float k_inv = rsqrtf(k_sq + eps);

        if (threadIdx.y == 0) {
            ((float4*)sh_q)[lane] = make_float4(q4.x * q_inv, q4.y * q_inv, q4.z * q_inv, q4.w * q_inv);
            ((float4*)sh_k)[lane] = make_float4(k4.x * k_inv, k4.y * k_inv, k4.z * k_inv, k4.w * k_inv);
        }
        __syncthreads();

        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = sh_k[i];
            q_reg[r] = sh_q[i];
        }

        const float beta = 1.0f / (1.0f + expf(-ba_b[vh]));
        const float alpha_biased = ba_b[n_v_heads + vh] + dt_b_v;
        const float softplus = (alpha_biased > 20.0f) ? alpha_biased : log1pf(expf(alpha_biased));
        const float g_val = expf(softplus * ssm_a_v);

        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) kv_shard += s_shard[r] * k_reg[r];
        float kv_col = warp_reduce_sum_w<lanes_per_col>(kv_shard);

        float delta_col = (v_t[col] - g_val * kv_col) * beta;

        const int dst_slot = (cur_slot + 1 + b) & 3;
        float* S_dst = ssm_base + (int64_t)dst_slot * ssm_slot_stride + col_off;
        float attn_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
            attn_shard += s_shard[r] * q_reg[r];
            S_dst[r * lanes_per_col + lane_in_col] = s_shard[r];
        }
        float attn_col = warp_reduce_sum_w<lanes_per_col>(attn_shard);
        if (lane_in_col == 0) {
            out[(int64_t)b * out_stride + vh * S_v + col] = attn_col;
        }
    }
}

void gdn_decode_ring_batch_cuda(const float* qkv_conv, const float* ba,
                                const float* ssm_a, const float* dt_bias,
                                float* ssm_base, int64_t ssm_slot_stride,
                                int64_t lin_offset, const int* d_ring_slot,
                                float* out, int64_t n_k_heads, int64_t n_v_heads,
                                int64_t state_size, float eps, int B, cudaStream_t s) {
    dim3 block(32, 4);
    dim3 grid((unsigned)n_v_heads, (unsigned)(state_size / 16));
    k_gdn_decode_ring_batch<<<grid, block, 0, s>>>(
        qkv_conv, ba, ssm_a, dt_bias, ssm_base, ssm_slot_stride, lin_offset,
        d_ring_slot, out, n_k_heads, n_v_heads, eps, B);
}

// Per v-head RMSNorm(128) * sigmoid(z) -> FP32 + Q8_1
__global__ void k_gdn_norm_gated_q8(const float* __restrict__ gdn_out,
                                    const float* __restrict__ ssm_norm_w,
                                    const float* __restrict__ z,
                                    float* __restrict__ d_out,
                                    BlockQ8_1* __restrict__ d_out_q8,
                                    int64_t head_dim, float eps) {
    const int vh = blockIdx.x;
    const int tid = threadIdx.x; // 0..127 (head_dim == 128)
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t idx = (int64_t)vh * head_dim + tid;

    float v = gdn_out[idx];
    float acc = warp_reduce_sum(v * v);
    __shared__ float sh_warp[4];
    if (lane == 0) sh_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sh_warp[lane] : 0.f;
        s = warp_reduce_sum(s);
        if (lane == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sh_warp[0];
    float normed = v * inv * ssm_norm_w[tid];
    float gated = normed * (1.0f / (1.0f + expf(-z[idx]))); // SIGMOID gate!
    d_out[idx] = gated;
    quantize_warp_q8_1(gated, d_out_q8 + vh * 4 + warp, lane);
}

void gdn_norm_gated_q8_cuda(const float* gdn_out, const float* ssm_norm_w, const float* z,
                            float* d_out, BlockQ8_1* d_out_q8,
                            int64_t n_v_heads, int64_t head_dim, float eps, cudaStream_t s) {
    k_gdn_norm_gated_q8<<<(unsigned)n_v_heads, (unsigned)head_dim, 0, s>>>(
        gdn_out, ssm_norm_w, z, d_out, d_out_q8, head_dim, eps);
}

__global__ void k_gdn_norm_gated_q8_batch(const float* __restrict__ gdn_out,
                                          const float* __restrict__ ssm_norm_w,
                                          const float* __restrict__ qkv_buf,
                                          int64_t qkv_buf_stride, int64_t conv_ch,
                                          float* __restrict__ d_out,
                                          BlockQ8_1* __restrict__ d_out_q8,
                                          int64_t n_v_heads, int64_t head_dim, float eps) {
    const int vh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t gdn_dim = n_v_heads * head_dim;
    const int64_t local_idx = (int64_t)vh * head_dim + tid;
    const int64_t global_idx = (int64_t)b * gdn_dim + local_idx;

    float v = gdn_out[global_idx];
    float acc = warp_reduce_sum(v * v);
    __shared__ float sh_warp[4];
    if (lane == 0) sh_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? sh_warp[lane] : 0.f;
        s = warp_reduce_sum(s);
        if (lane == 0) sh_warp[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = sh_warp[0];
    float normed = v * inv * ssm_norm_w[tid];
    float z_val = qkv_buf[(int64_t)b * qkv_buf_stride + conv_ch + local_idx];
    float gated = normed * (1.0f / (1.0f + expf(-z_val)));
    d_out[global_idx] = gated;
    quantize_warp_q8_1(gated, d_out_q8 + ((int64_t)b * n_v_heads + vh) * 4 + warp, lane);
}

void gdn_norm_gated_q8_batch_cuda(const float* gdn_out, const float* ssm_norm_w,
                                  const float* qkv_buf, int64_t qkv_buf_stride, int64_t conv_ch,
                                  float* d_out, BlockQ8_1* d_out_q8,
                                  int64_t n_v_heads, int64_t head_dim, float eps, int B, cudaStream_t s) {
    if (B <= 1) {
        gdn_norm_gated_q8_cuda(gdn_out, ssm_norm_w, qkv_buf + conv_ch, d_out, d_out_q8,
                               n_v_heads, head_dim, eps, s);
        return;
    }
    k_gdn_norm_gated_q8_batch<<<dim3((unsigned)n_v_heads, (unsigned)B), (unsigned)head_dim, 0, s>>>(
        gdn_out, ssm_norm_w, qkv_buf, qkv_buf_stride, conv_ch, d_out, d_out_q8, n_v_heads, head_dim, eps);
}

// ==================== PLE Kernels ====================

__global__ void k_ple_gate_prepare(const float* __restrict__ ple_k,
                                   const float* __restrict__ ple_v,
                                   const float* __restrict__ norm_k_w,
                                   const float* __restrict__ norm_q_w,
                                   const float* __restrict__ norm_conv_w,
                                   const float* __restrict__ d_hc,
                                   float* __restrict__ gated,
                                   float* __restrict__ normed_g,
                                   int64_t hidden, float eps) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x; // 256
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* kg = ple_k + g * hidden;
    const float* qg = d_hc + g * hidden;
    const float* wkg = norm_k_w + g * hidden;
    const float* wqg = norm_q_w + g * hidden;
    const float* wcg = norm_conv_w + g * hidden;

    float sq_k = 0.f, sq_q = 0.f;
    for (int64_t i = tid; i < hidden; i += 256) {
        float vk = kg[i], vq = qg[i];
        sq_k += vk * vk;
        sq_q += vq * vq;
    }
    sq_k = warp_reduce_sum(sq_k);
    sq_q = warp_reduce_sum(sq_q);
    __shared__ float sh_k[8], sh_q[8];
    if (lane == 0) { sh_k[warp] = sq_k; sh_q[warp] = sq_q; }
    __syncthreads();
    if (warp == 0) {
        float sk = warp_reduce_sum(lane < 8 ? sh_k[lane] : 0.f);
        float sq = warp_reduce_sum(lane < 8 ? sh_q[lane] : 0.f);
        if (lane == 0) {
            sh_k[0] = rsqrtf(sk / (float)hidden + eps);
            sh_q[0] = rsqrtf(sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_k = sh_k[0], inv_q = sh_q[0];

    float dot = 0.f;
    for (int64_t i = tid; i < hidden; i += 256) {
        float kn = kg[i] * inv_k * wkg[i];
        float qn = qg[i] * inv_q * wqg[i];
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sh_k[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float sd = warp_reduce_sum(lane < 8 ? sh_k[lane] : 0.f);
        if (lane == 0) {
            float s = sd / sqrtf((float)hidden);
            float sgn = (s > 0.f) ? 1.f : ((s < 0.f) ? -1.f : 0.f);
            float gate = 1.0f / (1.0f + expf(-(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)))));
            sh_k[0] = gate;
        }
    }
    __syncthreads();
    const float gate = sh_k[0];

    float sq_g = 0.f;
    float* gg = gated + g * hidden;
    for (int64_t i = tid; i < hidden; i += 256) {
        float gv = ple_v[i] * gate;
        gg[i] = gv;
        sq_g += gv * gv;
    }
    sq_g = warp_reduce_sum(sq_g);
    if (lane == 0) sh_q[warp] = sq_g;
    __syncthreads();
    if (warp == 0) {
        float sg = warp_reduce_sum(lane < 8 ? sh_q[lane] : 0.f);
        if (lane == 0) sh_q[0] = rsqrtf(sg / (float)hidden + eps);
    }
    __syncthreads();
    const float inv_g = sh_q[0];

    float* ngg = normed_g + g * hidden;
    for (int64_t i = tid; i < hidden; i += 256) {
        ngg[i] = gg[i] * inv_g * wcg[i];
    }
}

// Dilated causal conv1d (kernel=4, dilation=3, hist=9) + silu + residual add into d_hc
__global__ void k_ple_dilated_conv_add(const float* __restrict__ gated,
                                       const float* __restrict__ normed_g,
                                       const float* __restrict__ conv_w_f32,
                                       float* __restrict__ conv_state,
                                       float* __restrict__ d_hc,
                                       int64_t hc_dim) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    float s0 = conv_state[0 * hc_dim + c];
    float s3 = conv_state[3 * hc_dim + c];
    float s6 = conv_state[6 * hc_dim + c];
    float cur = normed_g[c];

    const float4 w = ((const float4*)conv_w_f32)[c];
    float val = s0 * w.x + s3 * w.y + s6 * w.z + cur * w.w;

    // Shift 9-slot history left by 1
    for (int k = 0; k < 8; ++k) {
        conv_state[k * hc_dim + c] = conv_state[(k + 1) * hc_dim + c];
    }
    conv_state[8 * hc_dim + c] = cur;

    float conv_silu = val / (1.0f + expf(-val));
    d_hc[c] += gated[c] + conv_silu;
}

void ple_gate_conv_add_cuda(const float* ple_k, const float* ple_v,
                            const float* norm_k_w, const float* norm_q_w, const float* norm_conv_w,
                            const float* conv_w_f32, float* conv_state,
                            float* d_hc, float* /*scratch_normed_k*/, float* /*scratch_normed_q*/,
                            float* scratch_gated, float* scratch_normed_g,
                            int64_t hc, int64_t hidden, int64_t /*conv_kernel*/, int64_t /*conv_dil*/,
                            float eps, cudaStream_t s) {
    k_ple_gate_prepare<<<(unsigned)hc, 256, 0, s>>>(
        ple_k, ple_v, norm_k_w, norm_q_w, norm_conv_w, d_hc, scratch_gated, scratch_normed_g, hidden, eps);
    int64_t hc_dim = hc * hidden;
    k_ple_dilated_conv_add<<<(unsigned)((hc_dim + 255) / 256), 256, 0, s>>>(
        scratch_gated, scratch_normed_g, conv_w_f32, conv_state, d_hc, hc_dim);
}

__global__ void k_ple_gate_prepare_batch(const float* __restrict__ ple_k,
                                         const float* __restrict__ ple_v,
                                         const float* __restrict__ norm_k_w,
                                         const float* __restrict__ norm_q_w,
                                         const float* __restrict__ norm_conv_w,
                                         const float* __restrict__ d_hc,
                                         float* __restrict__ gated,
                                         float* __restrict__ normed_g,
                                         int64_t hc, int64_t hidden, float eps) {
    const int g = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 256
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t off = ((int64_t)b * hc + g) * hidden;
    const float* kg = ple_k + off;
    const float* qg = d_hc + off;
    const float* pv = ple_v + (int64_t)b * hidden;
    const float* wkg = norm_k_w + g * hidden;
    const float* wqg = norm_q_w + g * hidden;
    const float* wcg = norm_conv_w + g * hidden;

    float sq_k = 0.f, sq_q = 0.f;
    for (int64_t i = tid; i < hidden; i += 256) {
        float vk = kg[i], vq = qg[i];
        sq_k += vk * vk;
        sq_q += vq * vq;
    }
    sq_k = warp_reduce_sum(sq_k);
    sq_q = warp_reduce_sum(sq_q);
    __shared__ float sh_k[8], sh_q[8];
    if (lane == 0) { sh_k[warp] = sq_k; sh_q[warp] = sq_q; }
    __syncthreads();
    if (warp == 0) {
        float sk = warp_reduce_sum(lane < 8 ? sh_k[lane] : 0.f);
        float sq = warp_reduce_sum(lane < 8 ? sh_q[lane] : 0.f);
        if (lane == 0) {
            sh_k[0] = rsqrtf(sk / (float)hidden + eps);
            sh_q[0] = rsqrtf(sq / (float)hidden + eps);
        }
    }
    __syncthreads();
    const float inv_k = sh_k[0], inv_q = sh_q[0];

    float dot = 0.f;
    for (int64_t i = tid; i < hidden; i += 256) {
        float kn = kg[i] * inv_k * wkg[i];
        float qn = qg[i] * inv_q * wqg[i];
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sh_k[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float sd = warp_reduce_sum(lane < 8 ? sh_k[lane] : 0.f);
        if (lane == 0) {
            float s = sd / sqrtf((float)hidden);
            float sgn = (s > 0.f) ? 1.f : ((s < 0.f) ? -1.f : 0.f);
            float gate = 1.0f / (1.0f + expf(-(sgn * sqrtf(fmaxf(fabsf(s), 1e-6f)))));
            sh_k[0] = gate;
        }
    }
    __syncthreads();
    const float gate = sh_k[0];

    float sq_g = 0.f;
    float* gg = gated + off;
    for (int64_t i = tid; i < hidden; i += 256) {
        float gv = pv[i] * gate;
        gg[i] = gv;
        sq_g += gv * gv;
    }
    sq_g = warp_reduce_sum(sq_g);
    if (lane == 0) sh_q[warp] = sq_g;
    __syncthreads();
    if (warp == 0) {
        float sg = warp_reduce_sum(lane < 8 ? sh_q[lane] : 0.f);
        if (lane == 0) sh_q[0] = rsqrtf(sg / (float)hidden + eps);
    }
    __syncthreads();
    const float inv_g = sh_q[0];

    float* ngg = normed_g + off;
    for (int64_t i = tid; i < hidden; i += 256) {
        ngg[i] = gg[i] * inv_g * wcg[i];
    }
}

__global__ void k_ple_dilated_conv_add_ring_batch(const float* __restrict__ gated,
                                                  const float* __restrict__ normed_g,
                                                  const float* __restrict__ conv_w_f32,
                                                  float* __restrict__ conv_state_base,
                                                  int64_t ple_slot_stride,
                                                  const int* __restrict__ d_ring_slot,
                                                  float* __restrict__ d_hc,
                                                  int64_t hc_dim, int B) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;

    const int cur_slot = *d_ring_slot;
    const float* src_st = conv_state_base + (int64_t)cur_slot * ple_slot_stride;
    float s[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) s[k] = src_st[(int64_t)k * hc_dim + c];

    const float4 w = ((const float4*)conv_w_f32)[c];

    for (int b = 0; b < B; ++b) {
        const int64_t off = (int64_t)b * hc_dim + c;
        float cur = normed_g[off];
        float val = s[0] * w.x + s[3] * w.y + s[6] * w.z + cur * w.w;
        float conv_silu = val / (1.0f + expf(-val));
        d_hc[off] += gated[off] + conv_silu;

        #pragma unroll
        for (int k = 0; k < 8; ++k) s[k] = s[k + 1];
        s[8] = cur;

        const int dst_slot = (cur_slot + 1 + b) & 3;
        float* dst_st = conv_state_base + (int64_t)dst_slot * ple_slot_stride;
        #pragma unroll
        for (int k = 0; k < 9; ++k) dst_st[(int64_t)k * hc_dim + c] = s[k];
    }
}

void ple_gate_conv_add_ring_batch_cuda(const float* ple_k, const float* ple_v,
                                       const float* norm_k_w, const float* norm_q_w, const float* norm_conv_w,
                                       const float* conv_w_f32, float* conv_state_base, int64_t ple_slot_stride,
                                       const int* d_ring_slot,
                                       float* d_hc, float* scratch_gated, float* scratch_normed_g,
                                       int64_t hc, int64_t hidden, float eps, int B, cudaStream_t s) {
    k_ple_gate_prepare_batch<<<dim3((unsigned)hc, (unsigned)B), 256, 0, s>>>(
        ple_k, ple_v, norm_k_w, norm_q_w, norm_conv_w, d_hc, scratch_gated, scratch_normed_g, hc, hidden, eps);
    int64_t hc_dim = hc * hidden;
    k_ple_dilated_conv_add_ring_batch<<<(unsigned)((hc_dim + 255) / 256), 256, 0, s>>>(
        scratch_gated, scratch_normed_g, conv_w_f32, conv_state_base, ple_slot_stride, d_ring_slot,
        d_hc, hc_dim, B);
}

// ==================== MoE + Shared Expert Kernels ====================

// Exact softmax over 256 experts + deterministic top-k + normalize
__global__ void k_router_topk(const float* __restrict__ scores, int* __restrict__ out_idx,
                              float* __restrict__ out_w, int64_t n, int k, bool norm_topk) {
    int tid = threadIdx.x; // 256
    int warp = tid >> 5;
    int lane = tid & 31;
    __shared__ float sh_prob[256];
    __shared__ float sh_w[8];
    __shared__ int sh_idx[8];

    float val = (tid < n) ? scores[tid] : -1e30f;
    float mx = warp_reduce_max(val);
    if (lane == 0) sh_w[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = warp_reduce_max(lane < 8 ? sh_w[lane] : -1e30f);
        if (lane == 0) sh_w[0] = m;
    }
    __syncthreads();
    float max_val = sh_w[0];

    float e = (tid < n) ? expf(val - max_val) : 0.f;
    float sm = warp_reduce_sum(e);
    if (lane == 0) sh_w[warp] = sm;
    __syncthreads();
    if (warp == 0) {
        float s = warp_reduce_sum(lane < 8 ? sh_w[lane] : 0.f);
        if (lane == 0) sh_w[0] = 1.0f / s;
    }
    __syncthreads();
    if (tid < n) sh_prob[tid] = e * sh_w[0];
    __syncthreads();

    for (int step = 0; step < k; ++step) {
        float p = (tid < n) ? sh_prob[tid] : -1.0f;
        int idx = tid;
        // Warp argmax (lowest index breaks ties)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, p, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (op > p || (op == p && oi < idx)) { p = op; idx = oi; }
        }
        if (lane == 0) { sh_w[warp] = p; sh_idx[warp] = idx; }
        __syncthreads();
        if (warp == 0) {
            float wp = (lane < 8) ? sh_w[lane] : -1.0f;
            int wi = (lane < 8) ? sh_idx[lane] : 999999;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float op = __shfl_xor_sync(0xffffffff, wp, off);
                int oi = __shfl_xor_sync(0xffffffff, wi, off);
                if (op > wp || (op == wp && oi < wi)) { wp = op; wi = oi; }
            }
            if (lane == 0) {
                out_idx[step] = wi;
                out_w[step] = wp;
                sh_prob[wi] = -1.0f;
            }
        }
        __syncthreads();
    }

    if (norm_topk && tid == 0) {
        float sum8 = 0.f;
        for (int i = 0; i < k; ++i) sum8 += out_w[i];
        float inv8 = (sum8 > 0.f) ? (1.0f / sum8) : 1.0f;
        for (int i = 0; i < k; ++i) out_w[i] *= inv8;
    }
}

// Single-warp register-only softmax + deterministic lowest-index top-k (n <= 256, k <= 16)
// Zero shared memory, zero __syncthreads()
__global__ void k_router_topk_w32(const float* __restrict__ scores, int* __restrict__ out_idx,
                                  float* __restrict__ out_w, int64_t n, int k, bool norm_topk) {
    const int lane = threadIdx.x; // 0..31
    float p[8];
    if (n == 256 && ((uintptr_t)scores & 15U) == 0U) {
        const float4* s4 = (const float4*)scores;
        float4 a = s4[lane * 2 + 0];
        float4 b = s4[lane * 2 + 1];
        p[0] = a.x; p[1] = a.y; p[2] = a.z; p[3] = a.w;
        p[4] = b.x; p[5] = b.y; p[6] = b.z; p[7] = b.w;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = lane * 8 + j;
            p[j] = (idx < n) ? scores[idx] : -1e30f;
        }
    }

    float local_mx = p[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) local_mx = fmaxf(local_mx, p[j]);
    float mx = warp_reduce_max(local_mx);

    float local_sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane * 8 + j;
        float e = (idx < n) ? expf(p[j] - mx) : 0.f;
        p[j] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / warp_reduce_sum(local_sum);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane * 8 + j;
        p[j] = (idx < n) ? (p[j] * inv_sum) : -1.0f;
    }

    __shared__ int sh_idx[16];
    __shared__ float sh_w[16];
    for (int step = 0; step < k; ++step) {
        float bp = p[0];
        int bi = lane * 8;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (p[j] > bp) {
                bp = p[j];
                bi = lane * 8 + j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, bp, off);
            int oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lane * 8 + j == bi) p[j] = -1.0f;
        }
        if (lane == 0) {
            sh_idx[step] = bi;
            sh_w[step] = bp;
        }
    }

    if (lane == 0) {
        float inv_w = 1.0f;
        if (norm_topk) {
            float sumk = 0.f;
            for (int i = 0; i < k; ++i) sumk += sh_w[i];
            if (sumk > 0.f) inv_w = 1.0f / sumk;
        }
        for (int i = 0; i < k; ++i) {
            out_idx[i] = sh_idx[i];
            out_w[i] = sh_w[i] * inv_w;
        }
    }
}

void router_topk_cuda(const float* scores, int* out_idx, float* out_w,
                      int64_t n_experts, int k, bool norm_topk, cudaStream_t s) {
    if (n_experts <= 256 && k <= 16) {
        k_router_topk_w32<<<1, 32, 0, s>>>(scores, out_idx, out_w, n_experts, k, norm_topk);
    } else {
        k_router_topk<<<1, 256, 0, s>>>(scores, out_idx, out_w, n_experts, k, norm_topk);
    }
}

__global__ void k_router_topk_w32_batch(const float* __restrict__ scores, int* __restrict__ out_idx,
                                        float* __restrict__ out_w, int64_t n, int k, bool norm_topk) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const float* sb = scores + (int64_t)b * n;
    int* oidx = out_idx + (int64_t)b * k;
    float* ow = out_w + (int64_t)b * k;

    float p[8];
    if (n == 256 && ((uintptr_t)sb & 15U) == 0U) {
        const float4* s4 = (const float4*)sb;
        float4 a = s4[lane * 2 + 0];
        float4 b4 = s4[lane * 2 + 1];
        p[0] = a.x; p[1] = a.y; p[2] = a.z; p[3] = a.w;
        p[4] = b4.x; p[5] = b4.y; p[6] = b4.z; p[7] = b4.w;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = lane * 8 + j;
            p[j] = (idx < n) ? sb[idx] : -1e30f;
        }
    }

    float local_mx = p[0];
    #pragma unroll
    for (int j = 1; j < 8; ++j) local_mx = fmaxf(local_mx, p[j]);
    float mx = warp_reduce_max(local_mx);

    float local_sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane * 8 + j;
        float e = (idx < n) ? expf(p[j] - mx) : 0.f;
        p[j] = e;
        local_sum += e;
    }
    float inv_sum = 1.0f / warp_reduce_sum(local_sum);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = lane * 8 + j;
        p[j] = (idx < n) ? (p[j] * inv_sum) : -1.0f;
    }

    __shared__ int sh_idx[16];
    __shared__ float sh_w[16];
    for (int step = 0; step < k; ++step) {
        float bp = p[0];
        int bi = lane * 8;
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (p[j] > bp) {
                bp = p[j];
                bi = lane * 8 + j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffff, bp, off);
            int oi = __shfl_xor_sync(0xffffffff, bi, off);
            if (op > bp || (op == bp && oi < bi)) { bp = op; bi = oi; }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (lane * 8 + j == bi) p[j] = -1.0f;
        }
        if (lane == 0) {
            sh_idx[step] = bi;
            sh_w[step] = bp;
        }
    }

    if (lane == 0) {
        float inv_w = 1.0f;
        if (norm_topk) {
            float sumk = 0.f;
            for (int i = 0; i < k; ++i) sumk += sh_w[i];
            if (sumk > 0.f) inv_w = 1.0f / sumk;
        }
        for (int i = 0; i < k; ++i) {
            oidx[i] = sh_idx[i];
            ow[i] = sh_w[i] * inv_w;
        }
    }
}

void router_topk_batch_cuda(const float* scores, int* out_idx, float* out_w,
                            int64_t n_experts, int k, bool norm_topk, int B, cudaStream_t s) {
    if (B <= 1) {
        router_topk_cuda(scores, out_idx, out_w, n_experts, k, norm_topk, s);
        return;
    }
    if (n_experts <= 256 && k <= 16) {
        k_router_topk_w32_batch<<<(unsigned)B, 32, 0, s>>>(scores, out_idx, out_w, n_experts, k, norm_topk);
    } else {
        for (int b = 0; b < B; ++b) {
            k_router_topk<<<1, 256, 0, s>>>(scores + (int64_t)b * n_experts, out_idx + (int64_t)b * k,
                                            out_w + (int64_t)b * k, n_experts, k, norm_topk);
        }
    }
}

// Fused MoE Gate + Up + SwiGLU + Q8_1 quantization directly into out_q8
// Grid: (moe_inter / 32, k) = (16, 8) = 128 CTAs; Block: (32, 16) = 512 threads (16 warps, 1 row at a time x 2)
template <GgmlType T, bool Cached>
__global__ void __launch_bounds__(512, 2)
k_moe_gate_up_swiglu_q8(const void* __restrict__ w_gate,
                        const void* __restrict__ w_up,
                        const BlockQ8_1* __restrict__ x_q8,
                        BlockQ8_1* __restrict__ out_q8,
                        const int* __restrict__ topk_idx,
                        int64_t moe_inter, int64_t hidden,
                        const uint8_t* const* __restrict__ gate_bases,
                        const uint8_t* const* __restrict__ up_bases) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;
    constexpr int blks_per_warp_iter = 32 / lanes_per_blk;

    const int n_w_blks = (int)(hidden / qk);
    __shared__ float sh_act[32];

    const int slot = blockIdx.y;
    const int64_t row_bytes = (int64_t)n_w_blks * QTraits<T>::bs;
    const uint8_t* wg_base;
    const uint8_t* wu_base;
    if constexpr (Cached) {
        wg_base = gate_bases[slot];
        wu_base = up_bases[slot];
    } else {
        const int exp_id = topk_idx[slot];
        const int64_t base_off = (int64_t)exp_id * moe_inter * row_bytes;
        wg_base = (const uint8_t*)w_gate + base_off;
        wu_base = (const uint8_t*)w_up + base_off;
    }
    const int lane = threadIdx.x;
    const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t row = (int64_t)blockIdx.x * 32 + (int64_t)threadIdx.y * 2 + sub;
        if (row < moe_inter) {
            const uint8_t* wg_row = wg_base + row * row_bytes;
            const uint8_t* wu_row = wu_base + row * row_bytes;
            float ag = 0.f, au = 0.f;
            for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
                const BlockQ8_1* bx = x_q8 + kbx * (qk / 32);
                ag = __fadd_rn(ag, QTraits<T>::vec_dot(wg_row, bx, kbx, iqs));
                au = __fadd_rn(au, QTraits<T>::vec_dot(wu_row, bx, kbx, iqs));
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0) {
                sh_act[threadIdx.y * 2 + sub] = (ag / (1.0f + expf(-ag))) * au;
            }
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        float v = ((int64_t)blockIdx.x * 32 + lane < moe_inter) ? sh_act[lane] : 0.f;
        quantize_warp_q8_1(v, out_q8 + (int64_t)slot * (moe_inter / 32) + blockIdx.x, lane);
    }
}

void moe_gate_up_swiglu_q8_cuda(const void* w_gate, GgmlType gate_t,
                                const void* w_up, GgmlType up_t,
                                const BlockQ8_1* x_q8, BlockQ8_1* out_q8,
                                const int* topk_idx, int k,
                                int64_t moe_inter, int64_t hidden, cudaStream_t s,
                                const uint8_t* const* gate_bases, const uint8_t* const* up_bases) {
    if (gate_t != up_t) {
        fprintf(stderr, "moe_gate_up_swiglu_q8_cuda: gate_t(%d) != up_t(%d)\n", (int)gate_t, (int)up_t);
        return;
    }
    dim3 block(32, 16);
    dim3 grid((unsigned)((moe_inter + 31) / 32), (unsigned)k);
    const bool cached = (gate_bases != nullptr && up_bases != nullptr);
    auto launch = [&](auto tag) {
        constexpr bool CACHED = decltype(tag)::value;
        switch (gate_t) {
        case GGML_TYPE_IQ2_XXS: k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ2_XXS, CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ2_XS:  k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ2_XS,  CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ2_S:   k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ2_S,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ3_XXS: k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ3_XXS, CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ3_S:   k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ3_S,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ4_XS:  k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ4_XS,  CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ1_M:   k_moe_gate_up_swiglu_q8<GGML_TYPE_IQ1_M,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q4_K:    k_moe_gate_up_swiglu_q8<GGML_TYPE_Q4_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q5_K:    k_moe_gate_up_swiglu_q8<GGML_TYPE_Q5_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q6_K:    k_moe_gate_up_swiglu_q8<GGML_TYPE_Q6_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q8_0:    k_moe_gate_up_swiglu_q8<GGML_TYPE_Q8_0,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, moe_inter, hidden, gate_bases, up_bases); break;
        default: fprintf(stderr, "moe_gate_up_swiglu_q8_cuda: unsupported type %d\n", (int)gate_t); break;
        }
    };
    if (cached) launch(std::true_type{});
    else        launch(std::false_type{});
}

template <GgmlType T, bool Cached>
__global__ void __launch_bounds__(512, 2)
k_moe_gate_up_swiglu_q8_batch(const void* __restrict__ w_gate,
                              const void* __restrict__ w_up,
                              const BlockQ8_1* __restrict__ x_q8,
                              BlockQ8_1* __restrict__ out_q8,
                              const int* __restrict__ topk_idx,
                              int k_used, int64_t moe_inter, int64_t hidden,
                              const uint8_t* const* __restrict__ gate_bases,
                              const uint8_t* const* __restrict__ up_bases) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;
    constexpr int blks_per_warp_iter = 32 / lanes_per_blk;

    const int n_w_blks = (int)(hidden / qk);
    __shared__ float sh_act[32];

    const int sel = (int)blockIdx.z * k_used + (int)blockIdx.y;
    const int64_t row_bytes = (int64_t)n_w_blks * QTraits<T>::bs;
    const uint8_t* wg_base;
    const uint8_t* wu_base;
    if constexpr (Cached) {
        wg_base = gate_bases[sel];
        wu_base = up_bases[sel];
    } else {
        const int exp_id = topk_idx[sel];
        const int64_t base_off = (int64_t)exp_id * moe_inter * row_bytes;
        wg_base = (const uint8_t*)w_gate + base_off;
        wu_base = (const uint8_t*)w_up + base_off;
    }
    const int lane = threadIdx.x;
    const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);
    const BlockQ8_1* xb = x_q8 + (int64_t)blockIdx.z * (hidden / 32);

    #pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t row = (int64_t)blockIdx.x * 32 + (int64_t)threadIdx.y * 2 + sub;
        if (row < moe_inter) {
            const uint8_t* wg_row = wg_base + row * row_bytes;
            const uint8_t* wu_row = wu_base + row * row_bytes;
            float ag = 0.f, au = 0.f;
            for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
                const BlockQ8_1* bx = xb + kbx * (qk / 32);
                ag = __fadd_rn(ag, QTraits<T>::vec_dot(wg_row, bx, kbx, iqs));
                au = __fadd_rn(au, QTraits<T>::vec_dot(wu_row, bx, kbx, iqs));
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0) {
                sh_act[threadIdx.y * 2 + sub] = (ag / (1.0f + expf(-ag))) * au;
            }
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        float v = ((int64_t)blockIdx.x * 32 + lane < moe_inter) ? sh_act[lane] : 0.f;
        const int64_t out_stride_blks = (int64_t)(k_used + 1) * (moe_inter / 32);
        quantize_warp_q8_1(v, out_q8 + (int64_t)blockIdx.z * out_stride_blks + (int64_t)blockIdx.y * (moe_inter / 32) + blockIdx.x, lane);
    }
}

void moe_gate_up_swiglu_q8_batch_cuda(const void* w_gate, GgmlType gate_t,
                                      const void* w_up, GgmlType up_t,
                                      const BlockQ8_1* x_q8, BlockQ8_1* out_q8,
                                      const int* topk_idx, int k,
                                      int64_t moe_inter, int64_t hidden, int B, cudaStream_t s,
                                      const uint8_t* const* gate_bases, const uint8_t* const* up_bases) {
    if (B <= 1) {
        moe_gate_up_swiglu_q8_cuda(w_gate, gate_t, w_up, up_t, x_q8, out_q8, topk_idx, k, moe_inter, hidden, s,
                                   gate_bases, up_bases);
        return;
    }
    if (gate_t != up_t) {
        fprintf(stderr, "moe_gate_up_swiglu_q8_batch_cuda: gate_t(%d) != up_t(%d)\n", (int)gate_t, (int)up_t);
        return;
    }
    dim3 block(32, 16);
    dim3 grid((unsigned)((moe_inter + 31) / 32), (unsigned)k, (unsigned)B);
    const bool cached = (gate_bases != nullptr && up_bases != nullptr);
    auto launch = [&](auto tag) {
        constexpr bool CACHED = decltype(tag)::value;
        switch (gate_t) {
        case GGML_TYPE_IQ2_XXS: k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ2_XXS, CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ2_XS:  k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ2_XS,  CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ2_S:   k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ2_S,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ3_XXS: k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ3_XXS, CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ3_S:   k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ3_S,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ4_XS:  k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ4_XS,  CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_IQ1_M:   k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_IQ1_M,   CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q4_K:    k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_Q4_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q5_K:    k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_Q5_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q6_K:    k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_Q6_K,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        case GGML_TYPE_Q8_0:    k_moe_gate_up_swiglu_q8_batch<GGML_TYPE_Q8_0,    CACHED><<<grid, block, 0, s>>>(w_gate, w_up, x_q8, out_q8, topk_idx, k, moe_inter, hidden, gate_bases, up_bases); break;
        default: fprintf(stderr, "moe_gate_up_swiglu_q8_batch_cuda: unsupported type %d\n", (int)gate_t); break;
        }
    };
    if (cached) launch(std::true_type{});
    else        launch(std::false_type{});
}

// Fused shared expert Gate + Up + SwiGLU + scalar gate sigmoid + Q8_1 quantization directly into out_q8
template <GgmlType T>
__global__ void k_shexp_gate_up_swiglu_q8(const void* __restrict__ w_gate,
                                          const void* __restrict__ w_up,
                                          const float* __restrict__ w_gate_inp,
                                          const float* __restrict__ x_f32,
                                          const BlockQ8_1* __restrict__ x_q8,
                                          BlockQ8_1* __restrict__ out_q8,
                                          float* __restrict__ out_shexp_gate,
                                          int64_t shexp_inter, int64_t hidden) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;
    constexpr int blks_per_warp_iter = 32 / lanes_per_blk;

    const int n_w_blks = (int)(hidden / qk);
    __shared__ float sh_act[32];
    const int tid_flat = threadIdx.y * 32 + threadIdx.x;

    // Block 0 also computes scalar shared_expert_gate = sigmoid(dot(w_gate_inp, x_f32))
    if (blockIdx.x == 0) {
        const float4* w4 = (const float4*)w_gate_inp;
        const float4* x4 = (const float4*)x_f32;
        float dot = 0.f;
        const int in4 = (int)(hidden / 4);
        for (int i = tid_flat; i < in4; i += 512) {
            float4 wv = __ldg(w4 + i), xv = __ldg(x4 + i);
            dot += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        dot = warp_reduce_sum(dot);
        __shared__ float sh_sg[16];
        if (threadIdx.x == 0) sh_sg[threadIdx.y] = dot;
        __syncthreads();
        if (threadIdx.y == 0) {
            float s = warp_reduce_sum((threadIdx.x < 16) ? sh_sg[threadIdx.x] : 0.f);
            if (threadIdx.x == 0) *out_shexp_gate = 1.0f / (1.0f + expf(-s));
        }
    }

    const int64_t row_bytes = (int64_t)n_w_blks * QTraits<T>::bs;
    const int lane = threadIdx.x;
    const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t row = (int64_t)blockIdx.x * 32 + (int64_t)threadIdx.y * 2 + sub;
        if (row < shexp_inter) {
            const uint8_t* wg_row = (const uint8_t*)w_gate + row * row_bytes;
            const uint8_t* wu_row = (const uint8_t*)w_up   + row * row_bytes;
            float ag = 0.f, au = 0.f;
            for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
                const BlockQ8_1* bx = x_q8 + kbx * (qk / 32);
                ag = __fadd_rn(ag, QTraits<T>::vec_dot(wg_row, bx, kbx, iqs));
                au = __fadd_rn(au, QTraits<T>::vec_dot(wu_row, bx, kbx, iqs));
            }
            ag = warp_reduce_sum(ag);
            au = warp_reduce_sum(au);
            if (lane == 0) {
                sh_act[threadIdx.y * 2 + sub] = (ag / (1.0f + expf(-ag))) * au;
            }
        }
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        float v = ((int64_t)blockIdx.x * 32 + lane < shexp_inter) ? sh_act[lane] : 0.f;
        quantize_warp_q8_1(v, out_q8 + blockIdx.x, lane);
    }
}

void shexp_gate_up_swiglu_q8_cuda(const void* w_gate, GgmlType gate_t,
                                  const void* w_up, GgmlType up_t,
                                  const float* w_gate_inp,
                                  const float* x_f32, const BlockQ8_1* x_q8,
                                  BlockQ8_1* out_q8, float* out_shexp_gate,
                                  int64_t shexp_inter, int64_t hidden, cudaStream_t s) {
    (void)up_t;
    dim3 block(32, 16);
    dim3 grid((unsigned)((shexp_inter + 31) / 32));
    if (gate_t == GGML_TYPE_Q8_0) {
        k_shexp_gate_up_swiglu_q8<GGML_TYPE_Q8_0><<<grid, block, 0, s>>>(
            w_gate, w_up, w_gate_inp, x_f32, x_q8, out_q8, out_shexp_gate, shexp_inter, hidden);
    } else if (gate_t == GGML_TYPE_Q4_K) {
        k_shexp_gate_up_swiglu_q8<GGML_TYPE_Q4_K><<<grid, block, 0, s>>>(
            w_gate, w_up, w_gate_inp, x_f32, x_q8, out_q8, out_shexp_gate, shexp_inter, hidden);
    } else {
        fprintf(stderr, "shexp_gate_up_swiglu_q8_cuda: unsupported type %d\n", (int)gate_t);
    }
}

template <GgmlType T, int B>
__global__ void k_shexp_gate_up_swiglu_q8_batch(const void* __restrict__ w_gate,
                                                const void* __restrict__ w_up,
                                                const float* __restrict__ w_gate_inp,
                                                const float* __restrict__ x_f32,
                                                const BlockQ8_1* __restrict__ x_q8,
                                                BlockQ8_1* __restrict__ out_q8,
                                                int64_t out_slot_stride_blks,
                                                float* __restrict__ out_shexp_gate,
                                                int64_t shexp_inter, int64_t hidden) {
    constexpr int qk = QTraits<T>::qk;
    constexpr int lanes_per_blk = QTraits<T>::qi / QTraits<T>::vdr;
    constexpr int blks_per_warp_iter = 32 / lanes_per_blk;

    const int n_w_blks = (int)(hidden / qk);
    const int x_stride_blks = (int)(hidden / 32);
    __shared__ float sh_act[B][32];
    const int tid_flat = threadIdx.y * 32 + threadIdx.x;

    if (blockIdx.x == 0) {
        const float4* w4 = (const float4*)w_gate_inp;
        const float4* x4 = (const float4*)x_f32;
        const int in4 = (int)(hidden / 4);
        float dot[B] = {};
        for (int i = tid_flat; i < in4; i += 512) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float4 xv = __ldg(x4 + (int64_t)t * in4 + i);
                dot[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
        __shared__ float sh_sg[16][B];
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            dot[t] = warp_reduce_sum(dot[t]);
            if (threadIdx.x == 0) sh_sg[threadIdx.y][t] = dot[t];
        }
        __syncthreads();
        if (threadIdx.y == 0) {
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                float s = warp_reduce_sum((threadIdx.x < 16) ? sh_sg[threadIdx.x][t] : 0.f);
                if (threadIdx.x == 0) out_shexp_gate[t] = 1.0f / (1.0f + expf(-s));
            }
        }
    }

    const int64_t row_bytes = (int64_t)n_w_blks * QTraits<T>::bs;
    const int lane = threadIdx.x;
    const int iqs = QTraits<T>::vdr * (lane % lanes_per_blk);
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t row = (int64_t)blockIdx.x * 32 + (int64_t)threadIdx.y * 2 + sub;
        if (row < shexp_inter) {
            const uint8_t* wg_row = (const uint8_t*)w_gate + row * row_bytes;
            const uint8_t* wu_row = (const uint8_t*)w_up   + row * row_bytes;
            float ag[B] = {}, au[B] = {};
            for (int kbx = lane / lanes_per_blk; kbx < n_w_blks; kbx += blks_per_warp_iter) {
                const BlockQ8_1* bx = x_q8 + kbx * (qk / 32);
                QTraits<T>::template vec_dot_batch<B>(wg_row, bx, x_stride_blks, kbx, iqs, ag);
                QTraits<T>::template vec_dot_batch<B>(wu_row, bx, x_stride_blks, kbx, iqs, au);
            }
            #pragma unroll
            for (int t = 0; t < B; ++t) {
                ag[t] = warp_reduce_sum(ag[t]);
                au[t] = warp_reduce_sum(au[t]);
                if (lane == 0) {
                    sh_act[t][threadIdx.y * 2 + sub] = (ag[t] / (1.0f + expf(-ag[t]))) * au[t];
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y < B) {
        float v = ((int64_t)blockIdx.x * 32 + lane < shexp_inter) ? sh_act[threadIdx.y][lane] : 0.f;
        quantize_warp_q8_1(v, out_q8 + (int64_t)threadIdx.y * out_slot_stride_blks + blockIdx.x, lane);
    }
}

void shexp_gate_up_swiglu_q8_batch_cuda(const void* w_gate, GgmlType gate_t,
                                        const void* w_up, GgmlType up_t,
                                        const float* w_gate_inp,
                                        const float* x_f32, const BlockQ8_1* x_q8,
                                        BlockQ8_1* out_q8, int64_t out_slot_stride_blks,
                                        float* out_shexp_gate,
                                        int64_t shexp_inter, int64_t hidden, int B, cudaStream_t s) {
    if (B <= 1) {
        shexp_gate_up_swiglu_q8_cuda(w_gate, gate_t, w_up, up_t, w_gate_inp, x_f32, x_q8,
                                     out_q8, out_shexp_gate, shexp_inter, hidden, s);
        return;
    }
    (void)up_t;
    dim3 block(32, 16);
    dim3 grid((unsigned)((shexp_inter + 31) / 32));
    auto launch_b = [&](auto tag) {
        constexpr int KB = decltype(tag)::value;
        if (gate_t == GGML_TYPE_Q8_0) {
            k_shexp_gate_up_swiglu_q8_batch<GGML_TYPE_Q8_0, KB><<<grid, block, 0, s>>>(
                w_gate, w_up, w_gate_inp, x_f32, x_q8, out_q8, out_slot_stride_blks, out_shexp_gate, shexp_inter, hidden);
        } else if (gate_t == GGML_TYPE_Q4_K) {
            k_shexp_gate_up_swiglu_q8_batch<GGML_TYPE_Q4_K, KB><<<grid, block, 0, s>>>(
                w_gate, w_up, w_gate_inp, x_f32, x_q8, out_q8, out_slot_stride_blks, out_shexp_gate, shexp_inter, hidden);
        } else {
            fprintf(stderr, "shexp_gate_up_swiglu_q8_batch_cuda: unsupported type %d\n", (int)gate_t);
        }
    };
    if (B == 2)      launch_b(std::integral_constant<int, 2>{});
    else if (B == 3) launch_b(std::integral_constant<int, 3>{});
    else if (B == 4) launch_b(std::integral_constant<int, 4>{});
}

// Fused MoE Down (8 experts weighted) + Shared Expert Down * gate + HC post-combine (4 streams)
// act_q8 layout: [k * (moe_inter/32) | (moe_inter/32)] BlockQ8_1 blocks (contiguous 9 * 16 = 144 blocks)
// Grid: hidden / 4 = 512 CTAs; Block: (32, 4) = 128 threads (1 warp/row), zero dynamic SMEM.
template <GgmlType T_EXPS, GgmlType T_SHEXP, bool Cached>
__global__ void k_moe_down_shexp_hc_combine(const void* __restrict__ w_down_exps,
                                            const void* __restrict__ w_down_shexp,
                                            const BlockQ8_1* __restrict__ act_q8,
                                            const int* __restrict__ topk_idx,
                                            const float* __restrict__ topk_w,
                                            const float* __restrict__ shexp_gate,
                                            float* __restrict__ d_hc,
                                            const float* __restrict__ d_hc_inj_w,
                                            int k, int64_t moe_inter, int64_t hidden, int64_t hc,
                                            const uint8_t* const* __restrict__ down_bases) {
    constexpr int qk_e = QTraits<T_EXPS>::qk;
    constexpr int lpb_e = QTraits<T_EXPS>::qi / QTraits<T_EXPS>::vdr;
    constexpr int qk_s = QTraits<T_SHEXP>::qk;
    constexpr int lpb_s = QTraits<T_SHEXP>::qi / QTraits<T_SHEXP>::vdr;

    const int n_q8_per_slot = (int)(moe_inter / 32);
    const int n_w_blks_e = (int)(moe_inter / qk_e);
    const int n_w_blks_s = (int)(moe_inter / qk_s);

    __shared__ int sh_exp[16];
    __shared__ const uint8_t* sh_down[16];
    __shared__ float sh_w[16];
    __shared__ float sh_inj[8];
    __shared__ float sh_sg;

    const int tid_flat = threadIdx.y * 32 + threadIdx.x;
    if (tid_flat < k && tid_flat < 16) {
        sh_exp[tid_flat] = topk_idx[tid_flat];
        sh_w[tid_flat] = topk_w[tid_flat];
        if constexpr (Cached) sh_down[tid_flat] = down_bases[tid_flat];
    }
    if (tid_flat < hc && tid_flat < 8) {
        sh_inj[tid_flat] = d_hc_inj_w[tid_flat];
    }
    if (tid_flat == 0) {
        sh_sg = *shexp_gate;
    }
    __syncthreads();

    const int64_t row = (int64_t)blockIdx.x * 4 + threadIdx.y;
    if (row >= hidden) return;
    const int lane = threadIdx.x;

    const int64_t row_bytes_e = (int64_t)n_w_blks_e * QTraits<T_EXPS>::bs;
    const int64_t exp_stride_e = hidden * row_bytes_e;
    const uint8_t* we8 = (const uint8_t*)w_down_exps + row * row_bytes_e;

    float total = 0.f;

    // Pairs of slots run simultaneously when 16 lanes cover 1 slot (n_w_blks_e * lpb_e == 16 for moe_inter==512, qk==256)
    if (k == 8 && n_w_blks_e * lpb_e == 16) {
        const int pair_half = lane >> 4; // 0 or 1
        const int local_lane = lane & 15;
        const int kbx = local_lane / lpb_e;
        const int iqs = QTraits<T_EXPS>::vdr * (local_lane % lpb_e);
        #pragma unroll
        for (int s = 0; s < 8; s += 2) {
            const int slot = s + pair_half;
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            const BlockQ8_1* bx = act_q8 + slot * n_q8_per_slot + kbx * (qk_e / 32);
            total += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs) * w_slot;
        }
    } else if (n_w_blks_e * lpb_e == 16 && (k % 2 == 0)) {
        const int pair_half = lane >> 4;
        const int local_lane = lane & 15;
        const int kbx = local_lane / lpb_e;
        const int iqs = QTraits<T_EXPS>::vdr * (local_lane % lpb_e);
        for (int s = 0; s < k; s += 2) {
            const int slot = s + pair_half;
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            const BlockQ8_1* bx = act_q8 + slot * n_q8_per_slot + kbx * (qk_e / 32);
            total += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs) * w_slot;
        }
    } else {
        const int iqs = QTraits<T_EXPS>::vdr * (lane % lpb_e);
        const int bpi = 32 / lpb_e;
        for (int slot = 0; slot < k; ++slot) {
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            float part = 0.f;
            for (int kbx = lane / lpb_e; kbx < n_w_blks_e; kbx += bpi) {
                const BlockQ8_1* bx = act_q8 + slot * n_q8_per_slot + kbx * (qk_e / 32);
                part += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs);
            }
            total += part * w_slot;
        }
    }

    // Shared expert down
    {
        const int64_t row_bytes_s = (int64_t)n_w_blks_s * QTraits<T_SHEXP>::bs;
        const uint8_t* ws_row = (const uint8_t*)w_down_shexp + row * row_bytes_s;
        const int iqs_s = QTraits<T_SHEXP>::vdr * (lane % lpb_s);
        const int bpi_s = 32 / lpb_s;
        const float sg = sh_sg;
        float part_s = 0.f;
        for (int kbx = lane / lpb_s; kbx < n_w_blks_s; kbx += bpi_s) {
            const BlockQ8_1* bx = act_q8 + k * n_q8_per_slot + kbx * (qk_s / 32);
            part_s += QTraits<T_SHEXP>::vec_dot(ws_row, bx, kbx, iqs_s);
        }
        total += part_s * sg;
    }

    total = warp_reduce_sum(total);
    if (lane == 0) {
        if (hc == 4) {
            d_hc[0 * hidden + row] += total * sh_inj[0];
            d_hc[1 * hidden + row] += total * sh_inj[1];
            d_hc[2 * hidden + row] += total * sh_inj[2];
            d_hc[3 * hidden + row] += total * sh_inj[3];
        } else {
            for (int64_t c = 0; c < hc; ++c) {
                d_hc[c * hidden + row] += total * sh_inj[c];
            }
        }
    }
}

void moe_down_shexp_hc_combine_cuda(const void* w_down_exps, GgmlType down_t,
                                    const void* w_down_shexp, GgmlType shexp_t,
                                    const BlockQ8_1* act_q8,
                                    const int* topk_idx, const float* topk_w,
                                    const float* shexp_gate,
                                    float* d_hc, const float* d_hc_inj_w,
                                    int k, int64_t moe_inter, int64_t hidden,
                                    int64_t hc, cudaStream_t s,
                                    const uint8_t* const* down_bases) {
    dim3 block(32, 4);
    dim3 grid((unsigned)((hidden + 3) / 4));
    const bool cached = (down_bases != nullptr);
    auto launch = [&](auto tag) {
        constexpr bool CACHED = decltype(tag)::value;
        if (shexp_t == GGML_TYPE_Q4_K && down_t == GGML_TYPE_Q4_K) {
            k_moe_down_shexp_hc_combine<GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, CACHED><<<grid, block, 0, s>>>(
                w_down_exps, w_down_shexp, act_q8, topk_idx, topk_w, shexp_gate, d_hc, d_hc_inj_w, k, moe_inter, hidden, hc, down_bases);
            return;
        }
        if (shexp_t != GGML_TYPE_Q8_0) {
            fprintf(stderr, "moe_down_shexp_hc_combine_cuda: expected Q8_0 shexp, got %d\n", (int)shexp_t);
            return;
        }
        #define LAUNCH_MD(TE) k_moe_down_shexp_hc_combine<TE, GGML_TYPE_Q8_0, CACHED><<<grid, block, 0, s>>>( \
            w_down_exps, w_down_shexp, act_q8, topk_idx, topk_w, shexp_gate, d_hc, d_hc_inj_w, k, moe_inter, hidden, hc, down_bases)
        switch (down_t) {
        case GGML_TYPE_IQ2_XXS: LAUNCH_MD(GGML_TYPE_IQ2_XXS); break;
        case GGML_TYPE_IQ2_XS:  LAUNCH_MD(GGML_TYPE_IQ2_XS); break;
        case GGML_TYPE_IQ2_S:   LAUNCH_MD(GGML_TYPE_IQ2_S); break;
        case GGML_TYPE_IQ3_XXS: LAUNCH_MD(GGML_TYPE_IQ3_XXS); break;
        case GGML_TYPE_IQ3_S:   LAUNCH_MD(GGML_TYPE_IQ3_S); break;
        case GGML_TYPE_IQ4_XS:  LAUNCH_MD(GGML_TYPE_IQ4_XS); break;
        case GGML_TYPE_IQ1_M:   LAUNCH_MD(GGML_TYPE_IQ1_M); break;
        case GGML_TYPE_Q4_K:    LAUNCH_MD(GGML_TYPE_Q4_K); break;
        case GGML_TYPE_Q5_K:    LAUNCH_MD(GGML_TYPE_Q5_K); break;
        case GGML_TYPE_Q6_K:    LAUNCH_MD(GGML_TYPE_Q6_K); break;
        case GGML_TYPE_Q8_0:    LAUNCH_MD(GGML_TYPE_Q8_0); break;
        default: fprintf(stderr, "moe_down_shexp_hc_combine_cuda: unsupported down_t %d\n", (int)down_t); break;
        }
        #undef LAUNCH_MD
    };
    if (cached) launch(std::true_type{});
    else        launch(std::false_type{});
}

template <GgmlType T_EXPS, GgmlType T_SHEXP, bool Cached>
__global__ void k_moe_down_shexp_hc_combine_batch(const void* __restrict__ w_down_exps,
                                                  const void* __restrict__ w_down_shexp,
                                                  const BlockQ8_1* __restrict__ act_q8,
                                                  const int* __restrict__ topk_idx,
                                                  const float* __restrict__ topk_w,
                                                  const float* __restrict__ shexp_gate,
                                                  float* __restrict__ d_hc,
                                                  const float* __restrict__ d_hc_inj_w,
                                                  int k, int64_t moe_inter, int64_t hidden, int64_t hc,
                                                  const uint8_t* const* __restrict__ down_bases) {
    constexpr int qk_e = QTraits<T_EXPS>::qk;
    constexpr int lpb_e = QTraits<T_EXPS>::qi / QTraits<T_EXPS>::vdr;
    constexpr int qk_s = QTraits<T_SHEXP>::qk;
    constexpr int lpb_s = QTraits<T_SHEXP>::qi / QTraits<T_SHEXP>::vdr;

    const int b = blockIdx.y;
    const int n_q8_per_slot = (int)(moe_inter / 32);
    const int n_w_blks_e = (int)(moe_inter / qk_e);
    const int n_w_blks_s = (int)(moe_inter / qk_s);

    const BlockQ8_1* act_b = act_q8 + (int64_t)b * (k + 1) * n_q8_per_slot;
    const int* topk_idx_b = topk_idx + (int64_t)b * k;
    const float* topk_w_b = topk_w + (int64_t)b * k;
    float* d_hc_b = d_hc + (int64_t)b * hc * hidden;
    const float* d_hc_inj_b = d_hc_inj_w + (int64_t)b * hc;

    __shared__ int sh_exp[16];
    __shared__ const uint8_t* sh_down[16];
    __shared__ float sh_w[16];
    __shared__ float sh_inj[8];
    __shared__ float sh_sg;

    const int tid_flat = threadIdx.y * 32 + threadIdx.x;
    if (tid_flat < k && tid_flat < 16) {
        sh_exp[tid_flat] = topk_idx_b[tid_flat];
        sh_w[tid_flat] = topk_w_b[tid_flat];
        if constexpr (Cached) sh_down[tid_flat] = down_bases[(int64_t)b * k + tid_flat];
    }
    if (tid_flat < hc && tid_flat < 8) {
        sh_inj[tid_flat] = d_hc_inj_b[tid_flat];
    }
    if (tid_flat == 0) {
        sh_sg = shexp_gate[b];
    }
    __syncthreads();

    const int64_t row = (int64_t)blockIdx.x * 4 + threadIdx.y;
    if (row >= hidden) return;
    const int lane = threadIdx.x;

    const int64_t row_bytes_e = (int64_t)n_w_blks_e * QTraits<T_EXPS>::bs;
    const int64_t exp_stride_e = hidden * row_bytes_e;
    const uint8_t* we8 = (const uint8_t*)w_down_exps + row * row_bytes_e;

    float total = 0.f;

    if (k == 8 && n_w_blks_e * lpb_e == 16) {
        const int pair_half = lane >> 4;
        const int local_lane = lane & 15;
        const int kbx = local_lane / lpb_e;
        const int iqs = QTraits<T_EXPS>::vdr * (local_lane % lpb_e);
        #pragma unroll
        for (int s = 0; s < 8; s += 2) {
            const int slot = s + pair_half;
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            const BlockQ8_1* bx = act_b + slot * n_q8_per_slot + kbx * (qk_e / 32);
            total += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs) * w_slot;
        }
    } else if (n_w_blks_e * lpb_e == 16 && (k % 2 == 0)) {
        const int pair_half = lane >> 4;
        const int local_lane = lane & 15;
        const int kbx = local_lane / lpb_e;
        const int iqs = QTraits<T_EXPS>::vdr * (local_lane % lpb_e);
        for (int s = 0; s < k; s += 2) {
            const int slot = s + pair_half;
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            const BlockQ8_1* bx = act_b + slot * n_q8_per_slot + kbx * (qk_e / 32);
            total += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs) * w_slot;
        }
    } else {
        const int iqs = QTraits<T_EXPS>::vdr * (lane % lpb_e);
        const int bpi = 32 / lpb_e;
        for (int slot = 0; slot < k; ++slot) {
            const int exp_id = sh_exp[slot];
            const float w_slot = sh_w[slot];
            const uint8_t* wrow = Cached ? sh_down[slot] + row * row_bytes_e : we8 + (int64_t)exp_id * exp_stride_e;
            float part = 0.f;
            for (int kbx = lane / lpb_e; kbx < n_w_blks_e; kbx += bpi) {
                const BlockQ8_1* bx = act_b + slot * n_q8_per_slot + kbx * (qk_e / 32);
                part += QTraits<T_EXPS>::vec_dot(wrow, bx, kbx, iqs);
            }
            total += part * w_slot;
        }
    }

    {
        const int64_t row_bytes_s = (int64_t)n_w_blks_s * QTraits<T_SHEXP>::bs;
        const uint8_t* ws_row = (const uint8_t*)w_down_shexp + row * row_bytes_s;
        const int iqs_s = QTraits<T_SHEXP>::vdr * (lane % lpb_s);
        const int bpi_s = 32 / lpb_s;
        const float sg = sh_sg;
        float part_s = 0.f;
        for (int kbx = lane / lpb_s; kbx < n_w_blks_s; kbx += bpi_s) {
            const BlockQ8_1* bx = act_b + k * n_q8_per_slot + kbx * (qk_s / 32);
            part_s += QTraits<T_SHEXP>::vec_dot(ws_row, bx, kbx, iqs_s);
        }
        total += part_s * sg;
    }

    total = warp_reduce_sum(total);
    if (lane == 0) {
        if (hc == 4) {
            d_hc_b[0 * hidden + row] += total * sh_inj[0];
            d_hc_b[1 * hidden + row] += total * sh_inj[1];
            d_hc_b[2 * hidden + row] += total * sh_inj[2];
            d_hc_b[3 * hidden + row] += total * sh_inj[3];
        } else {
            for (int64_t c = 0; c < hc; ++c) {
                d_hc_b[c * hidden + row] += total * sh_inj[c];
            }
        }
    }
}

void moe_down_shexp_hc_combine_batch_cuda(const void* w_down_exps, GgmlType down_t,
                                          const void* w_down_shexp, GgmlType shexp_t,
                                          const BlockQ8_1* act_q8,
                                          const int* topk_idx, const float* topk_w,
                                          const float* shexp_gate,
                                          float* d_hc, const float* d_hc_inj_w,
                                          int k, int64_t moe_inter, int64_t hidden,
                                          int64_t hc, int B, cudaStream_t s,
                                          const uint8_t* const* down_bases) {
    if (B <= 1) {
        moe_down_shexp_hc_combine_cuda(w_down_exps, down_t, w_down_shexp, shexp_t,
                                       act_q8, topk_idx, topk_w, shexp_gate,
                                       d_hc, d_hc_inj_w, k, moe_inter, hidden, hc, s, down_bases);
        return;
    }
    dim3 block(32, 4);
    dim3 grid((unsigned)((hidden + 3) / 4), (unsigned)B);
    const bool cached = (down_bases != nullptr);
    auto launch = [&](auto tag) {
        constexpr bool CACHED = decltype(tag)::value;
        if (shexp_t == GGML_TYPE_Q4_K && down_t == GGML_TYPE_Q4_K) {
            k_moe_down_shexp_hc_combine_batch<GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, CACHED><<<grid, block, 0, s>>>(
                w_down_exps, w_down_shexp, act_q8, topk_idx, topk_w, shexp_gate, d_hc, d_hc_inj_w, k, moe_inter, hidden, hc, down_bases);
            return;
        }
        if (shexp_t != GGML_TYPE_Q8_0) {
            fprintf(stderr, "moe_down_shexp_hc_combine_batch_cuda: expected Q8_0 shexp, got %d\n", (int)shexp_t);
            return;
        }
        #define LAUNCH_MDB(TE) k_moe_down_shexp_hc_combine_batch<TE, GGML_TYPE_Q8_0, CACHED><<<grid, block, 0, s>>>( \
            w_down_exps, w_down_shexp, act_q8, topk_idx, topk_w, shexp_gate, d_hc, d_hc_inj_w, k, moe_inter, hidden, hc, down_bases)
        switch (down_t) {
        case GGML_TYPE_IQ2_XXS: LAUNCH_MDB(GGML_TYPE_IQ2_XXS); break;
        case GGML_TYPE_IQ2_XS:  LAUNCH_MDB(GGML_TYPE_IQ2_XS); break;
        case GGML_TYPE_IQ2_S:   LAUNCH_MDB(GGML_TYPE_IQ2_S); break;
        case GGML_TYPE_IQ3_XXS: LAUNCH_MDB(GGML_TYPE_IQ3_XXS); break;
        case GGML_TYPE_IQ3_S:   LAUNCH_MDB(GGML_TYPE_IQ3_S); break;
        case GGML_TYPE_IQ4_XS:  LAUNCH_MDB(GGML_TYPE_IQ4_XS); break;
        case GGML_TYPE_IQ1_M:   LAUNCH_MDB(GGML_TYPE_IQ1_M); break;
        case GGML_TYPE_Q4_K:    LAUNCH_MDB(GGML_TYPE_Q4_K); break;
        case GGML_TYPE_Q5_K:    LAUNCH_MDB(GGML_TYPE_Q5_K); break;
        case GGML_TYPE_Q6_K:    LAUNCH_MDB(GGML_TYPE_Q6_K); break;
        case GGML_TYPE_Q8_0:    LAUNCH_MDB(GGML_TYPE_Q8_0); break;
        default: fprintf(stderr, "moe_down_shexp_hc_combine_batch_cuda: unsupported down_t %d\n", (int)down_t); break;
        }
        #undef LAUNCH_MDB
    };
    if (cached) launch(std::true_type{});
    else        launch(std::false_type{});
}

// ==================== 2-Stage Parallel Argmax ====================

__global__ void k_argmax_stage1(const float* __restrict__ logits, int64_t vocab,
                                float* __restrict__ tmp_vals, int* __restrict__ tmp_idx) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;

    float mx = -1e30f;
    int arg = 0;
    for (; i < vocab; i += stride) {
        float v = logits[i];
        if (v > mx || (v == mx && (int)i < arg)) { mx = v; arg = (int)i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int oi = __shfl_xor_sync(0xffffffff, arg, off);
        if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = mx; si[warp] = arg; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { tmp_vals[blockIdx.x] = v; tmp_idx[blockIdx.x] = idx; }
    }
}

__global__ void k_argmax_stage2(const float* __restrict__ tmp_vals, const int* __restrict__ tmp_idx,
                                int n, int* __restrict__ d_out) {
    int tid = threadIdx.x; // 256
    int warp = tid >> 5;
    int lane = tid & 31;
    float mx = (tid < n) ? tmp_vals[tid] : -1e30f;
    int arg = (tid < n) ? tmp_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int oi = __shfl_xor_sync(0xffffffff, arg, off);
        if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = mx; si[warp] = arg; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) *d_out = idx;
    }
}

void argmax_cuda(const float* logits, int64_t vocab,
                 float* tmp_vals, int* tmp_idx, int* d_out, cudaStream_t s) {
    k_argmax_stage1<<<256, 256, 0, s>>>(logits, vocab, tmp_vals, tmp_idx);
    k_argmax_stage2<<<1, 256, 0, s>>>(tmp_vals, tmp_idx, 256, d_out);
}

__global__ void k_argmax_stage1_batch(const float* __restrict__ logits, int64_t vocab,
                                      float* __restrict__ tmp_vals, int* __restrict__ tmp_idx) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;
    const float* lb = logits + (int64_t)b * vocab;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + tid;

    float mx = -1e30f;
    int arg = 0;
    for (; i < vocab; i += stride) {
        float v = lb[i];
        if (v > mx || (v == mx && (int)i < arg)) { mx = v; arg = (int)i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int oi = __shfl_xor_sync(0xffffffff, arg, off);
        if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = mx; si[warp] = arg; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) {
            tmp_vals[b * 256 + blockIdx.x] = v;
            tmp_idx[b * 256 + blockIdx.x] = idx;
        }
    }
}

__global__ void k_argmax_stage2_batch(const float* __restrict__ tmp_vals, const int* __restrict__ tmp_idx,
                                      int n, int* __restrict__ d_out) {
    int tid = threadIdx.x; // 256
    int warp = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.x;
    const float* tv = tmp_vals + b * 256;
    const int* ti = tmp_idx + b * 256;
    float mx = (tid < n) ? tv[tid] : -1e30f;
    int arg = (tid < n) ? ti[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, mx, off);
        int oi = __shfl_xor_sync(0xffffffff, arg, off);
        if (ov > mx || (ov == mx && oi < arg)) { mx = ov; arg = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = mx; si[warp] = arg; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, v, off);
            int oi = __shfl_xor_sync(0xffffffff, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) d_out[b] = idx;
    }
}

__device__ void stage_copy(const uint8_t* src, uint8_t* dst_a, uint8_t* dst_b, int64_t n, bool two) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const bool vec = ((uintptr_t)src % 16u) == 0 && ((uintptr_t)dst_a % 16u) == 0 &&
                     (!two || ((uintptr_t)dst_b % 16u) == 0) && (n % 16) == 0;
    if (vec) {
        const int64_t n16 = n >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* a4 = reinterpret_cast<uint4*>(dst_a);
        uint4* b4 = two ? reinterpret_cast<uint4*>(dst_b) : nullptr;
        for (int64_t i = tid; i < n16; i += nt) {
            uint4 v = s4[i];
            a4[i] = v;
            if (two) b4[i] = v;
        }
        return;
    }
    for (int64_t i = tid; i < n; i += nt) {
        uint8_t v = src[i];
        dst_a[i] = v;
        if (two) dst_b[i] = v;
    }
}

// Parallel fast-hit check (1 barrier total on 100% cache hit), 2-chance CLOCK-LRU eviction, and batch deduplication.
__global__ void k_stage_experts(const int* __restrict__ topk,
                                const uint8_t* __restrict__ src_gate,
                                const uint8_t* __restrict__ src_up,
                                const uint8_t* __restrict__ src_down,
                                uint8_t* __restrict__ cache,
                                int* __restrict__ table,
                                int* __restrict__ slot_key,
                                uint8_t* __restrict__ ref_bit,
                                int* __restrict__ clock,
                                const uint8_t** __restrict__ gate_ptrs,
                                const uint8_t** __restrict__ up_ptrs,
                                const uint8_t** __restrict__ down_ptrs,
                                int layer, int n_experts, int k, int B, int n_slots,
                                int64_t slot_span, int64_t up_off, int64_t down_off,
                                int64_t gate_bytes, int64_t up_bytes, int64_t down_bytes) {
    const int tid = threadIdx.x;
    const int n = B * k; // <= 32 for MAX_BATCH=4, k=8
    __shared__ int sh_exp[32];
    __shared__ int sh_key[32];
    __shared__ int sh_slot[32];
    __shared__ int sh_miss[32];
    __shared__ int sh_any_miss;

    if (tid < 32) {
        int e = 0;
        int key = 0;
        int sl = -1;
        bool hit = true;
        if (tid < n) {
            e = topk[tid];
            if (e < 0 || e >= n_experts) e = 0;
            key = layer * n_experts + e;
            sl = table[key];
            hit = (sl >= 0 && sl < n_slots && slot_key[sl] == key);
            if (hit) {
                ref_bit[sl] = 1;
                uint8_t* cache_g = cache + (int64_t)sl * slot_span;
                gate_ptrs[tid] = cache_g;
                up_ptrs[tid]   = cache_g + up_off;
                down_ptrs[tid] = cache_g + down_off;
            }
        }
        sh_exp[tid] = e;
        sh_key[tid] = key;
        sh_slot[tid] = hit ? sl : -1;
        sh_miss[tid] = (tid < n && !hit) ? 1 : 0;
        unsigned miss_mask = __ballot_sync(0xFFFFFFFFu, (tid < n) && !hit);
        if (tid == 0) sh_any_miss = (miss_mask != 0u) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_any_miss) return;

    if (tid == 0) {
        // Pin slots used by hits in this step so they cannot be evicted
        for (int i = 0; i < n; ++i) {
            if (sh_slot[i] >= 0) ref_bit[sh_slot[i]] = 2;
        }
        int hand = clock[0];
        if (hand < 0 || hand >= n_slots) hand = 0;

        for (int i = 0; i < n; ++i) {
            if (!sh_miss[i]) continue;
            const int key = sh_key[i];
            int sl = table[key];
            if (sl >= 0 && sl < n_slots && slot_key[sl] == key) {
                sh_slot[i] = sl;
                sh_miss[i] = 0;
                ref_bit[sl] = 2;
                uint8_t* cache_g = cache + (int64_t)sl * slot_span;
                gate_ptrs[i] = cache_g;
                up_ptrs[i]   = cache_g + up_off;
                down_ptrs[i] = cache_g + down_off;
                continue;
            }
            int victim = -1;
            const int max_probe = 2 * n_slots + n + 4;
            for (int probe = 0; probe < max_probe; ++probe) {
                uint8_t rb = ref_bit[hand];
                if (rb == 2) {
                    // Pinned by current step
                } else if (rb == 1) {
                    ref_bit[hand] = 0; // Second chance
                } else {
                    victim = hand;
                    hand = (hand + 1 < n_slots) ? (hand + 1) : 0;
                    break;
                }
                hand = (hand + 1 < n_slots) ? (hand + 1) : 0;
            }
            if (victim < 0) {
                victim = hand;
                hand = (hand + 1 < n_slots) ? (hand + 1) : 0;
            }
            const int old = slot_key[victim];
            if (old >= 0 && old != key && table[old] == victim) {
                table[old] = -1;
            }
            slot_key[victim] = key;
            table[key] = victim;
            ref_bit[victim] = 2;
            sh_slot[i] = victim;

            uint8_t* cache_g = cache + (int64_t)victim * slot_span;
            gate_ptrs[i] = cache_g;
            up_ptrs[i]   = cache_g + up_off;
            down_ptrs[i] = cache_g + down_off;
        }
        clock[0] = hand;
        for (int i = 0; i < n; ++i) {
            if (sh_slot[i] >= 0) ref_bit[sh_slot[i]] = 1;
        }
    }
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        if (!sh_miss[i]) continue;
        const int exp = sh_exp[i];
        uint8_t* cache_g = cache + (int64_t)sh_slot[i] * slot_span;
        stage_copy(src_gate + (int64_t)exp * gate_bytes, cache_g, nullptr, gate_bytes, false);
        stage_copy(src_up + (int64_t)exp * up_bytes, cache_g + up_off, nullptr, up_bytes, false);
        stage_copy(src_down + (int64_t)exp * down_bytes, cache_g + down_off, nullptr, down_bytes, false);
    }
}

void stage_experts_cuda(const int* topk,
                        const uint8_t* src_gate, const uint8_t* src_up, const uint8_t* src_down,
                        uint8_t* cache, int* table, int* slot_key, uint8_t* ref_bit, int* clock,
                        const uint8_t** gate_ptrs, const uint8_t** up_ptrs, const uint8_t** down_ptrs,
                        int layer, int n_experts, int k, int B, int n_slots,
                        int64_t slot_span, int64_t up_off, int64_t down_off,
                        int64_t gate_bytes, int64_t up_bytes, int64_t down_bytes,
                        cudaStream_t s) {
    if (B <= 0 || k <= 0 || n_slots <= 0) return;
    k_stage_experts<<<1, 1024, 0, s>>>(topk, src_gate, src_up, src_down, cache, table, slot_key, ref_bit, clock,
                                      gate_ptrs, up_ptrs, down_ptrs,
                                      layer, n_experts, k, B, n_slots,
                                      slot_span, up_off, down_off, gate_bytes, up_bytes, down_bytes);
}

void argmax_batch_cuda(const float* logits, int64_t vocab,
                       float* tmp_vals, int* tmp_idx, int* d_out, int B, cudaStream_t s) {
    if (B <= 1) {
        argmax_cuda(logits, vocab, tmp_vals, tmp_idx, d_out, s);
        return;
    }
    k_argmax_stage1_batch<<<dim3(256, (unsigned)B), 256, 0, s>>>(logits, vocab, tmp_vals, tmp_idx);
    k_argmax_stage2_batch<<<(unsigned)B, 256, 0, s>>>(tmp_vals, tmp_idx, 256, d_out);
}

// ==================== Exact 3-Pass Radix Top-K (K <= 64, Graph-Capturable) ====================

__device__ __forceinline__ uint32_t float_to_ordered(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) return 0x80000000u;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (uint32_t)(-((int32_t)(u >> 31))) | 0x80000000u;
    return u ^ mask;
}

// Per-batch layout in d_scratch: hist[2048] + meta[8]
// meta: [0]=prefix, [1]=rem, [2]=strict, [3]=strict_pos, [4]=eq_pos, [5]=k_eff
__global__ void k_topk_init(int* __restrict__ scratch, int64_t vocab) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    int* sc = scratch + (int64_t)b * TOPK_SCRATCH_INTS_PER_B;
    for (int i = tid; i < 2048; i += 256) sc[i] = 0;
    if (tid == 0) {
        int* meta = sc + 2048;
        int k_eff = (vocab < TOPK_GPU_MAX) ? (int)vocab : TOPK_GPU_MAX;
        meta[0] = 0;
        meta[1] = k_eff;
        meta[2] = 0;
        meta[3] = 0;
        meta[4] = 0;
        meta[5] = k_eff;
    }
}

template <int SHIFT, uint32_t MASK, int CHK_SHIFT, int BINS>
__global__ void k_topk_hist_pass(const float* __restrict__ logits, int64_t vocab, int* __restrict__ scratch) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* lb = logits + (int64_t)b * vocab;
    int* sc = scratch + (int64_t)b * TOPK_SCRATCH_INTS_PER_B;
    int* hist = sc;
    const uint32_t target = (uint32_t)sc[2048];

    __shared__ int sh_h[BINS];
    for (int i = tid; i < BINS; i += 256) sh_h[i] = 0;
    __syncthreads();

    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        uint32_t key = float_to_ordered(lb[i]);
        if (CHK_SHIFT == 0 || ((key >> CHK_SHIFT) == target)) {
            uint32_t bin = (key >> SHIFT) & MASK;
            atomicAdd(&sh_h[bin], 1);
        }
    }
    __syncthreads();
    for (int i = tid; i < BINS; i += 256) {
        int c = sh_h[i];
        if (c > 0) atomicAdd(&hist[i], c);
    }
}

template <int BITS, int BINS>
__global__ void k_topk_find_pass(int* __restrict__ scratch) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    int* sc = scratch + (int64_t)b * TOPK_SCRATCH_INTS_PER_B;
    int* hist = sc;
    int* meta = sc + 2048;

    __shared__ int sh_h[BINS];
    for (int i = tid; i < BINS; i += 256) {
        sh_h[i] = hist[i];
        hist[i] = 0;
    }
    __syncthreads();

    if (tid < 32) {
        const int rem = meta[1];
        const int chunk_sz = BINS / 32; // 64 for 2048, 32 for 1024
        const int hi = BINS - 1 - tid * chunk_sz;
        const int lo = hi - chunk_sz + 1;

        int csum = 0;
        for (int bin = hi; bin >= lo; --bin) csum += sh_h[bin];

        // Inclusive prefix sum across warp lanes (descending bin order)
        int cum = csum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, cum, off);
            if (tid >= off) cum += up;
        }
        int prev_cum = cum - csum;

        if (prev_cum < rem && cum >= rem) {
            int acc = prev_cum;
            for (int bin = hi; bin >= lo; --bin) {
                int cnt = sh_h[bin];
                if (acc + cnt >= rem) {
                    meta[0] = (meta[0] << BITS) | bin;
                    meta[1] = rem - acc;
                    meta[2] += acc;
                    break;
                }
                acc += cnt;
            }
        }
    }
}

__global__ void k_topk_collect(const float* __restrict__ logits, int64_t vocab,
                               int* __restrict__ scratch,
                               float* __restrict__ out_vals, int* __restrict__ out_idx) {
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* lb = logits + (int64_t)b * vocab;
    int* sc = scratch + (int64_t)b * TOPK_SCRATCH_INTS_PER_B;
    int* meta = sc + 2048;

    const uint32_t kth_key = (uint32_t)meta[0];
    const int rem = meta[1];
    const int strict = meta[2];
    const int k_eff = meta[5];
    const int out_base = b * TOPK_GPU_MAX;

    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + tid; i < vocab; i += stride) {
        float v = lb[i];
        uint32_t key = float_to_ordered(v);
        if (key > kth_key) {
            int pos = atomicAdd(&meta[3], 1);
            if (pos < k_eff) {
                out_vals[out_base + pos] = v;
                out_idx[out_base + pos] = (int)i;
            }
        } else if (key == kth_key) {
            int eq_pos = atomicAdd(&meta[4], 1);
            if (eq_pos < rem) {
                int pos = strict + eq_pos;
                out_vals[out_base + pos] = v;
                out_idx[out_base + pos] = (int)i;
            }
        }
    }
}

__global__ void k_topk_sort64(int* __restrict__ scratch,
                              float* __restrict__ out_vals, int* __restrict__ out_idx) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..63
    const int* meta = scratch + (int64_t)b * TOPK_SCRATCH_INTS_PER_B + 2048;
    const int k_eff = meta[5];
    const int out_base = b * TOPK_GPU_MAX;

    __shared__ uint32_t sk[64];
    __shared__ float    sv[64];
    __shared__ int      si[64];

    float mv = (tid < k_eff) ? out_vals[out_base + tid] : -1e38f;
    int   mi = (tid < k_eff) ? out_idx[out_base + tid]  : 0x7FFFFFFF;
    uint32_t mk = (tid < k_eff) ? float_to_ordered(mv) : 0u;

    sk[tid] = mk;
    sv[tid] = mv;
    si[tid] = mi;
    __syncthreads();

    for (int sz = 2; sz <= 64; sz <<= 1) {
        for (int st = sz >> 1; st > 0; st >>= 1) {
            int p = tid ^ st;
            uint32_t pk = sk[p];
            float    pv = sv[p];
            int      pi = si[p];
            __syncthreads();
            bool i_am_low = (tid < p);
            bool up = ((tid & sz) == 0);
            bool want_better = (up == i_am_low);
            bool p_better = (pk > mk) || (pk == mk && pi < mi);
            if (want_better == p_better) {
                mk = pk;
                mv = pv;
                mi = pi;
            }
            sk[tid] = mk;
            sv[tid] = mv;
            si[tid] = mi;
            __syncthreads();
        }
    }

    out_vals[out_base + tid] = mv;
    out_idx[out_base + tid] = mi;
}

void topk_logits_cuda(const float* logits, int64_t vocab, int* d_scratch,
                      float* out_vals, int* out_idx, cudaStream_t s) {
    topk_logits_batch_cuda(logits, vocab, d_scratch, out_vals, out_idx, 1, s);
}

void topk_logits_batch_cuda(const float* logits, int64_t vocab, int* d_scratch,
                            float* out_vals, int* out_idx, int B, cudaStream_t s) {
    if (B <= 0 || vocab <= 0) return;
    k_topk_init<<<(unsigned)B, 256, 0, s>>>(d_scratch, vocab);
    k_topk_hist_pass<21, 0x7FFu, 0, 2048><<<dim3(128, (unsigned)B), 256, 0, s>>>(logits, vocab, d_scratch);
    k_topk_find_pass<11, 2048><<<(unsigned)B, 256, 0, s>>>(d_scratch);
    k_topk_hist_pass<10, 0x7FFu, 21, 2048><<<dim3(128, (unsigned)B), 256, 0, s>>>(logits, vocab, d_scratch);
    k_topk_find_pass<11, 2048><<<(unsigned)B, 256, 0, s>>>(d_scratch);
    k_topk_hist_pass<0, 0x3FFu, 10, 1024><<<dim3(128, (unsigned)B), 256, 0, s>>>(logits, vocab, d_scratch);
    k_topk_find_pass<10, 1024><<<(unsigned)B, 256, 0, s>>>(d_scratch);
    k_topk_collect<<<dim3(128, (unsigned)B), 256, 0, s>>>(logits, vocab, d_scratch, out_vals, out_idx);
    k_topk_sort64<<<(unsigned)B, 64, 0, s>>>(d_scratch, out_vals, out_idx);
}

__global__ void k_record_ts(uint64_t* dst, int idx) {
    if (threadIdx.x == 0) {
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        dst[idx] = t;
    }
}

void record_ts_cuda(uint64_t* d_ts, int idx, cudaStream_t s) {
    k_record_ts<<<1, 1, 0, s>>>(d_ts, idx);
}
