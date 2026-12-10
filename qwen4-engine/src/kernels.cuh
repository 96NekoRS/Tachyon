#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "gguf.h"

// Q8_1 activation quantization block (32 elements, matches ggml block_q8_1: 36 bytes)
struct alignas(4) BlockQ8_1 {
    uint32_t ds;     // packed half2 (d, d * sum(qs))
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

// ---- reference / utility ----
void dequant_row_cuda(const uint8_t* src, float* dst, int64_t n, GgmlType t, cudaStream_t s);
void bf16_to_f32_cuda(const void* src, float* dst, int64_t n, cudaStream_t s);
void quantize_q8_1_cuda(const float* x, BlockQ8_1* y, int64_t n, cudaStream_t s);

// ---- fast GEMV / Batched GEMM: y = W x ----
// Uses x_f32 for F32/F16/BF16 weights, x_q8 for all quantized weights.
void gemv_cuda(const void* w, GgmlType wt, const float* x_f32, const BlockQ8_1* x_q8,
               float* y, int64_t out, int64_t in, cudaStream_t s);

void gemm_batch_cuda(const void* w, GgmlType wt, const float* x_f32, const BlockQ8_1* x_q8,
                     float* y, int64_t out, int64_t in, int B, cudaStream_t s);

// ---- hyper-connections ----
void hc_pre_cuda(float* d_hc, const float* w_norm,
                 const void* w_down_inject, GgmlType di_t,
                 const void* w_up, GgmlType up_t,
                 float* d_hc_normed, BlockQ8_1* d_hc_normed_q8,
                 float* d_hc_down, BlockQ8_1* d_hc_down_q8,
                 float* d_hc_inj_w,
                 float* d_x, BlockQ8_1* d_x_q8,
                 int64_t hc, int64_t hidden, int64_t low_rank,
                 bool has_inject, float eps, cudaStream_t s,
                 const float* post_block_out = nullptr);

void hc_pre_batch_cuda(float* d_hc, const float* w_norm,
                       const void* w_down_inject, GgmlType di_t,
                       const void* w_up, GgmlType up_t,
                       float* d_hc_normed, BlockQ8_1* d_hc_normed_q8,
                       float* d_hc_down, BlockQ8_1* d_hc_down_q8,
                       float* d_hc_inj_w,
                       float* d_x, BlockQ8_1* d_x_q8,
                       int64_t hc, int64_t hidden, int64_t low_rank,
                       bool has_inject, float eps, int B, cudaStream_t s,
                       const float* post_block_out = nullptr);

void hc_post_cuda(float* d_hc, const float* block_out, const float* d_hc_inj_w,
                  int64_t hc, int64_t hidden, cudaStream_t s);

void broadcast_hc_cuda(const float* x, float* hc, int64_t hc_count, int64_t n, cudaStream_t s);
void broadcast_hc_batch_cuda(const float* x, float* hc, int64_t hc_count, int64_t n, int B, cudaStream_t s);

// ---- MTP blk.40 [e_norm(hidden); h_norm(hc*hidden)] -> eh_proj -> res_hc(hc*hidden) ----
void mtp_eh_proj_cuda(const float* d_emb, const float* d_h,
                      const float* w_enorm, const float* w_hnorm,
                      const void* w_eh_proj, GgmlType eh_t,
                      BlockQ8_1* d_eh_q8, float* d_hc_out,
                      int64_t hc, int64_t hidden, float eps, cudaStream_t s);

// ---- full attention (GQA + QK RMSNorm + partial NeoX RoPE + Paged INT8 KV + Split-K Online Softmax + Gate) ----
static constexpr int KV_PAGE_TOKENS = 2048;
static constexpr int KV_PAGE_SHIFT  = 11;
static constexpr int KV_PAGE_MASK   = KV_PAGE_TOKENS - 1;
static constexpr int ATTN_SPLITS    = 8;

void qk_norm_rope_kvstore_cuda(const float* qbuf, const float* kbuf, const float* vbuf,
                               const float* q_norm_w, const float* k_norm_w,
                               float* d_q, float* d_gate,
                               int8_t* const* d_k_pages, int8_t* const* d_v_pages,
                               __half* const* d_k_scales, __half* const* d_v_scales,
                               const int* d_pos, int64_t full_i,
                               int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                               int64_t rope_dim, float rope_base, float eps, cudaStream_t s);

void qk_norm_rope_kvstore_batch_cuda(const float* qbuf, const float* kbuf, const float* vbuf,
                                     const float* q_norm_w, const float* k_norm_w,
                                     float* d_q, float* d_gate,
                                     int8_t* const* d_k_pages, int8_t* const* d_v_pages,
                                     __half* const* d_k_scales, __half* const* d_v_scales,
                                     const int* d_pos, int64_t full_i,
                                     int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                     int64_t rope_dim, float rope_base, float eps, int B, cudaStream_t s);

void attn_decode_gqa_gated_q8_cuda(const float* d_q, const float* d_gate,
                                   const int8_t* const* d_k_pages, const int8_t* const* d_v_pages,
                                   const __half* const* d_k_scales, const __half* const* d_v_scales,
                                   float* d_out, BlockQ8_1* d_out_q8,
                                   float* d_split_m, float* d_split_l, float* d_split_o,
                                   const int* d_pos, int64_t full_i,
                                   int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                   float scale, cudaStream_t s);

void attn_decode_gqa_gated_q8_batch_cuda(const float* d_q, const float* d_gate,
                                         const int8_t* const* d_k_pages, const int8_t* const* d_v_pages,
                                         const __half* const* d_k_scales, const __half* const* d_v_scales,
                                         float* d_out, BlockQ8_1* d_out_q8,
                                         float* d_split_m, float* d_split_l, float* d_split_o,
                                         const int* d_pos, int64_t full_i,
                                         int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                                         float scale, int B, cudaStream_t s);

// ---- GatedDeltaNet linear attention ----
void ssm_conv1d_silu_cuda(const float* qkv_in, const float* conv_w,
                          float* conv_state, float* qkv_out,
                          int64_t channels, int64_t kernel_size, cudaStream_t s);

void ssm_conv1d_silu_ring_batch_cuda(const float* qkv_in, const float* conv_w,
                                     float* conv_state_base, int64_t conv_slot_stride,
                                     int64_t lin_offset, const int* d_ring_slot,
                                     float* qkv_out, int64_t channels, int64_t qkv_in_stride,
                                     int B, cudaStream_t s);

void gdn_decode_cuda(const float* qkv_conv, const float* ba,
                     const float* ssm_a, const float* dt_bias,
                     float* state, float* out,
                     int64_t n_k_heads, int64_t n_v_heads,
                     int64_t state_size, float eps, cudaStream_t s);

void gdn_decode_ring_batch_cuda(const float* qkv_conv, const float* ba,
                                const float* ssm_a, const float* dt_bias,
                                float* ssm_base, int64_t ssm_slot_stride,
                                int64_t lin_offset, const int* d_ring_slot,
                                float* out, int64_t n_k_heads, int64_t n_v_heads,
                                int64_t state_size, float eps, int B, cudaStream_t s);

void gdn_norm_gated_q8_cuda(const float* gdn_out, const float* ssm_norm_w, const float* z,
                            float* d_out, BlockQ8_1* d_out_q8,
                            int64_t n_v_heads, int64_t head_dim, float eps, cudaStream_t s);

void gdn_norm_gated_q8_batch_cuda(const float* gdn_out, const float* ssm_norm_w,
                                  const float* qkv_buf, int64_t qkv_buf_stride, int64_t conv_ch,
                                  float* d_out, BlockQ8_1* d_out_q8,
                                  int64_t n_v_heads, int64_t head_dim, float eps, int B, cudaStream_t s);

// ---- PLE (Per-Layer Embedding at blk.1) ----
void ple_gate_conv_add_cuda(const float* ple_k, const float* ple_v,
                            const float* norm_k_w, const float* norm_q_w, const float* norm_conv_w,
                            const float* conv_w_f32, float* conv_state,
                            float* d_hc, float* scratch_normed_k, float* scratch_normed_q,
                            float* scratch_gated, float* scratch_normed_g,
                            int64_t hc, int64_t hidden, int64_t conv_kernel, int64_t conv_dil,
                            float eps, cudaStream_t s);

void ple_gate_conv_add_ring_batch_cuda(const float* ple_k, const float* ple_v,
                                       const float* norm_k_w, const float* norm_q_w, const float* norm_conv_w,
                                       const float* conv_w_f32, float* conv_state_base, int64_t ple_slot_stride,
                                       const int* d_ring_slot,
                                       float* d_hc, float* scratch_gated, float* scratch_normed_g,
                                       int64_t hc, int64_t hidden, float eps, int B, cudaStream_t s);

// ---- MoE + Shared Expert ----
void router_topk_cuda(const float* scores, int* out_idx, float* out_w,
                      int64_t n_experts, int k, bool norm_topk, cudaStream_t s);

void router_topk_batch_cuda(const float* scores, int* out_idx, float* out_w,
                            int64_t n_experts, int k, bool norm_topk, int B, cudaStream_t s);

void moe_gate_up_swiglu_q8_cuda(const void* w_gate, GgmlType gate_t,
                                const void* w_up, GgmlType up_t,
                                const BlockQ8_1* x_q8, BlockQ8_1* out_q8,
                                const int* topk_idx, int k,
                                int64_t moe_inter, int64_t hidden, cudaStream_t s,
                                const uint8_t* const* gate_bases = nullptr,
                                const uint8_t* const* up_bases = nullptr);

void moe_gate_up_swiglu_q8_batch_cuda(const void* w_gate, GgmlType gate_t,
                                      const void* w_up, GgmlType up_t,
                                      const BlockQ8_1* x_q8, BlockQ8_1* out_q8,
                                      const int* topk_idx, int k,
                                      int64_t moe_inter, int64_t hidden, int B, cudaStream_t s,
                                      const uint8_t* const* gate_bases = nullptr,
                                      const uint8_t* const* up_bases = nullptr);

void shexp_gate_up_swiglu_q8_cuda(const void* w_gate, GgmlType gate_t,
                                  const void* w_up, GgmlType up_t,
                                  const float* w_gate_inp,
                                  const float* x_f32, const BlockQ8_1* x_q8,
                                  BlockQ8_1* out_q8, float* out_shexp_gate,
                                  int64_t shexp_inter, int64_t hidden, cudaStream_t s);

void shexp_gate_up_swiglu_q8_batch_cuda(const void* w_gate, GgmlType gate_t,
                                        const void* w_up, GgmlType up_t,
                                        const float* w_gate_inp,
                                        const float* x_f32, const BlockQ8_1* x_q8,
                                        BlockQ8_1* out_q8, int64_t out_slot_stride_blks,
                                        float* out_shexp_gate,
                                        int64_t shexp_inter, int64_t hidden, int B, cudaStream_t s);

void moe_down_shexp_hc_combine_cuda(const void* w_down_exps, GgmlType down_t,
                                    const void* w_down_shexp, GgmlType shexp_t,
                                    const BlockQ8_1* act_q8,
                                    const int* topk_idx, const float* topk_w,
                                    const float* shexp_gate,
                                    float* d_hc, const float* d_hc_inj_w,
                                    int k, int64_t moe_inter, int64_t hidden,
                                    int64_t hc, cudaStream_t s,
                                    const uint8_t* const* down_bases = nullptr);

// Copy the routed experts for this step into a compact VRAM buffer.
// Hits stay in the resident cache; misses are copied once from host-mapped weights.
void stage_experts_cuda(const int* topk,
                        const uint8_t* src_gate, const uint8_t* src_up, const uint8_t* src_down,
                        uint8_t* cache, int* table, int* slot_key, uint8_t* ref_bit, int* clock,
                        const uint8_t** gate_ptrs, const uint8_t** up_ptrs, const uint8_t** down_ptrs,
                        int layer, int n_experts, int k, int B, int n_slots,
                        int64_t slot_span, int64_t up_off, int64_t down_off,
                        int64_t gate_bytes, int64_t up_bytes, int64_t down_bytes,
                        cudaStream_t s);

void moe_down_shexp_hc_combine_batch_cuda(const void* w_down_exps, GgmlType down_t,
                                          const void* w_down_shexp, GgmlType shexp_t,
                                          const BlockQ8_1* act_q8,
                                          const int* topk_idx, const float* topk_w,
                                          const float* shexp_gate,
                                          float* d_hc, const float* d_hc_inj_w,
                                          int k, int64_t moe_inter, int64_t hidden,
                                          int64_t hc, int B, cudaStream_t s,
                                          const uint8_t* const* down_bases = nullptr);

// ---- sampler ----
static constexpr int TOPK_GPU_MAX = 64;
static constexpr int TOPK_SCRATCH_INTS_PER_B = 2048 + 8;

void argmax_cuda(const float* logits, int64_t vocab,
                 float* tmp_vals, int* tmp_idx, int* d_out, cudaStream_t s);

void argmax_batch_cuda(const float* logits, int64_t vocab,
                       float* tmp_vals, int* tmp_idx, int* d_out, int B, cudaStream_t s);

void topk_logits_cuda(const float* logits, int64_t vocab, int* d_scratch,
                      float* out_vals, int* out_idx, cudaStream_t s);

void topk_logits_batch_cuda(const float* logits, int64_t vocab, int* d_scratch,
                            float* out_vals, int* out_idx, int B, cudaStream_t s);

// ---- GPU nanosecond timer (graph-capturable) ----
void record_ts_cuda(uint64_t* d_ts, int idx, cudaStream_t s);
