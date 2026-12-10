#pragma once
#include "gguf.h"
#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <vector>
#include <string>
#include <unordered_map>

struct ModelConfig {
    int64_t n_layer = 40;
    int64_t n_embd = 2048;
    int64_t n_expert = 256;
    int64_t n_expert_used = 8;
    int64_t moe_inter = 512;
    int64_t shexp_inter = 512;
    int64_t hc_count = 4;
    int64_t hc_low_rank = 256;
    int64_t full_attn_interval = 4;
    int64_t n_head = 16;
    int64_t n_head_kv = 2;
    int64_t head_dim = 256;
    int64_t rope_dim = 64;
    float rope_base = 1e7f;
    int rope_sections[4] = {11, 11, 10, 0};
    int64_t vocab = 248320;
    float rms_eps = 1e-6f;
    // linear attention
    int64_t ssm_state = 128;
    int64_t ssm_n_k_head = 16;
    int64_t ssm_n_v_head = 32;
    int64_t conv_kernel = 4;
    // PLE
    int64_t ple_layer = -1;
    int64_t ple_ngram_size = 3;
    int64_t ple_heads_per_ngram = 8;
    int64_t ple_n_heads = 16;
    int64_t ple_conv_kernel = 4;
    int64_t ple_embd_dim = 128;
    uint32_t ple_eos_token = 248044;
};

struct LayerWeights {
    // hyper-connection attn
    const float* hc_attn_norm = nullptr;
    const uint8_t* hc_attn_down_inject = nullptr; GgmlType hc_attn_di_t = GGML_TYPE_F32;
    const uint8_t* hc_attn_up = nullptr; GgmlType hc_attn_up_t = GGML_TYPE_F32;
    // full attention
    bool full = false;
    const uint8_t* attn_q = nullptr; GgmlType attn_q_t = GGML_TYPE_F32;
    const uint8_t* attn_k = nullptr; GgmlType attn_k_t = GGML_TYPE_F32;
    const uint8_t* attn_v = nullptr; GgmlType attn_v_t = GGML_TYPE_F32;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;
    const uint8_t* attn_output = nullptr; GgmlType attn_output_t = GGML_TYPE_F32;
    // linear attention
    const uint8_t* qkv_gate = nullptr; GgmlType qkv_gate_t = GGML_TYPE_F32;
    const float* ssm_conv = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_dt_bias = nullptr;
    const uint8_t* ssm_beta_alpha = nullptr; GgmlType ssm_ba_t = GGML_TYPE_F32;
    const float* ssm_norm = nullptr;
    const uint8_t* ssm_out = nullptr; GgmlType ssm_out_t = GGML_TYPE_F32;
    // PLE
    bool has_ple = false;
    const uint8_t* ple_key = nullptr; GgmlType ple_key_t = GGML_TYPE_F32;
    const uint8_t* ple_value = nullptr; GgmlType ple_value_t = GGML_TYPE_F32;
    const float* ple_norm_key = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
    float* ple_conv1d_f32 = nullptr;
    // MoE
    const uint8_t* router = nullptr; GgmlType router_t = GGML_TYPE_F32;
    const uint8_t* gate_exps = nullptr; GgmlType gate_exps_t = GGML_TYPE_F32;
    const uint8_t* up_exps = nullptr; GgmlType up_exps_t = GGML_TYPE_F32;
    const uint8_t* down_exps = nullptr; GgmlType down_exps_t = GGML_TYPE_F32;
    const uint8_t* gate_shexp = nullptr; GgmlType gate_shexp_t = GGML_TYPE_F32;
    const uint8_t* up_shexp = nullptr; GgmlType up_shexp_t = GGML_TYPE_F32;
    const uint8_t* down_shexp = nullptr; GgmlType down_shexp_t = GGML_TYPE_F32;
    const float* gate_inp_shexp = nullptr;
    // hyper-connection ffn
    const float* hc_ffn_norm = nullptr;
    const uint8_t* hc_ffn_down_inject = nullptr; GgmlType hc_ffn_di_t = GGML_TYPE_F32;
    const uint8_t* hc_ffn_up = nullptr; GgmlType hc_ffn_up_t = GGML_TYPE_F32;
};

struct MtpWeights {
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const uint8_t* eh_proj = nullptr; GgmlType eh_proj_t = GGML_TYPE_Q4_K;

    const float* hc_attn_norm = nullptr;
    const uint8_t* hc_attn_down_inject = nullptr; GgmlType hc_attn_di_t = GGML_TYPE_Q4_K;
    const uint8_t* hc_attn_up = nullptr; GgmlType hc_attn_up_t = GGML_TYPE_Q4_K;

    const uint8_t* attn_q = nullptr; GgmlType attn_q_t = GGML_TYPE_Q4_K;
    const uint8_t* attn_k = nullptr; GgmlType attn_k_t = GGML_TYPE_Q4_K;
    const uint8_t* attn_v = nullptr; GgmlType attn_v_t = GGML_TYPE_Q4_K;
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;
    const uint8_t* attn_output = nullptr; GgmlType attn_output_t = GGML_TYPE_Q4_K;

    const float* hc_ffn_norm = nullptr;
    const uint8_t* hc_ffn_down_inject = nullptr; GgmlType hc_ffn_di_t = GGML_TYPE_Q4_K;
    const uint8_t* hc_ffn_up = nullptr; GgmlType hc_ffn_up_t = GGML_TYPE_Q4_K;

    const uint8_t* router = nullptr; GgmlType router_t = GGML_TYPE_F32;
    const uint8_t* gate_exps = nullptr; GgmlType gate_exps_t = GGML_TYPE_Q4_K;
    const uint8_t* up_exps = nullptr; GgmlType up_exps_t = GGML_TYPE_Q4_K;
    const uint8_t* down_exps = nullptr; GgmlType down_exps_t = GGML_TYPE_Q4_K;
    const uint8_t* gate_shexp = nullptr; GgmlType gate_shexp_t = GGML_TYPE_Q4_K;
    const uint8_t* up_shexp = nullptr; GgmlType up_shexp_t = GGML_TYPE_Q4_K;
    const uint8_t* down_shexp = nullptr; GgmlType down_shexp_t = GGML_TYPE_Q4_K;
    const float* gate_inp_shexp = nullptr;

    const float* hc_head_norm = nullptr;
    const uint8_t* hc_head_down = nullptr; GgmlType hc_head_down_t = GGML_TYPE_Q4_K;
    const uint8_t* hc_head_up = nullptr; GgmlType hc_head_up_t = GGML_TYPE_Q4_K;
};

struct MtpStats {
    int64_t rounds = 0;
    int64_t drafted = 0;
    int64_t accepted = 0;
    int64_t emitted = 0;
};

struct ProfileBreakdown {
    double cpu_prep_ms = 0.0;
    double ple_gpu_ms = 0.0;
    double hc_ms = 0.0;
    double full_attn_ms = 0.0;
    double gdn_ms = 0.0;
    double moe_ms = 0.0;
    double lm_head_ms = 0.0;
    double sample_ms = 0.0;
    double total_ms = 0.0;
};

class Model {
public:
    static constexpr int MAX_BATCH = 4;
    static constexpr int RING_SLOTS = 4;
    static constexpr int MAX_CHECKPOINTS = 3;

    struct StateCheckpoint {
        std::vector<int> tokens;
        bool mtp_kv_valid = false;
        std::vector<float> ssm;
        std::vector<float> conv;
        std::vector<float> ple_conv;
        std::vector<float> h_pending;
    };

    Model() = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    ~Model();

    bool load(const std::string& path, int ctx_len = 2048,
              const std::string& ple_path = "", bool use_ple = true);
    void unload();
    void reset();

    int prefill_and_sample(const std::vector<int>& ids, float temp = 0.0f, int top_k = 20, float top_p = 0.95f,
                           bool use_graph = true, bool track_mtp = false,
                           int* out_reused_tokens = nullptr, int checkpoint_split_pos = -1);
    void save_checkpoint();
    int restore_prefix(const std::vector<int>& ids, bool need_mtp);
    int forward(int token, float temp = 0.0f, int top_k = 20, float top_p = 0.95f,
                bool use_graph = true, bool track_mtp = false);
    int step_mtp(int current_tok, int K, std::vector<int>& out_new_tokens,
                 MtpStats* stats = nullptr, bool use_graph = true);
    int step_mtp_sampled(int current_tok, int K, float temp, int top_k, float top_p,
                         std::vector<int>& out_new_tokens, MtpStats* stats = nullptr,
                         bool use_graph = true);
    int forward_profile(int token, ProfileBreakdown& stats);
    bool debug_verify_batch_vs_seq(const std::vector<int>& prefix, const std::vector<int>& probe,
                                   int& out_argmax_mismatches, double& out_max_abs_diff, double& out_min_cos);

    const ModelConfig& cfg() const { return cfg_; }
    const GgufFile& gguf() const { return gguf_; }
    int64_t seq_len() const { return seq_; }
    bool ple_enabled() const { return ple_active_; }
    bool mtp_enabled() const { return mtp_loaded_; }
    size_t vram_weights_bytes() const { return vram_weights_bytes_; }
    size_t pinned_weights_bytes() const { return pinned_weights_bytes_; }

private:
    GgufFile gguf_;
    PleNgramFile ple_file_;
    ModelConfig cfg_;
    int64_t seq_ = 0;
    int ctx_len_ = 0;
    bool ple_active_ = false;
    bool mtp_loaded_ = false;
    bool expert_cache_on_ = false;
    std::vector<bool> layer_expert_cached_;
    int n_cache_slots_ = 0;
    int64_t slot_span_ = 0;
    int64_t cache_up_off_ = 0;
    int64_t cache_down_off_ = 0;
    std::vector<int64_t> layer_gate_bytes_;
    std::vector<int64_t> layer_up_bytes_;
    std::vector<int64_t> layer_down_bytes_;
    int ring_slot_ = 0;
    uint64_t rng_state_ = 0x9E3779B97F4A7C15ULL;

    cudaStream_t stream_ = nullptr;
    cudaStream_t stream_aux_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr;
    cudaEvent_t ev_join_ = nullptr;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    cudaGraph_t graph_sample_ = nullptr;
    cudaGraphExec_t graph_sample_exec_ = nullptr;
    cudaGraph_t graph_sample_topk_ = nullptr;
    cudaGraphExec_t graph_sample_topk_exec_ = nullptr;
    cudaGraph_t graph_mtp_draft_ = nullptr;
    cudaGraphExec_t graph_mtp_draft_exec_ = nullptr;
    cudaGraph_t graph_mtp_draft_topk_ = nullptr;
    cudaGraphExec_t graph_mtp_draft_topk_exec_ = nullptr;
    cudaGraph_t graph_mtp_kv_ = nullptr;
    cudaGraphExec_t graph_mtp_kv_exec_ = nullptr;
    cudaGraph_t graph_verify_[MAX_BATCH + 1] = {};
    cudaGraphExec_t graph_verify_exec_[MAX_BATCH + 1] = {};
    cudaGraph_t graph_verify_topk_[MAX_BATCH + 1] = {};
    cudaGraphExec_t graph_verify_topk_exec_[MAX_BATCH + 1] = {};
    cudaGraph_t graph_prefill1_ = nullptr;
    cudaGraphExec_t graph_prefill1_exec_ = nullptr;
    cudaGraph_t graph_prefill1_mtp_ = nullptr;
    cudaGraphExec_t graph_prefill1_mtp_exec_ = nullptr;
    cudaGraph_t graph_prefill4_ = nullptr;
    cudaGraphExec_t graph_prefill4_exec_ = nullptr;
    cudaGraph_t graph_prefill4_mtp_ = nullptr;
    cudaGraphExec_t graph_prefill4_mtp_exec_ = nullptr;

    std::unordered_map<std::string, void*> dev_;
    std::vector<void*> vram_allocs_;
    std::vector<void*> host_allocs_;
    size_t vram_weights_bytes_ = 0;
    size_t pinned_weights_bytes_ = 0;
    std::vector<LayerWeights> layers_;
    MtpWeights mtp_;

    // Global head weights
    const float* output_hc_norm_ = nullptr;
    const uint8_t* output_hc_down_ = nullptr; GgmlType output_hc_down_t_ = GGML_TYPE_BF16;
    const uint8_t* output_hc_up_ = nullptr; GgmlType output_hc_up_t_ = GGML_TYPE_BF16;
    const uint8_t* output_w_ = nullptr; GgmlType output_t_ = GGML_TYPE_Q6_K;
    const uint8_t* token_embd_host_ = nullptr; GgmlType token_embd_t_ = GGML_TYPE_BF16;

    // Pinned host IO buffers (fixed addresses for CUDA Graph capture)
    float* h_emb_batch_ = nullptr;
    float* h_ple_batch_ = nullptr;
    int* h_pos_ = nullptr;
    int* h_ring_slot_ = nullptr;
    int* h_mtp_pos_ = nullptr;
    int* h_mtp_catchup_pos_ = nullptr;
    int* h_sampled_tok_ = nullptr;
    int* h_sampled_batch_ = nullptr;
    float* h_topk_vals_ = nullptr;
    int* h_topk_idx_ = nullptr;
    std::vector<float> h_logits_;
    std::vector<int> token_history_;
    std::vector<int> kv_tokens_;
    int64_t mtp_kv_valid_len_ = 0;
    std::vector<StateCheckpoint> checkpoints_;

    // Device persistent paged INT8 KV state + 4-slot ring buffers for GDN/PLE rollback
    int max_kv_pages_ = 0;
    int kv_pages_allocated_ = 0;
    bool has_mtp_kv_ = false;
    bool kv_host_spilled_logged_ = false;
    int8_t** d_k_pages_ = nullptr;
    int8_t** d_v_pages_ = nullptr;
    __half** d_k_scales_ = nullptr;
    __half** d_v_scales_ = nullptr;
    int8_t** d_k_pages_mtp_ = nullptr;
    int8_t** d_v_pages_mtp_ = nullptr;
    __half** d_k_scales_mtp_ = nullptr;
    __half** d_v_scales_mtp_ = nullptr;
    std::vector<int8_t*> h_k_pages_;
    std::vector<int8_t*> h_v_pages_;
    std::vector<__half*> h_k_scales_;
    std::vector<__half*> h_v_scales_;
    std::vector<int8_t*> h_k_pages_mtp_;
    std::vector<int8_t*> h_v_pages_mtp_;
    std::vector<__half*> h_k_scales_mtp_;
    std::vector<__half*> h_v_scales_mtp_;
    float* d_attn_split_m_ = nullptr;
    float* d_attn_split_l_ = nullptr;
    float* d_attn_split_o_ = nullptr;
    float* d_ssm_ = nullptr;
    float* d_conv_state_ = nullptr;
    float* d_ple_conv_state_ = nullptr;
    int64_t ssm_slot_stride_ = 0;
    int64_t conv_slot_stride_ = 0;
    int64_t ple_slot_stride_ = 0;

    // MTP state
    float* d_h_pending_ = nullptr;
    float* d_h_mtp_ = nullptr;
    float* d_hc_mtp_ = nullptr;
    float* d_mtp_emb_ = nullptr;
    BlockQ8_1* d_mtp_eh_q8_ = nullptr;
    float* d_emb_batch_ = nullptr;

    // Device per-step scratch buffers (sized for MAX_BATCH)
    float* d_x_ = nullptr;
    BlockQ8_1* d_x_q8_ = nullptr;
    float* d_hc_ = nullptr;
    float* d_hc_normed_ = nullptr;
    BlockQ8_1* d_hc_normed_q8_ = nullptr;
    float* d_hc_down_ = nullptr;
    BlockQ8_1* d_hc_down_q8_ = nullptr;
    float* d_hc_inj_w_ = nullptr;

    float* d_qkv_buf_ = nullptr;
    float* d_qkv_conv_ = nullptr;
    float* d_q_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_k_tmp_ = nullptr;
    float* d_v_tmp_ = nullptr;
    float* d_attn_out_ = nullptr;
    BlockQ8_1* d_attn_q8_ = nullptr;
    float* d_ba_ = nullptr;

    float* d_ple_in_ = nullptr;
    float* d_ple_k_ = nullptr;
    float* d_ple_v_ = nullptr;
    float* d_ple_gated_ = nullptr;
    float* d_ple_normed_ = nullptr;

    float* d_router_ = nullptr;
    int* d_topk_idx_ = nullptr;
    float* d_topk_w_ = nullptr;
    uint8_t* d_expert_cache_ = nullptr;
    int* d_expert_table_ = nullptr;
    int* d_expert_slot_key_ = nullptr;
    uint8_t* d_expert_ref_ = nullptr;
    int* d_expert_clock_ = nullptr;
    const uint8_t** d_gate_ptrs_ = nullptr;
    const uint8_t** d_up_ptrs_ = nullptr;
    const uint8_t** d_down_ptrs_ = nullptr;
    float* d_moe_shexp_act_ = nullptr;
    BlockQ8_1* d_moe_shexp_q8_ = nullptr;
    float* d_shexp_gate_ = nullptr;

    float* d_logits_ = nullptr;
    float* d_argmax_vals_ = nullptr;
    int* d_argmax_idx_ = nullptr;
    int* d_topk_scratch_ = nullptr;
    float* d_topk_vals_ = nullptr;
    int* d_topk_idx_out_ = nullptr;
    int* d_pos_ = nullptr;
    int* d_ring_slot_ = nullptr;
    int* d_mtp_pos_ = nullptr;
    int* d_sampled_tok_ = nullptr;
    int* d_sampled_batch_ = nullptr;

    int64_t n_full_ = 0, n_linear_ = 0;

    const uint8_t* tens(const std::string& name, GgmlType& t) const;
    const float* tensf(const std::string& name) const;
    bool upload_tensor(const std::string& name, size_t& vram_budget, bool prefer_vram);
    bool ensure_kv_pages(int64_t needed_tokens);
    void dequant_token_emb(int token, float* dst) const;
    void compute_ple_rows(int token, const int* extra_hist, int n_extra, int64_t* rows_16) const;
    void prepare_host_inputs(int token);
    enum class LogitsMode { None, Full, Argmax, TopK };

    void bind_moe(const LayerWeights& L, int layer, int B,
                  const uint8_t*& gate, const uint8_t*& up, const uint8_t*& down, const int*& idx);
    void enqueue_trunk_layers(int B, LogitsMode mode);
    void enqueue_forward(LogitsMode mode);
    void enqueue_forward_batch(int B, LogitsMode mode);
    void enqueue_mtp_step(bool with_logits, bool use_topk = false, const int* pos_ptr = nullptr);
    double next_rand_f64();
    int sample_stochastic(float temp, int top_k, float top_p);
};
