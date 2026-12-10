#include "model.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <numeric>

#define CK(x) do { cudaError_t e = (x); if (e) { fprintf(stderr, "cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); } } while(0)

static std::string blk(int i) { return "blk." + std::to_string(i) + "."; }

static float cpu_bf16_to_fp32(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static float cpu_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1f);
    uint32_t man = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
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
    float out;
    memcpy(&out, &f, 4);
    return out;
}

Model::~Model() {
    unload();
}

void Model::unload() {
    if (stream_) cudaDeviceSynchronize();
    if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
    if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
    if (graph_mtp_draft_exec_) { cudaGraphExecDestroy(graph_mtp_draft_exec_); graph_mtp_draft_exec_ = nullptr; }
    if (graph_mtp_draft_) { cudaGraphDestroy(graph_mtp_draft_); graph_mtp_draft_ = nullptr; }
    if (graph_mtp_kv_exec_) { cudaGraphExecDestroy(graph_mtp_kv_exec_); graph_mtp_kv_exec_ = nullptr; }
    if (graph_mtp_kv_) { cudaGraphDestroy(graph_mtp_kv_); graph_mtp_kv_ = nullptr; }
    for (int i = 0; i <= MAX_BATCH; i++) {
        if (graph_verify_exec_[i]) { cudaGraphExecDestroy(graph_verify_exec_[i]); graph_verify_exec_[i] = nullptr; }
        if (graph_verify_[i]) { cudaGraphDestroy(graph_verify_[i]); graph_verify_[i] = nullptr; }
    }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (stream_aux_) { cudaStreamDestroy(stream_aux_); stream_aux_ = nullptr; }
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    for (void* p : vram_allocs_) cudaFree(p);
    vram_allocs_.clear();
    for (void* p : host_allocs_) cudaFreeHost(p);
    host_allocs_.clear();
    dev_.clear();
    layers_.clear();
    mtp_ = {};
    mtp_loaded_ = false;
    ple_file_.close();
    gguf_.close();
    vram_weights_bytes_ = 0;
    pinned_weights_bytes_ = 0;
}

const uint8_t* Model::tens(const std::string& name, GgmlType& t) const {
    auto it = gguf_.tensors.find(name);
    if (it == gguf_.tensors.end()) return nullptr;
    t = it->second.type;
    auto d = dev_.find(name);
    return d != dev_.end() ? (const uint8_t*)d->second : nullptr;
}

const float* Model::tensf(const std::string& name) const {
    GgmlType t;
    const uint8_t* p = tens(name, t);
    return p ? (const float*)p : nullptr;
}

bool Model::upload_tensor(const std::string& name, size_t& vram_budget, bool prefer_vram) {
    auto it = gguf_.tensors.find(name);
    if (it == gguf_.tensors.end()) return false;
    const auto& te = it->second;
    const uint8_t* src = gguf_.tensor_ptr(te);

    void* ptr = nullptr;
    if (prefer_vram && vram_budget >= te.size) {
        if (cudaMalloc(&ptr, te.size) == cudaSuccess) {
            CK(cudaMemcpy(ptr, src, te.size, cudaMemcpyHostToDevice));
            vram_allocs_.push_back(ptr);
            vram_budget -= te.size;
            vram_weights_bytes_ += te.size;
            dev_[name] = ptr;
            return true;
        }
        // Reset sticky error if cudaMalloc failed
        cudaGetLastError();
        ptr = nullptr;
    }

    CK(cudaHostAlloc(&ptr, te.size, cudaHostAllocMapped));
    if (!ptr) return false;
    memcpy(ptr, src, te.size);
    host_allocs_.push_back(ptr);
    pinned_weights_bytes_ += te.size;
    dev_[name] = ptr;
    return true;
}

bool Model::load(const std::string& path, int ctx_len, const std::string& ple_path, bool use_ple) {
    unload();
    ctx_len_ = ctx_len;
    if (!gguf_.open(path)) {
        fprintf(stderr, "model: gguf open failed\n");
        return false;
    }

    const auto& m = gguf_.model;
    cfg_.n_layer = m.n_layer ? m.n_layer : 40;
    cfg_.n_embd = m.embd_length ? m.embd_length : 2048;
    cfg_.n_expert = m.n_expert ? m.n_expert : 256;
    cfg_.n_expert_used = m.n_expert_used ? m.n_expert_used : 8;
    cfg_.moe_inter = m.expert_feed_forward_length ? m.expert_feed_forward_length : 512;
    cfg_.shexp_inter = m.expert_shared_feed_forward_length ? m.expert_shared_feed_forward_length : 512;
    cfg_.hc_count = m.hc_count ? m.hc_count : 4;
    cfg_.hc_low_rank = m.hc_low_rank ? m.hc_low_rank : 256;
    cfg_.full_attn_interval = m.full_attention_interval ? m.full_attention_interval : 4;
    cfg_.n_head = m.n_head ? m.n_head : 16;
    cfg_.n_head_kv = m.n_head_kv ? m.n_head_kv : 2;
    cfg_.head_dim = m.key_length ? m.key_length : 256;
    cfg_.rope_dim = m.rope_dim ? m.rope_dim : 64;
    cfg_.rope_base = m.rope_freq_base > 0 ? m.rope_freq_base : 1e7f;
    cfg_.vocab = m.vocab_size ? m.vocab_size : 248320;
    cfg_.rms_eps = m.rms_eps > 0 ? m.rms_eps : 1e-6f;
    cfg_.ssm_state = m.ssm_state_size ? m.ssm_state_size : 128;
    cfg_.ssm_n_k_head = m.ssm_group_count ? m.ssm_group_count : 16;
    cfg_.ssm_n_v_head = m.ssm_time_step_rank ? m.ssm_time_step_rank : (cfg_.ssm_n_k_head * 2);
    cfg_.conv_kernel = m.ssm_conv_kernel ? m.ssm_conv_kernel : 4;
    for (int i = 0; i < 4; i++) cfg_.rope_sections[i] = (int)m.rope_sections[i];

    cfg_.ple_layer = !m.ple_layers.empty() ? (int64_t)m.ple_layers[0] : -1;
    cfg_.ple_ngram_size = m.ple_ngram_size ? m.ple_ngram_size : 3;
    cfg_.ple_heads_per_ngram = m.ple_heads_per_ngram ? m.ple_heads_per_ngram : 8;
    cfg_.ple_n_heads = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    cfg_.ple_conv_kernel = m.ple_conv_kernel ? m.ple_conv_kernel : 4;
    cfg_.ple_embd_dim = m.embd_per_layer_input ? m.embd_per_layer_input : 128;
    cfg_.ple_eos_token = m.ple_eos_token ? m.ple_eos_token : 248044;

    // Auto-detect or open PLE shard if requested
    ple_active_ = false;
    if (use_ple && cfg_.ple_layer >= 0) {
        std::string chosen_ple = ple_path;
        if (chosen_ple.empty()) {
            namespace fs = std::filesystem;
            fs::path dir = fs::path(path).parent_path();
            fs::path cand1 = dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf";
            fs::path cand2 = dir / "Qwen4-35B-A3B-ngram-Q8_0.gguf";
            if (fs::exists(cand1)) chosen_ple = cand1.string();
            else if (fs::exists(cand2)) chosen_ple = cand2.string();
        }
        if (!chosen_ple.empty()) {
            ple_active_ = ple_file_.open(chosen_ple);
        } else {
            fprintf(stderr, "model: no PLE ngram shard found; continuing without PLE\n");
        }
    }

    // Count full & linear layers
    n_full_ = 0;
    n_linear_ = 0;
    for (int64_t i = 0; i < cfg_.n_layer; i++) {
        bool is_full = !m.recurrent_layers.empty() && (size_t)i < m.recurrent_layers.size()
            ? (m.recurrent_layers[(size_t)i] == 0)
            : (i % cfg_.full_attn_interval == cfg_.full_attn_interval - 1);
        if (is_full) n_full_++; else n_linear_++;
    }

    CK(cudaStreamCreate(&stream_));
    CK(cudaStreamCreateWithFlags(&stream_aux_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));

    auto alloc_vram = [&](auto** ptr, size_t bytes, bool zero = false) {
        CK(cudaMalloc(ptr, bytes));
        vram_allocs_.push_back(*ptr);
        if (zero) CK(cudaMemset(*ptr, 0, bytes));
    };
    auto alloc_host = [&](auto** ptr, size_t bytes) {
        CK(cudaHostAlloc(ptr, bytes, cudaHostAllocDefault));
        host_allocs_.push_back(*ptr);
    };

    // Allocate persistent states + runtime scratch FIRST so VRAM budget for weights is exact
    size_t kv_bytes = (size_t)n_full_ * cfg_.n_head_kv * ctx_len_ * cfg_.head_dim * sizeof(__half);
    alloc_vram(&d_k_cache_, kv_bytes, true);
    alloc_vram(&d_v_cache_, kv_bytes, true);

    bool has_mtp_in_gguf = (gguf_.find("blk." + std::to_string((int)cfg_.n_layer) + ".nextn.eh_proj.weight") != nullptr);
    if (has_mtp_in_gguf) {
        size_t mtp_kv_bytes = (size_t)1 * cfg_.n_head_kv * ctx_len_ * cfg_.head_dim * sizeof(__half);
        alloc_vram(&d_k_cache_mtp_, mtp_kv_bytes, true);
        alloc_vram(&d_v_cache_mtp_, mtp_kv_bytes, true);
    }

    ssm_slot_stride_ = n_linear_ * cfg_.ssm_n_v_head * cfg_.ssm_state * cfg_.ssm_state;
    alloc_vram(&d_ssm_, (size_t)RING_SLOTS * (size_t)ssm_slot_stride_ * sizeof(float), true);

    int64_t conv_ch = cfg_.ssm_n_k_head * cfg_.ssm_state * 2 + cfg_.ssm_n_v_head * cfg_.ssm_state;
    conv_slot_stride_ = n_linear_ * (cfg_.conv_kernel - 1) * conv_ch;
    alloc_vram(&d_conv_state_, (size_t)RING_SLOTS * (size_t)conv_slot_stride_ * sizeof(float), true);

    int64_t hc_dim = cfg_.hc_count * cfg_.n_embd;
    int64_t ple_hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram_size; // 9
    ple_slot_stride_ = ple_hist * hc_dim;
    alloc_vram(&d_ple_conv_state_, (size_t)RING_SLOTS * (size_t)ple_slot_stride_ * sizeof(float), true);

    alloc_vram(&d_h_pending_, (size_t)hc_dim * sizeof(float), true);
    alloc_vram(&d_h_mtp_, (size_t)hc_dim * sizeof(float), true);
    alloc_vram(&d_hc_mtp_, (size_t)hc_dim * sizeof(float), true);
    alloc_vram(&d_mtp_emb_, (size_t)cfg_.n_embd * sizeof(float), true);
    alloc_vram(&d_mtp_eh_q8_, (size_t)(cfg_.hc_count * (2 * cfg_.n_embd / 32)) * sizeof(BlockQ8_1));
    alloc_vram(&d_emb_batch_, (size_t)MAX_BATCH * cfg_.n_embd * sizeof(float));

    alloc_vram(&d_x_, (size_t)MAX_BATCH * cfg_.n_embd * sizeof(float));
    alloc_vram(&d_x_q8_, (size_t)MAX_BATCH * (cfg_.n_embd / 32) * sizeof(BlockQ8_1));
    alloc_vram(&d_hc_, (size_t)MAX_BATCH * hc_dim * sizeof(float));
    alloc_vram(&d_hc_normed_, (size_t)MAX_BATCH * hc_dim * sizeof(float));
    alloc_vram(&d_hc_normed_q8_, (size_t)MAX_BATCH * (hc_dim / 32) * sizeof(BlockQ8_1));
    alloc_vram(&d_hc_down_, (size_t)MAX_BATCH * (cfg_.hc_low_rank + cfg_.hc_count) * sizeof(float));
    alloc_vram(&d_hc_down_q8_, (size_t)MAX_BATCH * (cfg_.hc_low_rank / 32) * sizeof(BlockQ8_1));
    alloc_vram(&d_hc_inj_w_, (size_t)MAX_BATCH * cfg_.hc_count * sizeof(float));

    alloc_vram(&d_qkv_buf_, (size_t)MAX_BATCH * 12288 * sizeof(float));
    alloc_vram(&d_qkv_conv_, (size_t)MAX_BATCH * 8192 * sizeof(float));
    int64_t qdim = cfg_.n_head * cfg_.head_dim;
    int64_t kvdim = cfg_.n_head_kv * cfg_.head_dim;
    alloc_vram(&d_q_, (size_t)MAX_BATCH * qdim * sizeof(float));
    alloc_vram(&d_gate_, (size_t)MAX_BATCH * qdim * sizeof(float));
    alloc_vram(&d_k_tmp_, (size_t)MAX_BATCH * kvdim * sizeof(float));
    alloc_vram(&d_v_tmp_, (size_t)MAX_BATCH * kvdim * sizeof(float));
    alloc_vram(&d_attn_out_, (size_t)MAX_BATCH * qdim * sizeof(float));
    alloc_vram(&d_attn_q8_, (size_t)MAX_BATCH * (qdim / 32) * sizeof(BlockQ8_1));
    alloc_vram(&d_ba_, (size_t)MAX_BATCH * 2 * cfg_.ssm_n_v_head * sizeof(float));

    alloc_vram(&d_ple_in_, (size_t)MAX_BATCH * cfg_.ple_n_heads * cfg_.ple_embd_dim * sizeof(float));
    alloc_vram(&d_ple_k_, (size_t)MAX_BATCH * hc_dim * sizeof(float));
    alloc_vram(&d_ple_v_, (size_t)MAX_BATCH * cfg_.n_embd * sizeof(float));
    alloc_vram(&d_ple_gated_, (size_t)MAX_BATCH * hc_dim * sizeof(float));
    alloc_vram(&d_ple_normed_, (size_t)MAX_BATCH * hc_dim * sizeof(float));

    alloc_vram(&d_router_, (size_t)MAX_BATCH * cfg_.n_expert * sizeof(float));
    alloc_vram(&d_topk_idx_, (size_t)MAX_BATCH * cfg_.n_expert_used * sizeof(int));
    alloc_vram(&d_topk_w_, (size_t)MAX_BATCH * cfg_.n_expert_used * sizeof(float));
    int64_t moe_shexp_elems = (cfg_.n_expert_used + 1) * cfg_.moe_inter;
    alloc_vram(&d_moe_shexp_act_, (size_t)MAX_BATCH * moe_shexp_elems * sizeof(float));
    alloc_vram(&d_moe_shexp_q8_, (size_t)MAX_BATCH * (moe_shexp_elems / 32) * sizeof(BlockQ8_1));
    alloc_vram(&d_shexp_gate_, (size_t)MAX_BATCH * sizeof(float));

    alloc_vram(&d_logits_, (size_t)MAX_BATCH * cfg_.vocab * sizeof(float));
    alloc_vram(&d_argmax_vals_, (size_t)MAX_BATCH * 256 * sizeof(float));
    alloc_vram(&d_argmax_idx_, (size_t)MAX_BATCH * 256 * sizeof(int));
    alloc_vram(&d_pos_, sizeof(int));
    alloc_vram(&d_ring_slot_, sizeof(int));
    alloc_vram(&d_mtp_pos_, sizeof(int));
    alloc_vram(&d_sampled_tok_, sizeof(int));
    alloc_vram(&d_sampled_batch_, (size_t)MAX_BATCH * sizeof(int));

    alloc_host(&h_emb_batch_, (size_t)MAX_BATCH * cfg_.n_embd * sizeof(float));
    alloc_host(&h_ple_batch_, (size_t)MAX_BATCH * cfg_.ple_n_heads * cfg_.ple_embd_dim * sizeof(float));
    alloc_host(&h_pos_, sizeof(int));
    alloc_host(&h_ring_slot_, sizeof(int));
    alloc_host(&h_mtp_pos_, (size_t)MAX_BATCH * sizeof(int));
    alloc_host(&h_mtp_catchup_pos_, (size_t)MAX_BATCH * sizeof(int));
    alloc_host(&h_sampled_tok_, sizeof(int));
    alloc_host(&h_sampled_batch_, (size_t)MAX_BATCH * sizeof(int));
    h_logits_.resize((size_t)cfg_.vocab);

    // Keep token_embd on host mmap (CPU lookup of 1 row per token saves 970 MiB VRAM!)
    const auto* emb_t = gguf_.find("token_embd.weight");
    if (!emb_t) { fprintf(stderr, "model: missing token_embd.weight\n"); return false; }
    token_embd_host_ = gguf_.tensor_ptr(*emb_t);
    token_embd_t_ = emb_t->type;

    // Query free VRAM after state allocations; leave 256 MiB headroom for desktop/driver/graphs
    size_t free_vram = 0, total_vram = 0;
    CK(cudaMemGetInfo(&free_vram, &total_vram));
    const size_t headroom = 256ULL << 20;
    size_t vram_budget = free_vram > headroom ? (free_vram - headroom) : 0;
    fprintf(stderr, "model: free VRAM %.1f MiB (budget %.1f MiB for weights)\n",
            free_vram / 1048576.0, vram_budget / 1048576.0);

    // Collect trunk dense, blk.40 MTP, and trunk MoE tensors (skip unused *.indexer.*)
    std::vector<std::string> dense_names;
    std::vector<std::string> mtp_names;
    std::vector<std::string> moe_names;
    for (const auto& name : gguf_.order) {
        if (name == "token_embd.weight") continue;
        if (name.find(".indexer.") != std::string::npos) continue;
        if (name.rfind("blk.", 0) == 0) {
            int b = atoi(name.c_str() + 4);
            if (b == (int)cfg_.n_layer) {
                if (has_mtp_in_gguf) mtp_names.push_back(name);
                continue;
            }
            if (b > (int)cfg_.n_layer) continue;
        }
        if (name.find("_exps.") != std::string::npos) moe_names.push_back(name);
        else dense_names.push_back(name);
    }

    // Pass 1: priority upload ALL trunk dense weights & output.weight to VRAM
    for (const auto& name : dense_names) {
        if (!upload_tensor(name, vram_budget, true)) return false;
    }
    // Pass 2: upload blk.40 MTP weights (464 MiB) to VRAM
    for (const auto& name : mtp_names) {
        if (!upload_tensor(name, vram_budget, true)) return false;
    }
    // Pass 3: upload MoE expert weights to VRAM while budget permits, pinned fallback otherwise
    for (const auto& name : moe_names) {
        if (!upload_tensor(name, vram_budget, true)) return false;
    }

    CK(cudaDeviceSynchronize());
    fprintf(stderr, "model: weights loaded | VRAM: %.2f GiB | Pinned host: %.2f GiB\n",
            vram_weights_bytes_ / (1024.0 * 1024.0 * 1024.0),
            pinned_weights_bytes_ / (1024.0 * 1024.0 * 1024.0));

    // Bind global head pointers
    output_hc_norm_ = tensf("output_hc_norm.weight");
    output_hc_down_ = tens("output_hc_down.weight", output_hc_down_t_);
    output_hc_up_ = tens("output_hc_up.weight", output_hc_up_t_);
    output_w_ = tens("output.weight", output_t_);
    if (!output_hc_norm_ || !output_hc_down_ || !output_hc_up_ || !output_w_) {
        fprintf(stderr, "model: missing output / output_hc tensors\n");
        return false;
    }

    // Bind layer weights + validate every single pointer
    layers_.resize((size_t)cfg_.n_layer);
    for (int64_t i = 0; i < cfg_.n_layer; i++) {
        auto& L = layers_[(size_t)i];
        std::string p = blk((int)i);
        GgmlType t;
        L.hc_attn_norm = tensf(p + "hc_attn_norm.weight");
        L.hc_attn_down_inject = tens(p + "hc_attn_down_inject.weight", t); L.hc_attn_di_t = t;
        L.hc_attn_up = tens(p + "hc_attn_up.weight", t); L.hc_attn_up_t = t;
        L.hc_ffn_norm = tensf(p + "hc_ffn_norm.weight");
        L.hc_ffn_down_inject = tens(p + "hc_ffn_down_inject.weight", t); L.hc_ffn_di_t = t;
        L.hc_ffn_up = tens(p + "hc_ffn_up.weight", t); L.hc_ffn_up_t = t;

        L.full = !m.recurrent_layers.empty() && (size_t)i < m.recurrent_layers.size()
            ? (m.recurrent_layers[(size_t)i] == 0)
            : (i % cfg_.full_attn_interval == cfg_.full_attn_interval - 1);

        if (L.full) {
            L.attn_q = tens(p + "attn_q.weight", t); L.attn_q_t = t;
            L.attn_k = tens(p + "attn_k.weight", t); L.attn_k_t = t;
            L.attn_v = tens(p + "attn_v.weight", t); L.attn_v_t = t;
            L.attn_q_norm = tensf(p + "attn_q_norm.weight");
            L.attn_k_norm = tensf(p + "attn_k_norm.weight");
            L.attn_output = tens(p + "attn_output.weight", t); L.attn_output_t = t;
            if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_q_norm || !L.attn_k_norm || !L.attn_output) {
                fprintf(stderr, "model: missing full attn tensor at blk %lld\n", (long long)i);
                return false;
            }
        } else {
            L.qkv_gate = tens(p + "attn_qkv_gate.weight", t); L.qkv_gate_t = t;
            L.ssm_conv = tensf(p + "ssm_conv1d.weight");
            L.ssm_a = tensf(p + "ssm_a");
            L.ssm_dt_bias = tensf(p + "ssm_dt.bias");
            L.ssm_beta_alpha = tens(p + "ssm_beta_alpha.weight", t); L.ssm_ba_t = t;
            L.ssm_norm = tensf(p + "ssm_norm.weight");
            L.ssm_out = tens(p + "ssm_out.weight", t); L.ssm_out_t = t;
            if (!L.qkv_gate || !L.ssm_conv || !L.ssm_a || !L.ssm_dt_bias || !L.ssm_beta_alpha || !L.ssm_norm || !L.ssm_out) {
                fprintf(stderr, "model: missing linear attn tensor at blk %lld\n", (long long)i);
                return false;
            }
        }

        if (i == cfg_.ple_layer && gguf_.find(p + "ple_key.weight") != nullptr) {
            L.has_ple = true;
            L.ple_key = tens(p + "ple_key.weight", t); L.ple_key_t = t;
            L.ple_value = tens(p + "ple_value.weight", t); L.ple_value_t = t;
            L.ple_norm_key = tensf(p + "ple_norm_key.weight");
            L.ple_norm_query = tensf(p + "ple_norm_query.weight");
            L.ple_norm_conv = tensf(p + "ple_norm_conv.weight");
            const uint8_t* pc = tens(p + "ple_conv1d.weight", t);
            if (!L.ple_key || !L.ple_value || !L.ple_norm_key || !L.ple_norm_query || !L.ple_norm_conv || !pc) {
                fprintf(stderr, "model: missing PLE tensor at blk %lld\n", (long long)i);
                return false;
            }
            size_t conv_elems = (size_t)cfg_.ple_conv_kernel * (size_t)hc_dim;
            alloc_vram(&L.ple_conv1d_f32, conv_elems * sizeof(float));
            if (t == GGML_TYPE_BF16) {
                bf16_to_f32_cuda(pc, L.ple_conv1d_f32, (int64_t)conv_elems, stream_);
            } else {
                CK(cudaMemcpyAsync(L.ple_conv1d_f32, pc, conv_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            }
        }

        L.router = tens(p + "ffn_gate_inp.weight", t); L.router_t = t;
        L.gate_exps = tens(p + "ffn_gate_exps.weight", t); L.gate_exps_t = t;
        L.up_exps = tens(p + "ffn_up_exps.weight", t); L.up_exps_t = t;
        L.down_exps = tens(p + "ffn_down_exps.weight", t); L.down_exps_t = t;
        L.gate_shexp = tens(p + "ffn_gate_shexp.weight", t); L.gate_shexp_t = t;
        L.up_shexp = tens(p + "ffn_up_shexp.weight", t); L.up_shexp_t = t;
        L.down_shexp = tens(p + "ffn_down_shexp.weight", t); L.down_shexp_t = t;
        L.gate_inp_shexp = tensf(p + "ffn_gate_inp_shexp.weight");
        if (!L.hc_attn_norm || !L.hc_attn_down_inject || !L.hc_attn_up ||
            !L.hc_ffn_norm || !L.hc_ffn_down_inject || !L.hc_ffn_up ||
            !L.router || !L.gate_exps || !L.up_exps || !L.down_exps ||
            !L.gate_shexp || !L.up_shexp || !L.down_shexp || !L.gate_inp_shexp) {
            fprintf(stderr, "model: missing hc/moe tensor at blk %lld\n", (long long)i);
            return false;
        }
    }

    // Bind blk.40 MTP weights if loaded
    mtp_loaded_ = false;
    if (has_mtp_in_gguf) {
        std::string p = blk((int)cfg_.n_layer);
        GgmlType t;
        mtp_.enorm = tensf(p + "nextn.enorm.weight");
        mtp_.hnorm = tensf(p + "nextn.hnorm.weight");
        mtp_.eh_proj = tens(p + "nextn.eh_proj.weight", t); mtp_.eh_proj_t = t;
        mtp_.hc_attn_norm = tensf(p + "hc_attn_norm.weight");
        mtp_.hc_attn_down_inject = tens(p + "hc_attn_down_inject.weight", t); mtp_.hc_attn_di_t = t;
        mtp_.hc_attn_up = tens(p + "hc_attn_up.weight", t); mtp_.hc_attn_up_t = t;
        mtp_.attn_q = tens(p + "attn_q.weight", t); mtp_.attn_q_t = t;
        mtp_.attn_k = tens(p + "attn_k.weight", t); mtp_.attn_k_t = t;
        mtp_.attn_v = tens(p + "attn_v.weight", t); mtp_.attn_v_t = t;
        mtp_.attn_q_norm = tensf(p + "attn_q_norm.weight");
        mtp_.attn_k_norm = tensf(p + "attn_k_norm.weight");
        mtp_.attn_output = tens(p + "attn_output.weight", t); mtp_.attn_output_t = t;
        mtp_.hc_ffn_norm = tensf(p + "hc_ffn_norm.weight");
        mtp_.hc_ffn_down_inject = tens(p + "hc_ffn_down_inject.weight", t); mtp_.hc_ffn_di_t = t;
        mtp_.hc_ffn_up = tens(p + "hc_ffn_up.weight", t); mtp_.hc_ffn_up_t = t;
        mtp_.router = tens(p + "ffn_gate_inp.weight", t); mtp_.router_t = t;
        mtp_.gate_exps = tens(p + "ffn_gate_exps.weight", t); mtp_.gate_exps_t = t;
        mtp_.up_exps = tens(p + "ffn_up_exps.weight", t); mtp_.up_exps_t = t;
        mtp_.down_exps = tens(p + "ffn_down_exps.weight", t); mtp_.down_exps_t = t;
        mtp_.gate_shexp = tens(p + "ffn_gate_shexp.weight", t); mtp_.gate_shexp_t = t;
        mtp_.up_shexp = tens(p + "ffn_up_shexp.weight", t); mtp_.up_shexp_t = t;
        mtp_.down_shexp = tens(p + "ffn_down_shexp.weight", t); mtp_.down_shexp_t = t;
        mtp_.gate_inp_shexp = tensf(p + "ffn_gate_inp_shexp.weight");
        mtp_.hc_head_norm = tensf(p + "nextn.hc_head_norm.weight");
        mtp_.hc_head_down = tens(p + "nextn.hc_head_down.weight", t); mtp_.hc_head_down_t = t;
        mtp_.hc_head_up = tens(p + "nextn.hc_head_up.weight", t); mtp_.hc_head_up_t = t;

        mtp_loaded_ = mtp_.enorm && mtp_.hnorm && mtp_.eh_proj &&
                      mtp_.hc_attn_norm && mtp_.hc_attn_down_inject && mtp_.hc_attn_up &&
                      mtp_.attn_q && mtp_.attn_k && mtp_.attn_v && mtp_.attn_q_norm && mtp_.attn_k_norm && mtp_.attn_output &&
                      mtp_.hc_ffn_norm && mtp_.hc_ffn_down_inject && mtp_.hc_ffn_up &&
                      mtp_.router && mtp_.gate_exps && mtp_.up_exps && mtp_.down_exps &&
                      mtp_.gate_shexp && mtp_.up_shexp && mtp_.down_shexp && mtp_.gate_inp_shexp &&
                      mtp_.hc_head_norm && mtp_.hc_head_down && mtp_.hc_head_up;
        if (!mtp_loaded_) {
            fprintf(stderr, "model: warning - blk.%lld MTP incomplete, MTP disabled\n", (long long)cfg_.n_layer);
        }
    }

    CK(cudaStreamSynchronize(stream_));
    reset();
    return true;
}

void Model::reset() {
    seq_ = 0;
    ring_slot_ = 0;
    token_history_.clear();
    if (!stream_) return;
    size_t kv_bytes = (size_t)n_full_ * cfg_.n_head_kv * ctx_len_ * cfg_.head_dim * sizeof(__half);
    CK(cudaMemsetAsync(d_k_cache_, 0, kv_bytes, stream_));
    CK(cudaMemsetAsync(d_v_cache_, 0, kv_bytes, stream_));
    if (d_k_cache_mtp_ && d_v_cache_mtp_) {
        size_t mkb = (size_t)cfg_.n_head_kv * ctx_len_ * cfg_.head_dim * sizeof(__half);
        CK(cudaMemsetAsync(d_k_cache_mtp_, 0, mkb, stream_));
        CK(cudaMemsetAsync(d_v_cache_mtp_, 0, mkb, stream_));
    }
    CK(cudaMemsetAsync(d_ssm_, 0, (size_t)RING_SLOTS * (size_t)ssm_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_conv_state_, 0, (size_t)RING_SLOTS * (size_t)conv_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_ple_conv_state_, 0, (size_t)RING_SLOTS * (size_t)ple_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_h_pending_, 0, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), stream_));
    CK(cudaStreamSynchronize(stream_));
}

void Model::dequant_token_emb(int token, float* dst) const {
    int clamped = (token >= 0 && token < cfg_.vocab) ? token : 0;
    if (token_embd_t_ == GGML_TYPE_BF16) {
        const uint16_t* row = (const uint16_t*)token_embd_host_ + (int64_t)clamped * cfg_.n_embd;
        for (int64_t i = 0; i < cfg_.n_embd; i++) dst[i] = cpu_bf16_to_fp32(row[i]);
    } else if (token_embd_t_ == GGML_TYPE_F16) {
        const uint16_t* row = (const uint16_t*)token_embd_host_ + (int64_t)clamped * cfg_.n_embd;
        for (int64_t i = 0; i < cfg_.n_embd; i++) dst[i] = cpu_fp16_to_fp32(row[i]);
    } else {
        const float* row = (const float*)token_embd_host_ + (int64_t)clamped * cfg_.n_embd;
        memcpy(dst, row, (size_t)cfg_.n_embd * sizeof(float));
    }
}

void Model::compute_ple_rows(int token, const int* extra_hist, int n_extra, int64_t* rows_16) const {
    int clamped = (token >= 0 && token < cfg_.vocab) ? token : 0;
    const auto& m = gguf_.model;
    uint64_t ctx[3] = {};
    ctx[0] = (uint64_t)(uint32_t)clamped;
    bool cut = false;
    int base_len = (int)token_history_.size();
    int total_hist = base_len + n_extra;
    for (int s = 1; s < (int)cfg_.ple_ngram_size; s++) {
        int idx = total_hist - s;
        int pt = -1;
        if (!cut && idx >= 0) {
            pt = (idx < base_len) ? token_history_[idx] : extra_hist[idx - base_len];
        }
        cut = cut || pt < 0 || pt == (int)cfg_.ple_eos_token;
        ctx[s] = cut ? (uint64_t)cfg_.ple_eos_token : (uint64_t)(uint32_t)pt;
    }
    for (int n = 2; n <= (int)cfg_.ple_ngram_size; n++) {
        uint64_t mixed = ctx[0] * m.ple_layer_multipliers[0];
        for (int j = 1; j < n; j++) mixed ^= ctx[j] * m.ple_layer_multipliers[j];
        int base = (n - 2) * (int)cfg_.ple_heads_per_ngram;
        for (int g = 0; g < (int)cfg_.ple_heads_per_ngram; g++) {
            int h_i = base + g;
            rows_16[h_i] = (int64_t)(mixed % m.ple_head_vocab_sizes[h_i] + m.ple_head_offsets[h_i]);
        }
    }
}

void Model::prepare_host_inputs(int token) {
    dequant_token_emb(token, h_emb_batch_);
    if (ple_active_) {
        int64_t rows[16];
        compute_ple_rows(token, nullptr, 0, rows);
        ple_file_.read_rows_dequant(rows, (int)cfg_.ple_n_heads, h_ple_batch_);
    }
    *h_pos_ = (int)seq_;
    *h_ring_slot_ = ring_slot_;
}

void Model::enqueue_trunk_layers(int B, bool greedy_argmax) {
    const int64_t qdim = cfg_.n_head * cfg_.head_dim;
    const int64_t kvdim = cfg_.n_head_kv * cfg_.head_dim;
    const int64_t gdn_dim = cfg_.ssm_n_v_head * cfg_.ssm_state;
    const int64_t conv_ch = cfg_.ssm_n_k_head * cfg_.ssm_state * 2 + gdn_dim;
    const float attn_scale = 1.0f / sqrtf((float)cfg_.head_dim);
    const int64_t shexp_q8_off = cfg_.n_expert_used * (cfg_.moe_inter / 32);
    const int64_t shexp_slot_stride = (cfg_.n_expert_used + 1) * (cfg_.moe_inter / 32);

    auto fork_aux = [&]() {
        CK(cudaEventRecord(ev_fork_, stream_));
        CK(cudaStreamWaitEvent(stream_aux_, ev_fork_, 0));
    };
    auto join_aux = [&]() {
        CK(cudaEventRecord(ev_join_, stream_aux_));
        CK(cudaStreamWaitEvent(stream_, ev_join_, 0));
    };

    int64_t full_i = 0;
    int64_t lin_i = 0;

    for (int64_t i = 0; i < cfg_.n_layer; i++) {
        const auto& L = layers_[(size_t)i];

        if (L.has_ple && ple_active_) {
            gemm_batch_cuda(L.ple_key, L.ple_key_t, d_ple_in_, nullptr, d_ple_k_, cfg_.hc_count * cfg_.n_embd, cfg_.n_embd, B, stream_);
            gemm_batch_cuda(L.ple_value, L.ple_value_t, d_ple_in_, nullptr, d_ple_v_, cfg_.n_embd, cfg_.n_embd, B, stream_);
            ple_gate_conv_add_ring_batch_cuda(d_ple_k_, d_ple_v_, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                              L.ple_conv1d_f32, d_ple_conv_state_, ple_slot_stride_, d_ring_slot_,
                                              d_hc_, d_ple_gated_, d_ple_normed_,
                                              cfg_.hc_count, cfg_.n_embd, cfg_.rms_eps, B, stream_);
        }

        // Attention / GDN HC read
        hc_pre_batch_cuda(d_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_di_t,
                          L.hc_attn_up, L.hc_attn_up_t,
                          d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                          d_hc_inj_w_, d_x_, d_x_q8_,
                          cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, B, stream_);

        if (L.full) {
            fork_aux();
            gemm_batch_cuda(L.attn_q, L.attn_q_t, d_x_, d_x_q8_, d_qkv_buf_, qdim * 2, cfg_.n_embd, B, stream_);
            gemm_batch_cuda(L.attn_k, L.attn_k_t, d_x_, d_x_q8_, d_k_tmp_, kvdim, cfg_.n_embd, B, stream_aux_);
            gemm_batch_cuda(L.attn_v, L.attn_v_t, d_x_, d_x_q8_, d_v_tmp_, kvdim, cfg_.n_embd, B, stream_aux_);
            join_aux();
            qk_norm_rope_kvstore_batch_cuda(d_qkv_buf_, d_k_tmp_, d_v_tmp_, L.attn_q_norm, L.attn_k_norm,
                                            d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                            d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                            cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, B, stream_);
            attn_decode_gqa_gated_q8_batch_cuda(d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                                d_attn_out_, d_attn_q8_,
                                                d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                                cfg_.head_dim, attn_scale, B, stream_);
            gemm_batch_cuda(L.attn_output, L.attn_output_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, qdim, B, stream_);
            full_i++;
        } else {
            int64_t c_off = lin_i * (cfg_.conv_kernel - 1) * conv_ch;
            int64_t s_off = lin_i * cfg_.ssm_n_v_head * cfg_.ssm_state * cfg_.ssm_state;
            fork_aux();
            gemm_batch_cuda(L.qkv_gate, L.qkv_gate_t, d_x_, d_x_q8_, d_qkv_buf_, conv_ch + gdn_dim, cfg_.n_embd, B, stream_);
            ssm_conv1d_silu_ring_batch_cuda(d_qkv_buf_, L.ssm_conv, d_conv_state_, conv_slot_stride_,
                                            c_off, d_ring_slot_, d_qkv_conv_, conv_ch, conv_ch + gdn_dim, B, stream_);
            gemm_batch_cuda(L.ssm_beta_alpha, L.ssm_ba_t, d_x_, d_x_q8_, d_ba_, 2 * cfg_.ssm_n_v_head, cfg_.n_embd, B, stream_aux_);
            join_aux();
            gdn_decode_ring_batch_cuda(d_qkv_conv_, d_ba_, L.ssm_a, L.ssm_dt_bias, d_ssm_, ssm_slot_stride_,
                                       s_off, d_ring_slot_, d_q_, cfg_.ssm_n_k_head, cfg_.ssm_n_v_head,
                                       cfg_.ssm_state, cfg_.rms_eps, B, stream_);
            gdn_norm_gated_q8_batch_cuda(d_q_, L.ssm_norm, d_qkv_buf_, conv_ch + gdn_dim, conv_ch,
                                         d_attn_out_, d_attn_q8_,
                                         cfg_.ssm_n_v_head, cfg_.ssm_state, cfg_.rms_eps, B, stream_);
            gemm_batch_cuda(L.ssm_out, L.ssm_out_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, gdn_dim, B, stream_);
            lin_i++;
        }

        // Fused Attn/GDN HC write-back + FFN HC read
        hc_pre_batch_cuda(d_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_di_t,
                          L.hc_ffn_up, L.hc_ffn_up_t,
                          d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                          d_hc_inj_w_, d_x_, d_x_q8_,
                          cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, B, stream_, d_x_);

        fork_aux();
        gemm_batch_cuda(L.router, L.router_t, d_x_, d_x_q8_, d_router_, cfg_.n_expert, cfg_.n_embd, B, stream_);
        router_topk_batch_cuda(d_router_, d_topk_idx_, d_topk_w_, cfg_.n_expert, (int)cfg_.n_expert_used, true, B, stream_);
        moe_gate_up_swiglu_q8_batch_cuda(L.gate_exps, L.gate_exps_t, L.up_exps, L.up_exps_t,
                                         d_x_q8_, d_moe_shexp_q8_, d_topk_idx_, (int)cfg_.n_expert_used,
                                         cfg_.moe_inter, cfg_.n_embd, B, stream_);
        shexp_gate_up_swiglu_q8_batch_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                           L.gate_inp_shexp, d_x_, d_x_q8_,
                                           d_moe_shexp_q8_ + shexp_q8_off, shexp_slot_stride,
                                           d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, B, stream_aux_);
        join_aux();
        moe_down_shexp_hc_combine_batch_cuda(L.down_exps, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                             d_moe_shexp_q8_, d_topk_idx_, d_topk_w_, d_shexp_gate_,
                                             d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                             cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, B, stream_);
    }

    // Final HC mixer (use_combine=false; leaves d_hc_ untouched for MTP!)
    hc_pre_batch_cuda(d_hc_, output_hc_norm_, output_hc_down_, output_hc_down_t_,
                      output_hc_up_, output_hc_up_t_,
                      d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                      d_hc_inj_w_, d_x_, d_x_q8_,
                      cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, false, cfg_.rms_eps, B, stream_);

    // LM Head
    gemm_batch_cuda(output_w_, output_t_, d_x_, d_x_q8_, d_logits_, cfg_.vocab, cfg_.n_embd, B, stream_);

    if (greedy_argmax) {
        if (B <= 1) {
            argmax_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_tok_, stream_);
            CK(cudaMemcpyAsync(h_sampled_tok_, d_sampled_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        } else {
            argmax_batch_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_batch_, B, stream_);
            CK(cudaMemcpyAsync(h_sampled_batch_, d_sampled_batch_, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        }
    }
}

void Model::enqueue_forward(bool greedy_argmax) {
    CK(cudaMemcpyAsync(d_x_, h_emb_batch_, (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (ple_active_) {
        CK(cudaMemcpyAsync(d_ple_in_, h_ple_batch_, (size_t)(cfg_.ple_n_heads * cfg_.ple_embd_dim) * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CK(cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ring_slot_, h_ring_slot_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    broadcast_hc_cuda(d_x_, d_hc_, cfg_.hc_count, cfg_.n_embd, stream_);
    enqueue_trunk_layers(1, greedy_argmax);
}

void Model::enqueue_forward_batch(int B, bool greedy_argmax) {
    CK(cudaMemcpyAsync(d_emb_batch_, h_emb_batch_, (size_t)B * cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_x_, d_emb_batch_, (size_t)B * cfg_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (ple_active_) {
        CK(cudaMemcpyAsync(d_ple_in_, h_ple_batch_, (size_t)B * cfg_.ple_n_heads * cfg_.ple_embd_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CK(cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ring_slot_, h_ring_slot_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    broadcast_hc_batch_cuda(d_x_, d_hc_, cfg_.hc_count, cfg_.n_embd, B, stream_);
    enqueue_trunk_layers(B, greedy_argmax);
}

void Model::enqueue_mtp_step(bool with_logits) {
    const int64_t qdim = cfg_.n_head * cfg_.head_dim;
    const int64_t kvdim = cfg_.n_head_kv * cfg_.head_dim;
    const float attn_scale = 1.0f / sqrtf((float)cfg_.head_dim);

    auto fork_aux = [&]() {
        CK(cudaEventRecord(ev_fork_, stream_));
        CK(cudaStreamWaitEvent(stream_aux_, ev_fork_, 0));
    };
    auto join_aux = [&]() {
        CK(cudaEventRecord(ev_join_, stream_aux_));
        CK(cudaStreamWaitEvent(stream_, ev_join_, 0));
    };

    // 1. [e_norm(2048); h_norm(8192)] -> eh_proj -> d_hc_mtp_ (4 x 2048)
    mtp_eh_proj_cuda(d_mtp_emb_, d_h_mtp_, mtp_.enorm, mtp_.hnorm,
                     mtp_.eh_proj, mtp_.eh_proj_t, d_mtp_eh_q8_, d_hc_mtp_,
                     cfg_.hc_count, cfg_.n_embd, cfg_.rms_eps, stream_);

    // 2. Attention HC read + full attention KV write (at d_mtp_pos_)
    hc_pre_cuda(d_hc_mtp_, mtp_.hc_attn_norm, mtp_.hc_attn_down_inject, mtp_.hc_attn_di_t,
                mtp_.hc_attn_up, mtp_.hc_attn_up_t,
                d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                d_hc_inj_w_, d_x_, d_x_q8_,
                cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, stream_);

    fork_aux();
    gemv_cuda(mtp_.attn_q, mtp_.attn_q_t, d_x_, d_x_q8_, d_qkv_buf_, qdim * 2, cfg_.n_embd, stream_);
    gemv_cuda(mtp_.attn_k, mtp_.attn_k_t, d_x_, d_x_q8_, d_k_tmp_, kvdim, cfg_.n_embd, stream_aux_);
    gemv_cuda(mtp_.attn_v, mtp_.attn_v_t, d_x_, d_x_q8_, d_v_tmp_, kvdim, cfg_.n_embd, stream_aux_);
    join_aux();

    qk_norm_rope_kvstore_cuda(d_qkv_buf_, d_k_tmp_, d_v_tmp_, mtp_.attn_q_norm, mtp_.attn_k_norm,
                              d_q_, d_gate_, d_k_cache_mtp_, d_v_cache_mtp_,
                              d_mtp_pos_, 0, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                              cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);

    if (!with_logits) return;

    attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_, d_k_cache_mtp_, d_v_cache_mtp_,
                                  d_attn_out_, d_attn_q8_,
                                  d_mtp_pos_, 0, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                  cfg_.head_dim, attn_scale, stream_);
    gemv_cuda(mtp_.attn_output, mtp_.attn_output_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, qdim, stream_);

    // 3. FFN HC + MoE
    hc_pre_cuda(d_hc_mtp_, mtp_.hc_ffn_norm, mtp_.hc_ffn_down_inject, mtp_.hc_ffn_di_t,
                mtp_.hc_ffn_up, mtp_.hc_ffn_up_t,
                d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                d_hc_inj_w_, d_x_, d_x_q8_,
                cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, stream_, d_x_);

    fork_aux();
    gemv_cuda(mtp_.router, mtp_.router_t, d_x_, d_x_q8_, d_router_, cfg_.n_expert, cfg_.n_embd, stream_);
    router_topk_cuda(d_router_, d_topk_idx_, d_topk_w_, cfg_.n_expert, (int)cfg_.n_expert_used, true, stream_);
    moe_gate_up_swiglu_q8_cuda(mtp_.gate_exps, mtp_.gate_exps_t, mtp_.up_exps, mtp_.up_exps_t,
                               d_x_q8_, d_moe_shexp_q8_, d_topk_idx_, (int)cfg_.n_expert_used,
                               cfg_.moe_inter, cfg_.n_embd, stream_);
    shexp_gate_up_swiglu_q8_cuda(mtp_.gate_shexp, mtp_.gate_shexp_t, mtp_.up_shexp, mtp_.up_shexp_t,
                                 mtp_.gate_inp_shexp, d_x_, d_x_q8_,
                                 d_moe_shexp_q8_ + cfg_.n_expert_used * (cfg_.moe_inter / 32),
                                 d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, stream_aux_);
    join_aux();

    moe_down_shexp_hc_combine_cuda(mtp_.down_exps, mtp_.down_exps_t, mtp_.down_shexp, mtp_.down_shexp_t,
                                   d_moe_shexp_q8_, d_topk_idx_, d_topk_w_, d_shexp_gate_,
                                   d_hc_mtp_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                   cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, stream_);

    // Carry res_hc forward to next draft step in chain
    CK(cudaMemcpyAsync(d_h_mtp_, d_hc_mtp_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    // 4. Head HC + shared LM Head + Argmax
    hc_pre_cuda(d_hc_mtp_, mtp_.hc_head_norm, mtp_.hc_head_down, mtp_.hc_head_down_t,
                mtp_.hc_head_up, mtp_.hc_head_up_t,
                d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                d_hc_inj_w_, d_x_, d_x_q8_,
                cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, false, cfg_.rms_eps, stream_);

    gemv_cuda(output_w_, output_t_, d_x_, d_x_q8_, d_logits_, cfg_.vocab, cfg_.n_embd, stream_);
    argmax_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_tok_, stream_);
    CK(cudaMemcpyAsync(h_sampled_tok_, d_sampled_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
}

int Model::sample_stochastic(float temp, int top_k, float top_p) {
    CK(cudaMemcpyAsync(h_logits_.data(), d_logits_, (size_t)cfg_.vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CK(cudaStreamSynchronize(stream_));

    int V = (int)cfg_.vocab;
    int k = std::min(std::max(1, top_k), V);
    std::vector<std::pair<float, int>> cand(V);
    for (int i = 0; i < V; i++) cand[i] = {h_logits_[i], i};
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    float max_l = cand[0].first;
    float sum = 0.f;
    for (auto& c : cand) {
        c.first = expf((c.first - max_l) / temp);
        sum += c.first;
    }
    for (auto& c : cand) c.first /= sum;

    if (top_p > 0.f && top_p < 1.f) {
        float cum = 0.f;
        int keep = 0;
        for (int i = 0; i < k; i++) {
            cum += cand[i].first;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        cand.resize(keep);
        float inv = 1.0f / cum;
        for (auto& c : cand) c.first *= inv;
    }

    rng_state_ ^= rng_state_ >> 12;
    rng_state_ ^= rng_state_ << 25;
    rng_state_ ^= rng_state_ >> 27;
    double r = (double)((rng_state_ * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / (double)(1ULL << 53));
    float cdf = 0.f;
    for (const auto& c : cand) {
        cdf += c.first;
        if (r <= (double)cdf) return c.second;
    }
    return cand.back().second;
}

int Model::forward(int token, float temp, int top_k, float top_p, bool use_graph, bool track_mtp) {
    if (seq_ >= ctx_len_) {
        fprintf(stderr, "model: seq_len %lld >= ctx_len %d\n", (long long)seq_, ctx_len_);
        return 0;
    }
    prepare_host_inputs(token);

    if (track_mtp && mtp_loaded_) {
        CK(cudaMemcpyAsync(d_mtp_emb_, h_emb_batch_, (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CK(cudaMemcpyAsync(d_h_mtp_, d_h_pending_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemcpyAsync(d_mtp_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (use_graph) {
            if (!graph_mtp_kv_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_mtp_step(false);
                CK(cudaStreamEndCapture(stream_, &graph_mtp_kv_));
                CK(cudaGraphInstantiate(&graph_mtp_kv_exec_, graph_mtp_kv_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_mtp_kv_exec_, stream_));
        } else {
            enqueue_mtp_step(false);
        }
    }

    int next_tok = 0;
    if (temp <= 0.0f) {
        if (use_graph) {
            if (!graph_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_forward(true);
                CK(cudaStreamEndCapture(stream_, &graph_));
                CK(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_exec_, stream_));
        } else {
            enqueue_forward(true);
        }
        if (track_mtp && mtp_loaded_) {
            CK(cudaMemcpyAsync(d_h_pending_, d_hc_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        CK(cudaStreamSynchronize(stream_));
        next_tok = *h_sampled_tok_;
    } else {
        enqueue_forward(false);
        if (track_mtp && mtp_loaded_) {
            CK(cudaMemcpyAsync(d_h_pending_, d_hc_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        next_tok = sample_stochastic(temp, top_k, top_p);
    }

    token_history_.push_back(token);
    seq_++;
    ring_slot_ = (ring_slot_ + 1) & 3;
    return next_tok;
}

int Model::step_mtp(int current_tok, int K, std::vector<int>& out_new_tokens,
                    MtpStats* stats, bool use_graph) {
    K = std::max(0, std::min(K, MAX_BATCH - 1));
    if (!mtp_loaded_ || K <= 0 || seq_ + K + 1 > ctx_len_) {
        return forward(current_tok, 0.0f, 20, 0.95f, use_graph, mtp_loaded_);
    }

    const int N = (int)seq_;
    const int B = K + 1;

    // Phase A: Draft K tokens sequentially on blk.40 while overlapping CPU PLE I/O
    CK(cudaMemcpyAsync(d_h_mtp_, d_h_pending_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                       cudaMemcpyDeviceToDevice, stream_));
    dequant_token_emb(current_tok, h_emb_batch_);

    int drafts[MAX_BATCH] = {};
    int extra_hist[MAX_BATCH] = {};
    int64_t ple_rows[16];

    for (int j = 0; j < K; j++) {
        h_mtp_pos_[j] = N + j;
        CK(cudaMemcpyAsync(d_mtp_emb_, h_emb_batch_ + (size_t)j * cfg_.n_embd,
                           (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CK(cudaMemcpyAsync(d_mtp_pos_, &h_mtp_pos_[j], sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (use_graph) {
            if (!graph_mtp_draft_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_mtp_step(true);
                CK(cudaStreamEndCapture(stream_, &graph_mtp_draft_));
                CK(cudaGraphInstantiate(&graph_mtp_draft_exec_, graph_mtp_draft_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_mtp_draft_exec_, stream_));
        } else {
            enqueue_mtp_step(true);
        }

        if (ple_active_) {
            int tok_j = (j == 0) ? current_tok : drafts[j - 1];
            compute_ple_rows(tok_j, extra_hist, j, ple_rows);
            ple_file_.read_rows_dequant(ple_rows, (int)cfg_.ple_n_heads,
                                        h_ple_batch_ + (size_t)j * cfg_.ple_n_heads * cfg_.ple_embd_dim);
        }

        CK(cudaStreamSynchronize(stream_));
        drafts[j] = *h_sampled_tok_;
        extra_hist[j] = (j == 0) ? current_tok : drafts[j - 1];
        dequant_token_emb(drafts[j], h_emb_batch_ + (size_t)(j + 1) * cfg_.n_embd);
    }

    if (ple_active_) {
        compute_ple_rows(drafts[K - 1], extra_hist, K, ple_rows);
        ple_file_.read_rows_dequant(ple_rows, (int)cfg_.ple_n_heads,
                                    h_ple_batch_ + (size_t)K * cfg_.ple_n_heads * cfg_.ple_embd_dim);
    }

    // Phase B: Batched B-token Trunk Verify ([current_tok, d_1..d_K])
    *h_pos_ = N;
    *h_ring_slot_ = ring_slot_;
    if (use_graph) {
        if (!graph_verify_exec_[B]) {
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            enqueue_forward_batch(B, true);
            CK(cudaStreamEndCapture(stream_, &graph_verify_[B]));
            CK(cudaGraphInstantiate(&graph_verify_exec_[B], graph_verify_[B], nullptr, nullptr, 0));
        }
        CK(cudaGraphLaunch(graph_verify_exec_[B], stream_));
    } else {
        enqueue_forward_batch(B, true);
    }
    CK(cudaStreamSynchronize(stream_));

    // Phase C: Greedy Acceptance + Zero-Copy Ring Rollback
    int a = 0;
    while (a < K && h_sampled_batch_[a] == drafts[a]) {
        a++;
    }
    int next_tok = h_sampled_batch_[a];

    token_history_.push_back(current_tok);
    for (int i = 0; i < a; i++) {
        out_new_tokens.push_back(drafts[i]);
        token_history_.push_back(drafts[i]);
    }
    seq_ += a + 1;
    ring_slot_ = (ring_slot_ + a + 1) & 3;
    if (stats) {
        stats->rounds++;
        stats->drafted += K;
        stats->accepted += a;
        stats->emitted += a + 1;
    }

    // Phase D: Async blk.40 KV catchup for accepted drafts (pos N+1 .. N+a) + save trunk h_{N+a}
    for (int i = 0; i < a; i++) {
        h_mtp_catchup_pos_[i] = N + 1 + i;
        CK(cudaMemcpyAsync(d_mtp_emb_, d_emb_batch_ + (size_t)(i + 1) * cfg_.n_embd,
                           (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemcpyAsync(d_h_mtp_, d_hc_ + (size_t)i * (cfg_.hc_count * cfg_.n_embd),
                           (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CK(cudaMemcpyAsync(d_mtp_pos_, &h_mtp_catchup_pos_[i], sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (use_graph) {
            if (!graph_mtp_kv_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_mtp_step(false);
                CK(cudaStreamEndCapture(stream_, &graph_mtp_kv_));
                CK(cudaGraphInstantiate(&graph_mtp_kv_exec_, graph_mtp_kv_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_mtp_kv_exec_, stream_));
        } else {
            enqueue_mtp_step(false);
        }
    }
    CK(cudaMemcpyAsync(d_h_pending_, d_hc_ + (size_t)a * (cfg_.hc_count * cfg_.n_embd),
                       (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    return next_tok;
}

int Model::forward_profile(int token, ProfileBreakdown& stats) {
    if (seq_ >= ctx_len_) return 0;
    stats = {};

    auto tc0 = std::chrono::steady_clock::now();
    prepare_host_inputs(token);
    auto tc1 = std::chrono::steady_clock::now();
    stats.cpu_prep_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();

    constexpr int MAX_TS = 320;
    uint64_t* d_ts = nullptr;
    CK(cudaMalloc(&d_ts, MAX_TS * sizeof(uint64_t)));

    struct Span { double* dst; int a; int b; };
    std::vector<Span> spans;
    spans.reserve(240);
    int ts_cnt = 0;
    auto rec = [&]() -> int {
        int id = ts_cnt++;
        if (id < MAX_TS) record_ts_cuda(d_ts, id, stream_);
        return id;
    };
    auto mark = [&](double& dst, int start_id) -> int {
        int end_id = rec();
        spans.push_back({&dst, start_id, end_id});
        return end_id;
    };

    // Detailed single-layer sub-timers (for i == 3 FullAttn and i == 4 HC/GDN/MoE)
    double sub_ts_cal = 0, sub_hc_post_pre = 0;
    double sub_fa_qkv = 0, sub_fa_rope = 0, sub_fa_dec = 0, sub_fa_out = 0;
    double sub_gdn_qkv_ba_conv = 0, sub_gdn_dec = 0, sub_gdn_norm = 0, sub_gdn_out = 0;
    double sub_moe_gu_shexp = 0, sub_moe_down = 0;

    auto fork_aux = [&]() {
        CK(cudaEventRecord(ev_fork_, stream_));
        CK(cudaStreamWaitEvent(stream_aux_, ev_fork_, 0));
    };
    auto join_aux = [&]() {
        CK(cudaEventRecord(ev_join_, stream_aux_));
        CK(cudaStreamWaitEvent(stream_, ev_join_, 0));
    };

    cudaGraph_t pg = nullptr;
    cudaGraphExec_t pge = nullptr;
    CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));

    // Calibrate back-to-back record_ts_cuda overhead
    int cal0 = rec();
    int cal1 = rec();
    int cal2 = rec();
    spans.push_back({&sub_ts_cal, cal0, cal2});

    int cur = cal2;
    CK(cudaMemcpyAsync(d_x_, h_emb_batch_, (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (ple_active_) {
        CK(cudaMemcpyAsync(d_ple_in_, h_ple_batch_, (size_t)(cfg_.ple_n_heads * cfg_.ple_embd_dim) * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CK(cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ring_slot_, h_ring_slot_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    broadcast_hc_cuda(d_x_, d_hc_, cfg_.hc_count, cfg_.n_embd, stream_);
    double h2d_ms = 0.0;
    cur = mark(h2d_ms, cur);

    const int64_t qdim = cfg_.n_head * cfg_.head_dim;
    const int64_t kvdim = cfg_.n_head_kv * cfg_.head_dim;
    const int64_t gdn_dim = cfg_.ssm_n_v_head * cfg_.ssm_state;
    const int64_t conv_ch = cfg_.ssm_n_k_head * cfg_.ssm_state * 2 + gdn_dim;
    const float attn_scale = 1.0f / sqrtf((float)cfg_.head_dim);

    int64_t full_i = 0, lin_i = 0;
    for (int64_t i = 0; i < cfg_.n_layer; i++) {
        const auto& L = layers_[(size_t)i];

        if (L.has_ple && ple_active_) {
            gemv_cuda(L.ple_key, L.ple_key_t, d_ple_in_, nullptr, d_ple_k_, cfg_.hc_count * cfg_.n_embd, cfg_.n_embd, stream_);
            gemv_cuda(L.ple_value, L.ple_value_t, d_ple_in_, nullptr, d_ple_v_, cfg_.n_embd, cfg_.n_embd, stream_);
            ple_gate_conv_add_ring_batch_cuda(d_ple_k_, d_ple_v_, L.ple_norm_key, L.ple_norm_query, L.ple_norm_conv,
                                              L.ple_conv1d_f32, d_ple_conv_state_, ple_slot_stride_, d_ring_slot_,
                                              d_hc_, d_ple_gated_, d_ple_normed_,
                                              cfg_.hc_count, cfg_.n_embd, cfg_.rms_eps, 1, stream_);
            cur = mark(stats.ple_gpu_ms, cur);
        }

        hc_pre_cuda(d_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_di_t,
                    L.hc_attn_up, L.hc_attn_up_t,
                    d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                    d_hc_inj_w_, d_x_, d_x_q8_,
                    cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, stream_);
        cur = mark(stats.hc_ms, cur);

        if (L.full) {
            if (i == 3) {
                int s0 = cur;
                fork_aux();
                gemv_cuda(L.attn_q, L.attn_q_t, d_x_, d_x_q8_, d_qkv_buf_, qdim * 2, cfg_.n_embd, stream_);
                gemv_cuda(L.attn_k, L.attn_k_t, d_x_, d_x_q8_, d_k_tmp_, kvdim, cfg_.n_embd, stream_aux_);
                gemv_cuda(L.attn_v, L.attn_v_t, d_x_, d_x_q8_, d_v_tmp_, kvdim, cfg_.n_embd, stream_aux_);
                join_aux();
                int s1 = mark(sub_fa_qkv, s0);
                qk_norm_rope_kvstore_cuda(d_qkv_buf_, d_k_tmp_, d_v_tmp_, L.attn_q_norm, L.attn_k_norm,
                                          d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                          d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                          cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);
                int s2 = mark(sub_fa_rope, s1);
                attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                              d_attn_out_, d_attn_q8_,
                                              d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                              cfg_.head_dim, attn_scale, stream_);
                int s3 = mark(sub_fa_dec, s2);
                gemv_cuda(L.attn_output, L.attn_output_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, qdim, stream_);
                cur = mark(sub_fa_out, s3);
                spans.push_back({&stats.full_attn_ms, s0, cur});
            } else {
                fork_aux();
                gemv_cuda(L.attn_q, L.attn_q_t, d_x_, d_x_q8_, d_qkv_buf_, qdim * 2, cfg_.n_embd, stream_);
                gemv_cuda(L.attn_k, L.attn_k_t, d_x_, d_x_q8_, d_k_tmp_, kvdim, cfg_.n_embd, stream_aux_);
                gemv_cuda(L.attn_v, L.attn_v_t, d_x_, d_x_q8_, d_v_tmp_, kvdim, cfg_.n_embd, stream_aux_);
                join_aux();
                qk_norm_rope_kvstore_cuda(d_qkv_buf_, d_k_tmp_, d_v_tmp_, L.attn_q_norm, L.attn_k_norm,
                                          d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                          d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                          cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);
                attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_, d_k_cache_, d_v_cache_,
                                              d_attn_out_, d_attn_q8_,
                                              d_pos_, full_i, ctx_len_, cfg_.n_head, cfg_.n_head_kv,
                                              cfg_.head_dim, attn_scale, stream_);
                gemv_cuda(L.attn_output, L.attn_output_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, qdim, stream_);
                cur = mark(stats.full_attn_ms, cur);
            }
            full_i++;
        } else {
            int64_t c_off = lin_i * (cfg_.conv_kernel - 1) * conv_ch;
            int64_t s_off = lin_i * cfg_.ssm_n_v_head * cfg_.ssm_state * cfg_.ssm_state;
            if (i == 4) {
                int s0 = cur;
                fork_aux();
                gemv_cuda(L.qkv_gate, L.qkv_gate_t, d_x_, d_x_q8_, d_qkv_buf_, conv_ch + gdn_dim, cfg_.n_embd, stream_);
                ssm_conv1d_silu_ring_batch_cuda(d_qkv_buf_, L.ssm_conv, d_conv_state_, conv_slot_stride_,
                                                c_off, d_ring_slot_, d_qkv_conv_, conv_ch, conv_ch + gdn_dim, 1, stream_);
                gemv_cuda(L.ssm_beta_alpha, L.ssm_ba_t, d_x_, d_x_q8_, d_ba_, 2 * cfg_.ssm_n_v_head, cfg_.n_embd, stream_aux_);
                join_aux();
                int s1 = mark(sub_gdn_qkv_ba_conv, s0);
                gdn_decode_ring_batch_cuda(d_qkv_conv_, d_ba_, L.ssm_a, L.ssm_dt_bias, d_ssm_, ssm_slot_stride_,
                                           s_off, d_ring_slot_, d_q_, cfg_.ssm_n_k_head, cfg_.ssm_n_v_head,
                                           cfg_.ssm_state, cfg_.rms_eps, 1, stream_);
                int s2 = mark(sub_gdn_dec, s1);
                gdn_norm_gated_q8_cuda(d_q_, L.ssm_norm, d_qkv_buf_ + conv_ch, d_attn_out_, d_attn_q8_,
                                       cfg_.ssm_n_v_head, cfg_.ssm_state, cfg_.rms_eps, stream_);
                int s3 = mark(sub_gdn_norm, s2);
                gemv_cuda(L.ssm_out, L.ssm_out_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, gdn_dim, stream_);
                cur = mark(sub_gdn_out, s3);
                spans.push_back({&stats.gdn_ms, s0, cur});
            } else {
                fork_aux();
                gemv_cuda(L.qkv_gate, L.qkv_gate_t, d_x_, d_x_q8_, d_qkv_buf_, conv_ch + gdn_dim, cfg_.n_embd, stream_);
                ssm_conv1d_silu_ring_batch_cuda(d_qkv_buf_, L.ssm_conv, d_conv_state_, conv_slot_stride_,
                                                c_off, d_ring_slot_, d_qkv_conv_, conv_ch, conv_ch + gdn_dim, 1, stream_);
                gemv_cuda(L.ssm_beta_alpha, L.ssm_ba_t, d_x_, d_x_q8_, d_ba_, 2 * cfg_.ssm_n_v_head, cfg_.n_embd, stream_aux_);
                join_aux();
                gdn_decode_ring_batch_cuda(d_qkv_conv_, d_ba_, L.ssm_a, L.ssm_dt_bias, d_ssm_, ssm_slot_stride_,
                                           s_off, d_ring_slot_, d_q_, cfg_.ssm_n_k_head, cfg_.ssm_n_v_head,
                                           cfg_.ssm_state, cfg_.rms_eps, 1, stream_);
                gdn_norm_gated_q8_cuda(d_q_, L.ssm_norm, d_qkv_buf_ + conv_ch, d_attn_out_, d_attn_q8_,
                                       cfg_.ssm_n_v_head, cfg_.ssm_state, cfg_.rms_eps, stream_);
                gemv_cuda(L.ssm_out, L.ssm_out_t, d_attn_out_, d_attn_q8_, d_x_, cfg_.n_embd, gdn_dim, stream_);
                cur = mark(stats.gdn_ms, cur);
            }
            lin_i++;
        }

        if (i == 4) {
            int h0 = cur;
            hc_pre_cuda(d_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_di_t,
                        L.hc_ffn_up, L.hc_ffn_up_t,
                        d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                        d_hc_inj_w_, d_x_, d_x_q8_,
                        cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, stream_, d_x_);
            cur = mark(sub_hc_post_pre, h0);
            spans.push_back({&stats.hc_ms, h0, cur});

            int m0 = cur;
            fork_aux();
            gemv_cuda(L.router, L.router_t, d_x_, d_x_q8_, d_router_, cfg_.n_expert, cfg_.n_embd, stream_);
            router_topk_cuda(d_router_, d_topk_idx_, d_topk_w_, cfg_.n_expert, (int)cfg_.n_expert_used, true, stream_);
            moe_gate_up_swiglu_q8_cuda(L.gate_exps, L.gate_exps_t, L.up_exps, L.up_exps_t,
                                       d_x_q8_, d_moe_shexp_q8_, d_topk_idx_, (int)cfg_.n_expert_used,
                                       cfg_.moe_inter, cfg_.n_embd, stream_);
            shexp_gate_up_swiglu_q8_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                         L.gate_inp_shexp, d_x_, d_x_q8_,
                                         d_moe_shexp_q8_ + cfg_.n_expert_used * (cfg_.moe_inter / 32),
                                         d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, stream_aux_);
            join_aux();
            int m1 = mark(sub_moe_gu_shexp, m0);
            moe_down_shexp_hc_combine_cuda(L.down_exps, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                           d_moe_shexp_q8_, d_topk_idx_, d_topk_w_, d_shexp_gate_,
                                           d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                           cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, stream_);
            cur = mark(sub_moe_down, m1);
            spans.push_back({&stats.moe_ms, m0, cur});
        } else {
            hc_pre_cuda(d_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_di_t,
                        L.hc_ffn_up, L.hc_ffn_up_t,
                        d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                        d_hc_inj_w_, d_x_, d_x_q8_,
                        cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, true, cfg_.rms_eps, stream_, d_x_);
            cur = mark(stats.hc_ms, cur);

            fork_aux();
            gemv_cuda(L.router, L.router_t, d_x_, d_x_q8_, d_router_, cfg_.n_expert, cfg_.n_embd, stream_);
            router_topk_cuda(d_router_, d_topk_idx_, d_topk_w_, cfg_.n_expert, (int)cfg_.n_expert_used, true, stream_);
            moe_gate_up_swiglu_q8_cuda(L.gate_exps, L.gate_exps_t, L.up_exps, L.up_exps_t,
                                       d_x_q8_, d_moe_shexp_q8_, d_topk_idx_, (int)cfg_.n_expert_used,
                                       cfg_.moe_inter, cfg_.n_embd, stream_);
            shexp_gate_up_swiglu_q8_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                         L.gate_inp_shexp, d_x_, d_x_q8_,
                                         d_moe_shexp_q8_ + cfg_.n_expert_used * (cfg_.moe_inter / 32),
                                         d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, stream_aux_);
            join_aux();
            moe_down_shexp_hc_combine_cuda(L.down_exps, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                           d_moe_shexp_q8_, d_topk_idx_, d_topk_w_, d_shexp_gate_,
                                           d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                           cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, stream_);
            cur = mark(stats.moe_ms, cur);
        }
    }

    hc_pre_cuda(d_hc_, output_hc_norm_, output_hc_down_, output_hc_down_t_,
                output_hc_up_, output_hc_up_t_,
                d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                d_hc_inj_w_, d_x_, d_x_q8_,
                cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, false, cfg_.rms_eps, stream_);
    cur = mark(stats.hc_ms, cur);

    gemv_cuda(output_w_, output_t_, d_x_, d_x_q8_, d_logits_, cfg_.vocab, cfg_.n_embd, stream_);
    cur = mark(stats.lm_head_ms, cur);

    argmax_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_tok_, stream_);
    CK(cudaMemcpyAsync(h_sampled_tok_, d_sampled_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    cur = mark(stats.sample_ms, cur);

    CK(cudaStreamEndCapture(stream_, &pg));
    CK(cudaGraphInstantiate(&pge, pg, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(pge, stream_));
    CK(cudaStreamSynchronize(stream_));

    std::vector<uint64_t> h_ts((size_t)ts_cnt);
    CK(cudaMemcpy(h_ts.data(), d_ts, (size_t)ts_cnt * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    for (const auto& sp : spans) {
        if (sp.b < ts_cnt && sp.a < ts_cnt) {
            *(sp.dst) += (double)(h_ts[sp.b] - h_ts[sp.a]) * 1e-6;
        }
    }
    if (seq_ == 12) {
        printf("\n=== Sub-layer GPU timings (in-graph, seq=12, cal_ts=%.4f ms/2ts) ===\n", sub_ts_cal);
        printf("  HC_blk4 : post+pre=%.4f | FA_blk3: qkv=%.4f rope=%.4f dec=%.4f out=%.4f\n",
               sub_hc_post_pre, sub_fa_qkv, sub_fa_rope, sub_fa_dec, sub_fa_out);
        printf("  GDN_blk4: qkv+ba+conv=%.4f dec=%.4f norm=%.4f out=%.4f | MOE_blk4: gu+shexp=%.4f down=%.4f\n",
               sub_gdn_qkv_ba_conv, sub_gdn_dec, sub_gdn_norm, sub_gdn_out, sub_moe_gu_shexp, sub_moe_down);
    }
    stats.cpu_prep_ms += h2d_ms;
    stats.total_ms = stats.cpu_prep_ms + stats.ple_gpu_ms + stats.hc_ms +
                     stats.full_attn_ms + stats.gdn_ms + stats.moe_ms +
                     stats.lm_head_ms + stats.sample_ms;

    cudaGraphExecDestroy(pge);
    cudaGraphDestroy(pg);
    cudaFree(d_ts);

    token_history_.push_back(token);
    seq_++;
    ring_slot_ = (ring_slot_ + 1) & 3;
    return *h_sampled_tok_;
}

bool Model::debug_verify_batch_vs_seq(const std::vector<int>& prefix, const std::vector<int>& probe,
                                      int& out_argmax_mismatches, double& out_max_abs_diff, double& out_min_cos) {
    out_argmax_mismatches = 0;
    out_max_abs_diff = 0.0;
    out_min_cos = 1.0;
    const int B = (int)probe.size();
    if (B <= 0 || B > MAX_BATCH || prefix.size() + probe.size() >= (size_t)ctx_len_) {
        fprintf(stderr, "debug_verify_batch_vs_seq: invalid sizes prefix=%zu probe=%zu\n", prefix.size(), probe.size());
        return false;
    }

    const int64_t V = cfg_.vocab;
    std::vector<float> logits_seq((size_t)B * (size_t)V);
    std::vector<float> logits_bat((size_t)B * (size_t)V);

    // 1. Sequential reference: prefill prefix, then enqueue_forward(false) per probe token
    reset();
    for (int id : prefix) forward(id, 0.0f, 20, 0.95f, false, false);
    for (int b = 0; b < B; b++) {
        prepare_host_inputs(probe[b]);
        enqueue_forward(false);
        CK(cudaMemcpyAsync(logits_seq.data() + (size_t)b * (size_t)V, d_logits_, (size_t)V * sizeof(float),
                           cudaMemcpyDeviceToHost, stream_));
        CK(cudaStreamSynchronize(stream_));
        token_history_.push_back(probe[b]);
        seq_++;
        ring_slot_ = (ring_slot_ + 1) & 3;
    }

    // 2. Batched run: identical prefix, then enqueue_forward_batch(B, false)
    reset();
    for (int id : prefix) forward(id, 0.0f, 20, 0.95f, false, false);
    std::vector<int> extra_hist;
    int64_t ple_rows[16];
    for (int b = 0; b < B; b++) {
        dequant_token_emb(probe[b], h_emb_batch_ + (size_t)b * cfg_.n_embd);
        if (ple_active_) {
            compute_ple_rows(probe[b], extra_hist.data(), (int)extra_hist.size(), ple_rows);
            ple_file_.read_rows_dequant(ple_rows, (int)cfg_.ple_n_heads,
                                        h_ple_batch_ + (size_t)b * cfg_.ple_n_heads * cfg_.ple_embd_dim);
        }
        extra_hist.push_back(probe[b]);
    }
    *h_pos_ = (int)seq_;
    *h_ring_slot_ = ring_slot_;
    enqueue_forward_batch(B, false);
    CK(cudaMemcpyAsync(logits_bat.data(), d_logits_, (size_t)B * (size_t)V * sizeof(float),
                       cudaMemcpyDeviceToHost, stream_));
    CK(cudaStreamSynchronize(stream_));

    // 3. Compare logits_seq vs logits_bat
    for (int b = 0; b < B; b++) {
        const float* a = logits_seq.data() + (size_t)b * (size_t)V;
        const float* c = logits_bat.data() + (size_t)b * (size_t)V;
        double dot = 0.0, na = 0.0, nc = 0.0, max_diff = 0.0;
        size_t bit_diffs = 0;
        int arg_a = 0, arg_c = 0;
        float top1 = -1e30f, top2 = -1e30f;
        for (int64_t i = 0; i < V; i++) {
            float va = a[i], vc = c[i];
            if (va > top1) { top2 = top1; top1 = va; arg_a = (int)i; }
            else if (va > top2) { top2 = va; }
            if (vc > c[arg_c]) arg_c = (int)i;
            double d = fabs((double)va - (double)vc);
            if (d > max_diff) max_diff = d;
            uint32_t ua, uc;
            memcpy(&ua, &va, 4);
            memcpy(&uc, &vc, 4);
            if (ua != uc) bit_diffs++;
            dot += (double)va * (double)vc;
            na += (double)va * (double)va;
            nc += (double)vc * (double)vc;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nc) + 1e-12);
        if (arg_a != arg_c) out_argmax_mismatches++;
        out_max_abs_diff = std::max(out_max_abs_diff, max_diff);
        out_min_cos = std::min(out_min_cos, cos_sim);
        printf("[MODEL_B%d ple=%d pos=%d] tok=%d cos=%.9f max_diff=%.7f bit_diffs=%zu argmax=(%d vs %d) top2_margin=%.5f\n",
               B, ple_active_ ? 1 : 0, (int)seq_ + b, probe[b], cos_sim, max_diff, bit_diffs, arg_a, arg_c, top1 - top2);
    }
    return true;
}
