#include "model.h"
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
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
    if (graph_sample_exec_) { cudaGraphExecDestroy(graph_sample_exec_); graph_sample_exec_ = nullptr; }
    if (graph_sample_) { cudaGraphDestroy(graph_sample_); graph_sample_ = nullptr; }
    if (graph_sample_topk_exec_) { cudaGraphExecDestroy(graph_sample_topk_exec_); graph_sample_topk_exec_ = nullptr; }
    if (graph_sample_topk_) { cudaGraphDestroy(graph_sample_topk_); graph_sample_topk_ = nullptr; }
    if (graph_mtp_draft_exec_) { cudaGraphExecDestroy(graph_mtp_draft_exec_); graph_mtp_draft_exec_ = nullptr; }
    if (graph_mtp_draft_) { cudaGraphDestroy(graph_mtp_draft_); graph_mtp_draft_ = nullptr; }
    if (graph_mtp_draft_topk_exec_) { cudaGraphExecDestroy(graph_mtp_draft_topk_exec_); graph_mtp_draft_topk_exec_ = nullptr; }
    if (graph_mtp_draft_topk_) { cudaGraphDestroy(graph_mtp_draft_topk_); graph_mtp_draft_topk_ = nullptr; }
    if (graph_mtp_kv_exec_) { cudaGraphExecDestroy(graph_mtp_kv_exec_); graph_mtp_kv_exec_ = nullptr; }
    if (graph_mtp_kv_) { cudaGraphDestroy(graph_mtp_kv_); graph_mtp_kv_ = nullptr; }
    for (int i = 0; i <= MAX_BATCH; i++) {
        if (graph_verify_exec_[i]) { cudaGraphExecDestroy(graph_verify_exec_[i]); graph_verify_exec_[i] = nullptr; }
        if (graph_verify_[i]) { cudaGraphDestroy(graph_verify_[i]); graph_verify_[i] = nullptr; }
        if (graph_verify_topk_exec_[i]) { cudaGraphExecDestroy(graph_verify_topk_exec_[i]); graph_verify_topk_exec_[i] = nullptr; }
        if (graph_verify_topk_[i]) { cudaGraphDestroy(graph_verify_topk_[i]); graph_verify_topk_[i] = nullptr; }
    }
    if (graph_prefill1_exec_) { cudaGraphExecDestroy(graph_prefill1_exec_); graph_prefill1_exec_ = nullptr; }
    if (graph_prefill1_) { cudaGraphDestroy(graph_prefill1_); graph_prefill1_ = nullptr; }
    if (graph_prefill1_mtp_exec_) { cudaGraphExecDestroy(graph_prefill1_mtp_exec_); graph_prefill1_mtp_exec_ = nullptr; }
    if (graph_prefill1_mtp_) { cudaGraphDestroy(graph_prefill1_mtp_); graph_prefill1_mtp_ = nullptr; }
    if (graph_prefill4_exec_) { cudaGraphExecDestroy(graph_prefill4_exec_); graph_prefill4_exec_ = nullptr; }
    if (graph_prefill4_) { cudaGraphDestroy(graph_prefill4_); graph_prefill4_ = nullptr; }
    if (graph_prefill4_mtp_exec_) { cudaGraphExecDestroy(graph_prefill4_mtp_exec_); graph_prefill4_mtp_exec_ = nullptr; }
    if (graph_prefill4_mtp_) { cudaGraphDestroy(graph_prefill4_mtp_); graph_prefill4_mtp_ = nullptr; }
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
    expert_cache_on_ = false;
    layer_expert_cached_.clear();
    n_cache_slots_ = 0;
    slot_span_ = 0;
    cache_up_off_ = 0;
    cache_down_off_ = 0;
    d_expert_cache_ = nullptr;
    d_expert_table_ = nullptr;
    d_expert_slot_key_ = nullptr;
    d_expert_ref_ = nullptr;
    d_expert_clock_ = nullptr;
    d_gate_ptrs_ = nullptr;
    d_up_ptrs_ = nullptr;
    d_down_ptrs_ = nullptr;
    layer_gate_bytes_.clear();
    layer_up_bytes_.clear();
    layer_down_bytes_.clear();
    kv_pages_allocated_ = 0;
    max_kv_pages_ = 0;
    has_mtp_kv_ = false;
    kv_host_spilled_logged_ = false;
    d_k_pages_ = d_v_pages_ = d_k_pages_mtp_ = d_v_pages_mtp_ = nullptr;
    d_k_scales_ = d_v_scales_ = d_k_scales_mtp_ = d_v_scales_mtp_ = nullptr;
    h_k_pages_.clear(); h_v_pages_.clear(); h_k_scales_.clear(); h_v_scales_.clear();
    h_k_pages_mtp_.clear(); h_v_pages_mtp_.clear(); h_k_scales_mtp_.clear(); h_v_scales_mtp_.clear();
    d_attn_split_m_ = d_attn_split_l_ = d_attn_split_o_ = nullptr;
    d_ssm_ = d_conv_state_ = d_ple_conv_state_ = nullptr;
    token_history_.clear();
    kv_tokens_.clear();
    checkpoints_.clear();
    mtp_kv_valid_len_ = 0;
    seq_ = 0;
    ring_slot_ = 0;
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
    void* devptr = ptr;
    if (cudaHostGetDevicePointer(&devptr, ptr, 0) != cudaSuccess) devptr = ptr;
    host_allocs_.push_back(ptr);
    pinned_weights_bytes_ += te.size;
    dev_[name] = devptr;
    return true;
}

void Model::bind_moe(const LayerWeights& L, int layer, int B,
                     const uint8_t*& gate, const uint8_t*& up, const uint8_t*& down, const int*& idx) {
    gate = L.gate_exps;
    up = L.up_exps;
    down = L.down_exps;
    idx = d_topk_idx_;
    if (!expert_cache_on_ || (size_t)layer >= layer_expert_cached_.size() || !layer_expert_cached_[(size_t)layer]) {
        return;
    }
    stage_experts_cuda(d_topk_idx_, L.gate_exps, L.up_exps, L.down_exps,
                       d_expert_cache_, d_expert_table_, d_expert_slot_key_, d_expert_ref_, d_expert_clock_,
                       d_gate_ptrs_, d_up_ptrs_, d_down_ptrs_,
                       layer, (int)cfg_.n_expert, (int)cfg_.n_expert_used, B, n_cache_slots_,
                       slot_span_, cache_up_off_, cache_down_off_,
                       layer_gate_bytes_[(size_t)layer], layer_up_bytes_[(size_t)layer],
                       layer_down_bytes_[(size_t)layer], stream_);
}

bool Model::ensure_kv_pages(int64_t needed_tokens) {
    if (needed_tokens <= 0) needed_tokens = 1;
    int need = (int)((needed_tokens + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
    if (need > max_kv_pages_) need = max_kv_pages_;
    if (need <= kv_pages_allocated_) return true;

    if (stream_) CK(cudaStreamSynchronize(stream_));
    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    const size_t trunk_data_bytes = (size_t)n_full_ * cfg_.n_head_kv * KV_PAGE_TOKENS * cfg_.head_dim;
    const size_t trunk_scale_bytes = (size_t)n_full_ * cfg_.n_head_kv * KV_PAGE_TOKENS * sizeof(__half);
    const size_t trunk_page_bytes = align256(trunk_data_bytes) * 2 + align256(trunk_scale_bytes) * 2;
    const size_t mtp_data_bytes = (size_t)1 * cfg_.n_head_kv * KV_PAGE_TOKENS * cfg_.head_dim;
    const size_t mtp_scale_bytes = (size_t)1 * cfg_.n_head_kv * KV_PAGE_TOKENS * sizeof(__half);
    const size_t mtp_page_bytes = has_mtp_kv_ ? (align256(mtp_data_bytes) * 2 + align256(mtp_scale_bytes) * 2) : 0;
    const size_t page_total = trunk_page_bytes + mtp_page_bytes;

    for (int p = kv_pages_allocated_; p < need; p++) {
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        uint8_t* dev_base = nullptr;
        const size_t kv_vram_reserve = (kv_pages_allocated_ < 2) ? (64ULL << 20) : (128ULL << 20);
        if (free_vram >= page_total + kv_vram_reserve) {
            void* vp = nullptr;
            if (cudaMalloc(&vp, page_total) == cudaSuccess && vp) {
                vram_allocs_.push_back(vp);
                dev_base = (uint8_t*)vp;
            } else {
                cudaGetLastError();
            }
        }
        if (!dev_base) {
            void* hp = nullptr;
            if (cudaHostAlloc(&hp, page_total, cudaHostAllocMapped) != cudaSuccess || !hp) {
                fprintf(stderr, "model: failed to allocate KV page %d (%zu bytes)\n", p, page_total);
                return false;
            }
            host_allocs_.push_back(hp);
            void* dp = hp;
            if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) dp = hp;
            dev_base = (uint8_t*)dp;
            if (!kv_host_spilled_logged_) {
                fprintf(stderr, "model: elastic KV spilling overflow pages to pinned host RAM at page %d (%d tokens)\n",
                        p, p * KV_PAGE_TOKENS);
                kv_host_spilled_logged_ = true;
            }
        }

        size_t off = 0;
        h_k_pages_[p]  = (int8_t*)(dev_base + off); off += align256(trunk_data_bytes);
        h_v_pages_[p]  = (int8_t*)(dev_base + off); off += align256(trunk_data_bytes);
        h_k_scales_[p] = (__half*)(dev_base + off); off += align256(trunk_scale_bytes);
        h_v_scales_[p] = (__half*)(dev_base + off); off += align256(trunk_scale_bytes);
        if (has_mtp_kv_) {
            h_k_pages_mtp_[p]  = (int8_t*)(dev_base + off); off += align256(mtp_data_bytes);
            h_v_pages_mtp_[p]  = (int8_t*)(dev_base + off); off += align256(mtp_data_bytes);
            h_k_scales_mtp_[p] = (__half*)(dev_base + off); off += align256(mtp_scale_bytes);
            h_v_scales_mtp_[p] = (__half*)(dev_base + off); off += align256(mtp_scale_bytes);
        }
    }

    int count = need - kv_pages_allocated_;
    CK(cudaMemcpy(d_k_pages_ + kv_pages_allocated_, h_k_pages_.data() + kv_pages_allocated_, (size_t)count * sizeof(int8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v_pages_ + kv_pages_allocated_, h_v_pages_.data() + kv_pages_allocated_, (size_t)count * sizeof(int8_t*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k_scales_ + kv_pages_allocated_, h_k_scales_.data() + kv_pages_allocated_, (size_t)count * sizeof(__half*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v_scales_ + kv_pages_allocated_, h_v_scales_.data() + kv_pages_allocated_, (size_t)count * sizeof(__half*), cudaMemcpyHostToDevice));
    if (has_mtp_kv_) {
        CK(cudaMemcpy(d_k_pages_mtp_ + kv_pages_allocated_, h_k_pages_mtp_.data() + kv_pages_allocated_, (size_t)count * sizeof(int8_t*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v_pages_mtp_ + kv_pages_allocated_, h_v_pages_mtp_.data() + kv_pages_allocated_, (size_t)count * sizeof(int8_t*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k_scales_mtp_ + kv_pages_allocated_, h_k_scales_mtp_.data() + kv_pages_allocated_, (size_t)count * sizeof(__half*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_v_scales_mtp_ + kv_pages_allocated_, h_v_scales_mtp_.data() + kv_pages_allocated_, (size_t)count * sizeof(__half*), cudaMemcpyHostToDevice));
    }
    kv_pages_allocated_ = need;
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

    // Allocate persistent paged INT8 KV tables + initial 2 pages (4096 tokens, ~44 MiB) + split-K scratch
    max_kv_pages_ = std::max(1, (int)((ctx_len_ + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS));
    alloc_vram(&d_k_pages_, (size_t)max_kv_pages_ * sizeof(int8_t*), true);
    alloc_vram(&d_v_pages_, (size_t)max_kv_pages_ * sizeof(int8_t*), true);
    alloc_vram(&d_k_scales_, (size_t)max_kv_pages_ * sizeof(__half*), true);
    alloc_vram(&d_v_scales_, (size_t)max_kv_pages_ * sizeof(__half*), true);
    h_k_pages_.assign((size_t)max_kv_pages_, nullptr);
    h_v_pages_.assign((size_t)max_kv_pages_, nullptr);
    h_k_scales_.assign((size_t)max_kv_pages_, nullptr);
    h_v_scales_.assign((size_t)max_kv_pages_, nullptr);

    bool has_mtp_in_gguf = (gguf_.find("blk." + std::to_string((int)cfg_.n_layer) + ".nextn.eh_proj.weight") != nullptr);
    has_mtp_kv_ = has_mtp_in_gguf;
    if (has_mtp_kv_) {
        alloc_vram(&d_k_pages_mtp_, (size_t)max_kv_pages_ * sizeof(int8_t*), true);
        alloc_vram(&d_v_pages_mtp_, (size_t)max_kv_pages_ * sizeof(int8_t*), true);
        alloc_vram(&d_k_scales_mtp_, (size_t)max_kv_pages_ * sizeof(__half*), true);
        alloc_vram(&d_v_scales_mtp_, (size_t)max_kv_pages_ * sizeof(__half*), true);
        h_k_pages_mtp_.assign((size_t)max_kv_pages_, nullptr);
        h_v_pages_mtp_.assign((size_t)max_kv_pages_, nullptr);
        h_k_scales_mtp_.assign((size_t)max_kv_pages_, nullptr);
        h_v_scales_mtp_.assign((size_t)max_kv_pages_, nullptr);
    }

    int64_t split_cnt = (int64_t)MAX_BATCH * cfg_.n_head * ATTN_SPLITS;
    alloc_vram(&d_attn_split_m_, (size_t)split_cnt * sizeof(float));
    alloc_vram(&d_attn_split_l_, (size_t)split_cnt * sizeof(float));
    alloc_vram(&d_attn_split_o_, (size_t)split_cnt * cfg_.head_dim * sizeof(float));

    int64_t init_kv_tokens = std::min<int64_t>(ctx_len_, 2LL * KV_PAGE_TOKENS);
    if (!ensure_kv_pages(init_kv_tokens)) return false;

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
    alloc_vram(&d_topk_scratch_, (size_t)MAX_BATCH * TOPK_SCRATCH_INTS_PER_B * sizeof(int), true);
    alloc_vram(&d_topk_vals_, (size_t)MAX_BATCH * TOPK_GPU_MAX * sizeof(float));
    alloc_vram(&d_topk_idx_out_, (size_t)MAX_BATCH * TOPK_GPU_MAX * sizeof(int));
    alloc_vram(&d_pos_, sizeof(int));
    alloc_vram(&d_ring_slot_, sizeof(int));
    alloc_vram(&d_mtp_pos_, (size_t)MAX_BATCH * sizeof(int));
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
    alloc_host(&h_topk_vals_, (size_t)MAX_BATCH * TOPK_GPU_MAX * sizeof(float));
    alloc_host(&h_topk_idx_, (size_t)MAX_BATCH * TOPK_GPU_MAX * sizeof(int));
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
    if (const char* cap = std::getenv("QWEN4_WEIGHT_BUDGET_MIB")) {
        unsigned long long mib = std::strtoull(cap, nullptr, 10);
        if (mib > 0) {
            size_t cap_bytes = (size_t)mib << 20;
            if (cap_bytes < vram_budget) vram_budget = cap_bytes;
        }
    }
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
    // Pass 3: Hybrid Static-Prefix + Per-Layer-Selective Dynamic Expert Cache.
    // All layers stay 100% static in VRAM when they fit; otherwise keep as many full layers
    // static as leave ample resident cache slots for the remaining spilled layers.
    size_t moe_bytes = 0;
    layer_gate_bytes_.assign((size_t)cfg_.n_layer, 0);
    layer_up_bytes_.assign((size_t)cfg_.n_layer, 0);
    layer_down_bytes_.assign((size_t)cfg_.n_layer, 0);
    layer_expert_cached_.assign((size_t)cfg_.n_layer, false);
    bool expert_layout_ok = !moe_names.empty() && cfg_.n_expert > 0;
    for (const auto& name : moe_names) {
        const auto& te = gguf_.tensors.at(name);
        moe_bytes += te.size;
        if (te.size % (size_t)cfg_.n_expert != 0) {
            expert_layout_ok = false;
            continue;
        }
        const int layer = atoi(name.c_str() + 4);
        if (layer < 0 || layer >= (int)cfg_.n_layer) {
            expert_layout_ok = false;
            continue;
        }
        const int64_t eb = (int64_t)(te.size / (size_t)cfg_.n_expert);
        if (name.find("ffn_gate_exps") != std::string::npos)      layer_gate_bytes_[(size_t)layer] = eb;
        else if (name.find("ffn_up_exps") != std::string::npos)   layer_up_bytes_[(size_t)layer] = eb;
        else if (name.find("ffn_down_exps") != std::string::npos) layer_down_bytes_[(size_t)layer] = eb;
        else expert_layout_ok = false;
    }
    std::vector<size_t> layer_moe_bytes((size_t)cfg_.n_layer, 0);
    for (int64_t i = 0; i < cfg_.n_layer; i++) {
        if (!layer_gate_bytes_[(size_t)i] || !layer_up_bytes_[(size_t)i] || !layer_down_bytes_[(size_t)i]) {
            expert_layout_ok = false;
        } else {
            layer_moe_bytes[(size_t)i] = (size_t)(layer_gate_bytes_[(size_t)i] + layer_up_bytes_[(size_t)i] + layer_down_bytes_[(size_t)i]) * (size_t)cfg_.n_expert;
        }
    }
    const bool experts_fit = expert_layout_ok && vram_budget >= moe_bytes;
    if (experts_fit || !expert_layout_ok) {
        for (const auto& name : moe_names) {
            if (!upload_tensor(name, vram_budget, true)) return false;
        }
    } else {
        auto align16 = [](int64_t x) -> int64_t { return (x + 15LL) & ~15LL; };
        const int64_t k_used = cfg_.n_expert_used > 0 ? cfg_.n_expert_used : 8;
        const size_t ptr_bytes = (size_t)MAX_BATCH * (size_t)k_used * sizeof(const uint8_t*);
        const int table_n = (int)(cfg_.n_layer * cfg_.n_expert);
        const size_t compact_bytes = ptr_bytes * 3 + (size_t)table_n * sizeof(int) + 64ULL * 1024ULL;
        const size_t reserve = 64ULL << 20;

        int chosen_static = -1;
        int64_t chosen_up_off = 0, chosen_down_off = 0, chosen_span = 0;
        for (int target_per_layer : {96, 48, 0}) {
            for (int ns = (int)cfg_.n_layer - 1; ns >= 0; ns--) {
                size_t static_bytes = 0;
                for (int l = 0; l < ns; l++) static_bytes += layer_moe_bytes[(size_t)l];
                if (vram_budget < static_bytes + compact_bytes + reserve) continue;

                int64_t mg = 0, mu = 0, md = 0;
                for (int l = ns; l < (int)cfg_.n_layer; l++) {
                    mg = std::max(mg, layer_gate_bytes_[(size_t)l]);
                    mu = std::max(mu, layer_up_bytes_[(size_t)l]);
                    md = std::max(md, layer_down_bytes_[(size_t)l]);
                }
                int64_t u_off = align16(mg);
                int64_t d_off = align16(u_off + mu);
                int64_t span = align16(d_off + md);
                size_t rem_budget = vram_budget - static_bytes - compact_bytes - reserve;
                int slots = span ? (int)(rem_budget / (size_t)span) : 0;
                int need_slots = target_per_layer > 0 ? ((int)cfg_.n_layer - ns) * target_per_layer : (int)(MAX_BATCH * k_used);
                if (slots >= need_slots) {
                    chosen_static = ns;
                    chosen_up_off = u_off;
                    chosen_down_off = d_off;
                    chosen_span = span;
                    break;
                }
            }
            if (chosen_static >= 0) break;
        }

        if (chosen_static < 0 || chosen_span <= 0) {
            fprintf(stderr, "model: %d MiB left after dense weights, streaming experts from host\n",
                    (int)(vram_budget / (1024 * 1024)));
            for (const auto& name : moe_names) {
                if (!upload_tensor(name, vram_budget, true)) return false;
            }
        } else {
            std::vector<std::string> spilled_names;
            for (const auto& name : moe_names) {
                const int layer = atoi(name.c_str() + 4);
                if (layer < chosen_static) {
                    if (!upload_tensor(name, vram_budget, true)) return false;
                } else {
                    layer_expert_cached_[(size_t)layer] = true;
                    spilled_names.push_back(name);
                }
            }

            // Single contiguous pinned slab for spilled MoE layers (guards >= 2 GiB free RAM)
            auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
            size_t slab_bytes = 0;
            std::vector<size_t> slab_offs(spilled_names.size(), 0);
            for (size_t i = 0; i < spilled_names.size(); i++) {
                slab_offs[i] = slab_bytes;
                slab_bytes += align256(gguf_.tensors.at(spilled_names[i]).size);
            }

            bool slab_ok = false;
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            if (slab_bytes > 0 && ms.ullAvailPhys >= slab_bytes + (2ULL << 30)) {
                void* slab = nullptr;
                if (cudaHostAlloc(&slab, slab_bytes, cudaHostAllocMapped) == cudaSuccess && slab) {
                    void* slab_dev = slab;
                    if (cudaHostGetDevicePointer(&slab_dev, slab, 0) != cudaSuccess) slab_dev = slab;
                    host_allocs_.push_back(slab);
                    pinned_weights_bytes_ += slab_bytes;
                    for (size_t i = 0; i < spilled_names.size(); i++) {
                        const auto& te = gguf_.tensors.at(spilled_names[i]);
                        memcpy((uint8_t*)slab + slab_offs[i], gguf_.tensor_ptr(te), te.size);
                        dev_[spilled_names[i]] = (uint8_t*)slab_dev + slab_offs[i];
                    }
                    slab_ok = true;
                } else {
                    cudaGetLastError();
                }
            } else if (slab_bytes > 0) {
                fprintf(stderr, "model: warning - low system RAM (avail %.1f GiB vs spilled %.2f GiB), falling back to per-tensor pinned allocs\n",
                        ms.ullAvailPhys / 1073741824.0, slab_bytes / 1073741824.0);
            }
            if (!slab_ok) {
                size_t ignored = 0;
                for (const auto& name : spilled_names) {
                    if (!upload_tensor(name, ignored, false)) return false;
                }
            }

            size_t slot_budget = vram_budget > compact_bytes + reserve ? vram_budget - compact_bytes - reserve : 0;
            int n_slots = (int)(slot_budget / (size_t)chosen_span);
            const int max_slots = (int)((cfg_.n_layer - chosen_static) * cfg_.n_expert);
            if (n_slots > max_slots) n_slots = max_slots;
            if (n_slots < (int)(MAX_BATCH * k_used)) n_slots = std::min(max_slots, (int)(MAX_BATCH * k_used));

            alloc_vram(&d_expert_cache_, (size_t)n_slots * (size_t)chosen_span);
            alloc_vram(&d_gate_ptrs_, ptr_bytes);
            alloc_vram(&d_up_ptrs_, ptr_bytes);
            alloc_vram(&d_down_ptrs_, ptr_bytes);
            alloc_vram(&d_expert_table_, (size_t)table_n * sizeof(int));
            alloc_vram(&d_expert_slot_key_, (size_t)n_slots * sizeof(int));
            alloc_vram(&d_expert_ref_, (size_t)n_slots * sizeof(uint8_t), true);
            alloc_vram(&d_expert_clock_, sizeof(int), true);
            CK(cudaMemset(d_expert_table_, 0xFF, (size_t)table_n * sizeof(int)));
            CK(cudaMemset(d_expert_slot_key_, 0xFF, (size_t)n_slots * sizeof(int)));
            expert_cache_on_ = true;
            n_cache_slots_ = n_slots;
            slot_span_ = chosen_span;
            cache_up_off_ = chosen_up_off;
            cache_down_off_ = chosen_down_off;
            vram_weights_bytes_ += (size_t)n_slots * (size_t)chosen_span;
            int cached_layers = (int)cfg_.n_layer - chosen_static;
            fprintf(stderr,
                    "model: hybrid expert cache: %d static VRAM layers + %d cached layers (%d slots = %.0f MiB, %.1f slots/layer)\n",
                    chosen_static, cached_layers, n_slots,
                    ((size_t)n_slots * (size_t)chosen_span) / 1048576.0,
                    cached_layers > 0 ? (double)n_slots / cached_layers : 0.0);
        }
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
    kv_tokens_.clear();
    checkpoints_.clear();
    mtp_kv_valid_len_ = 0;
    if (!stream_) return;
    CK(cudaMemsetAsync(d_ssm_, 0, (size_t)RING_SLOTS * (size_t)ssm_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_conv_state_, 0, (size_t)RING_SLOTS * (size_t)conv_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_ple_conv_state_, 0, (size_t)RING_SLOTS * (size_t)ple_slot_stride_ * sizeof(float), stream_));
    CK(cudaMemsetAsync(d_h_pending_, 0, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float), stream_));
    CK(cudaStreamSynchronize(stream_));
}

void Model::save_checkpoint() {
    if (seq_ <= 0 || !stream_) return;
    const bool mtp_ok = (mtp_kv_valid_len_ >= seq_);
    for (const auto& existing : checkpoints_) {
        if (existing.tokens.size() == token_history_.size() &&
            existing.tokens == token_history_ &&
            (!mtp_ok || existing.mtp_kv_valid)) {
            return;
        }
    }
    CK(cudaStreamSynchronize(stream_));
    StateCheckpoint cp;
    cp.tokens = token_history_;
    cp.mtp_kv_valid = mtp_ok;
    cp.ssm.resize((size_t)ssm_slot_stride_);
    cp.conv.resize((size_t)conv_slot_stride_);
    cp.ple_conv.resize((size_t)ple_slot_stride_);
    const size_t hc_elems = (size_t)(cfg_.hc_count * cfg_.n_embd);
    cp.h_pending.resize(hc_elems);

    CK(cudaMemcpy(cp.ssm.data(), d_ssm_ + (size_t)ring_slot_ * ssm_slot_stride_,
                  cp.ssm.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cp.conv.data(), d_conv_state_ + (size_t)ring_slot_ * conv_slot_stride_,
                  cp.conv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cp.ple_conv.data(), d_ple_conv_state_ + (size_t)ring_slot_ * ple_slot_stride_,
                  cp.ple_conv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cp.h_pending.data(), d_h_pending_, hc_elems * sizeof(float), cudaMemcpyDeviceToHost));

    for (auto& existing : checkpoints_) {
        if (existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return;
        }
    }
    if ((int)checkpoints_.size() >= MAX_CHECKPOINTS) {
        std::sort(checkpoints_.begin(), checkpoints_.end(),
                  [](const StateCheckpoint& a, const StateCheckpoint& b) {
                      return a.tokens.size() < b.tokens.size();
                  });
        checkpoints_.erase(checkpoints_.begin() + (ptrdiff_t)(checkpoints_.size() / 2));
    }
    checkpoints_.push_back(std::move(cp));
}

int Model::restore_prefix(const std::vector<int>& ids, bool need_mtp) {
    if (ids.size() <= 1) {
        reset();
        return 0;
    }
    if (!token_history_.empty() &&
        token_history_.size() < ids.size() &&
        kv_tokens_.size() >= token_history_.size() &&
        std::equal(token_history_.begin(), token_history_.end(), kv_tokens_.begin()) &&
        std::equal(token_history_.begin(), token_history_.end(), ids.begin()) &&
        (!need_mtp || mtp_kv_valid_len_ >= (int64_t)token_history_.size())) {
        return (int)token_history_.size();
    }

    int best_idx = -1;
    size_t best_len = 0;
    for (int i = 0; i < (int)checkpoints_.size(); i++) {
        const auto& cp = checkpoints_[i];
        if (cp.tokens.empty() || cp.tokens.size() >= ids.size()) continue;
        if (cp.tokens.size() > kv_tokens_.size()) continue;
        if (need_mtp && (!cp.mtp_kv_valid || mtp_kv_valid_len_ < (int64_t)cp.tokens.size())) continue;
        if (!std::equal(cp.tokens.begin(), cp.tokens.end(), kv_tokens_.begin())) continue;
        if (!std::equal(cp.tokens.begin(), cp.tokens.end(), ids.begin())) continue;
        if (cp.tokens.size() > best_len) {
            best_len = cp.tokens.size();
            best_idx = i;
        }
    }
    if (best_idx < 0) {
        reset();
        return 0;
    }

    const StateCheckpoint cp = checkpoints_[best_idx];
    CK(cudaStreamSynchronize(stream_));
    ring_slot_ = 0;
    seq_ = (int64_t)cp.tokens.size();
    token_history_ = cp.tokens;
    kv_tokens_ = cp.tokens;
    mtp_kv_valid_len_ = cp.mtp_kv_valid ? seq_ : 0;

    CK(cudaMemcpyAsync(d_ssm_, cp.ssm.data(), cp.ssm.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_conv_state_, cp.conv.data(), cp.conv.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ple_conv_state_, cp.ple_conv.data(), cp.ple_conv.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_h_pending_, cp.h_pending.data(), cp.h_pending.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaStreamSynchronize(stream_));

    checkpoints_.erase(
        std::remove_if(checkpoints_.begin(), checkpoints_.end(),
                       [&](const StateCheckpoint& c) { return c.tokens.size() > (size_t)seq_; }),
        checkpoints_.end());
    return (int)seq_;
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

void Model::enqueue_trunk_layers(int B, LogitsMode mode) {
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
                                            d_q_, d_gate_, d_k_pages_, d_v_pages_, d_k_scales_, d_v_scales_,
                                            d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
                                            cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, B, stream_);
            attn_decode_gqa_gated_q8_batch_cuda(d_q_, d_gate_,
                                                (const int8_t* const*)d_k_pages_, (const int8_t* const*)d_v_pages_,
                                                (const __half* const*)d_k_scales_, (const __half* const*)d_v_scales_,
                                                d_attn_out_, d_attn_q8_,
                                                d_attn_split_m_, d_attn_split_l_, d_attn_split_o_,
                                                d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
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
        const uint8_t* moe_gate = nullptr;
        const uint8_t* moe_up = nullptr;
        const uint8_t* moe_down = nullptr;
        const int* moe_idx = nullptr;
        bind_moe(L, (int)i, B, moe_gate, moe_up, moe_down, moe_idx);
        const bool use_exp_cache = expert_cache_on_ && (size_t)i < layer_expert_cached_.size() && layer_expert_cached_[(size_t)i];
        moe_gate_up_swiglu_q8_batch_cuda(moe_gate, L.gate_exps_t, moe_up, L.up_exps_t,
                                         d_x_q8_, d_moe_shexp_q8_, moe_idx, (int)cfg_.n_expert_used,
                                         cfg_.moe_inter, cfg_.n_embd, B, stream_,
                                         use_exp_cache ? d_gate_ptrs_ : nullptr,
                                         use_exp_cache ? d_up_ptrs_ : nullptr);
        shexp_gate_up_swiglu_q8_batch_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                           L.gate_inp_shexp, d_x_, d_x_q8_,
                                           d_moe_shexp_q8_ + shexp_q8_off, shexp_slot_stride,
                                           d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, B, stream_aux_);
        join_aux();
        moe_down_shexp_hc_combine_batch_cuda(moe_down, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                             d_moe_shexp_q8_, moe_idx, d_topk_w_, d_shexp_gate_,
                                             d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                             cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, B, stream_,
                                             use_exp_cache ? d_down_ptrs_ : nullptr);
    }

    if (mode == LogitsMode::None) return;

    // Final HC mixer (use_combine=false; leaves d_hc_ untouched for MTP!)
    hc_pre_batch_cuda(d_hc_, output_hc_norm_, output_hc_down_, output_hc_down_t_,
                      output_hc_up_, output_hc_up_t_,
                      d_hc_normed_, d_hc_normed_q8_, d_hc_down_, d_hc_down_q8_,
                      d_hc_inj_w_, d_x_, d_x_q8_,
                      cfg_.hc_count, cfg_.n_embd, cfg_.hc_low_rank, false, cfg_.rms_eps, B, stream_);

    // LM Head
    gemm_batch_cuda(output_w_, output_t_, d_x_, d_x_q8_, d_logits_, cfg_.vocab, cfg_.n_embd, B, stream_);

    if (mode == LogitsMode::Argmax) {
        if (B <= 1) {
            argmax_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_tok_, stream_);
            CK(cudaMemcpyAsync(h_sampled_tok_, d_sampled_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
        } else {
            argmax_batch_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_batch_, B, stream_);
            CK(cudaMemcpyAsync(h_sampled_batch_, d_sampled_batch_, (size_t)B * sizeof(int), cudaMemcpyDeviceToHost, stream_));
        }
    } else if (mode == LogitsMode::TopK) {
        topk_logits_batch_cuda(d_logits_, cfg_.vocab, d_topk_scratch_, d_topk_vals_, d_topk_idx_out_, B, stream_);
        CK(cudaMemcpyAsync(h_topk_vals_, d_topk_vals_, (size_t)B * TOPK_GPU_MAX * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CK(cudaMemcpyAsync(h_topk_idx_, d_topk_idx_out_, (size_t)B * TOPK_GPU_MAX * sizeof(int), cudaMemcpyDeviceToHost, stream_));
    }
}

void Model::enqueue_forward(LogitsMode mode) {
    CK(cudaMemcpyAsync(d_x_, h_emb_batch_, (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (ple_active_) {
        CK(cudaMemcpyAsync(d_ple_in_, h_ple_batch_, (size_t)(cfg_.ple_n_heads * cfg_.ple_embd_dim) * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CK(cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ring_slot_, h_ring_slot_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    broadcast_hc_cuda(d_x_, d_hc_, cfg_.hc_count, cfg_.n_embd, stream_);
    enqueue_trunk_layers(1, mode);
}

void Model::enqueue_forward_batch(int B, LogitsMode mode) {
    CK(cudaMemcpyAsync(d_emb_batch_, h_emb_batch_, (size_t)B * cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_x_, d_emb_batch_, (size_t)B * cfg_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (ple_active_) {
        CK(cudaMemcpyAsync(d_ple_in_, h_ple_batch_, (size_t)B * cfg_.ple_n_heads * cfg_.ple_embd_dim * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    CK(cudaMemcpyAsync(d_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    CK(cudaMemcpyAsync(d_ring_slot_, h_ring_slot_, sizeof(int), cudaMemcpyHostToDevice, stream_));
    broadcast_hc_batch_cuda(d_x_, d_hc_, cfg_.hc_count, cfg_.n_embd, B, stream_);
    enqueue_trunk_layers(B, mode);
}

void Model::enqueue_mtp_step(bool with_logits, bool use_topk, const int* pos_ptr) {
    const int* p_pos = pos_ptr ? pos_ptr : d_mtp_pos_;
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
                              d_q_, d_gate_, d_k_pages_mtp_, d_v_pages_mtp_, d_k_scales_mtp_, d_v_scales_mtp_,
                              p_pos, 0, cfg_.n_head, cfg_.n_head_kv,
                              cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);

    if (!with_logits) return;

    attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_,
                                  (const int8_t* const*)d_k_pages_mtp_, (const int8_t* const*)d_v_pages_mtp_,
                                  (const __half* const*)d_k_scales_mtp_, (const __half* const*)d_v_scales_mtp_,
                                  d_attn_out_, d_attn_q8_,
                                  d_attn_split_m_, d_attn_split_l_, d_attn_split_o_,
                                  p_pos, 0, cfg_.n_head, cfg_.n_head_kv,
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
    if (use_topk) {
        topk_logits_cuda(d_logits_, cfg_.vocab, d_topk_scratch_, d_topk_vals_, d_topk_idx_out_, stream_);
        CK(cudaMemcpyAsync(h_topk_vals_, d_topk_vals_, TOPK_GPU_MAX * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CK(cudaMemcpyAsync(h_topk_idx_, d_topk_idx_out_, TOPK_GPU_MAX * sizeof(int), cudaMemcpyDeviceToHost, stream_));
    } else {
        argmax_cuda(d_logits_, cfg_.vocab, d_argmax_vals_, d_argmax_idx_, d_sampled_tok_, stream_);
        CK(cudaMemcpyAsync(h_sampled_tok_, d_sampled_tok_, sizeof(int), cudaMemcpyDeviceToHost, stream_));
    }
}

namespace {
struct TopDist {
    int n = 0;
    int idx[TOPK_GPU_MAX]{};
    float prob[TOPK_GPU_MAX]{};
    float prob_of(int tok) const {
        for (int i = 0; i < n; i++) {
            if (idx[i] == tok) return prob[i];
        }
        return 0.0f;
    }
};

TopDist build_top_dist(const float* vals, const int* idxs, int avail, float temp, int top_k, float top_p) {
    TopDist d{};
    int k = std::min(std::max(1, top_k), avail);
    float max_l = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        d.idx[i] = idxs[i];
        d.prob[i] = expf((vals[i] - max_l) / temp);
        sum += d.prob[i];
    }
    if (sum <= 0.0f) {
        d.n = 1;
        d.idx[0] = idxs[0];
        d.prob[0] = 1.0f;
        return d;
    }
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < k; i++) d.prob[i] *= inv_sum;

    int keep = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        keep = 0;
        for (int i = 0; i < k; i++) {
            cum += d.prob[i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
        if (cum > 0.0f) {
            float inv = 1.0f / cum;
            for (int i = 0; i < keep; i++) d.prob[i] *= inv;
        }
    }
    d.n = keep;
    return d;
}

int sample_from_dist(const TopDist& d, double r) {
    float cdf = 0.0f;
    for (int i = 0; i < d.n; i++) {
        cdf += d.prob[i];
        if (r <= (double)cdf) return d.idx[i];
    }
    return d.idx[d.n - 1];
}

int sample_residual_dist(const TopDist& P, const TopDist& Q, double r) {
    float res[TOPK_GPU_MAX];
    float sum = 0.0f;
    for (int i = 0; i < P.n; i++) {
        float diff = std::max(0.0f, P.prob[i] - Q.prob_of(P.idx[i]));
        res[i] = diff;
        sum += diff;
    }
    if (sum <= 1e-7f) return sample_from_dist(P, r);
    float inv = 1.0f / sum;
    float cdf = 0.0f;
    for (int i = 0; i < P.n; i++) {
        cdf += res[i] * inv;
        if (r <= (double)cdf) return P.idx[i];
    }
    return P.idx[P.n - 1];
}
} // namespace

double Model::next_rand_f64() {
    rng_state_ ^= rng_state_ >> 12;
    rng_state_ ^= rng_state_ << 25;
    rng_state_ ^= rng_state_ >> 27;
    return (double)((rng_state_ * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / (double)(1ULL << 53));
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

    double r = next_rand_f64();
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
    if (!ensure_kv_pages(seq_ + 1)) return 0;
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
                enqueue_forward(LogitsMode::Argmax);
                CK(cudaStreamEndCapture(stream_, &graph_));
                CK(cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_exec_, stream_));
        } else {
            enqueue_forward(LogitsMode::Argmax);
        }
        if (track_mtp && mtp_loaded_) {
            CK(cudaMemcpyAsync(d_h_pending_, d_hc_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        CK(cudaStreamSynchronize(stream_));
        next_tok = *h_sampled_tok_;
    } else if (top_k >= 1 && top_k <= TOPK_GPU_MAX) {
        if (use_graph) {
            if (!graph_sample_topk_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_forward(LogitsMode::TopK);
                CK(cudaStreamEndCapture(stream_, &graph_sample_topk_));
                CK(cudaGraphInstantiate(&graph_sample_topk_exec_, graph_sample_topk_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_sample_topk_exec_, stream_));
        } else {
            enqueue_forward(LogitsMode::TopK);
        }
        if (track_mtp && mtp_loaded_) {
            CK(cudaMemcpyAsync(d_h_pending_, d_hc_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        CK(cudaStreamSynchronize(stream_));
        int avail = std::min((int)cfg_.vocab, TOPK_GPU_MAX);
        TopDist dist = build_top_dist(h_topk_vals_, h_topk_idx_, avail, temp, top_k, top_p);
        next_tok = sample_from_dist(dist, next_rand_f64());
    } else {
        if (use_graph) {
            if (!graph_sample_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_forward(LogitsMode::Full);
                CK(cudaStreamEndCapture(stream_, &graph_sample_));
                CK(cudaGraphInstantiate(&graph_sample_exec_, graph_sample_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_sample_exec_, stream_));
        } else {
            enqueue_forward(LogitsMode::Full);
        }
        if (track_mtp && mtp_loaded_) {
            CK(cudaMemcpyAsync(d_h_pending_, d_hc_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
        }
        next_tok = sample_stochastic(temp, top_k, top_p);
    }

    const int64_t old_seq = seq_;
    if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
    kv_tokens_.push_back(token);
    token_history_.push_back(token);
    seq_ = old_seq + 1;
    ring_slot_ = (ring_slot_ + 1) & 3;
    if (track_mtp && mtp_loaded_) {
        if (mtp_kv_valid_len_ >= old_seq) mtp_kv_valid_len_ = seq_;
    } else if (mtp_kv_valid_len_ > old_seq) {
        mtp_kv_valid_len_ = old_seq;
    }
    return next_tok;
}

int Model::prefill_and_sample(const std::vector<int>& ids, float temp, int top_k, float top_p,
                                bool use_graph, bool track_mtp,
                                int* out_reused_tokens, int checkpoint_split_pos) {
    if (ids.empty()) {
        if (out_reused_tokens) *out_reused_tokens = 0;
        return 0;
    }
    if ((int64_t)ids.size() > ctx_len_) {
        fprintf(stderr, "model: prefill len %zu > ctx_len %d\n", ids.size(), ctx_len_);
        if (out_reused_tokens) *out_reused_tokens = 0;
        return 0;
    }
    if (!ensure_kv_pages((int64_t)ids.size())) {
        if (out_reused_tokens) *out_reused_tokens = 0;
        return 0;
    }

    const bool do_mtp = (track_mtp && mtp_loaded_);
    const int reused = restore_prefix(ids, do_mtp);
    if (out_reused_tokens) *out_reused_tokens = reused;

    const size_t hc_elems = (size_t)(cfg_.hc_count * cfg_.n_embd);
    const int end = (int)ids.size() - 1;
    int idx = reused;

    auto prefill_range = [&](int stop) {
        int64_t ple_rows_all[64];
        while (stop - idx >= MAX_BATCH) {
            for (int b = 0; b < MAX_BATCH; b++) {
                dequant_token_emb(ids[(size_t)(idx + b)], h_emb_batch_ + (size_t)b * cfg_.n_embd);
                if (ple_active_) {
                    compute_ple_rows(ids[(size_t)(idx + b)], ids.data() + idx, b,
                                     ple_rows_all + (size_t)b * cfg_.ple_n_heads);
                }
                h_mtp_pos_[b] = (int)seq_ + b;
            }
            if (ple_active_) {
                ple_file_.read_rows_dequant(ple_rows_all, MAX_BATCH * (int)cfg_.ple_n_heads, h_ple_batch_);
            }
            *h_pos_ = (int)seq_;
            *h_ring_slot_ = ring_slot_;

            auto enqueue_b4 = [&]() {
                enqueue_forward_batch(MAX_BATCH, LogitsMode::None);
                if (do_mtp) {
                    CK(cudaMemcpyAsync(d_mtp_pos_, h_mtp_pos_, (size_t)MAX_BATCH * sizeof(int),
                                       cudaMemcpyHostToDevice, stream_));
                    for (int b = 0; b < MAX_BATCH; b++) {
                        CK(cudaMemcpyAsync(d_mtp_emb_, d_emb_batch_ + (size_t)b * cfg_.n_embd,
                                           (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                        const float* h_src = (b == 0) ? d_h_pending_ : (d_hc_ + (size_t)(b - 1) * hc_elems);
                        CK(cudaMemcpyAsync(d_h_mtp_, h_src, hc_elems * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_));
                        enqueue_mtp_step(false, false, d_mtp_pos_ + b);
                    }
                    CK(cudaMemcpyAsync(d_h_pending_, d_hc_ + (size_t)(MAX_BATCH - 1) * hc_elems,
                                       hc_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }
            };

            if (use_graph) {
                cudaGraph_t& g = do_mtp ? graph_prefill4_mtp_ : graph_prefill4_;
                cudaGraphExec_t& ge = do_mtp ? graph_prefill4_mtp_exec_ : graph_prefill4_exec_;
                if (!ge) {
                    CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                    enqueue_b4();
                    CK(cudaStreamEndCapture(stream_, &g));
                    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                }
                CK(cudaGraphLaunch(ge, stream_));
            } else {
                enqueue_b4();
            }
            CK(cudaStreamSynchronize(stream_));

            const int64_t old_seq = seq_;
            if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
            for (int b = 0; b < MAX_BATCH; b++) {
                token_history_.push_back(ids[(size_t)(idx + b)]);
                kv_tokens_.push_back(ids[(size_t)(idx + b)]);
            }
            seq_ = old_seq + MAX_BATCH;
            ring_slot_ = (ring_slot_ + MAX_BATCH) & 3;
            if (do_mtp) {
                if (mtp_kv_valid_len_ >= old_seq) mtp_kv_valid_len_ = seq_;
            } else if (mtp_kv_valid_len_ > old_seq) {
                mtp_kv_valid_len_ = old_seq;
            }
            idx += MAX_BATCH;
        }

        while (idx < stop) {
            prepare_host_inputs(ids[(size_t)idx]);
            auto enqueue_b1 = [&]() {
                if (do_mtp) {
                    CK(cudaMemcpyAsync(d_mtp_emb_, h_emb_batch_, (size_t)cfg_.n_embd * sizeof(float),
                                       cudaMemcpyHostToDevice, stream_));
                    CK(cudaMemcpyAsync(d_h_mtp_, d_h_pending_, hc_elems * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
                    CK(cudaMemcpyAsync(d_mtp_pos_, h_pos_, sizeof(int), cudaMemcpyHostToDevice, stream_));
                    enqueue_mtp_step(false);
                }
                enqueue_forward(LogitsMode::None);
                if (do_mtp) {
                    CK(cudaMemcpyAsync(d_h_pending_, d_hc_, hc_elems * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream_));
                }
            };

            if (use_graph) {
                cudaGraph_t& g = do_mtp ? graph_prefill1_mtp_ : graph_prefill1_;
                cudaGraphExec_t& ge = do_mtp ? graph_prefill1_mtp_exec_ : graph_prefill1_exec_;
                if (!ge) {
                    CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                    enqueue_b1();
                    CK(cudaStreamEndCapture(stream_, &g));
                    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                }
                CK(cudaGraphLaunch(ge, stream_));
            } else {
                enqueue_b1();
            }
            CK(cudaStreamSynchronize(stream_));

            const int64_t old_seq = seq_;
            if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
            token_history_.push_back(ids[(size_t)idx]);
            kv_tokens_.push_back(ids[(size_t)idx]);
            seq_ = old_seq + 1;
            ring_slot_ = (ring_slot_ + 1) & 3;
            if (do_mtp) {
                if (mtp_kv_valid_len_ >= old_seq) mtp_kv_valid_len_ = seq_;
            } else if (mtp_kv_valid_len_ > old_seq) {
                mtp_kv_valid_len_ = old_seq;
            }
            idx++;
        }
    };

    if (checkpoint_split_pos > idx && checkpoint_split_pos < end) {
        prefill_range(checkpoint_split_pos);
        save_checkpoint();
    }
    if (idx < end) {
        prefill_range(end);
    }

    return forward(ids.back(), temp, top_k, top_p, use_graph, do_mtp);
}

int Model::step_mtp(int current_tok, int K, std::vector<int>& out_new_tokens,
                    MtpStats* stats, bool use_graph) {
    K = std::max(0, std::min(K, MAX_BATCH - 1));
    if (!mtp_loaded_ || K <= 0 || seq_ + K + 1 > ctx_len_) {
        return forward(current_tok, 0.0f, 20, 0.95f, use_graph, mtp_loaded_);
    }
    if (!ensure_kv_pages(seq_ + K + 1)) return 0;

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
            enqueue_forward_batch(B, LogitsMode::Argmax);
            CK(cudaStreamEndCapture(stream_, &graph_verify_[B]));
            CK(cudaGraphInstantiate(&graph_verify_exec_[B], graph_verify_[B], nullptr, nullptr, 0));
        }
        CK(cudaGraphLaunch(graph_verify_exec_[B], stream_));
    } else {
        enqueue_forward_batch(B, LogitsMode::Argmax);
    }
    CK(cudaStreamSynchronize(stream_));

    // Phase C: Greedy Acceptance + Zero-Copy Ring Rollback
    int a = 0;
    while (a < K && h_sampled_batch_[a] == drafts[a]) {
        a++;
    }
    int next_tok = h_sampled_batch_[a];

    const int64_t old_seq = seq_;
    if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
    token_history_.push_back(current_tok);
    kv_tokens_.push_back(current_tok);
    for (int i = 0; i < a; i++) {
        out_new_tokens.push_back(drafts[i]);
        token_history_.push_back(drafts[i]);
        kv_tokens_.push_back(drafts[i]);
    }
    seq_ = old_seq + a + 1;
    ring_slot_ = (ring_slot_ + a + 1) & 3;
    if (mtp_kv_valid_len_ >= old_seq) mtp_kv_valid_len_ = seq_;
    else mtp_kv_valid_len_ = std::min(mtp_kv_valid_len_, old_seq);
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

int Model::step_mtp_sampled(int current_tok, int K, float temp, int top_k, float top_p,
                            std::vector<int>& out_new_tokens, MtpStats* stats, bool use_graph) {
    if (temp <= 0.0f) {
        return step_mtp(current_tok, K, out_new_tokens, stats, use_graph);
    }
    K = std::max(0, std::min(K, MAX_BATCH - 1));
    if (!mtp_loaded_ || K <= 0 || seq_ + K + 1 > ctx_len_) {
        return forward(current_tok, temp, top_k, top_p, use_graph, mtp_loaded_);
    }
    if (!ensure_kv_pages(seq_ + K + 1)) return 0;

    const int N = (int)seq_;
    const int B = K + 1;
    const int eff_k = (top_k > 0) ? std::min(top_k, TOPK_GPU_MAX) : TOPK_GPU_MAX;
    const int avail = std::min((int)cfg_.vocab, TOPK_GPU_MAX);

    // Phase A: Stochastic draft K tokens sequentially on blk.40 while overlapping CPU PLE I/O
    CK(cudaMemcpyAsync(d_h_mtp_, d_h_pending_, (size_t)(cfg_.hc_count * cfg_.n_embd) * sizeof(float),
                       cudaMemcpyDeviceToDevice, stream_));
    dequant_token_emb(current_tok, h_emb_batch_);

    int drafts[MAX_BATCH] = {};
    int extra_hist[MAX_BATCH] = {};
    int64_t ple_rows[16];
    TopDist Q[MAX_BATCH]{};

    for (int j = 0; j < K; j++) {
        h_mtp_pos_[j] = N + j;
        CK(cudaMemcpyAsync(d_mtp_emb_, h_emb_batch_ + (size_t)j * cfg_.n_embd,
                           (size_t)cfg_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_));
        CK(cudaMemcpyAsync(d_mtp_pos_, &h_mtp_pos_[j], sizeof(int), cudaMemcpyHostToDevice, stream_));
        if (use_graph) {
            if (!graph_mtp_draft_topk_exec_) {
                CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
                enqueue_mtp_step(true, true);
                CK(cudaStreamEndCapture(stream_, &graph_mtp_draft_topk_));
                CK(cudaGraphInstantiate(&graph_mtp_draft_topk_exec_, graph_mtp_draft_topk_, nullptr, nullptr, 0));
            }
            CK(cudaGraphLaunch(graph_mtp_draft_topk_exec_, stream_));
        } else {
            enqueue_mtp_step(true, true);
        }

        if (ple_active_) {
            int tok_j = (j == 0) ? current_tok : drafts[j - 1];
            compute_ple_rows(tok_j, extra_hist, j, ple_rows);
            ple_file_.read_rows_dequant(ple_rows, (int)cfg_.ple_n_heads,
                                        h_ple_batch_ + (size_t)j * cfg_.ple_n_heads * cfg_.ple_embd_dim);
        }

        CK(cudaStreamSynchronize(stream_));
        Q[j] = build_top_dist(h_topk_vals_, h_topk_idx_, avail, temp, eff_k, top_p);
        drafts[j] = sample_from_dist(Q[j], next_rand_f64());
        extra_hist[j] = (j == 0) ? current_tok : drafts[j - 1];
        dequant_token_emb(drafts[j], h_emb_batch_ + (size_t)(j + 1) * cfg_.n_embd);
    }

    if (ple_active_) {
        compute_ple_rows(drafts[K - 1], extra_hist, K, ple_rows);
        ple_file_.read_rows_dequant(ple_rows, (int)cfg_.ple_n_heads,
                                    h_ple_batch_ + (size_t)K * cfg_.ple_n_heads * cfg_.ple_embd_dim);
    }

    // Phase B: Batched B-token Trunk Verify returning Top-K distributions for all B steps
    *h_pos_ = N;
    *h_ring_slot_ = ring_slot_;
    if (use_graph) {
        if (!graph_verify_topk_exec_[B]) {
            CK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            enqueue_forward_batch(B, LogitsMode::TopK);
            CK(cudaStreamEndCapture(stream_, &graph_verify_topk_[B]));
            CK(cudaGraphInstantiate(&graph_verify_topk_exec_[B], graph_verify_topk_[B], nullptr, nullptr, 0));
        }
        CK(cudaGraphLaunch(graph_verify_topk_exec_[B], stream_));
    } else {
        enqueue_forward_batch(B, LogitsMode::TopK);
    }
    CK(cudaStreamSynchronize(stream_));

    // Phase C: Exact Lossless Speculative Rejection Sampling (Leviathan et al.)
    TopDist P[MAX_BATCH]{};
    for (int j = 0; j < B; j++) {
        P[j] = build_top_dist(h_topk_vals_ + j * TOPK_GPU_MAX, h_topk_idx_ + j * TOPK_GPU_MAX,
                              avail, temp, eff_k, top_p);
    }

    int a = 0;
    int next_tok = 0;
    while (a < K) {
        int d = drafts[a];
        float p_d = P[a].prob_of(d);
        float q_d = Q[a].prob_of(d);
        float ratio = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
        if (next_rand_f64() < (double)ratio) {
            a++;
        } else {
            next_tok = sample_residual_dist(P[a], Q[a], next_rand_f64());
            break;
        }
    }
    if (a == K) {
        next_tok = sample_from_dist(P[K], next_rand_f64());
    }

    const int64_t old_seq = seq_;
    if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
    token_history_.push_back(current_tok);
    kv_tokens_.push_back(current_tok);
    for (int i = 0; i < a; i++) {
        out_new_tokens.push_back(drafts[i]);
        token_history_.push_back(drafts[i]);
        kv_tokens_.push_back(drafts[i]);
    }
    seq_ = old_seq + a + 1;
    ring_slot_ = (ring_slot_ + a + 1) & 3;
    if (mtp_kv_valid_len_ >= old_seq) mtp_kv_valid_len_ = seq_;
    else mtp_kv_valid_len_ = std::min(mtp_kv_valid_len_, old_seq);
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
    if (!ensure_kv_pages(seq_ + 1)) return 0;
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
                                          d_q_, d_gate_, d_k_pages_, d_v_pages_, d_k_scales_, d_v_scales_,
                                          d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
                                          cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);
                int s2 = mark(sub_fa_rope, s1);
                attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_,
                                              (const int8_t* const*)d_k_pages_, (const int8_t* const*)d_v_pages_,
                                              (const __half* const*)d_k_scales_, (const __half* const*)d_v_scales_,
                                              d_attn_out_, d_attn_q8_,
                                              d_attn_split_m_, d_attn_split_l_, d_attn_split_o_,
                                              d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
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
                                          d_q_, d_gate_, d_k_pages_, d_v_pages_, d_k_scales_, d_v_scales_,
                                          d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
                                          cfg_.head_dim, cfg_.rope_dim, cfg_.rope_base, cfg_.rms_eps, stream_);
                attn_decode_gqa_gated_q8_cuda(d_q_, d_gate_,
                                              (const int8_t* const*)d_k_pages_, (const int8_t* const*)d_v_pages_,
                                              (const __half* const*)d_k_scales_, (const __half* const*)d_v_scales_,
                                              d_attn_out_, d_attn_q8_,
                                              d_attn_split_m_, d_attn_split_l_, d_attn_split_o_,
                                              d_pos_, full_i, cfg_.n_head, cfg_.n_head_kv,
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
            const uint8_t* moe_gate = nullptr;
            const uint8_t* moe_up = nullptr;
            const uint8_t* moe_down = nullptr;
            const int* moe_idx = nullptr;
            bind_moe(L, (int)i, 1, moe_gate, moe_up, moe_down, moe_idx);
            const bool use_exp_cache = expert_cache_on_ && (size_t)i < layer_expert_cached_.size() && layer_expert_cached_[(size_t)i];
            moe_gate_up_swiglu_q8_cuda(moe_gate, L.gate_exps_t, moe_up, L.up_exps_t,
                                       d_x_q8_, d_moe_shexp_q8_, moe_idx, (int)cfg_.n_expert_used,
                                       cfg_.moe_inter, cfg_.n_embd, stream_,
                                       use_exp_cache ? d_gate_ptrs_ : nullptr,
                                       use_exp_cache ? d_up_ptrs_ : nullptr);
            shexp_gate_up_swiglu_q8_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                         L.gate_inp_shexp, d_x_, d_x_q8_,
                                         d_moe_shexp_q8_ + cfg_.n_expert_used * (cfg_.moe_inter / 32),
                                         d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, stream_aux_);
            join_aux();
            int m1 = mark(sub_moe_gu_shexp, m0);
            moe_down_shexp_hc_combine_cuda(moe_down, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                           d_moe_shexp_q8_, moe_idx, d_topk_w_, d_shexp_gate_,
                                           d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                           cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, stream_,
                                           use_exp_cache ? d_down_ptrs_ : nullptr);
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
            const uint8_t* moe_gate = nullptr;
            const uint8_t* moe_up = nullptr;
            const uint8_t* moe_down = nullptr;
            const int* moe_idx = nullptr;
            bind_moe(L, (int)i, 1, moe_gate, moe_up, moe_down, moe_idx);
            const bool use_exp_cache = expert_cache_on_ && (size_t)i < layer_expert_cached_.size() && layer_expert_cached_[(size_t)i];
            moe_gate_up_swiglu_q8_cuda(moe_gate, L.gate_exps_t, moe_up, L.up_exps_t,
                                       d_x_q8_, d_moe_shexp_q8_, moe_idx, (int)cfg_.n_expert_used,
                                       cfg_.moe_inter, cfg_.n_embd, stream_,
                                       use_exp_cache ? d_gate_ptrs_ : nullptr,
                                       use_exp_cache ? d_up_ptrs_ : nullptr);
            shexp_gate_up_swiglu_q8_cuda(L.gate_shexp, L.gate_shexp_t, L.up_shexp, L.up_shexp_t,
                                         L.gate_inp_shexp, d_x_, d_x_q8_,
                                         d_moe_shexp_q8_ + cfg_.n_expert_used * (cfg_.moe_inter / 32),
                                         d_shexp_gate_, cfg_.shexp_inter, cfg_.n_embd, stream_aux_);
            join_aux();
            moe_down_shexp_hc_combine_cuda(moe_down, L.down_exps_t, L.down_shexp, L.down_shexp_t,
                                           d_moe_shexp_q8_, moe_idx, d_topk_w_, d_shexp_gate_,
                                           d_hc_, d_hc_inj_w_, (int)cfg_.n_expert_used,
                                           cfg_.moe_inter, cfg_.n_embd, cfg_.hc_count, stream_,
                                           use_exp_cache ? d_down_ptrs_ : nullptr);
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

    const int64_t old_seq = seq_;
    if (old_seq < (int64_t)kv_tokens_.size()) kv_tokens_.resize((size_t)old_seq);
    kv_tokens_.push_back(token);
    token_history_.push_back(token);
    seq_ = old_seq + 1;
    ring_slot_ = (ring_slot_ + 1) & 3;
    if (mtp_kv_valid_len_ > old_seq) mtp_kv_valid_len_ = old_seq;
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
    if (!ensure_kv_pages((int64_t)(prefix.size() + probe.size()))) return false;

    const int64_t V = cfg_.vocab;
    std::vector<float> logits_seq((size_t)B * (size_t)V);
    std::vector<float> logits_bat((size_t)B * (size_t)V);

    // 1. Sequential reference: prefill prefix, then enqueue_forward(false) per probe token
    reset();
    for (int id : prefix) forward(id, 0.0f, 20, 0.95f, false, false);
    for (int b = 0; b < B; b++) {
        prepare_host_inputs(probe[b]);
        enqueue_forward(LogitsMode::Full);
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
    enqueue_forward_batch(B, LogitsMode::Full);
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
