#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// GGUF v3 parser with mmap support and on-demand PLE n-gram reader.

enum GgmlType : int {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
};

struct GgmlTypeInfo {
    int64_t block_bytes; // bytes per quantization block
    int64_t block_elems; // elements per quantization block (1 for scalar types)
};

GgmlTypeInfo ggml_type_info(GgmlType t);
const char* ggml_type_name(GgmlType t);

enum class GgufValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5,
    FLOAT32 = 6, BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11,
    FLOAT64 = 12,
};

struct GgufTensor {
    std::string name;
    int32_t n_dims = 0;
    int64_t dims[8] = {0};
    GgmlType type = GGML_TYPE_F32;
    uint64_t offset = 0;   // byte offset from start of file (after open() adds data_start)
    uint64_t size = 0;     // total bytes
    int64_t nelem() const { int64_t n = 1; for (int i = 0; i < n_dims; i++) n *= dims[i]; return n; }
    int64_t rows() const { return n_dims > 0 ? dims[n_dims - 1] : 1; }
    int64_t cols() const { return n_dims > 1 ? dims[n_dims - 2] : 1; }
};

struct GgufModel {
    std::string arch = "qwen4exp";
    uint32_t vocab_size = 0;
    uint32_t ctx_length = 0;
    uint32_t embd_length = 0;
    uint32_t n_head = 0, n_head_kv = 0;
    uint32_t n_layer_all = 0;      // total blocks in GGUF (incl. MTP)
    uint32_t n_layer = 0;          // trunk blocks (n_layer_all - nextn_predict_layers)
    uint32_t nextn_predict_layers = 0;
    uint32_t n_expert = 0, n_expert_used = 0;
    uint32_t key_length = 0, value_length = 0;
    uint32_t expert_feed_forward_length = 0;
    uint32_t expert_shared_feed_forward_length = 0;
    uint32_t ssm_conv_kernel = 0, ssm_state_size = 0, ssm_group_count = 0, ssm_time_step_rank = 0, ssm_inner_size = 0;
    uint32_t full_attention_interval = 4;
    uint32_t rope_dim = 0;
    float rope_freq_base = 1e7f;
    uint32_t rope_sections[4] = {0};
    float rms_eps = 1e-6f;
    uint32_t hc_count = 0, hc_low_rank = 0;
    uint32_t indexer_n_heads = 0, indexer_key_len = 0, indexer_top_k = 0;
    std::vector<uint8_t> recurrent_layers;
    std::vector<uint32_t> compress_ratios;

    // PLE metadata
    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size = 0, ple_heads_per_ngram = 0, ple_conv_kernel = 0;
    uint32_t ple_eos_token = 0, ple_image_token = 0;
    uint32_t embd_per_layer_input = 0;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<uint64_t> ple_head_vocab_sizes;

    // Tokenizer metadata
    std::string vocab_type;
    std::string tokenizer_pre;
    std::string chat_template;
    uint32_t eos_token_id = 248046;
    uint32_t padding_token_id = 248044;
    bool add_bos_token = false;
    std::vector<std::string> vocab_tokens;
    std::vector<int32_t> vocab_types;
    std::vector<std::string> vocab_merges;
};

struct GgufFile {
    void* map_base = nullptr;
    size_t map_size = 0;
    GgufModel model;
    std::unordered_map<std::string, GgufTensor> tensors;
    std::vector<std::string> order;

    GgufFile() = default;
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;
    ~GgufFile();

    bool open(const std::string& path);
    void close();
    const GgufTensor* find(std::string_view name) const;
    const uint8_t* tensor_ptr(const GgufTensor& t) const;
};

// On-demand Win32 random-access reader for the ~20GB Q8_0 PLE n-gram table.
// Never maps the whole file into virtual address space; uses a 64K-slot in-memory cache.
struct PleNgramFile {
    void* handle = nullptr; // HANDLE
    uint64_t data_offset = 0;
    int64_t embd_dim = 0;   // 128
    int64_t n_rows = 0;     // 160003584
    size_t row_bytes = 0;   // 136 for 128 Q8_0

    struct CacheSlot {
        int64_t key = -1;
        uint8_t data[136];
    };
    std::vector<CacheSlot> cache;
    void* events[64] = {};

    PleNgramFile() = default;
    PleNgramFile(const PleNgramFile&) = delete;
    PleNgramFile& operator=(const PleNgramFile&) = delete;
    ~PleNgramFile();

    bool open(const std::string& path);
    void close();
    bool is_open() const { return handle != nullptr; }
    bool read_row_dequant(int64_t row_idx, float* dst_128);
    bool read_rows_dequant(const int64_t* row_idxs, int count, float* dst_all);
};

std::vector<std::string> gguf_split(std::string_view s, char sep);
