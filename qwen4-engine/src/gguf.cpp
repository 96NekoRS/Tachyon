#include "gguf.h"
#include "blocks.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <windows.h>

GgmlTypeInfo ggml_type_info(GgmlType t) {
    switch (t) {
    case GGML_TYPE_F32:     return {4, 1};
    case GGML_TYPE_F16:     return {2, 1};
    case GGML_TYPE_BF16:    return {2, 1};
    case GGML_TYPE_Q8_0:    return {34, 32};
    case GGML_TYPE_Q8_1:    return {36, 32};
    case GGML_TYPE_Q4_0:    return {18, 32};
    case GGML_TYPE_Q4_1:    return {20, 32};
    case GGML_TYPE_Q5_0:    return {22, 32};
    case GGML_TYPE_Q5_1:    return {24, 32};
    case GGML_TYPE_Q2_K:    return {84, 256};
    case GGML_TYPE_Q3_K:    return {110, 256};
    case GGML_TYPE_Q4_K:    return {144, 256};
    case GGML_TYPE_Q5_K:    return {176, 256};
    case GGML_TYPE_Q6_K:    return {210, 256};
    case GGML_TYPE_Q8_K:    return {292, 256};
    case GGML_TYPE_IQ2_XXS: return {66, 256};
    case GGML_TYPE_IQ2_XS:  return {74, 256};
    case GGML_TYPE_IQ3_XXS: return {98, 256};
    case GGML_TYPE_IQ1_S:   return {50, 256};
    case GGML_TYPE_IQ4_NL:  return {18, 32};
    case GGML_TYPE_IQ3_S:   return {110, 256};
    case GGML_TYPE_IQ2_S:   return {82, 256};
    case GGML_TYPE_IQ4_XS:  return {136, 256};
    case GGML_TYPE_I8:      return {1, 1};
    case GGML_TYPE_I16:     return {2, 1};
    case GGML_TYPE_I32:     return {4, 1};
    case GGML_TYPE_I64:     return {8, 1};
    case GGML_TYPE_F64:     return {8, 1};
    case GGML_TYPE_IQ1_M:   return {56, 256};
    default:                return {0, 0};
    }
}

const char* ggml_type_name(GgmlType t) {
    switch (t) {
    case GGML_TYPE_F32:     return "F32";
    case GGML_TYPE_F16:     return "F16";
    case GGML_TYPE_BF16:    return "BF16";
    case GGML_TYPE_Q8_0:    return "Q8_0";
    case GGML_TYPE_Q4_K:    return "Q4_K";
    case GGML_TYPE_Q5_K:    return "Q5_K";
    case GGML_TYPE_Q6_K:    return "Q6_K";
    case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
    case GGML_TYPE_IQ2_XS:  return "IQ2_XS";
    case GGML_TYPE_IQ2_S:   return "IQ2_S";
    case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
    case GGML_TYPE_IQ3_S:   return "IQ3_S";
    case GGML_TYPE_IQ4_XS:  return "IQ4_XS";
    case GGML_TYPE_IQ1_M:   return "IQ1_M";
    default:                return "UNKNOWN";
    }
}

std::vector<std::string> gguf_split(std::string_view s, char sep) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t next = s.find(sep, pos);
        if (next == std::string_view::npos) { out.emplace_back(s.substr(pos)); break; }
        out.emplace_back(s.substr(pos, next - pos));
        pos = next + 1;
        if (next == s.size()) break;
    }
    return out;
}

namespace {

struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    uint8_t  u8()  { if (p + 1 > end) { ok = false; return 0; } return *p++; }
    uint16_t u16() { if (p + 2 > end) { ok = false; return 0; } uint16_t v; memcpy(&v, p, 2); p += 2; return v; }
    uint32_t u32() { if (p + 4 > end) { ok = false; return 0; } uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
    uint64_t u64() { if (p + 8 > end) { ok = false; return 0; } uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
    int32_t  i32() { return (int32_t)u32(); }
    int64_t  i64() { return (int64_t)u64(); }
    float    f32() { uint32_t v = u32(); float f; memcpy(&f, &v, 4); return f; }
    double   f64() { uint64_t v = u64(); double d; memcpy(&d, &v, 8); return d; }
    std::string str() {
        uint64_t n = u64();
        if (!ok || n > (uint64_t)(end - p)) { ok = false; return {}; }
        std::string s((const char*)p, (size_t)n);
        p += n;
        return s;
    }
    void skip_bytes(uint64_t n) {
        if (!ok || n > (uint64_t)(end - p)) { ok = false; return; }
        p += n;
    }
};

size_t scalar_size(GgufValueType t) {
    switch (t) {
    case GgufValueType::UINT8:
    case GgufValueType::INT8:
    case GgufValueType::BOOL:    return 1;
    case GgufValueType::UINT16:
    case GgufValueType::INT16:   return 2;
    case GgufValueType::UINT32:
    case GgufValueType::INT32:
    case GgufValueType::FLOAT32: return 4;
    case GgufValueType::UINT64:
    case GgufValueType::INT64:
    case GgufValueType::FLOAT64: return 8;
    default:                     return 0;
    }
}

void skip_value(Reader& r, GgufValueType t) {
    size_t sz = scalar_size(t);
    if (sz > 0) { r.skip_bytes(sz); return; }
    if (t == GgufValueType::STRING) {
        uint64_t n = r.u64();
        r.skip_bytes(n);
    } else if (t == GgufValueType::ARRAY) {
        GgufValueType et = (GgufValueType)r.u32();
        uint64_t count = r.u64();
        size_t esz = scalar_size(et);
        if (esz > 0) {
            r.skip_bytes(count * esz);
        } else {
            for (uint64_t i = 0; i < count && r.ok; i++) skip_value(r, et);
        }
    } else {
        r.ok = false;
    }
}

uint64_t read_u64_scalar(Reader& r, GgufValueType t) {
    switch (t) {
    case GgufValueType::UINT8:  return r.u8();
    case GgufValueType::INT8:   return (uint64_t)(int64_t)(int8_t)r.u8();
    case GgufValueType::UINT16: return r.u16();
    case GgufValueType::INT16:  return (uint64_t)(int64_t)(int16_t)r.u16();
    case GgufValueType::UINT32: return r.u32();
    case GgufValueType::INT32:  return (uint64_t)(int64_t)r.i32();
    case GgufValueType::UINT64: return r.u64();
    case GgufValueType::INT64:  return (uint64_t)r.i64();
    case GgufValueType::BOOL:   return r.u8() ? 1ULL : 0ULL;
    default: skip_value(r, t); return 0;
    }
}

double read_f64_scalar(Reader& r, GgufValueType t) {
    switch (t) {
    case GgufValueType::FLOAT32: return (double)r.f32();
    case GgufValueType::FLOAT64: return r.f64();
    default: return (double)(int64_t)read_u64_scalar(r, t);
    }
}

template <typename Vec>
void read_u64_array(Reader& r, GgufValueType vt, Vec& out) {
    if (vt != GgufValueType::ARRAY) { skip_value(r, vt); return; }
    GgufValueType et = (GgufValueType)r.u32();
    uint64_t count = r.u64();
    out.resize((size_t)count);
    for (uint64_t i = 0; i < count && r.ok; i++) {
        out[(size_t)i] = (typename Vec::value_type)read_u64_scalar(r, et);
    }
}

float host_fp16_to_fp32(uint16_t h) {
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

} // namespace

const GgufTensor* GgufFile::find(std::string_view name) const {
    auto it = tensors.find(std::string(name));
    return it == tensors.end() ? nullptr : &it->second;
}

void GgufFile::close() {
    if (map_base) {
        UnmapViewOfFile(map_base);
        map_base = nullptr;
        map_size = 0;
    }
    tensors.clear();
    order.clear();
}

GgufFile::~GgufFile() {
    close();
}

bool GgufFile::open(const std::string& path) {
    close();
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "gguf: cannot open %s (%lu)\n", path.c_str(), GetLastError());
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) { CloseHandle(h); return false; }
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, sz.HighPart, sz.LowPart, nullptr);
    if (!m) { CloseHandle(h); fprintf(stderr, "gguf: mapping failed\n"); return false; }
    map_base = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(h);
    CloseHandle(m);
    if (!map_base) { fprintf(stderr, "gguf: MapViewOfFile failed\n"); return false; }
    map_size = (size_t)sz.QuadPart;

    Reader r{(const uint8_t*)map_base, (const uint8_t*)map_base + map_size};
    uint32_t magic = r.u32();
    if (magic != 0x46554747) { fprintf(stderr, "gguf: bad magic %08x\n", magic); return false; }
    uint32_t version = r.u32();
    uint64_t n_tensors = r.u64();
    uint64_t n_kv = r.u64();
    if (version != 3) fprintf(stderr, "gguf: warning version=%u\n", version);

    uint64_t align = 32;
    auto& M = model;

    for (uint64_t i = 0; i < n_kv && r.ok; i++) {
        std::string key = r.str();
        GgufValueType vt = (GgufValueType)r.u32();
        if (!r.ok) { fprintf(stderr, "gguf: metadata truncated at kv %llu\n", (unsigned long long)i); return false; }

        if (key == "general.alignment") align = read_u64_scalar(r, vt);
        else if (key == "general.architecture" && vt == GgufValueType::STRING) M.arch = r.str();
        else if (key == "qwen4exp.context_length" || key == "context_length") M.ctx_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.embedding_length" || key == "embedding_length") M.embd_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.block_count" || key == "block_count") M.n_layer_all = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.nextn_predict_layers") M.nextn_predict_layers = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.head_count") M.n_head = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.head_count_kv") M.n_head_kv = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.key_length") M.key_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.value_length") M.value_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.expert_count") M.n_expert = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.expert_used_count") M.n_expert_used = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.expert_feed_forward_length") M.expert_feed_forward_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.expert_shared_feed_forward_length") M.expert_shared_feed_forward_length = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ssm.conv_kernel") M.ssm_conv_kernel = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ssm.state_size") M.ssm_state_size = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ssm.group_count") M.ssm_group_count = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ssm.time_step_rank") M.ssm_time_step_rank = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ssm.inner_size") M.ssm_inner_size = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.full_attention_interval") M.full_attention_interval = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.rope.dimension_count") M.rope_dim = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.rope.freq_base") M.rope_freq_base = (float)read_f64_scalar(r, vt);
        else if (key == "qwen4exp.rope.dimension_sections") {
            std::vector<uint32_t> tmp;
            read_u64_array(r, vt, tmp);
            for (size_t j = 0; j < 4 && j < tmp.size(); j++) M.rope_sections[j] = tmp[j];
        }
        else if (key == "qwen4exp.attention.layer_norm_rms_epsilon" || key == "rms_norm_eps") M.rms_eps = (float)read_f64_scalar(r, vt);
        else if (key == "qwen4exp.hyper_connection.count") M.hc_count = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.hyper_connection.low_rank") M.hc_low_rank = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.indexer.head_count" || key == "qwen4exp.indexer.head_count") M.indexer_n_heads = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.indexer.key_length" || key == "qwen4exp.indexer.key_length") M.indexer_key_len = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.indexer.top_k" || key == "qwen4exp.indexer.top_k") M.indexer_top_k = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.attention.recurrent_layers") read_u64_array(r, vt, M.recurrent_layers);
        else if (key == "qwen4exp.attention.compress_ratios") read_u64_array(r, vt, M.compress_ratios);
        else if (key == "qwen4exp.ple.layers") read_u64_array(r, vt, M.ple_layers);
        else if (key == "qwen4exp.ple.ngram_size") M.ple_ngram_size = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ple.heads_per_ngram") M.ple_heads_per_ngram = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ple.conv_kernel") M.ple_conv_kernel = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ple.eos_token_id") M.ple_eos_token = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ple.image_token_id") M.ple_image_token = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.embedding_length_per_layer_input") M.embd_per_layer_input = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "qwen4exp.ple.layer_multipliers") read_u64_array(r, vt, M.ple_layer_multipliers);
        else if (key == "qwen4exp.ple.head_offsets") read_u64_array(r, vt, M.ple_head_offsets);
        else if (key == "qwen4exp.ple.head_vocab_sizes") read_u64_array(r, vt, M.ple_head_vocab_sizes);
        else if (key == "tokenizer.ggml.model" && vt == GgufValueType::STRING) M.vocab_type = r.str();
        else if (key == "tokenizer.ggml.pre" && vt == GgufValueType::STRING) M.tokenizer_pre = r.str();
        else if (key == "tokenizer.chat_template" && vt == GgufValueType::STRING) M.chat_template = r.str();
        else if (key == "tokenizer.ggml.eos_token_id") M.eos_token_id = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "tokenizer.ggml.padding_token_id") M.padding_token_id = (uint32_t)read_u64_scalar(r, vt);
        else if (key == "tokenizer.ggml.add_bos_token") M.add_bos_token = read_u64_scalar(r, vt) != 0;
        else if (key == "tokenizer.ggml.tokens" && vt == GgufValueType::ARRAY) {
            GgufValueType et = (GgufValueType)r.u32();
            uint64_t count = r.u64();
            if (et != GgufValueType::STRING) { r.ok = false; break; }
            M.vocab_tokens.resize((size_t)count);
            for (uint64_t j = 0; j < count && r.ok; j++) M.vocab_tokens[(size_t)j] = r.str();
        }
        else if (key == "tokenizer.ggml.token_type" && vt == GgufValueType::ARRAY) {
            read_u64_array(r, vt, M.vocab_types);
        }
        else if (key == "tokenizer.ggml.merges" && vt == GgufValueType::ARRAY) {
            GgufValueType et = (GgufValueType)r.u32();
            uint64_t count = r.u64();
            if (et != GgufValueType::STRING) { r.ok = false; break; }
            M.vocab_merges.resize((size_t)count);
            for (uint64_t j = 0; j < count && r.ok; j++) M.vocab_merges[(size_t)j] = r.str();
        }
        else {
            skip_value(r, vt);
        }
    }
    if (!r.ok) { fprintf(stderr, "gguf: metadata parse error\n"); return false; }

    M.n_layer = (M.n_layer_all > M.nextn_predict_layers)
        ? (M.n_layer_all - M.nextn_predict_layers)
        : M.n_layer_all;

    std::vector<GgufTensor> infos;
    infos.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors && r.ok; i++) {
        GgufTensor t;
        t.name = r.str();
        t.n_dims = (int32_t)r.u32();
        if (t.n_dims < 0 || t.n_dims > 8) { r.ok = false; break; }
        for (int d = 0; d < t.n_dims; d++) t.dims[d] = r.i64();
        t.type = (GgmlType)r.u32();
        t.offset = r.u64();
        auto ti = ggml_type_info(t.type);
        if (ti.block_elems == 0) {
            fprintf(stderr, "gguf: unknown tensor type %d on %s\n", (int)t.type, t.name.c_str());
            return false;
        }
        t.size = (uint64_t)(ti.block_bytes * t.nelem() / ti.block_elems);
        infos.push_back(std::move(t));
    }
    if (!r.ok) { fprintf(stderr, "gguf: tensor info parse error\n"); return false; }

    size_t data_start = (size_t)(r.p - (const uint8_t*)map_base);
    data_start = (data_start + align - 1) / align * align;

    tensors.reserve((size_t)n_tensors);
    order.reserve((size_t)n_tensors);
    for (auto& t : infos) {
        GgufTensor& stored = tensors[t.name];
        stored = t;
        stored.offset += data_start;
        order.push_back(t.name);
    }

    if (const auto* emb = find("token_embd.weight")) {
        if (emb->n_dims >= 2) M.vocab_size = (uint32_t)emb->dims[1];
    }
    if (M.vocab_size == 0 && !M.vocab_tokens.empty()) {
        M.vocab_size = (uint32_t)M.vocab_tokens.size();
    }

    fprintf(stderr, "gguf: loaded %s | arch=%s layers=%u (+%u mtp) tensors=%zu vocab=%u\n",
            path.c_str(), model.arch.c_str(), model.n_layer, model.nextn_predict_layers,
            tensors.size(), model.vocab_size);
    return true;
}

const uint8_t* GgufFile::tensor_ptr(const GgufTensor& t) const {
    return (const uint8_t*)map_base + t.offset;
}

// ==================== PleNgramFile ====================

void PleNgramFile::close() {
    if (handle) {
        CloseHandle((HANDLE)handle);
        handle = nullptr;
    }
    for (int i = 0; i < 64; i++) {
        if (events[i]) {
            CloseHandle((HANDLE)events[i]);
            events[i] = nullptr;
        }
    }
    cache.clear();
    data_offset = 0;
    embd_dim = 0;
    n_rows = 0;
    row_bytes = 0;
}

PleNgramFile::~PleNgramFile() {
    close();
}

bool PleNgramFile::open(const std::string& path) {
    close();
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ple: cannot open %s (%lu)\n", path.c_str(), GetLastError());
        return false;
    }
    for (int i = 0; i < 64; i++) {
        events[i] = (void*)CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (!events[i]) {
            CloseHandle(h);
            close();
            return false;
        }
    }
    uint8_t hdr[4096];
    OVERLAPPED hdr_ov{};
    hdr_ov.hEvent = (HANDLE)events[0];
    DWORD got = 0;
    if (!ReadFile(h, hdr, sizeof(hdr), &got, &hdr_ov)) {
        if (GetLastError() != ERROR_IO_PENDING || !GetOverlappedResult(h, &hdr_ov, &got, TRUE)) {
            CloseHandle(h);
            close();
            fprintf(stderr, "ple: failed reading header of %s\n", path.c_str());
            return false;
        }
    }
    if (got < 32) {
        CloseHandle(h);
        close();
        fprintf(stderr, "ple: failed reading header of %s\n", path.c_str());
        return false;
    }

    Reader r{hdr, hdr + got};
    if (r.u32() != 0x46554747) { CloseHandle(h); close(); fprintf(stderr, "ple: bad magic\n"); return false; }
    (void)r.u32(); // version
    uint64_t n_tensors = r.u64();
    uint64_t n_kv = r.u64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; i++) {
        std::string key = r.str();
        GgufValueType vt = (GgufValueType)r.u32();
        if (key == "general.alignment") align = read_u64_scalar(r, vt);
        else skip_value(r, vt);
    }

    bool found = false;
    GgufTensor target;
    for (uint64_t i = 0; i < n_tensors && r.ok; i++) {
        GgufTensor t;
        t.name = r.str();
        t.n_dims = (int32_t)r.u32();
        if (t.n_dims < 0 || t.n_dims > 8) { r.ok = false; break; }
        for (int d = 0; d < t.n_dims; d++) t.dims[d] = r.i64();
        t.type = (GgmlType)r.u32();
        t.offset = r.u64();
        if (t.name == "per_layer_token_embd.weight") {
            target = t;
            found = true;
        }
    }
    if (!r.ok || !found || target.type != GGML_TYPE_Q8_0 || target.n_dims < 2) {
        CloseHandle(h);
        close();
        fprintf(stderr, "ple: invalid header/tensor in %s\n", path.c_str());
        return false;
    }

    size_t hdr_bytes = (size_t)(r.p - hdr);
    uint64_t data_start = ((uint64_t)hdr_bytes + align - 1) / align * align;

    handle = (void*)h;
    embd_dim = target.dims[0];
    n_rows = target.dims[1];
    auto ti = ggml_type_info(target.type);
    row_bytes = (size_t)(ti.block_bytes * embd_dim / ti.block_elems);
    data_offset = data_start + target.offset;

    if (embd_dim != 128 || row_bytes != 136) {
        fprintf(stderr, "ple: unexpected dims=[%lld, %lld] row_bytes=%zu\n",
                (long long)embd_dim, (long long)n_rows, row_bytes);
        close();
        return false;
    }

    cache.resize(65536);
    fprintf(stderr, "ple: opened %s | rows=%lld dim=%lld (Q8_0, async OVERLAPPED + 64K cache)\n",
            path.c_str(), (long long)n_rows, (long long)embd_dim);
    return true;
}

static inline void dequant_ple_q8_row(const uint8_t* raw, float* dst_128) {
    const block_q8_0* blk = (const block_q8_0*)raw;
    for (int b = 0; b < 4; b++) {
        float d = host_fp16_to_fp32(blk[b].d);
        for (int j = 0; j < 32; j++) {
            dst_128[b * 32 + j] = d * (float)blk[b].qs[j];
        }
    }
}

bool PleNgramFile::read_row_dequant(int64_t row_idx, float* dst_128) {
    return read_rows_dequant(&row_idx, 1, dst_128);
}

bool PleNgramFile::read_rows_dequant(const int64_t* row_idxs, int count, float* dst_all) {
    if (!handle || count <= 0 || count > 64) return false;

    uint8_t raw_buf[64][136];
    OVERLAPPED ovs[64]{};
    int miss_i[64];
    size_t miss_slot[64];
    HANDLE wait_ev[64];
    int wait_k[64];
    int n_misses = 0;
    int n_pending = 0;

    for (int i = 0; i < count; i++) {
        int64_t row_idx = row_idxs[i];
        if (row_idx < 0 || row_idx >= n_rows) return false;
        size_t h = (size_t)(((uint64_t)row_idx * 0x9E3779B97F4A7C15ULL) >> (64 - 16));
        const CacheSlot& slot = cache[h];
        if (slot.key == row_idx) {
            dequant_ple_q8_row(slot.data, dst_all + (size_t)i * 128);
        } else {
            int m = n_misses++;
            miss_i[m] = i;
            miss_slot[m] = h;
            uint64_t byte_off = data_offset + (uint64_t)row_idx * (uint64_t)row_bytes;
            ResetEvent((HANDLE)events[m]);
            ovs[m] = {};
            ovs[m].Offset = (DWORD)(byte_off & 0xFFFFFFFFULL);
            ovs[m].OffsetHigh = (DWORD)(byte_off >> 32);
            ovs[m].hEvent = (HANDLE)events[m];
            DWORD got = 0;
            BOOL ok = ReadFile((HANDLE)handle, raw_buf[m], (DWORD)row_bytes, &got, &ovs[m]);
            if (!ok) {
                if (GetLastError() == ERROR_IO_PENDING) {
                    wait_ev[n_pending] = (HANDLE)events[m];
                    wait_k[n_pending] = m;
                    n_pending++;
                } else {
                    return false;
                }
            } else if (got != row_bytes) {
                return false;
            }
        }
    }

    if (n_pending > 0) {
        if (WaitForMultipleObjects((DWORD)n_pending, wait_ev, TRUE, INFINITE) == WAIT_FAILED) {
            return false;
        }
        for (int p = 0; p < n_pending; p++) {
            DWORD got = 0;
            if (!GetOverlappedResult((HANDLE)handle, &ovs[wait_k[p]], &got, FALSE) || got != row_bytes) {
                return false;
            }
        }
    }

    for (int m = 0; m < n_misses; m++) {
        int i = miss_i[m];
        CacheSlot& slot = cache[miss_slot[m]];
        memcpy(slot.data, raw_buf[m], row_bytes);
        slot.key = row_idxs[i];
        dequant_ple_q8_row(raw_buf[m], dst_all + (size_t)i * 128);
    }
    return true;
}
