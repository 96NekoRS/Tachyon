#pragma once
#include "gguf.h"
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>

// Exact GPT-2 / Qwen4 byte-level BPE tokenizer.
// Supports loading directly from GGUF metadata or from vocab.json + merges.txt.
class Tokenizer {
public:
    bool load_from_gguf(const GgufFile& gguf);
    bool load(const std::string& vocab_path, const std::string& merges_path);

    std::vector<int> encode(const std::string& text, bool add_bos = false) const;
    std::string decode(const std::vector<int>& tokens, bool skip_special = false) const;
    std::string decode_token(int token, bool skip_special = false) const;

    int bos() const { return bos_; }
    int eos() const { return eos_; }
    int pad() const { return pad_; }
    bool is_eos(int token) const { return token == eos_ || token == pad_; }
    int size() const { return (int)inv_vocab_.size(); }

private:
    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> inv_vocab_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int> merge_rank_;
    std::vector<std::pair<std::string, int>> special_tokens_; // sorted longest-first

    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    int bos_ = -1;
    int eos_ = 248046;
    int pad_ = 248044;
    bool ignore_merges_ = true;

    void init_byte_tables();
    void finalize_special_tokens();
    void encode_plain(const std::string& text, std::vector<int>& out) const;
    std::string to_byte_level(const std::string& raw) const;
    std::string from_byte_level(const std::string& bpe_tok) const;
};
