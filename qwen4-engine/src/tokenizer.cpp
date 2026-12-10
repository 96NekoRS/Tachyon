#include "tokenizer.h"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <climits>

namespace {

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp <= 0x7F) {
        s.push_back((char)cp);
    } else if (cp <= 0x7FF) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xF0 | (cp >> 18)));
        s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

// Decode one UTF-8 codepoint starting at pos; advances pos.
uint32_t utf8_next(const std::string& s, size_t& pos) {
    uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80) {
        pos += 1;
        return b0;
    } else if ((b0 >> 5) == 0x6 && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1F) << 6) | ((uint8_t)s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    } else if ((b0 >> 4) == 0xE && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0F) << 12) | (((uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    } else if ((b0 >> 3) == 0x1E && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07) << 18) | (((uint8_t)s[pos + 1] & 0x3F) << 12) |
                      (((uint8_t)s[pos + 2] & 0x3F) << 6) | ((uint8_t)s[pos + 3] & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return b0;
}

bool is_cp_whitespace(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_cp_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9');
}

bool is_cp_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    if (is_cp_whitespace(cp)) return false;
    // Common Unicode punctuation / symbol ranges
    if ((cp >= 0x2010 && cp <= 0x206F) || (cp >= 0x2190 && cp <= 0x2BFF) ||
        (cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFE30 && cp <= 0xFE6F) ||
        (cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) {
        return false;
    }
    // Combining marks / Latin / Cyrillic / Greek / Arabic / Hebrew / CJK / Hangul / Kana
    if ((cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) ||
        (cp >= 0x0300 && cp <= 0x1FFF) ||
        (cp >= 0x3040 && cp <= 0x31FF) ||
        (cp >= 0x3400 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) ||
        (cp >= 0xF900 && cp <= 0xFAFF)) {
        return true;
    }
    return false;
}

struct CpSpan {
    size_t start;
    size_t end;
    uint32_t cp;
};

std::vector<CpSpan> split_codepoints(const std::string& text) {
    std::vector<CpSpan> cps;
    cps.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t s = pos;
        uint32_t cp = utf8_next(text, pos);
        cps.push_back({s, pos, cp});
    }
    return cps;
}

// Implements Qwen3.5 / Qwen4 regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> qwen4_pre_tokenize(const std::string& text) {
    std::vector<std::string> chunks;
    auto cps = split_codepoints(text);
    size_t n = cps.size();
    size_t i = 0;

    auto eq_ci = [](uint32_t cp, char c) {
        return cp == (uint32_t)c || cp == (uint32_t)toupper((unsigned char)c);
    };

    while (i < n) {
        size_t start = i;

        // 1. Contractions: 's|'t|'re|'ve|'m|'ll|'d (case-insensitive)
        if (cps[i].cp == '\'' && i + 1 < n) {
            uint32_t c1 = cps[i + 1].cp;
            if (eq_ci(c1, 's') || eq_ci(c1, 't') || eq_ci(c1, 'm') || eq_ci(c1, 'd')) {
                chunks.emplace_back(text.substr(cps[i].start, cps[i + 1].end - cps[i].start));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = cps[i + 2].cp;
                if ((eq_ci(c1, 'r') && eq_ci(c2, 'e')) ||
                    (eq_ci(c1, 'v') && eq_ci(c2, 'e')) ||
                    (eq_ci(c1, 'l') && eq_ci(c2, 'l'))) {
                    chunks.emplace_back(text.substr(cps[i].start, cps[i + 2].end - cps[i].start));
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_cp_letter(cps[i].cp)) {
            i++;
            while (i < n && is_cp_letter(cps[i].cp)) i++;
            chunks.emplace_back(text.substr(cps[start].start, cps[i - 1].end - cps[start].start));
            continue;
        }
        if (cps[i].cp != '\r' && cps[i].cp != '\n' && !is_cp_digit(cps[i].cp) &&
            i + 1 < n && is_cp_letter(cps[i + 1].cp)) {
            i += 2;
            while (i < n && is_cp_letter(cps[i].cp)) i++;
            chunks.emplace_back(text.substr(cps[start].start, cps[i - 1].end - cps[start].start));
            continue;
        }

        // 3. \p{N} (single digit)
        if (is_cp_digit(cps[i].cp)) {
            chunks.emplace_back(text.substr(cps[i].start, cps[i].end - cps[i].start));
            i++;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        auto is_punct_other = [](uint32_t cp) {
            return !is_cp_whitespace(cp) && !is_cp_letter(cp) && !is_cp_digit(cp);
        };
        if (is_punct_other(cps[i].cp) || (cps[i].cp == ' ' && i + 1 < n && is_punct_other(cps[i + 1].cp))) {
            if (cps[i].cp == ' ') i++;
            while (i < n && is_punct_other(cps[i].cp)) i++;
            while (i < n && (cps[i].cp == '\r' || cps[i].cp == '\n')) i++;
            chunks.emplace_back(text.substr(cps[start].start, cps[i - 1].end - cps[start].start));
            continue;
        }

        // 5/6/7. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_whitespace(cps[i].cp)) {
            size_t ws_end = i;
            size_t last_nl = SIZE_MAX;
            while (ws_end < n && is_cp_whitespace(cps[ws_end].cp)) {
                if (cps[ws_end].cp == '\r' || cps[ws_end].cp == '\n') last_nl = ws_end;
                ws_end++;
            }
            if (last_nl != SIZE_MAX) {
                // \s*[\r\n]+
                i = last_nl + 1;
            } else if (ws_end < n && ws_end - i > 1) {
                // \s+(?!\S) leaves the trailing single space for the next token
                i = ws_end - 1;
            } else {
                i = ws_end;
            }
            chunks.emplace_back(text.substr(cps[start].start, cps[i - 1].end - cps[start].start));
            continue;
        }

        // Fallback single codepoint
        chunks.emplace_back(text.substr(cps[i].start, cps[i].end - cps[i].start));
        i++;
    }
    return chunks;
}

bool parse_flat_json(const std::string& s, std::unordered_map<std::string, int>& out) {
    size_t i = 0, n = s.size();
    while (i < n && s[i] != '{') i++;
    if (i >= n) return false;
    i++;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == ',' || s[i] == '\t')) i++;
        if (i >= n || s[i] == '}') break;
        if (s[i] != '"') return false;
        std::string key;
        i++;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                i++;
                switch (s[i]) {
                case 'n': key += '\n'; break;
                case 't': key += '\t'; break;
                case 'r': key += '\r'; break;
                case '\\': key += '\\'; break;
                case '"': key += '"'; break;
                case '/': key += '/'; break;
                case 'u': {
                    if (i + 4 < n) {
                        uint32_t cp = (uint32_t)strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16);
                        key += utf8_encode(cp);
                        i += 4;
                    }
                    break;
                }
                default: key += s[i]; break;
                }
            } else {
                key += s[i];
            }
            i++;
        }
        i++; // closing quote
        while (i < n && s[i] != ':') i++;
        i++;
        while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
        int val = 0; bool neg = false;
        if (i < n && s[i] == '-') { neg = true; i++; }
        while (i < n && isdigit((unsigned char)s[i])) { val = val * 10 + (s[i] - '0'); i++; }
        out[key] = neg ? -val : val;
    }
    return true;
}

std::string read_text_file(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

void Tokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; b++) is_direct[b] = true;
    for (int b = 161; b <= 172; b++) is_direct[b] = true;
    for (int b = 174; b <= 255; b++) is_direct[b] = true;

    int extra = 0;
    cp_to_byte_.clear();
    for (int b = 0; b < 256; b++) {
        uint32_t cp = is_direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
        byte_to_utf8_[b] = utf8_encode(cp);
        cp_to_byte_[cp] = (uint8_t)b;
    }
}

void Tokenizer::finalize_special_tokens() {
    special_tokens_.clear();
    for (size_t id = 0; id < inv_vocab_.size(); id++) {
        bool is_special = (id < token_types_.size() && token_types_[id] == 3);
        const std::string& tok = inv_vocab_[id];
        if (!is_special && tok.size() >= 4 && tok.front() == '<' && tok.back() == '>') {
            if (tok.rfind("<|", 0) == 0 || tok == "<think>" || tok == "</think>" ||
                tok == "<tool_call>" || tok == "</tool_call>" ||
                tok == "<tool_response>" || tok == "</tool_response>") {
                is_special = true;
            }
        }
        if (is_special && !tok.empty()) {
            special_tokens_.emplace_back(tok, (int)id);
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
}

bool Tokenizer::load_from_gguf(const GgufFile& gguf) {
    init_byte_tables();
    const auto& M = gguf.model;
    if (M.vocab_tokens.empty()) return false;

    inv_vocab_ = M.vocab_tokens;
    token_types_ = M.vocab_types;
    vocab_.clear();
    vocab_.reserve(inv_vocab_.size());
    for (size_t i = 0; i < inv_vocab_.size(); i++) {
        vocab_[inv_vocab_[i]] = (int)i;
    }

    merge_rank_.clear();
    merge_rank_.reserve(M.vocab_merges.size());
    for (size_t i = 0; i < M.vocab_merges.size(); i++) {
        merge_rank_[M.vocab_merges[i]] = (int)i;
    }

    eos_ = (int)M.eos_token_id;
    pad_ = (int)M.padding_token_id;
    ignore_merges_ = (M.tokenizer_pre == "qwen4" || M.tokenizer_pre.empty());
    finalize_special_tokens();
    return true;
}

bool Tokenizer::load(const std::string& vocab_path, const std::string& merges_path) {
    init_byte_tables();
    std::string vs = read_text_file(vocab_path);
    if (!parse_flat_json(vs, vocab_)) return false;
    int max_id = 0;
    for (const auto& kv : vocab_) max_id = std::max(max_id, kv.second);
    inv_vocab_.assign(max_id + 1, "");
    for (const auto& kv : vocab_) {
        if (kv.second >= 0) inv_vocab_[kv.second] = kv.first;
    }
    token_types_.clear();

    std::string ms = read_text_file(merges_path);
    std::istringstream ss(ms);
    std::string line;
    int rank = 0;
    merge_rank_.clear();
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string a, b;
        if (ls >> a >> b) merge_rank_[a + " " + b] = rank++;
    }

    auto it_eos = vocab_.find("<|im_end|>");
    if (it_eos != vocab_.end()) eos_ = it_eos->second;
    auto it_pad = vocab_.find("<|endoftext|>");
    if (it_pad != vocab_.end()) pad_ = it_pad->second;
    ignore_merges_ = true;
    finalize_special_tokens();
    return true;
}

std::string Tokenizer::to_byte_level(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (uint8_t b : raw) out += byte_to_utf8_[b];
    return out;
}

std::string Tokenizer::from_byte_level(const std::string& bpe_tok) const {
    std::string out;
    out.reserve(bpe_tok.size());
    size_t pos = 0;
    while (pos < bpe_tok.size()) {
        uint32_t cp = utf8_next(bpe_tok, pos);
        auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back((char)it->second);
        } else {
            out += utf8_encode(cp);
        }
    }
    return out;
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int>& out) const {
    if (text.empty()) return;
    for (const auto& chunk : qwen4_pre_tokenize(text)) {
        std::string word = to_byte_level(chunk);
        if (ignore_merges_) {
            auto whole = vocab_.find(word);
            if (whole != vocab_.end()) {
                out.push_back(whole->second);
                continue;
            }
        }

        // Split into single-codepoint BPE symbols (one per raw byte)
        std::vector<std::string> syms;
        size_t pos = 0;
        while (pos < word.size()) {
            size_t s = pos;
            utf8_next(word, pos);
            syms.emplace_back(word.substr(s, pos - s));
        }

        while (syms.size() > 1) {
            int best_rank = INT_MAX;
            std::string best_a, best_b;
            for (size_t i = 0; i + 1 < syms.size(); i++) {
                auto it = merge_rank_.find(syms[i] + " " + syms[i + 1]);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_a = syms[i];
                    best_b = syms[i + 1];
                }
            }
            if (best_rank == INT_MAX) break;

            std::vector<std::string> next_syms;
            next_syms.reserve(syms.size());
            for (size_t i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms[i] == best_a && syms[i + 1] == best_b) {
                    next_syms.push_back(best_a + best_b);
                    i += 2;
                } else {
                    next_syms.push_back(std::move(syms[i]));
                    i += 1;
                }
            }
            syms = std::move(next_syms);
        }

        for (const auto& sym : syms) {
            auto it = vocab_.find(sym);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            }
        }
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> ids;
    if (add_bos && bos_ >= 0) ids.push_back(bos_);

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        int matched_id = -1;
        size_t matched_len = 0;
        if (text[pos] == '<') {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matched_id = sp.second;
                    matched_len = sp.first.size();
                    break;
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > plain_start) {
                encode_plain(text.substr(plain_start, pos - plain_start), ids);
            }
            ids.push_back(matched_id);
            pos += matched_len;
            plain_start = pos;
        } else {
            pos++;
        }
    }
    if (plain_start < text.size()) {
        encode_plain(text.substr(plain_start), ids);
    }
    return ids;
}

std::string Tokenizer::decode_token(int token, bool skip_special) const {
    if (token < 0 || token >= (int)inv_vocab_.size()) return "";
    bool is_special = ((size_t)token < token_types_.size() && token_types_[token] == 3);
    if (is_special) {
        return skip_special ? "" : inv_vocab_[token];
    }
    return from_byte_level(inv_vocab_[token]);
}

std::string Tokenizer::decode(const std::vector<int>& tokens, bool skip_special) const {
    std::string out;
    for (int t : tokens) out += decode_token(t, skip_special);
    return out;
}
