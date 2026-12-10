#include "model.h"
#include "tokenizer.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

namespace {

Model g_model;
Tokenizer g_tk;
std::mutex g_model_mtx;
int g_mtp_k = 2;
int g_ctx_len = 2048;
std::string g_alias = "qwen4-35b-a3b";
std::string g_reasoning_mode = "off";
int g_im_end_id = -1;
int g_think_start_id = -1;
int g_think_end_id = -1;

// Lock-free Prometheus telemetry counters (scraped 1Hz by Tachyon TelemetryCollector)
std::atomic<uint64_t> g_prompt_tokens_total{0};
std::atomic<uint64_t> g_prompt_tokens_cached_total{0};
std::atomic<uint64_t> g_prompt_us_total{0};
std::atomic<uint64_t> g_tokens_predicted_total{0};
std::atomic<uint64_t> g_tokens_predicted_us_total{0};
std::atomic<uint64_t> g_max_seq_tokens{0};
std::atomic<int64_t> g_requests_processing{0};
std::atomic<uint64_t> g_spec_draft_tokens_total{0};
std::atomic<uint64_t> g_spec_accepted_tokens_total{0};
std::atomic<uint64_t> g_spec_drafts_total{0};
std::atomic<uint64_t> g_spec_accepted_per_pos[4];
std::atomic<uint64_t> g_req_seq{1};

struct ActiveRequestGuard {
    ActiveRequestGuard() { g_requests_processing.fetch_add(1, std::memory_order_relaxed); }
    ~ActiveRequestGuard() { g_requests_processing.fetch_sub(1, std::memory_order_relaxed); }
};

void update_atomic_max(std::atomic<uint64_t>& target, uint64_t val) {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
        }
    }
    return out;
}

std::string read_http_request(SOCKET c) {
    std::string req;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        int n = recv(c, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, n);
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = req.substr(0, hdr_end);
                for (char& ch : hdrs) ch = (char)tolower((unsigned char)ch);
                size_t cl = hdrs.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = (size_t)strtoull(hdrs.c_str() + cl + 15, nullptr, 10);
                }
            }
        }
        if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) {
            break;
        }
    }
    return req;
}

bool send_all(SOCKET c, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        int sent = send(c, s.data() + off, (int)(s.size() - off), 0);
        if (sent <= 0) return false;
        off += (size_t)sent;
    }
    return true;
}

void send_http_response(SOCKET c, int status, const char* status_text,
                        const std::string& content_type, const std::string& body) {
    std::string hdr =
        "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n" +
        "Content-Type: " + content_type + "\r\n" +
        "Access-Control-Allow-Origin: *\r\n" +
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" +
        "Connection: close\r\n" +
        "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    send_all(c, hdr + body);
}

void send_json(SOCKET c, int status, const char* status_text, const std::string& body) {
    send_http_response(c, status, status_text, "application/json", body);
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        pos++;
    }
    return pos;
}

std::string parse_json_string_at(const std::string& s, size_t quote_pos, size_t* end_pos = nullptr) {
    std::string out;
    size_t i = quote_pos + 1;
    while (i < s.size()) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            i++;
            switch (s[i]) {
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'u':
                if (i + 4 < s.size()) {
                    unsigned int cp = 0;
                    if (sscanf(s.c_str() + i + 1, "%4x", &cp) == 1) {
                        if (cp < 0x80) {
                            out.push_back((char)cp);
                        } else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                        i += 4;
                    }
                }
                break;
            default: out += s[i]; break;
            }
        } else if (s[i] == '"') {
            if (end_pos) *end_pos = i + 1;
            return out;
        } else {
            out += s[i];
        }
        i++;
    }
    if (end_pos) *end_pos = s.size();
    return out;
}

size_t skip_json_value(const std::string& s, size_t pos) {
    pos = skip_ws(s, pos);
    if (pos >= s.size()) return s.size();
    char ch = s[pos];
    if (ch == '"') {
        size_t end = pos;
        parse_json_string_at(s, pos, &end);
        return end;
    }
    if (ch == '{' || ch == '[') {
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t i = pos; i < s.size(); i++) {
            char c = s[i];
            if (esc) { esc = false; continue; }
            if (in_str) {
                if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') {
                depth--;
                if (depth == 0) return i + 1;
            }
        }
        return s.size();
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') pos++;
    return pos;
}

// Find the start of the JSON value for a key inside an object `{ ... }`.
size_t find_obj_key_val(const std::string& obj, const std::string& target_key) {
    size_t i = skip_ws(obj, 0);
    if (i >= obj.size() || obj[i] != '{') return std::string::npos;
    i++;
    while (i < obj.size()) {
        i = skip_ws(obj, i);
        if (i >= obj.size() || obj[i] == '}') return std::string::npos;
        if (obj[i] == ',') { i++; continue; }
        if (obj[i] != '"') { i++; continue; }
        size_t after_key = i;
        std::string key = parse_json_string_at(obj, i, &after_key);
        size_t col = skip_ws(obj, after_key);
        if (col >= obj.size() || obj[col] != ':') {
            i = after_key;
            continue;
        }
        size_t val_pos = skip_ws(obj, col + 1);
        if (key == target_key) return val_pos;
        i = skip_json_value(obj, val_pos);
    }
    return std::string::npos;
}

std::string extract_obj_str(const std::string& obj, const std::string& key, const std::string& def) {
    size_t v = find_obj_key_val(obj, key);
    if (v == std::string::npos || v >= obj.size() || obj[v] != '"') return def;
    return parse_json_string_at(obj, v);
}

double extract_obj_num(const std::string& obj, const std::string& key, double def) {
    size_t v = find_obj_key_val(obj, key);
    if (v == std::string::npos || v >= obj.size()) return def;
    if (!isdigit((unsigned char)obj[v]) && obj[v] != '-') return def;
    return strtod(obj.c_str() + v, nullptr);
}

int extract_obj_bool(const std::string& obj, const std::string& key, int def) {
    size_t v = find_obj_key_val(obj, key);
    if (v == std::string::npos || v >= obj.size()) return def;
    if (obj.compare(v, 4, "true") == 0) return 1;
    if (obj.compare(v, 5, "false") == 0) return 0;
    return def;
}

std::string extract_message_content(const std::string& msg_obj) {
    size_t v = find_obj_key_val(msg_obj, "content");
    if (v == std::string::npos || v >= msg_obj.size()) return "";
    if (msg_obj[v] == '"') {
        return parse_json_string_at(msg_obj, v);
    }
    if (msg_obj[v] == '[') {
        std::string combined;
        size_t arr_end = skip_json_value(msg_obj, v);
        std::string arr = msg_obj.substr(v, arr_end - v);
        bool in_str = false;
        bool esc = false;
        int depth = 0;
        size_t part_start = std::string::npos;
        for (size_t i = 1; i + 1 < arr.size(); i++) {
            char ch = arr[i];
            if (esc) { esc = false; continue; }
            if (in_str) {
                if (ch == '\\') esc = true;
                else if (ch == '"') in_str = false;
                continue;
            }
            if (ch == '"') {
                in_str = true;
            } else if (ch == '{') {
                if (depth == 0) part_start = i;
                depth++;
            } else if (ch == '}') {
                if (depth > 0) {
                    depth--;
                    if (depth == 0 && part_start != std::string::npos) {
                        std::string part = arr.substr(part_start, i - part_start + 1);
                        std::string text = extract_obj_str(part, "text", "");
                        if (!text.empty()) {
                            if (!combined.empty()) combined += "\n";
                            combined += text;
                        }
                        part_start = std::string::npos;
                    }
                }
            }
        }
        return combined;
    }
    return "";
}

bool resolve_enable_thinking(const std::string& body) {
    int def = (g_reasoning_mode == "on") ? 1 : 0;
    int top = extract_obj_bool(body, "enable_thinking", -1);
    if (top != -1) return top == 1;
    size_t kw = find_obj_key_val(body, "chat_template_kwargs");
    if (kw != std::string::npos && kw < body.size() && body[kw] == '{') {
        size_t kw_end = skip_json_value(body, kw);
        int nested = extract_obj_bool(body.substr(kw, kw_end - kw), "enable_thinking", -1);
        if (nested != -1) return nested == 1;
    }
    return def == 1;
}

std::string build_chat_prompt(const std::string& body, bool enable_thinking) {
    size_t arr_start = find_obj_key_val(body, "messages");
    if (arr_start == std::string::npos || arr_start >= body.size() || body[arr_start] != '[') {
        return extract_obj_str(body, "prompt", "Hello");
    }

    std::string prompt;
    bool in_str = false;
    bool esc = false;
    int brace_depth = 0;
    size_t obj_start = std::string::npos;

    for (size_t i = arr_start + 1; i < body.size(); i++) {
        char ch = body[i];
        if (esc) { esc = false; continue; }
        if (in_str) {
            if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            in_str = true;
        } else if (ch == '{') {
            if (brace_depth == 0) obj_start = i;
            brace_depth++;
        } else if (ch == '}') {
            if (brace_depth > 0) {
                brace_depth--;
                if (brace_depth == 0 && obj_start != std::string::npos) {
                    std::string obj = body.substr(obj_start, i - obj_start + 1);
                    std::string role = extract_obj_str(obj, "role", "user");
                    if (role == "developer") role = "system";
                    std::string content = extract_message_content(obj);
                    prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
                    obj_start = std::string::npos;
                }
            }
        } else if (ch == ']' && brace_depth == 0) {
            break;
        }
    }

    prompt += enable_thinking
        ? "<|im_start|>assistant\n<think>\n"
        : "<|im_start|>assistant\n<think></think>\n";
    return prompt;
}

bool is_stop_token(int tok) {
    return g_tk.is_eos(tok) || (g_im_end_id >= 0 && tok == g_im_end_id);
}

std::string build_metrics_text() {
    uint64_t prompt_toks = g_prompt_tokens_total.load(std::memory_order_relaxed);
    uint64_t cached_toks = g_prompt_tokens_cached_total.load(std::memory_order_relaxed);
    uint64_t prompt_us = g_prompt_us_total.load(std::memory_order_relaxed);
    uint64_t pred_toks = g_tokens_predicted_total.load(std::memory_order_relaxed);
    uint64_t pred_us = g_tokens_predicted_us_total.load(std::memory_order_relaxed);
    uint64_t max_seq = g_max_seq_tokens.load(std::memory_order_relaxed);
    int64_t proc_now = g_requests_processing.load(std::memory_order_relaxed);
    uint64_t spec_drafted = g_spec_draft_tokens_total.load(std::memory_order_relaxed);
    uint64_t spec_accepted = g_spec_accepted_tokens_total.load(std::memory_order_relaxed);
    uint64_t spec_rounds = g_spec_drafts_total.load(std::memory_order_relaxed);

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6);
    ss << "llamacpp:prompt_tokens_total " << prompt_toks << "\n";
    ss << "llamacpp:prompt_tokens_cached_total " << cached_toks << "\n";
    ss << "llamacpp:n_tokens_max " << max_seq << "\n";
    ss << "llamacpp:prompt_seconds_total " << ((double)prompt_us / 1e6) << "\n";
    ss << "llamacpp:tokens_predicted_total " << pred_toks << "\n";
    ss << "llamacpp:tokens_predicted_seconds_total " << ((double)pred_us / 1e6) << "\n";
    ss << "llamacpp:requests_processing " << proc_now << "\n";
    ss << "llamacpp:requests_deferred 0\n";
    ss << "llamacpp:spec_decode_num_draft_tokens_total " << spec_drafted << "\n";
    ss << "llamacpp:spec_decode_num_accepted_tokens_total " << spec_accepted << "\n";
    ss << "llamacpp:spec_decode_num_drafts_total " << spec_rounds << "\n";
    for (int p = 0; p < 3; p++) {
        ss << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\"" << p << "\"} "
           << g_spec_accepted_per_pos[p].load(std::memory_order_relaxed) << "\n";
    }
    return ss.str();
}

std::string build_timings_json(int eval_prompt_n, double prompt_ms, int predicted_n, double predicted_ms, int cache_n) {
    double p_tps = (prompt_ms > 0.01 && eval_prompt_n > 0) ? ((double)eval_prompt_n * 1000.0 / prompt_ms) : 0.0;
    double g_tps = (predicted_ms > 0.01 && predicted_n > 0) ? ((double)predicted_n * 1000.0 / predicted_ms) : 0.0;
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3);
    ss << "{\"prompt_n\":" << eval_prompt_n
       << ",\"prompt_ms\":" << prompt_ms
       << ",\"prompt_per_second\":" << p_tps
       << ",\"predicted_n\":" << predicted_n
       << ",\"predicted_ms\":" << predicted_ms
       << ",\"predicted_per_second\":" << g_tps
       << ",\"cache_n\":" << cache_n << "}";
    return ss.str();
}

std::string build_usage_json(int prompt_n, int predicted_n, int cache_n) {
    return "{\"prompt_tokens\":" + std::to_string(prompt_n) +
           ",\"completion_tokens\":" + std::to_string(predicted_n) +
           ",\"total_tokens\":" + std::to_string(prompt_n + predicted_n) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cache_n) + "}}";
}

struct ThinkRouter {
    bool active = false;
    bool in_think = false;
    bool strip_next_leading_nl = false;

    void init(bool is_chat, bool enable_thinking) {
        active = is_chat && enable_thinking;
        in_think = active;
        strip_next_leading_nl = false;
    }

    // Returns {reasoning_piece, content_piece} for a single sampled token
    std::pair<std::string, std::string> route(int tok) {
        std::string raw = g_tk.decode_token(tok, true);
        if (!active) {
            if ((g_think_start_id >= 0 && tok == g_think_start_id) ||
                (g_think_end_id >= 0 && tok == g_think_end_id)) {
                return {"", ""};
            }
            return {"", raw};
        }

        if (g_think_end_id >= 0 && tok == g_think_end_id) {
            in_think = false;
            strip_next_leading_nl = true;
            return {"", ""};
        }
        if (g_think_start_id >= 0 && tok == g_think_start_id) {
            return {"", ""};
        }

        std::string lit = g_tk.decode_token(tok, false);
        if (in_think && (lit == "</think>" || raw == "</think>")) {
            in_think = false;
            strip_next_leading_nl = true;
            return {"", ""};
        }

        if (in_think) {
            size_t end_tag = raw.find("</think>");
            if (end_tag != std::string::npos) {
                std::string r = raw.substr(0, end_tag);
                std::string c = raw.substr(end_tag + 8);
                in_think = false;
                if (!c.empty()) {
                    if (c[0] == '\n') c.erase(0, 1);
                } else {
                    strip_next_leading_nl = true;
                }
                return {r, c};
            }
            return {raw, ""};
        }

        if (strip_next_leading_nl) {
            strip_next_leading_nl = false;
            if (!raw.empty() && raw[0] == '\n') raw.erase(0, 1);
        }
        return {"", raw};
    }
};

void handle_client(SOCKET c) {
    std::string req = read_http_request(c);
    if (req.empty()) { closesocket(c); return; }

    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    std::string method = (sp1 != std::string::npos) ? req.substr(0, sp1) : "GET";
    std::string raw_path = (sp1 != std::string::npos && sp2 != std::string::npos)
        ? req.substr(sp1 + 1, sp2 - sp1 - 1) : "/";
    size_t qpos = raw_path.find('?');
    std::string path = (qpos != std::string::npos) ? raw_path.substr(0, qpos) : raw_path;

    size_t hdr_end = req.find("\r\n\r\n");
    std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";

    if (method == "OPTIONS") {
        send_http_response(c, 204, "No Content", "text/plain", "");
        closesocket(c);
        return;
    }

    if (path == "/health") {
        send_json(c, 200, "OK", "{\"status\":\"ok\"}");
        closesocket(c);
        return;
    }

    if (path == "/props") {
        std::string resp =
            "{\"default_generation_settings\":{\"n_ctx\":" + std::to_string(g_ctx_len) +
            "},\"chat_template_caps\":{\"supports_reasoning_effort\":false,\"supports_preserve_reasoning\":true}}";
        send_json(c, 200, "OK", resp);
        closesocket(c);
        return;
    }

    if (path == "/v1/models") {
        std::string resp =
            "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(g_alias) + "\",\"object\":\"model\"}]}";
        send_json(c, 200, "OK", resp);
        closesocket(c);
        return;
    }

    if (path == "/metrics") {
        send_http_response(c, 200, "OK", "text/plain; version=0.0.4", build_metrics_text());
        closesocket(c);
        return;
    }

    if (method == "POST" &&
        (path == "/completion" || path == "/v1/completions" || path == "/v1/chat/completions")) {
        bool is_chat = (path == "/v1/chat/completions");
        bool is_legacy_completion = (path == "/completion");
        bool enable_thinking = is_chat ? resolve_enable_thinking(body) : false;

        std::string prompt = is_chat
            ? build_chat_prompt(body, enable_thinking)
            : extract_obj_str(body, "prompt", "Hello");

        double raw_max = extract_obj_num(
            body, "max_completion_tokens",
            extract_obj_num(body, "max_tokens", extract_obj_num(body, "n_predict", 512.0)));
        int max_tokens = std::max(1, (int)raw_max);
        float temp = (float)extract_obj_num(body, "temperature", 0.0);
        int top_k = std::max(1, (int)extract_obj_num(body, "top_k", 20));
        float top_p = (float)extract_obj_num(body, "top_p", 0.95);
        int stream_flag = extract_obj_bool(body, "stream", is_legacy_completion ? 1 : 0);
        bool stream = (stream_flag == 1);

        std::string req_id = (is_chat ? "chatcmpl-q4-" : "cmpl-q4-") +
                             std::to_string(g_req_seq.fetch_add(1, std::memory_order_relaxed));
        int64_t created_ts = (int64_t)std::time(nullptr);
        std::string alias_esc = json_escape(g_alias);

        std::lock_guard<std::mutex> lock(g_model_mtx);
        ActiveRequestGuard proc_guard;

        auto ids = g_tk.encode(prompt);
        int prompt_n = (int)ids.size();
        if (prompt_n >= g_ctx_len - 1) {
            std::string err =
                "{\"error\":{\"type\":\"exceed_context_size_error\",\"message\":\"request (" +
                std::to_string(prompt_n) + " tokens) exceeds the available context size (" +
                std::to_string(g_ctx_len) + " tokens)\",\"n_prompt_tokens\":" +
                std::to_string(prompt_n) + ",\"n_ctx\":" + std::to_string(g_ctx_len) + "}}";
            send_json(c, 400, "Bad Request", err);
            closesocket(c);
            return;
        }

        int ctx_room = std::max(1, g_ctx_len - prompt_n - 1);
        int target_max_tokens = std::min(max_tokens, ctx_room);

        bool use_mtp = (g_mtp_k > 0 && g_model.mtp_enabled());
        int split_pos = -1;
        if (is_chat) {
            size_t sys_end = prompt.find("<|im_end|>\n");
            if (sys_end != std::string::npos && prompt.find("<|im_start|>", sys_end + 11) != std::string::npos) {
                auto sys_ids = g_tk.encode(prompt.substr(0, sys_end + 11));
                if ((int)sys_ids.size() >= 32 && (int)sys_ids.size() + 4 < prompt_n &&
                    std::equal(sys_ids.begin(), sys_ids.end(), ids.begin())) {
                    split_pos = (int)sys_ids.size();
                }
            }
        }

        int cache_n = 0;
        auto t_prefill_start = std::chrono::steady_clock::now();
        int next_tok = g_model.prefill_and_sample(ids, temp, top_k, top_p, true, use_mtp, &cache_n, split_pos);
        auto t_prefill_end = std::chrono::steady_clock::now();
        if (prompt_n >= 32 && prompt_n - cache_n >= 16) {
            g_model.save_checkpoint();
        }
        int eval_prompt_n = std::max(0, prompt_n - cache_n);
        uint64_t prompt_us = (uint64_t)std::max<int64_t>(
            1, std::chrono::duration_cast<std::chrono::microseconds>(t_prefill_end - t_prefill_start).count());
        g_prompt_tokens_total.fetch_add((uint64_t)eval_prompt_n, std::memory_order_relaxed);
        g_prompt_tokens_cached_total.fetch_add((uint64_t)cache_n, std::memory_order_relaxed);
        g_prompt_us_total.fetch_add(prompt_us, std::memory_order_relaxed);
        update_atomic_max(g_max_seq_tokens, (uint64_t)prompt_n);

        ThinkRouter router;
        router.init(is_chat, enable_thinking);

        if (stream) {
            send_all(c,
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n");

            if (is_chat) {
                std::string role_ev =
                    "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
                if (!send_all(c, role_ev)) { closesocket(c); return; }
            }

            int emitted = 0;
            bool hit_eos = false;
            auto t_decode_start = std::chrono::steady_clock::now();
            auto t_last = t_decode_start;

            auto emit_token = [&](int tok) -> bool {
                if (is_stop_token(tok)) {
                    hit_eos = true;
                    return false;
                }
                auto [r_piece, c_piece] = router.route(tok);
                emitted++;

                if (is_chat) {
                    if (!r_piece.empty() || !c_piece.empty()) {
                        std::string delta = "{";
                        bool need_comma = false;
                        if (!r_piece.empty()) {
                            delta += "\"reasoning_content\":\"" + json_escape(r_piece) + "\"";
                            need_comma = true;
                        }
                        if (!c_piece.empty()) {
                            if (need_comma) delta += ",";
                            delta += "\"content\":\"" + json_escape(c_piece) + "\"";
                        }
                        delta += "}";
                        std::string ev =
                            "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                            "\",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":null}]}\n\n";
                        if (!send_all(c, ev)) return false;
                    }
                } else if (is_legacy_completion) {
                    std::string ev = "data: {\"content\":\"" + json_escape(c_piece) + "\"}\n\n";
                    if (!send_all(c, ev)) return false;
                } else {
                    std::string ev =
                        "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(c_piece) +
                        "\",\"finish_reason\":null}]}\n\n";
                    if (!send_all(c, ev)) return false;
                }
                return emitted < target_max_tokens;
            };

            while (emitted < target_max_tokens && g_model.seq_len() < g_ctx_len - 1) {
                int before_emitted = emitted;
                bool cont = emit_token(next_tok);
                auto t_now = std::chrono::steady_clock::now();
                uint64_t step_us = (uint64_t)std::max<int64_t>(
                    0, std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_last).count());
                t_last = t_now;

                if (emitted > before_emitted) {
                    g_tokens_predicted_total.fetch_add((uint64_t)(emitted - before_emitted), std::memory_order_relaxed);
                    update_atomic_max(g_max_seq_tokens, (uint64_t)(prompt_n + emitted));
                }
                g_tokens_predicted_us_total.fetch_add(step_us, std::memory_order_relaxed);
                if (!cont) break;

                if (use_mtp) {
                    std::vector<int> acc;
                    MtpStats st{};
                    int nxt = (temp <= 0.0f)
                        ? g_model.step_mtp(next_tok, g_mtp_k, acc, &st, true)
                        : g_model.step_mtp_sampled(next_tok, g_mtp_k, temp, top_k, top_p, acc, &st, true);
                    auto t_step = std::chrono::steady_clock::now();
                    uint64_t mtp_us = (uint64_t)std::max<int64_t>(
                        0, std::chrono::duration_cast<std::chrono::microseconds>(t_step - t_last).count());
                    t_last = t_step;

                    if (st.drafted > 0) g_spec_draft_tokens_total.fetch_add((uint64_t)st.drafted, std::memory_order_relaxed);
                    if (st.accepted > 0) {
                        g_spec_accepted_tokens_total.fetch_add((uint64_t)st.accepted, std::memory_order_relaxed);
                        for (int p = 0; p < (int)st.accepted && p < 4; p++) {
                            g_spec_accepted_per_pos[p].fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (st.rounds > 0) g_spec_drafts_total.fetch_add((uint64_t)st.rounds, std::memory_order_relaxed);

                    bool stop = false;
                    int prev_emitted = emitted;
                    for (int dt : acc) {
                        if (!emit_token(dt)) { stop = true; break; }
                    }
                    int added = emitted - prev_emitted;
                    if (added > 0) {
                        g_tokens_predicted_total.fetch_add((uint64_t)added, std::memory_order_relaxed);
                        update_atomic_max(g_max_seq_tokens, (uint64_t)(prompt_n + emitted));
                    }
                    g_tokens_predicted_us_total.fetch_add(mtp_us, std::memory_order_relaxed);
                    if (stop) break;
                    next_tok = nxt;
                } else {
                    next_tok = g_model.forward(next_tok, temp, top_k, top_p, true);
                }
            }

            auto t_decode_end = std::chrono::steady_clock::now();
            if (g_model.seq_len() >= 16) g_model.save_checkpoint();
            double prompt_ms = (double)prompt_us / 1000.0;
            double decode_ms = std::max(0.01,
                std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count());
            std::string finish_reason = hit_eos ? "stop" : "length";
            std::string timings = build_timings_json(eval_prompt_n, prompt_ms, emitted, decode_ms, cache_n);
            std::string usage = build_usage_json(prompt_n, emitted, cache_n);

            if (is_chat) {
                std::string fin_ev =
                    "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]}\n\n";
                std::string usage_ev =
                    "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[],\"usage\":" + usage + ",\"timings\":" + timings + "}\n\n";
                send_all(c, fin_ev);
                send_all(c, usage_ev);
            } else if (!is_legacy_completion) {
                std::string fin_ev =
                    "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" + finish_reason +
                    "\"}],\"usage\":" + usage + ",\"timings\":" + timings + "}\n\n";
                send_all(c, fin_ev);
            }
            send_all(c, "data: [DONE]\n\n");
        } else {
            std::string generated_reasoning;
            std::string generated_content;
            int emitted = 0;
            bool hit_eos = false;
            auto t_decode_start = std::chrono::steady_clock::now();
            auto t_last = t_decode_start;

            auto collect_token = [&](int tok) -> bool {
                if (is_stop_token(tok)) {
                    hit_eos = true;
                    return false;
                }
                auto [r_piece, c_piece] = router.route(tok);
                generated_reasoning += r_piece;
                generated_content += c_piece;
                emitted++;
                return emitted < target_max_tokens;
            };

            while (emitted < target_max_tokens && g_model.seq_len() < g_ctx_len - 1) {
                int before_emitted = emitted;
                bool cont = collect_token(next_tok);
                auto t_now = std::chrono::steady_clock::now();
                uint64_t step_us = (uint64_t)std::max<int64_t>(
                    0, std::chrono::duration_cast<std::chrono::microseconds>(t_now - t_last).count());
                t_last = t_now;

                if (emitted > before_emitted) {
                    g_tokens_predicted_total.fetch_add((uint64_t)(emitted - before_emitted), std::memory_order_relaxed);
                    update_atomic_max(g_max_seq_tokens, (uint64_t)(prompt_n + emitted));
                }
                g_tokens_predicted_us_total.fetch_add(step_us, std::memory_order_relaxed);
                if (!cont) break;

                if (use_mtp) {
                    std::vector<int> acc;
                    MtpStats st{};
                    int nxt = (temp <= 0.0f)
                        ? g_model.step_mtp(next_tok, g_mtp_k, acc, &st, true)
                        : g_model.step_mtp_sampled(next_tok, g_mtp_k, temp, top_k, top_p, acc, &st, true);
                    auto t_step = std::chrono::steady_clock::now();
                    uint64_t mtp_us = (uint64_t)std::max<int64_t>(
                        0, std::chrono::duration_cast<std::chrono::microseconds>(t_step - t_last).count());
                    t_last = t_step;

                    if (st.drafted > 0) g_spec_draft_tokens_total.fetch_add((uint64_t)st.drafted, std::memory_order_relaxed);
                    if (st.accepted > 0) {
                        g_spec_accepted_tokens_total.fetch_add((uint64_t)st.accepted, std::memory_order_relaxed);
                        for (int p = 0; p < (int)st.accepted && p < 4; p++) {
                            g_spec_accepted_per_pos[p].fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (st.rounds > 0) g_spec_drafts_total.fetch_add((uint64_t)st.rounds, std::memory_order_relaxed);

                    bool stop = false;
                    int prev_emitted = emitted;
                    for (int dt : acc) {
                        if (!collect_token(dt)) { stop = true; break; }
                    }
                    int added = emitted - prev_emitted;
                    if (added > 0) {
                        g_tokens_predicted_total.fetch_add((uint64_t)added, std::memory_order_relaxed);
                        update_atomic_max(g_max_seq_tokens, (uint64_t)(prompt_n + emitted));
                    }
                    g_tokens_predicted_us_total.fetch_add(mtp_us, std::memory_order_relaxed);
                    if (stop) break;
                    next_tok = nxt;
                } else {
                    next_tok = g_model.forward(next_tok, temp, top_k, top_p, true);
                }
            }

            auto t_decode_end = std::chrono::steady_clock::now();
            if (g_model.seq_len() >= 16) g_model.save_checkpoint();
            double prompt_ms = (double)prompt_us / 1000.0;
            double decode_ms = std::max(0.01,
                std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count());
            std::string finish_reason = hit_eos ? "stop" : "length";
            std::string timings = build_timings_json(eval_prompt_n, prompt_ms, emitted, decode_ms, cache_n);
            std::string usage = build_usage_json(prompt_n, emitted, cache_n);

            std::string resp;
            if (is_chat) {
                std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(generated_content) + "\"";
                if (!generated_reasoning.empty()) {
                    msg_json += ",\"reasoning_content\":\"" + json_escape(generated_reasoning) + "\"";
                }
                msg_json += "}";
                resp =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                    ",\"finish_reason\":\"" + finish_reason + "\"}],\"usage\":" + usage +
                    ",\"timings\":" + timings + "}";
            } else {
                resp =
                    "{\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                    std::to_string(created_ts) + ",\"model\":\"" + alias_esc +
                    "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(generated_content) +
                    "\",\"finish_reason\":\"" + finish_reason + "\"}],\"usage\":" + usage +
                    ",\"timings\":" + timings + "}";
            }
            send_json(c, 200, "OK", resp);
        }
    } else {
        send_json(c, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\",\"type\":\"invalid_request_error\"}}");
    }
    closesocket(c);
}

} // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    int port = 8080;
    std::string host = "127.0.0.1";
    std::string gguf = "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf";
    std::string ple = "";
    bool use_ple = true;
    bool alias_set = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if ((a == "-m" || a == "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (a == "--ple" && i + 1 < argc) { ple = argv[++i]; use_ple = true; }
        else if (a == "--no-ple") { ple.clear(); use_ple = false; }
        else if (a == "-c" && i + 1 < argc) g_ctx_len = std::max(512, atoi(argv[++i]));
        else if (a == "--alias" && i + 1 < argc) { g_alias = argv[++i]; alias_set = true; }
        else if (a == "--mtp" && i + 1 < argc) g_mtp_k = std::max(0, std::min(3, atoi(argv[++i])));
        else if (a == "--no-mtp") g_mtp_k = 0;
        else if (a == "--reasoning" && i + 1 < argc) g_reasoning_mode = argv[++i];
    }

    if (!alias_set && !gguf.empty()) {
        std::string stem = std::filesystem::path(gguf).stem().string();
        if (!stem.empty()) g_alias = stem;
    }

    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    if (!g_model.load(gguf, g_ctx_len, ple, use_ple)) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    if (!g_tk.load_from_gguf(g_model.gguf())) {
        fprintf(stderr, "tokenizer load failed\n");
        return 1;
    }

    {
        auto im_ids = g_tk.encode("<|im_end|>");
        if (im_ids.size() == 1) g_im_end_id = im_ids[0];
        auto ts_ids = g_tk.encode("<think>");
        if (ts_ids.size() == 1) g_think_start_id = ts_ids[0];
        auto te_ids = g_tk.encode("</think>");
        if (te_ids.size() == 1) g_think_end_id = te_ids[0];
    }

    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    if (host == "0.0.0.0" || host.empty()) {
        a.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) {
        a.sin_addr.s_addr = INADDR_ANY;
    }
    a.sin_port = htons((u_short)port);
    if (bind(ls, (sockaddr*)&a, sizeof(a)) != 0 || listen(ls, 16) != 0) {
        fprintf(stderr, "failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    printf("qwen4-server listening on http://%s:%d (alias=%s ctx=%d mtp=%d ple=%d)\n",
           host.c_str(), port, g_alias.c_str(), g_ctx_len,
           g_model.mtp_enabled() ? g_mtp_k : 0, g_model.ple_enabled() ? 1 : 0);
    while (true) {
        SOCKET c = accept(ls, nullptr, nullptr);
        if (c != INVALID_SOCKET) std::thread(handle_client, c).detach();
    }
}
