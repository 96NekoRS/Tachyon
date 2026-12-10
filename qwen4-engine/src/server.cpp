#include "model.h"
#include "tokenizer.h"
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <thread>
#include <mutex>

#pragma comment(lib, "ws2_32.lib")

static Model g_model;
static Tokenizer g_tk;
static std::mutex g_model_mtx;
static int g_mtp_k = 2;

static std::string json_escape(const std::string& s) {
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

static std::string read_http_request(SOCKET c) {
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

static bool send_all(SOCKET c, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        int sent = send(c, s.data() + off, (int)(s.size() - off), 0);
        if (sent <= 0) return false;
        off += (size_t)sent;
    }
    return true;
}

static std::string extract_json_str(const std::string& body, const std::string& key, const std::string& def) {
    std::string pat = "\"" + key + "\"";
    size_t k = body.find(pat);
    if (k == std::string::npos) return def;
    size_t col = body.find(':', k + pat.size());
    if (col == std::string::npos) return def;
    size_t q1 = body.find('"', col + 1);
    if (q1 == std::string::npos) return def;
    std::string out;
    for (size_t i = q1 + 1; i < body.size(); i++) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            i++;
            switch (body[i]) {
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            default: out += body[i]; break;
            }
        } else if (body[i] == '"') {
            return out;
        } else {
            out += body[i];
        }
    }
    return def;
}

static double extract_json_num(const std::string& body, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t k = body.find(pat);
    if (k == std::string::npos) return def;
    size_t col = body.find(':', k + pat.size());
    if (col == std::string::npos) return def;
    size_t p = col + 1;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    if (p >= body.size() || (!isdigit((unsigned char)body[p]) && body[p] != '-')) return def;
    return strtod(body.c_str() + p, nullptr);
}

static std::string build_chat_prompt(const std::string& body) {
    // Parse OpenAI messages array into Qwen4 <|im_start|>role\ncontent<|im_end|>\n format
    std::string prompt;
    size_t pos = body.find("\"messages\"");
    if (pos == std::string::npos) {
        return extract_json_str(body, "prompt", "Hello");
    }
    size_t arr_start = body.find('[', pos + 10);
    if (arr_start == std::string::npos) {
        return extract_json_str(body, "prompt", "Hello");
    }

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
                    std::string role = extract_json_str(obj, "role", "user");
                    std::string content = extract_json_str(obj, "content", "");
                    prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
                    obj_start = std::string::npos;
                }
            }
        } else if (ch == ']' && brace_depth == 0) {
            break;
        }
    }
    prompt += "<|im_start|>assistant\n<think></think>";
    return prompt;
}

static void handle_client(SOCKET c) {
    std::string req = read_http_request(c);
    size_t sp1 = req.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
    std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
        ? req.substr(sp1 + 1, sp2 - sp1 - 1) : "/";
    size_t hdr_end = req.find("\r\n\r\n");
    std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";

    if (path == "/health" || path == "/v1/models") {
        std::string resp = (path == "/health")
            ? "{\"status\":\"ok\"}"
            : "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\"}]}";
        send_all(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                 std::to_string(resp.size()) + "\r\n\r\n" + resp);
    } else if (path == "/completion" || path == "/v1/chat/completions") {
        bool is_chat = (path == "/v1/chat/completions");
        std::string prompt = is_chat ? build_chat_prompt(body) : extract_json_str(body, "prompt", "Hello");
        int max_tokens = (int)extract_json_num(body, "max_tokens", extract_json_num(body, "n_predict", 256));
        float temp = (float)extract_json_num(body, "temperature", 0.0);
        int top_k = (int)extract_json_num(body, "top_k", 20);
        float top_p = (float)extract_json_num(body, "top_p", 0.95);
        bool stream = body.find("\"stream\":true") != std::string::npos ||
                      body.find("\"stream\": true") != std::string::npos || !is_chat;

        std::lock_guard<std::mutex> lock(g_model_mtx);
        g_model.reset();
        auto ids = g_tk.encode(prompt);
        bool use_mtp = (temp <= 0.0f && g_mtp_k > 0 && g_model.mtp_enabled());
        int next_tok = 0;
        for (int id : ids) next_tok = g_model.forward(id, temp, top_k, top_p, true, use_mtp);

        if (stream) {
            send_all(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            int emitted = 0;
            while (emitted < max_tokens) {
                if (g_tk.is_eos(next_tok)) break;
                std::string piece = g_tk.decode_token(next_tok, true);
                std::string ev = is_chat
                    ? ("data: {\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(piece) + "\"}}]}\n\n")
                    : ("data: {\"content\":\"" + json_escape(piece) + "\"}\n\n");
                if (!send_all(c, ev)) break;
                emitted++;
                if (emitted >= max_tokens) break;
                if (use_mtp) {
                    std::vector<int> acc;
                    int nxt = g_model.step_mtp(next_tok, g_mtp_k, acc, nullptr, true);
                    bool stop = false;
                    for (int dt : acc) {
                        if (g_tk.is_eos(dt) || emitted >= max_tokens) { stop = true; break; }
                        std::string p2 = g_tk.decode_token(dt, true);
                        std::string ev2 = is_chat
                            ? ("data: {\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(p2) + "\"}}]}\n\n")
                            : ("data: {\"content\":\"" + json_escape(p2) + "\"}\n\n");
                        if (!send_all(c, ev2)) { stop = true; break; }
                        emitted++;
                    }
                    if (stop) break;
                    next_tok = nxt;
                } else {
                    next_tok = g_model.forward(next_tok, temp, top_k, top_p, true);
                }
            }
            send_all(c, "data: [DONE]\n\n");
        } else {
            std::string generated;
            int emitted = 0;
            while (emitted < max_tokens) {
                if (g_tk.is_eos(next_tok)) break;
                generated += g_tk.decode_token(next_tok, true);
                emitted++;
                if (emitted >= max_tokens) break;
                if (use_mtp) {
                    std::vector<int> acc;
                    int nxt = g_model.step_mtp(next_tok, g_mtp_k, acc, nullptr, true);
                    bool stop = false;
                    for (int dt : acc) {
                        if (g_tk.is_eos(dt) || emitted >= max_tokens) { stop = true; break; }
                        generated += g_tk.decode_token(dt, true);
                        emitted++;
                    }
                    if (stop) break;
                    next_tok = nxt;
                } else {
                    next_tok = g_model.forward(next_tok, temp, top_k, top_p, true);
                }
            }
            std::string json = "{\"id\":\"chatcmpl-q4\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                               json_escape(generated) + "\"},\"finish_reason\":\"stop\"}]}";
            send_all(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                     std::to_string(json.size()) + "\r\n\r\n" + json);
        }
    } else {
        send_all(c, "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n");
    }
    closesocket(c);
}

int main(int argc, char** argv) {
    int port = 8080;
    std::string gguf = "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf";
    std::string ple = "";
    int ctx_len = 2048;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if ((a == "-m" || a == "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple = argv[++i];
        else if (a == "-c" && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) g_mtp_k = atoi(argv[++i]);
        else if (a == "--no-mtp") g_mtp_k = 0;
    }

    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    if (!g_model.load(gguf, ctx_len, ple, true)) { fprintf(stderr, "model load failed\n"); return 1; }
    if (!g_tk.load_from_gguf(g_model.gguf())) { fprintf(stderr, "tokenizer load failed\n"); return 1; }

    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&yes, sizeof(yes));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = INADDR_ANY;
    a.sin_port = htons((u_short)port);
    if (bind(ls, (sockaddr*)&a, sizeof(a)) != 0 || listen(ls, 16) != 0) {
        fprintf(stderr, "failed to bind port %d\n", port);
        return 1;
    }
    printf("qwen4-server listening on http://127.0.0.1:%d\n", port);
    while (true) {
        SOCKET c = accept(ls, nullptr, nullptr);
        if (c != INVALID_SOCKET) std::thread(handle_client, c).detach();
    }
}
