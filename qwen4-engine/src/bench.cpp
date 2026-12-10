#include "model.h"
#include "tokenizer.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string gguf = "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf";
    std::string ple = "";
    std::string prompt = "The meaning of life is";
    int n_tok = 64;
    int ctx_len = 2048;
    float temp = 0.0f;
    int top_k = 20;
    float top_p = 0.95f;
    bool use_ple = true;
    bool use_graph = true;
    bool do_profile = false;
    bool bench_mode = false;
    int mtp_k = 2;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if ((a == "-m" || a == "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple = argv[++i];
        else if (a == "--no-ple") use_ple = false;
        else if (a == "--no-graph") use_graph = false;
        else if (a == "--profile") do_profile = true;
        else if (a == "--bench") bench_mode = true;
        else if (a == "--mtp" && i + 1 < argc) mtp_k = atoi(argv[++i]);
        else if (a == "--no-mtp") mtp_k = 0;
        else if ((a == "-p" || a == "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if ((a == "-n" || a == "--n-predict") && i + 1 < argc) n_tok = atoi(argv[++i]);
        else if ((a == "-c" || a == "--ctx") && i + 1 < argc) ctx_len = atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)atof(argv[++i]);
    }

    auto t_load0 = std::chrono::steady_clock::now();
    Model m;
    if (!m.load(gguf, ctx_len, ple, use_ple)) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }
    Tokenizer tk;
    if (!tk.load_from_gguf(m.gguf())) {
        fprintf(stderr, "tokenizer load_from_gguf failed\n");
        return 1;
    }
    bool use_mtp = (mtp_k > 0 && m.mtp_enabled());
    auto t_load1 = std::chrono::steady_clock::now();
    printf("Loaded in %.2fs (PLE=%s, MTP=%s(K=%d), CUDA Graph=%s)\n",
           std::chrono::duration<double>(t_load1 - t_load0).count(),
           m.ple_enabled() ? "on" : "off",
           use_mtp ? "on" : "off",
           use_mtp ? mtp_k : 0,
           use_graph ? "on" : "off");

    auto ids = tk.encode(prompt);
    printf("Prompt (%zu tokens): %s\n", ids.size(), prompt.c_str());

    if (do_profile) {
        ProfileBreakdown acc{};
        int last = 0;
        for (int id : ids) {
            ProfileBreakdown step{};
            last = m.forward_profile(id, step);
        }
        int prof_steps = 8;
        for (int s = 0; s < prof_steps; s++) {
            ProfileBreakdown step{};
            last = m.forward_profile(last, step);
            acc.cpu_prep_ms  += step.cpu_prep_ms;
            acc.ple_gpu_ms   += step.ple_gpu_ms;
            acc.hc_ms        += step.hc_ms;
            acc.full_attn_ms += step.full_attn_ms;
            acc.gdn_ms       += step.gdn_ms;
            acc.moe_ms       += step.moe_ms;
            acc.lm_head_ms   += step.lm_head_ms;
            acc.sample_ms    += step.sample_ms;
            acc.total_ms     += step.total_ms;
        }
        double d = (double)prof_steps;
        printf("\n=== Profile Breakdown (avg over %d tokens, in-graph GPU) ===\n", prof_steps);
        printf("  cpu_prep+H2D : %6.3f ms (%5.1f%%)\n", acc.cpu_prep_ms / d, 100.0 * acc.cpu_prep_ms / acc.total_ms);
        printf("  ple_gpu      : %6.3f ms (%5.1f%%)\n", acc.ple_gpu_ms / d, 100.0 * acc.ple_gpu_ms / acc.total_ms);
        printf("  hc_mixers    : %6.3f ms (%5.1f%%)\n", acc.hc_ms / d, 100.0 * acc.hc_ms / acc.total_ms);
        printf("  full_attn(10): %6.3f ms (%5.1f%%)\n", acc.full_attn_ms / d, 100.0 * acc.full_attn_ms / acc.total_ms);
        printf("  gdn_lin(30)  : %6.3f ms (%5.1f%%)\n", acc.gdn_ms / d, 100.0 * acc.gdn_ms / acc.total_ms);
        printf("  moe(40)      : %6.3f ms (%5.1f%%)\n", acc.moe_ms / d, 100.0 * acc.moe_ms / acc.total_ms);
        printf("  lm_head      : %6.3f ms (%5.1f%%)\n", acc.lm_head_ms / d, 100.0 * acc.lm_head_ms / acc.total_ms);
        printf("  sample       : %6.3f ms (%5.1f%%)\n", acc.sample_ms / d, 100.0 * acc.sample_ms / acc.total_ms);
        printf("  TOTAL        : %6.3f ms (%.2f tok/s in-graph GPU)\n\n", acc.total_ms / d, 1000.0 / (acc.total_ms / d));
        m.reset();
    }

    // Prefill (batched B=4 skipping LM head + sampler on non-final tokens)
    int reused = 0;
    auto t_pf0 = std::chrono::steady_clock::now();
    int next_tok = m.prefill_and_sample(ids, temp, top_k, top_p, use_graph, use_mtp, &reused);
    auto t_pf1 = std::chrono::steady_clock::now();
    double pf_sec = std::chrono::duration<double>(t_pf1 - t_pf0).count();
    printf("Prefill: %zu tokens (%d cached) in %.3fs (%.2f tok/s)\n", ids.size(), reused, pf_sec, ids.size() / pf_sec);

    MtpStats mtp_stats{};
    if (bench_mode) {
        // Warmup >= 8 tokens (also captures CUDA Graphs), then time >= n_tok verified tokens
        if (use_mtp) {
            int warm = 0;
            while (warm < 8) {
                std::vector<int> acc;
                next_tok = (temp <= 0.0f)
                    ? m.step_mtp(next_tok, mtp_k, acc, nullptr, use_graph)
                    : m.step_mtp_sampled(next_tok, mtp_k, temp, top_k, top_p, acc, nullptr, use_graph);
                warm += 1 + (int)acc.size();
            }
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> out;
            out.reserve((size_t)n_tok + 8);
            out.push_back(next_tok);
            while ((int)out.size() < n_tok + 1) {
                std::vector<int> acc;
                next_tok = (temp <= 0.0f)
                    ? m.step_mtp(next_tok, mtp_k, acc, &mtp_stats, use_graph)
                    : m.step_mtp_sampled(next_tok, mtp_k, temp, top_k, top_p, acc, &mtp_stats, use_graph);
                for (int dt : acc) out.push_back(dt);
                out.push_back(next_tok);
            }
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            int gen = (int)mtp_stats.emitted;
            out.resize((size_t)n_tok);
            printf("Bench: %d tokens in %.4fs = %.2f tok/s (%.2f ms/tok)\n",
                   gen, sec, gen / sec, (sec * 1000.0) / gen);
            printf("MTP: accepted %lld/%lld (%.1f%%), avg %.2f tok/round (%lld rounds)\n",
                   (long long)mtp_stats.accepted, (long long)mtp_stats.drafted,
                   mtp_stats.drafted ? 100.0 * mtp_stats.accepted / mtp_stats.drafted : 0.0,
                   mtp_stats.rounds ? (double)mtp_stats.emitted / mtp_stats.rounds : 0.0,
                   (long long)mtp_stats.rounds);
            printf("Output: %s\n", tk.decode(out, true).c_str());
        } else {
            for (int i = 0; i < 8; i++) next_tok = m.forward(next_tok, temp, top_k, top_p, use_graph);
            auto t0 = std::chrono::steady_clock::now();
            std::vector<int> out;
            out.reserve(n_tok);
            for (int i = 0; i < n_tok; i++) {
                out.push_back(next_tok);
                next_tok = m.forward(next_tok, temp, top_k, top_p, use_graph);
            }
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            printf("Bench: %d tokens in %.4fs = %.2f tok/s (%.2f ms/tok)\n",
                   n_tok, sec, n_tok / sec, (sec * 1000.0) / n_tok);
            printf("Output: %s\n", tk.decode(out, true).c_str());
        }
    } else {
        std::vector<int> out;
        out.reserve(n_tok);
        auto t0 = std::chrono::steady_clock::now();
        printf("--- Generation ---\n%s", prompt.c_str());
        fflush(stdout);
        while ((int)out.size() < n_tok) {
            if (tk.is_eos(next_tok)) break;
            out.push_back(next_tok);
            std::string piece = tk.decode_token(next_tok, false);
            fwrite(piece.data(), 1, piece.size(), stdout);
            if ((int)out.size() >= n_tok) { fflush(stdout); break; }
            if (use_mtp) {
                std::vector<int> acc;
                int nxt = (temp <= 0.0f)
                    ? m.step_mtp(next_tok, mtp_k, acc, &mtp_stats, use_graph)
                    : m.step_mtp_sampled(next_tok, mtp_k, temp, top_k, top_p, acc, &mtp_stats, use_graph);
                bool stopped = false;
                for (int dt : acc) {
                    if (tk.is_eos(dt) || (int)out.size() >= n_tok) { stopped = true; break; }
                    out.push_back(dt);
                    std::string p2 = tk.decode_token(dt, false);
                    fwrite(p2.data(), 1, p2.size(), stdout);
                }
                fflush(stdout);
                if (stopped) break;
                next_tok = nxt;
            } else {
                fflush(stdout);
                next_tok = m.forward(next_tok, temp, top_k, top_p, use_graph);
            }
        }
        cudaDeviceSynchronize();
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("\n------------------\nDecoded %zu tokens in %.4fs = %.2f tok/s (%.2f ms/tok)\n",
               out.size(), sec, out.size() / sec, out.empty() ? 0.0 : (sec * 1000.0) / out.size());
        if (use_mtp && mtp_stats.rounds > 0) {
            printf("MTP: accepted %lld/%lld (%.1f%%), avg %.2f tok/round (%lld rounds)\n",
                   (long long)mtp_stats.accepted, (long long)mtp_stats.drafted,
                   mtp_stats.drafted ? 100.0 * mtp_stats.accepted / mtp_stats.drafted : 0.0,
                   (double)mtp_stats.emitted / mtp_stats.rounds,
                   (long long)mtp_stats.rounds);
        }
    }
    return 0;
}
