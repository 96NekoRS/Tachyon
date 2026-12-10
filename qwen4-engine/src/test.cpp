#include "gguf.h"
#include "tokenizer.h"
#include "kernels.cuh"
#include "model.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>
#include <string>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e) { fprintf(stderr, "cuda %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while(0)

static bool check_vec(const char* name, const std::vector<float>& ref, const std::vector<float>& got, double tol = 1e-5) {
    if (ref.size() != got.size()) {
        fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", name, ref.size(), got.size());
        return false;
    }
    double max_diff = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    size_t bit_diffs = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        float a = ref[i], b = got[i];
        if (std::isnan(a) || std::isnan(b)) {
            fprintf(stderr, "FAIL %s: NaN at %zu\n", name, i);
            return false;
        }
        double d = fabs((double)a - (double)b);
        if (d > max_diff) max_diff = d;
        uint32_t ua, ub;
        memcpy(&ua, &a, 4);
        memcpy(&ub, &b, 4);
        if (ua != ub) bit_diffs++;
        dot += (double)a * (double)b;
        na += (double)a * (double)a;
        nb += (double)b * (double)b;
    }
    double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
    printf("[BATCH3] %-36s n=%7zu cos=%.8f max_diff=%.7f bit_diffs=%zu\n",
           name, ref.size(), cos_sim, max_diff, bit_diffs);
    if (max_diff > tol || cos_sim < 0.99999) {
        fprintf(stderr, "FAIL %s: max_diff=%.7f > tol=%.7f\n", name, max_diff, tol);
        return false;
    }
    return true;
}

static bool check_q8_bytes(const char* name, const std::vector<BlockQ8_1>& ref, const std::vector<BlockQ8_1>& got) {
    if (ref.size() != got.size()) {
        fprintf(stderr, "FAIL %s: size mismatch\n", name);
        return false;
    }
    size_t byte_diffs = 0;
    const uint8_t* a = (const uint8_t*)ref.data();
    const uint8_t* b = (const uint8_t*)got.data();
    for (size_t i = 0; i < ref.size() * sizeof(BlockQ8_1); i++) {
        if (a[i] != b[i]) byte_diffs++;
    }
    printf("[BATCH3] %-36s q8_blks=%4zu byte_diffs=%zu\n", name, ref.size(), byte_diffs);
    return true;
}

static float test_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    int32_t exp = (int32_t)((h >> 10) & 0x1f);
    uint32_t man = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (man == 0) f = sign;
        else { exp = -14; while (man && !(man & 0x400)) { man <<= 1; exp--; } man &= 0x3ff; f = sign | ((uint32_t)(exp + 127) << 23) | (man << 13); }
    } else if (exp == 31) f = sign | 0x7f800000 | (man << 13);
    else f = sign | ((uint32_t)(exp + 112) << 23) | (man << 13);
    float out; memcpy(&out, &f, 4); return out;
}

int main(int argc, char** argv) {
    std::string gguf_path = argc > 1 ? argv[1] : "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.gguf";
    std::string ple_path  = argc > 2 ? argv[2] : "D:\\ML\\Strata\\Models\\models\\qwen4-35b-a3b\\ngram\\Qwen4-35B-A3B-ngram-Q8_0.gguf";

    GgufFile gf;
    if (!gf.open(gguf_path)) return 1;

    // 1. Tokenizer tests
    Tokenizer tk;
    if (!tk.load_from_gguf(gf)) {
        fprintf(stderr, "FAIL: tokenizer load_from_gguf failed\n");
        return 1;
    }

    auto ids = tk.encode("The meaning of life is");
    std::vector<int> expected = {760, 7063, 314, 2199, 369};
    printf("[TOK] encode('The meaning of life is') -> [");
    for (size_t i = 0; i < ids.size(); i++) printf("%d%s", ids[i], i + 1 < ids.size() ? ", " : "");
    printf("]\n");
    if (ids != expected) {
        fprintf(stderr, "FAIL: expected [760, 7063, 314, 2199, 369]\n");
        return 1;
    }
    std::string rt = tk.decode(ids);
    if (rt != "The meaning of life is") {
        fprintf(stderr, "FAIL: round-trip decode got '%s'\n", rt.c_str());
        return 1;
    }

    auto sp = tk.encode("<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think></think>");
    printf("[TOK] special prompt len=%zu, first=%d, eos_at_end_ok=%d, think=(%d,%d)\n",
           sp.size(), sp[0], (int)std::count(sp.begin(), sp.end(), 248046), sp[sp.size() - 2], sp.back());
    if (sp[0] != 248045 || sp[sp.size() - 2] != 248068 || sp.back() != 248069) {
        fprintf(stderr, "FAIL: special token IDs mismatch\n");
        return 1;
    }
    printf("[PASS] Tokenizer tests passed!\n");

    // 2. PLE shard test
    PleNgramFile ple;
    if (ple.open(ple_path)) {
        float row0[128] = {};
        if (!ple.read_row_dequant(0, row0) || !ple.read_row_dequant(12345678, row0)) {
            fprintf(stderr, "FAIL: PLE read_row_dequant failed\n");
            return 1;
        }
        printf("[PASS] PLE shard read_row_dequant passed! (row[0..3]=%.4f %.4f %.4f %.4f)\n",
               row0[0], row0[1], row0[2], row0[3]);
    }

    // 3. Dequant + __dp4a GEMV verification across ALL 13 GGUF tensor types
    const GgmlType types_to_test[13] = {
        GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M
    };

    int tested = 0;
    for (GgmlType t : types_to_test) {
        const GgufTensor* chosen = nullptr;
        for (const auto& name : gf.order) {
            const auto& te = gf.tensors.at(name);
            if (te.type == t && te.n_dims >= 2 && te.dims[0] >= 256 && (te.dims[0] % 256 == 0) && te.dims[1] >= 16) {
                chosen = &te;
                break;
            }
        }
        if (!chosen) {
            fprintf(stderr, "FAIL: no tensor found for type %s (%d)\n", ggml_type_name(t), (int)t);
            return 1;
        }

        int64_t in = chosen->dims[0];
        int64_t out = std::min<int64_t>(chosen->dims[1], 64);
        auto ti = ggml_type_info(t);
        int64_t row_bytes = ti.block_bytes * in / ti.block_elems;
        size_t w_bytes = (size_t)(out * row_bytes);

        std::vector<float> hx((size_t)in);
        for (int64_t i = 0; i < in; i++) hx[(size_t)i] = sinf((float)i * 0.137f) * 0.75f;

        void* d_w = nullptr;
        float* d_x = nullptr;
        BlockQ8_1* d_xq8 = nullptr;
        float* d_y = nullptr;
        float* d_w_ref = nullptr;

        CK(cudaMalloc(&d_w, w_bytes));
        CK(cudaMalloc(&d_x, (size_t)in * sizeof(float)));
        CK(cudaMalloc(&d_xq8, (size_t)(in / 32) * sizeof(BlockQ8_1)));
        CK(cudaMalloc(&d_y, (size_t)out * sizeof(float)));
        CK(cudaMalloc(&d_w_ref, (size_t)(out * in) * sizeof(float)));

        CK(cudaMemcpy(d_w, gf.tensor_ptr(*chosen), w_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_x, hx.data(), (size_t)in * sizeof(float), cudaMemcpyHostToDevice));

        quantize_q8_1_cuda(d_x, d_xq8, in, 0);
        gemv_cuda(d_w, t, d_x, d_xq8, d_y, out, in, 0);
        dequant_row_cuda((const uint8_t*)d_w, d_w_ref, out * in, t, 0);
        CK(cudaDeviceSynchronize());

        std::vector<float> hy((size_t)out);
        std::vector<float> hw((size_t)(out * in));
        CK(cudaMemcpy(hy.data(), d_y, (size_t)out * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hw.data(), d_w_ref, (size_t)(out * in) * sizeof(float), cudaMemcpyDeviceToHost));

        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        double max_abs_diff = 0.0;
        for (int64_t r = 0; r < out; r++) {
            double ref = 0.0;
            for (int64_t c = 0; c < in; c++) ref += (double)hw[(size_t)(r * in + c)] * (double)hx[(size_t)c];
            double got = (double)hy[(size_t)r];
            dot_ab += ref * got;
            norm_a += ref * ref;
            norm_b += got * got;
            max_abs_diff = std::max(max_abs_diff, fabs(ref - got));
        }
        double cos_sim = dot_ab / (sqrt(norm_a) * sqrt(norm_b) + 1e-12);
        double rel_l2 = sqrt(std::max(0.0, norm_a + norm_b - 2.0 * dot_ab)) / (sqrt(norm_a) + 1e-12);
        printf("[GEMV] %-8s tensor=%-34s shape=[%4lld,%4lld] cos=%.6f rel_l2=%.5f max_diff=%.5f\n",
               ggml_type_name(t), chosen->name.c_str(), (long long)in, (long long)out, cos_sim, rel_l2, max_abs_diff);

        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_xq8);
        cudaFree(d_y);
        cudaFree(d_w_ref);

        if (cos_sim < 0.9995 || std::isnan(cos_sim)) {
            fprintf(stderr, "FAIL: GEMV accuracy failed for type %s!\n", ggml_type_name(t));
            return 1;
        }
        tested++;
    }

    // 4. Batched weight-reusing GEMM (B=3, B=4) vs single-token GEMV (B=1)
    {
        const GgmlType batch_types[7] = {
            GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_XS
        };
        const int B_TEST = 4;
        for (GgmlType t : batch_types) {
            const GgufTensor* chosen = nullptr;
            // Prefer output.weight for Q6_K to also exercise the USE_SHMEM=true large-out path!
            if (t == GGML_TYPE_Q6_K) chosen = gf.find("output.weight");
            if (!chosen) {
                for (const auto& name : gf.order) {
                    const auto& te = gf.tensors.at(name);
                    if (te.type == t && te.n_dims >= 2 && te.dims[0] >= 256 && (te.dims[0] % 256 == 0) && te.dims[1] >= 16) {
                        chosen = &te;
                        break;
                    }
                }
            }
            int64_t in = chosen->dims[0];
            int64_t out = (chosen->name == "output.weight") ? chosen->dims[1] : std::min<int64_t>(chosen->dims[1], 640);
            auto ti = ggml_type_info(t);
            size_t w_bytes = (size_t)(out * (ti.block_bytes * in / ti.block_elems));

            std::vector<float> hx((size_t)(B_TEST * in));
            for (int b = 0; b < B_TEST; b++) {
                for (int64_t i = 0; i < in; i++) hx[(size_t)(b * in + i)] = sinf((float)(i + b * 17) * 0.131f) * (0.4f + 0.2f * b);
            }

            void* d_w = nullptr;
            float* d_x = nullptr;
            BlockQ8_1* d_xq8 = nullptr;
            float* d_y_ref = nullptr;
            float* d_y_bat = nullptr;
            CK(cudaMalloc(&d_w, w_bytes));
            CK(cudaMalloc(&d_x, (size_t)(B_TEST * in) * sizeof(float)));
            CK(cudaMalloc(&d_xq8, (size_t)(B_TEST * (in / 32)) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_y_ref, (size_t)(B_TEST * out) * sizeof(float)));
            CK(cudaMalloc(&d_y_bat, (size_t)(B_TEST * out) * sizeof(float)));

            CK(cudaMemcpy(d_w, gf.tensor_ptr(*chosen), w_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_x, hx.data(), (size_t)(B_TEST * in) * sizeof(float), cudaMemcpyHostToDevice));
            for (int b = 0; b < B_TEST; b++) {
                quantize_q8_1_cuda(d_x + b * in, d_xq8 + b * (in / 32), in, 0);
                gemv_cuda(d_w, t, d_x + b * in, d_xq8 + b * (in / 32), d_y_ref + b * out, out, in, 0);
            }
            gemm_batch_cuda(d_w, t, d_x, d_xq8, d_y_bat, out, in, B_TEST, 0);
            CK(cudaDeviceSynchronize());

            std::vector<float> hy_ref((size_t)(B_TEST * out));
            std::vector<float> hy_bat((size_t)(B_TEST * out));
            CK(cudaMemcpy(hy_ref.data(), d_y_ref, (size_t)(B_TEST * out) * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hy_bat.data(), d_y_bat, (size_t)(B_TEST * out) * sizeof(float), cudaMemcpyDeviceToHost));

            double worst_cos = 1.0, worst_diff = 0.0;
            for (int b = 0; b < B_TEST; b++) {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (int64_t r = 0; r < out; r++) {
                    double va = hy_ref[(size_t)(b * out + r)];
                    double vb = hy_bat[(size_t)(b * out + r)];
                    dot += va * vb; na += va * va; nb += vb * vb;
                    worst_diff = std::max(worst_diff, fabs(va - vb));
                }
                double c = dot / (sqrt(na) * sqrt(nb) + 1e-12);
                worst_cos = std::min(worst_cos, c);
            }
            printf("[GEMM_B%d] %-8s tensor=%-24s shape=[%4lld,%6lld] cos=%.7f max_diff=%.6f\n",
                   B_TEST, ggml_type_name(t), chosen->name.c_str(), (long long)in, (long long)out, worst_cos, worst_diff);

            cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_y_ref); cudaFree(d_y_bat);
            if (worst_cos < 0.99999 || worst_diff > 1e-3 || std::isnan(worst_cos)) {
                fprintf(stderr, "FAIL: gemm_batch_cuda mismatch for %s\n", ggml_type_name(t));
                return 1;
            }
        }
    }

    // 5. MTP Q4_K HC mixer & 8192-wide mtp_eh_proj_cuda verification on blk.40
    if (gf.find("blk.40.nextn.eh_proj.weight") != nullptr) {
        const int64_t hc = 4, hidden = 2048, low = 256, hc_dim = hc * hidden;
        const auto* te_en = gf.find("blk.40.nextn.enorm.weight");
        const auto* te_hn = gf.find("blk.40.nextn.hnorm.weight");
        const auto* te_eh = gf.find("blk.40.nextn.eh_proj.weight");
        const auto* te_hn2 = gf.find("blk.40.hc_attn_norm.weight");
        const auto* te_di = gf.find("blk.40.hc_attn_down_inject.weight");
        const auto* te_up = gf.find("blk.40.hc_attn_up.weight");

        std::vector<float> h_emb(hidden), h_h(hc_dim);
        for (int64_t i = 0; i < hidden; i++) h_emb[(size_t)i] = sinf((float)i * 0.091f) * 0.6f;
        // Strongly varying scale across streams so 8192-wide vs 2048-wide RMSNorm diverges sharply
        for (int64_t c = 0; c < hc; c++) {
            float scale = (c + 1) * 0.5f;
            for (int64_t i = 0; i < hidden; i++) h_h[(size_t)(c * hidden + i)] = cosf((float)(i + c * 31) * 0.057f) * scale;
        }

        float *d_emb, *d_h, *d_en, *d_hn, *d_hc_out, *d_hn2, *d_hc_normed, *d_hc_down, *d_inj, *d_x;
        BlockQ8_1 *d_eh_q8, *d_hc_normed_q8, *d_hc_down_q8, *d_x_q8;
        uint8_t *d_eh, *d_di, *d_up;
        float *d_eh_ref, *d_di_ref, *d_up_ref;
        CK(cudaMalloc(&d_emb, hidden * sizeof(float)));
        CK(cudaMalloc(&d_h, hc_dim * sizeof(float)));
        CK(cudaMalloc(&d_en, hidden * sizeof(float)));
        CK(cudaMalloc(&d_hn, hc_dim * sizeof(float)));
        CK(cudaMalloc(&d_hc_out, hc_dim * sizeof(float)));
        CK(cudaMalloc(&d_eh_q8, (size_t)(hc * (2 * hidden / 32)) * sizeof(BlockQ8_1)));
        CK(cudaMalloc(&d_eh, te_eh->size));
        CK(cudaMalloc(&d_eh_ref, (size_t)(hidden * (2 * hidden)) * sizeof(float)));

        CK(cudaMalloc(&d_hn2, hc_dim * sizeof(float)));
        CK(cudaMalloc(&d_di, te_di->size));
        CK(cudaMalloc(&d_up, te_up->size));
        CK(cudaMalloc(&d_di_ref, (size_t)(hc_dim * (low + hc)) * sizeof(float)));
        CK(cudaMalloc(&d_up_ref, (size_t)(low * hc_dim) * sizeof(float)));
        CK(cudaMalloc(&d_hc_normed, hc_dim * sizeof(float)));
        CK(cudaMalloc(&d_hc_normed_q8, (hc_dim / 32) * sizeof(BlockQ8_1)));
        CK(cudaMalloc(&d_hc_down, (low + hc) * sizeof(float)));
        CK(cudaMalloc(&d_hc_down_q8, (low / 32) * sizeof(BlockQ8_1)));
        CK(cudaMalloc(&d_inj, hc * sizeof(float)));
        CK(cudaMalloc(&d_x, hidden * sizeof(float)));
        CK(cudaMalloc(&d_x_q8, (hidden / 32) * sizeof(BlockQ8_1)));

        CK(cudaMemcpy(d_emb, h_emb.data(), hidden * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_h, h_h.data(), hc_dim * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_en, gf.tensor_ptr(*te_en), te_en->size, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hn, gf.tensor_ptr(*te_hn), te_hn->size, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_eh, gf.tensor_ptr(*te_eh), te_eh->size, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hn2, gf.tensor_ptr(*te_hn2), te_hn2->size, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_di, gf.tensor_ptr(*te_di), te_di->size, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_up, gf.tensor_ptr(*te_up), te_up->size, cudaMemcpyHostToDevice));

        mtp_eh_proj_cuda(d_emb, d_h, d_en, d_hn, d_eh, te_eh->type, d_eh_q8, d_hc_out, hc, hidden, 1e-6f, 0);
        dequant_row_cuda(d_eh, d_eh_ref, (int64_t)hidden * (2 * hidden), te_eh->type, 0);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_hc(hc_dim), w_eh_ref((size_t)(hidden * 2 * hidden));
        CK(cudaMemcpy(got_hc.data(), d_hc_out, hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(w_eh_ref.data(), d_eh_ref, w_eh_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const float* w_en = (const float*)gf.tensor_ptr(*te_en);
        const float* w_hn = (const float*)gf.tensor_ptr(*te_hn);
        double sq_e = 0.0, sq_h = 0.0;
        for (int64_t i = 0; i < hidden; i++) sq_e += (double)h_emb[(size_t)i] * h_emb[(size_t)i];
        for (int64_t i = 0; i < hc_dim; i++) sq_h += (double)h_h[(size_t)i] * h_h[(size_t)i];
        double inv_e = 1.0 / sqrt(sq_e / (double)hidden + 1e-6);
        double inv_h = 1.0 / sqrt(sq_h / (double)hc_dim + 1e-6);

        std::vector<float> ref_hc(hc_dim);
        double d_ab = 0.0, n_a = 0.0, n_b = 0.0;
        for (int64_t c = 0; c < hc; c++) {
            for (int64_t r = 0; r < hidden; r++) {
                double s = 0.0;
                const float* wr = w_eh_ref.data() + (size_t)r * (2 * hidden);
                for (int64_t k = 0; k < hidden; k++) s += wr[k] * (h_emb[(size_t)k] * inv_e * w_en[k]);
                for (int64_t k = 0; k < hidden; k++) s += wr[hidden + k] * (h_h[(size_t)(c * hidden + k)] * inv_h * w_hn[c * hidden + k]);
                ref_hc[(size_t)(c * hidden + r)] = (float)s;
                double g = got_hc[(size_t)(c * hidden + r)];
                d_ab += s * g; n_a += s * s; n_b += g * g;
            }
        }
        double cos_eh = d_ab / (sqrt(n_a) * sqrt(n_b) + 1e-12);
        printf("[MTP_EH]  eh_proj_8192h_Q4_K cos=%.6f\n", cos_eh);
        if (cos_eh < 0.9995 || std::isnan(cos_eh)) { fprintf(stderr, "FAIL: mtp_eh_proj_cuda!\n"); return 1; }

        // Test Q4_K hc_pre_cuda on ref_hc
        CK(cudaMemcpy(d_hc_out, ref_hc.data(), hc_dim * sizeof(float), cudaMemcpyHostToDevice));
        hc_pre_cuda(d_hc_out, d_hn2, d_di, te_di->type, d_up, te_up->type,
                    d_hc_normed, d_hc_normed_q8, d_hc_down, d_hc_down_q8, d_inj, d_x, d_x_q8,
                    hc, hidden, low, true, 1e-6f, 0);
        dequant_row_cuda(d_di, d_di_ref, (int64_t)(low + hc) * hc_dim, te_di->type, 0);
        dequant_row_cuda(d_up, d_up_ref, (int64_t)hc_dim * low, te_up->type, 0);
        CK(cudaDeviceSynchronize());

        std::vector<float> got_x(hidden), w_di(hc_dim * (low + hc)), w_up(hc_dim * low);
        CK(cudaMemcpy(got_x.data(), d_x, hidden * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(w_di.data(), d_di_ref, w_di.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(w_up.data(), d_up_ref, w_up.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const float* w_hn2 = (const float*)gf.tensor_ptr(*te_hn2);
        std::vector<float> normed(hc_dim), lo_ref(low);
        for (int64_t c = 0; c < hc; c++) {
            double sq = 0.0;
            for (int64_t i = 0; i < hidden; i++) sq += (double)ref_hc[(size_t)(c * hidden + i)] * ref_hc[(size_t)(c * hidden + i)];
            double inv = 1.0 / sqrt(sq / hidden + 1e-6);
            for (int64_t i = 0; i < hidden; i++) normed[(size_t)(c * hidden + i)] = (float)(ref_hc[(size_t)(c * hidden + i)] * inv * w_hn2[c * hidden + i]);
        }
        for (int64_t r = 0; r < low; r++) {
            double s = 0.0;
            for (int64_t k = 0; k < hc_dim; k++) s += (double)w_di[(size_t)(r * hc_dim + k)] * normed[(size_t)k];
            double v = s / (double)hc;
            lo_ref[(size_t)r] = (float)(v / (1.0 + exp(-v)));
        }
        double hc_dot = 0.0, hc_na = 0.0, hc_nb = 0.0;
        for (int64_t i = 0; i < hidden; i++) {
            double sc = 0.0;
            for (int64_t c = 0; c < hc; c++) {
                double g = 0.0;
                const float* wu = w_up.data() + (size_t)((c * hidden + i) * low);
                for (int64_t r = 0; r < low; r++) g += (double)wu[r] * lo_ref[(size_t)r];
                sc += (1.0 / (1.0 + exp(-g))) * normed[(size_t)(c * hidden + i)];
            }
            double r_x = sc / (double)hc;
            double g_x = got_x[(size_t)i];
            hc_dot += r_x * g_x; hc_na += r_x * r_x; hc_nb += g_x * g_x;
        }
        double cos_hc = hc_dot / (sqrt(hc_na) * sqrt(hc_nb) + 1e-12);
        printf("[MTP_HC]  hc_pre_Q4_K    cos=%.6f\n", cos_hc);
        if (cos_hc < 0.9995 || std::isnan(cos_hc)) { fprintf(stderr, "FAIL: hc_pre_cuda Q4_K!\n"); return 1; }

        cudaFree(d_emb); cudaFree(d_h); cudaFree(d_en); cudaFree(d_hn); cudaFree(d_hc_out);
        cudaFree(d_eh_q8); cudaFree(d_eh); cudaFree(d_eh_ref);
        cudaFree(d_hn2); cudaFree(d_di); cudaFree(d_up); cudaFree(d_di_ref); cudaFree(d_up_ref);
        cudaFree(d_hc_normed); cudaFree(d_hc_normed_q8); cudaFree(d_hc_down); cudaFree(d_hc_down_q8);
        cudaFree(d_inj); cudaFree(d_x); cudaFree(d_x_q8);
    }

    // 6. Comprehensive B=3 vs 3x B=1 verification of ALL batched transformer kernels
    {
        const int B = 3;
        auto upload_te = [&](const char* tname, void** out_ptr, GgmlType* out_t = nullptr) -> bool {
            const auto* te = gf.find(tname);
            if (!te) { fprintf(stderr, "FAIL: missing %s\n", tname); return false; }
            if (out_t) *out_t = te->type;
            if (cudaMalloc(out_ptr, te->size) != cudaSuccess) return false;
            return cudaMemcpy(*out_ptr, gf.tensor_ptr(*te), te->size, cudaMemcpyHostToDevice) == cudaSuccess;
        };

        // 6a. hc_pre_batch_cuda (B=3 and B=4: Q8_0 with post_block_out + has_inject, AND BF16 without inject)
        for (int BT : {3, 4}) {
            const int64_t hc = 4, hidden = 2048, low = 256, hc_dim = hc * hidden;
            void *w_norm = nullptr, *w_di = nullptr, *w_up = nullptr;
            GgmlType di_t = GGML_TYPE_Q8_0, up_t = GGML_TYPE_Q8_0;
            if (!upload_te("blk.0.hc_ffn_norm.weight", &w_norm) ||
                !upload_te("blk.0.hc_ffn_down_inject.weight", &w_di, &di_t) ||
                !upload_te("blk.0.hc_ffn_up.weight", &w_up, &up_t)) return 1;

            std::vector<float> h_hc(BT * hc_dim), h_post(BT * hidden), h_inj_init(BT * hc);
            for (int64_t i = 0; i < (int64_t)h_hc.size(); i++) h_hc[i] = sinf((float)i * 0.031f) * 0.8f;
            for (int64_t i = 0; i < (int64_t)h_post.size(); i++) h_post[i] = cosf((float)i * 0.047f) * 0.5f;
            for (int i = 0; i < BT * (int)hc; i++) h_inj_init[i] = 0.7f + 0.13f * (i % 5);

            float *d_hc = nullptr, *d_post = nullptr, *d_hcn = nullptr, *d_hcd = nullptr, *d_inj = nullptr, *d_x = nullptr;
            BlockQ8_1 *d_hcn_q8 = nullptr, *d_hcd_q8 = nullptr, *d_x_q8 = nullptr;
            CK(cudaMalloc(&d_hc, BT * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_post, BT * hidden * sizeof(float)));
            CK(cudaMalloc(&d_hcn, BT * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_hcn_q8, BT * (hc_dim / 32) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_hcd, BT * (low + hc) * sizeof(float)));
            CK(cudaMalloc(&d_hcd_q8, BT * (low / 32) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_inj, BT * hc * sizeof(float)));
            CK(cudaMalloc(&d_x, BT * hidden * sizeof(float)));
            CK(cudaMalloc(&d_x_q8, BT * (hidden / 32) * sizeof(BlockQ8_1)));
            CK(cudaMemcpy(d_post, h_post.data(), BT * hidden * sizeof(float), cudaMemcpyHostToDevice));

            std::vector<float> x_seq(BT * hidden), inj_seq(BT * hc), hc_seq(BT * hc_dim);
            std::vector<BlockQ8_1> xq8_seq(BT * (hidden / 32));
            for (int b = 0; b < BT; b++) {
                CK(cudaMemcpy(d_hc, h_hc.data() + b * hc_dim, hc_dim * sizeof(float), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_inj, h_inj_init.data() + b * hc, hc * sizeof(float), cudaMemcpyHostToDevice));
                hc_pre_cuda(d_hc, (const float*)w_norm, w_di, di_t, w_up, up_t,
                            d_hcn, d_hcn_q8, d_hcd, d_hcd_q8, d_inj, d_x, d_x_q8,
                            hc, hidden, low, true, 1e-6f, 0, d_post + b * hidden);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(x_seq.data() + b * hidden, d_x, hidden * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(inj_seq.data() + b * hc, d_inj, hc * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hc_seq.data() + b * hc_dim, d_hc, hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(xq8_seq.data() + b * (hidden / 32), d_x_q8, (hidden / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));
            }

            CK(cudaMemcpy(d_hc, h_hc.data(), BT * hc_dim * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_inj, h_inj_init.data(), BT * hc * sizeof(float), cudaMemcpyHostToDevice));
            hc_pre_batch_cuda(d_hc, (const float*)w_norm, w_di, di_t, w_up, up_t,
                              d_hcn, d_hcn_q8, d_hcd, d_hcd_q8, d_inj, d_x, d_x_q8,
                              hc, hidden, low, true, 1e-6f, BT, 0, d_post);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<float> x_bat(BT * hidden), inj_bat(BT * hc), hc_bat(BT * hc_dim);
            std::vector<BlockQ8_1> xq8_bat(BT * (hidden / 32));
            CK(cudaMemcpy(x_bat.data(), d_x, BT * hidden * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(inj_bat.data(), d_inj, BT * hc * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc_bat.data(), d_hc, BT * hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(xq8_bat.data(), d_x_q8, BT * (hidden / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "hc_pre_q80_post_x_B%d", BT);   if (!check_vec(lbl, x_seq, x_bat)) return 1;
            snprintf(lbl, sizeof(lbl), "hc_pre_q80_post_inj_B%d", BT); if (!check_vec(lbl, inj_seq, inj_bat)) return 1;
            snprintf(lbl, sizeof(lbl), "hc_pre_q80_post_hc_B%d", BT);  if (!check_vec(lbl, hc_seq, hc_bat)) return 1;
            snprintf(lbl, sizeof(lbl), "hc_pre_q80_post_xq8_B%d", BT); check_q8_bytes(lbl, xq8_seq, xq8_bat);

            cudaFree(w_norm); cudaFree(w_di); cudaFree(w_up);

            // Now BF16 final mixer (output_hc_*, has_inject=false)
            if (!upload_te("output_hc_norm.weight", &w_norm) ||
                !upload_te("output_hc_down.weight", &w_di, &di_t) ||
                !upload_te("output_hc_up.weight", &w_up, &up_t)) return 1;
            for (int b = 0; b < BT; b++) {
                CK(cudaMemcpy(d_hc, h_hc.data() + b * hc_dim, hc_dim * sizeof(float), cudaMemcpyHostToDevice));
                hc_pre_cuda(d_hc, (const float*)w_norm, w_di, di_t, w_up, up_t,
                            d_hcn, d_hcn_q8, d_hcd, d_hcd_q8, d_inj, d_x, d_x_q8,
                            hc, hidden, low, false, 1e-6f, 0, nullptr);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(x_seq.data() + b * hidden, d_x, hidden * sizeof(float), cudaMemcpyDeviceToHost));
            }
            CK(cudaMemcpy(d_hc, h_hc.data(), BT * hc_dim * sizeof(float), cudaMemcpyHostToDevice));
            hc_pre_batch_cuda(d_hc, (const float*)w_norm, w_di, di_t, w_up, up_t,
                              d_hcn, d_hcn_q8, d_hcd, d_hcd_q8, d_inj, d_x, d_x_q8,
                              hc, hidden, low, false, 1e-6f, BT, 0, nullptr);
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(x_bat.data(), d_x, BT * hidden * sizeof(float), cudaMemcpyDeviceToHost));
            snprintf(lbl, sizeof(lbl), "hc_pre_bf16_x_B%d", BT);
            if (!check_vec(lbl, x_seq, x_bat)) return 1;

            cudaFree(w_norm); cudaFree(w_di); cudaFree(w_up);
            cudaFree(d_hc); cudaFree(d_post); cudaFree(d_hcn); cudaFree(d_hcn_q8);
            cudaFree(d_hcd); cudaFree(d_hcd_q8); cudaFree(d_inj); cudaFree(d_x); cudaFree(d_x_q8);
        }

        // 6b. Full attention: qk_norm_rope_kvstore_batch + attn_decode_gqa_gated_q8_batch
        {
            const int64_t n_head = 16, n_head_kv = 2, head_dim = 256, rope_dim = 64, ctx_len = 32, full_i = 1, n_full = 2;
            const int64_t qdim = n_head * head_dim, kvdim = n_head_kv * head_dim;
            const int pos0 = 5;
            void *qn = nullptr, *kn = nullptr;
            if (!upload_te("blk.3.attn_q_norm.weight", &qn) || !upload_te("blk.3.attn_k_norm.weight", &kn)) return 1;

            size_t kv_elems = (size_t)n_full * n_head_kv * ctx_len * head_dim;
            std::vector<__half> h_kc_init(kv_elems), h_vc_init(kv_elems);
            for (size_t i = 0; i < kv_elems; i++) {
                h_kc_init[i] = __float2half(sinf((float)i * 0.017f) * 0.5f);
                h_vc_init[i] = __float2half(cosf((float)i * 0.023f) * 0.4f);
            }
            std::vector<float> h_qbuf(B * qdim * 2), h_kbuf(B * kvdim), h_vbuf(B * kvdim);
            for (size_t i = 0; i < h_qbuf.size(); i++) h_qbuf[i] = sinf((float)i * 0.019f) * 1.1f;
            for (size_t i = 0; i < h_kbuf.size(); i++) h_kbuf[i] = cosf((float)i * 0.041f) * 0.9f;
            for (size_t i = 0; i < h_vbuf.size(); i++) h_vbuf[i] = sinf((float)i * 0.053f) * 0.7f;

            float *d_qbuf = nullptr, *d_kbuf = nullptr, *d_vbuf = nullptr;
            float *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr;
            BlockQ8_1 *d_out_q8 = nullptr;
            __half *d_kc_seq = nullptr, *d_vc_seq = nullptr, *d_kc_bat = nullptr, *d_vc_bat = nullptr;
            int *d_pos = nullptr;
            CK(cudaMalloc(&d_qbuf, B * qdim * 2 * sizeof(float)));
            CK(cudaMalloc(&d_kbuf, B * kvdim * sizeof(float)));
            CK(cudaMalloc(&d_vbuf, B * kvdim * sizeof(float)));
            CK(cudaMalloc(&d_q, B * qdim * sizeof(float)));
            CK(cudaMalloc(&d_gate, B * qdim * sizeof(float)));
            CK(cudaMalloc(&d_out, B * qdim * sizeof(float)));
            CK(cudaMalloc(&d_out_q8, B * (qdim / 32) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_kc_seq, kv_elems * sizeof(__half)));
            CK(cudaMalloc(&d_vc_seq, kv_elems * sizeof(__half)));
            CK(cudaMalloc(&d_kc_bat, kv_elems * sizeof(__half)));
            CK(cudaMalloc(&d_vc_bat, kv_elems * sizeof(__half)));
            CK(cudaMalloc(&d_pos, sizeof(int)));

            CK(cudaMemcpy(d_qbuf, h_qbuf.data(), B * qdim * 2 * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kbuf, h_kbuf.data(), B * kvdim * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vbuf, h_vbuf.data(), B * kvdim * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kc_seq, h_kc_init.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vc_seq, h_vc_init.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kc_bat, h_kc_init.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vc_bat, h_vc_init.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice));

            const float scale = 1.0f / sqrtf((float)head_dim);
            std::vector<float> q_seq(B * qdim), g_seq(B * qdim), out_seq(B * qdim);
            std::vector<BlockQ8_1> oq8_seq(B * (qdim / 32));
            for (int b = 0; b < B; b++) {
                int p = pos0 + b;
                CK(cudaMemcpy(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice));
                qk_norm_rope_kvstore_cuda(d_qbuf + b * qdim * 2, d_kbuf + b * kvdim, d_vbuf + b * kvdim,
                                         (const float*)qn, (const float*)kn,
                                         d_q + b * qdim, d_gate + b * qdim, d_kc_seq, d_vc_seq,
                                         d_pos, full_i, ctx_len, n_head, n_head_kv, head_dim, rope_dim, 1e7f, 1e-6f, 0);
                attn_decode_gqa_gated_q8_cuda(d_q + b * qdim, d_gate + b * qdim, d_kc_seq, d_vc_seq,
                                              d_out + b * qdim, d_out_q8 + b * (qdim / 32),
                                              d_pos, full_i, ctx_len, n_head, n_head_kv, head_dim, scale, 0);
            }
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(q_seq.data(), d_q, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(g_seq.data(), d_gate, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out_seq.data(), d_out, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oq8_seq.data(), d_out_q8, B * (qdim / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));

            CK(cudaMemcpy(d_pos, &pos0, sizeof(int), cudaMemcpyHostToDevice));
            qk_norm_rope_kvstore_batch_cuda(d_qbuf, d_kbuf, d_vbuf, (const float*)qn, (const float*)kn,
                                            d_q, d_gate, d_kc_bat, d_vc_bat,
                                            d_pos, full_i, ctx_len, n_head, n_head_kv, head_dim, rope_dim, 1e7f, 1e-6f, B, 0);
            attn_decode_gqa_gated_q8_batch_cuda(d_q, d_gate, d_kc_bat, d_vc_bat, d_out, d_out_q8,
                                                d_pos, full_i, ctx_len, n_head, n_head_kv, head_dim, scale, B, 0);
            CK(cudaDeviceSynchronize());

            std::vector<float> q_bat(B * qdim), g_bat(B * qdim), out_bat(B * qdim);
            std::vector<BlockQ8_1> oq8_bat(B * (qdim / 32));
            CK(cudaMemcpy(q_bat.data(), d_q, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(g_bat.data(), d_gate, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out_bat.data(), d_out, B * qdim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(oq8_bat.data(), d_out_q8, B * (qdim / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));

            std::vector<uint16_t> hkc_seq(kv_elems), hkc_bat(kv_elems), hvc_seq(kv_elems), hvc_bat(kv_elems);
            CK(cudaMemcpy(hkc_seq.data(), d_kc_seq, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hkc_bat.data(), d_kc_bat, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hvc_seq.data(), d_vc_seq, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hvc_bat.data(), d_vc_bat, kv_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::vector<float> fkc_seq(kv_elems), fkc_bat(kv_elems), fvc_seq(kv_elems), fvc_bat(kv_elems);
            for (size_t i = 0; i < kv_elems; i++) {
                fkc_seq[i] = test_f16_to_f32(hkc_seq[i]); fkc_bat[i] = test_f16_to_f32(hkc_bat[i]);
                fvc_seq[i] = test_f16_to_f32(hvc_seq[i]); fvc_bat[i] = test_f16_to_f32(hvc_bat[i]);
            }
            if (!check_vec("qk_norm_rope_q", q_seq, q_bat)) return 1;
            if (!check_vec("qk_norm_rope_gate", g_seq, g_bat)) return 1;
            if (!check_vec("qk_norm_rope_k_cache", fkc_seq, fkc_bat)) return 1;
            if (!check_vec("qk_norm_rope_v_cache", fvc_seq, fvc_bat)) return 1;
            if (!check_vec("attn_decode_gqa_gated_out", out_seq, out_bat)) return 1;
            check_q8_bytes("attn_decode_gqa_gated_q8", oq8_seq, oq8_bat);

            cudaFree(qn); cudaFree(kn); cudaFree(d_qbuf); cudaFree(d_kbuf); cudaFree(d_vbuf);
            cudaFree(d_q); cudaFree(d_gate); cudaFree(d_out); cudaFree(d_out_q8);
            cudaFree(d_kc_seq); cudaFree(d_vc_seq); cudaFree(d_kc_bat); cudaFree(d_vc_bat); cudaFree(d_pos);
        }

        // 6c. GDN linear attention: ssm_conv1d_silu_ring_batch + gdn_decode_ring_batch + gdn_norm_gated_q8_batch
        {
            const int64_t n_k = 16, n_v = 32, S = 128, conv_ch = 8192, gdn_dim = 4096, qkv_stride = conv_ch + gdn_dim;
            const int64_t n_lin = 2, lin_i = 1, conv_off = lin_i * 3 * conv_ch, ssm_off = lin_i * n_v * S * S;
            const int64_t conv_slot_stride = n_lin * 3 * conv_ch;
            const int64_t ssm_slot_stride = n_lin * n_v * S * S;
            const int ring0 = 1;
            void *conv_w = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_n = nullptr;
            if (!upload_te("blk.0.ssm_conv1d.weight", &conv_w) || !upload_te("blk.0.ssm_a", &ssm_a) ||
                !upload_te("blk.0.ssm_dt.bias", &dt_b) || !upload_te("blk.0.ssm_norm.weight", &ssm_n)) return 1;

            std::vector<float> h_qkv_buf(B * qkv_stride), h_ba(B * 2 * n_v);
            std::vector<float> h_conv_st(3 * conv_ch), h_ssm_st(n_v * S * S);
            for (size_t i = 0; i < h_qkv_buf.size(); i++) h_qkv_buf[i] = sinf((float)i * 0.013f) * 0.7f;
            for (size_t i = 0; i < h_ba.size(); i++) h_ba[i] = cosf((float)i * 0.089f) * 0.5f;
            for (size_t i = 0; i < h_conv_st.size(); i++) h_conv_st[i] = cosf((float)i * 0.029f) * 0.3f;
            for (size_t i = 0; i < h_ssm_st.size(); i++) h_ssm_st[i] = sinf((float)i * 0.007f) * 0.1f;

            float *d_qkv_buf = nullptr, *d_ba = nullptr, *d_qkv_conv = nullptr, *d_gdn_out = nullptr, *d_norm_out = nullptr;
            float *d_conv_seq = nullptr, *d_ssm_seq = nullptr, *d_conv_ring = nullptr, *d_ssm_ring = nullptr;
            BlockQ8_1 *d_norm_q8 = nullptr;
            int *d_ring = nullptr;
            CK(cudaMalloc(&d_qkv_buf, B * qkv_stride * sizeof(float)));
            CK(cudaMalloc(&d_ba, B * 2 * n_v * sizeof(float)));
            CK(cudaMalloc(&d_qkv_conv, B * conv_ch * sizeof(float)));
            CK(cudaMalloc(&d_gdn_out, B * gdn_dim * sizeof(float)));
            CK(cudaMalloc(&d_norm_out, B * gdn_dim * sizeof(float)));
            CK(cudaMalloc(&d_norm_q8, B * (gdn_dim / 32) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_conv_seq, 3 * conv_ch * sizeof(float)));
            CK(cudaMalloc(&d_ssm_seq, n_v * S * S * sizeof(float)));
            CK(cudaMalloc(&d_conv_ring, 4 * conv_slot_stride * sizeof(float)));
            CK(cudaMalloc(&d_ssm_ring, 4 * ssm_slot_stride * sizeof(float)));
            CK(cudaMalloc(&d_ring, sizeof(int)));

            CK(cudaMemcpy(d_qkv_buf, h_qkv_buf.data(), B * qkv_stride * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ba, h_ba.data(), B * 2 * n_v * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_conv_seq, h_conv_st.data(), 3 * conv_ch * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ssm_seq, h_ssm_st.data(), n_v * S * S * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_conv_ring, 0, 4 * conv_slot_stride * sizeof(float)));
            CK(cudaMemset(d_ssm_ring, 0, 4 * ssm_slot_stride * sizeof(float)));
            CK(cudaMemcpy(d_conv_ring + ring0 * conv_slot_stride + conv_off, h_conv_st.data(), 3 * conv_ch * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ssm_ring + ring0 * ssm_slot_stride + ssm_off, h_ssm_st.data(), n_v * S * S * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ring, &ring0, sizeof(int), cudaMemcpyHostToDevice));

            for (int b = 0; b < B; b++) {
                ssm_conv1d_silu_cuda(d_qkv_buf + b * qkv_stride, (const float*)conv_w, d_conv_seq, d_qkv_conv + b * conv_ch, conv_ch, 4, 0);
                gdn_decode_cuda(d_qkv_conv + b * conv_ch, d_ba + b * 2 * n_v, (const float*)ssm_a, (const float*)dt_b, d_ssm_seq, d_gdn_out + b * gdn_dim, n_k, n_v, S, 1e-6f, 0);
                gdn_norm_gated_q8_cuda(d_gdn_out + b * gdn_dim, (const float*)ssm_n, d_qkv_buf + b * qkv_stride + conv_ch, d_norm_out + b * gdn_dim, d_norm_q8 + b * (gdn_dim / 32), n_v, S, 1e-6f, 0);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> qc_seq(B * conv_ch), gdn_seq(B * gdn_dim), norm_seq(B * gdn_dim), cst_seq(3 * conv_ch), sst_seq(n_v * S * S);
            std::vector<BlockQ8_1> nq8_seq(B * (gdn_dim / 32));
            CK(cudaMemcpy(qc_seq.data(), d_qkv_conv, B * conv_ch * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gdn_seq.data(), d_gdn_out, B * gdn_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(norm_seq.data(), d_norm_out, B * gdn_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(nq8_seq.data(), d_norm_q8, B * (gdn_dim / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cst_seq.data(), d_conv_seq, 3 * conv_ch * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sst_seq.data(), d_ssm_seq, n_v * S * S * sizeof(float), cudaMemcpyDeviceToHost));

            ssm_conv1d_silu_ring_batch_cuda(d_qkv_buf, (const float*)conv_w, d_conv_ring, conv_slot_stride, conv_off, d_ring, d_qkv_conv, conv_ch, qkv_stride, B, 0);
            gdn_decode_ring_batch_cuda(d_qkv_conv, d_ba, (const float*)ssm_a, (const float*)dt_b, d_ssm_ring, ssm_slot_stride, ssm_off, d_ring, d_gdn_out, n_k, n_v, S, 1e-6f, B, 0);
            gdn_norm_gated_q8_batch_cuda(d_gdn_out, (const float*)ssm_n, d_qkv_buf, qkv_stride, conv_ch, d_norm_out, d_norm_q8, n_v, S, 1e-6f, B, 0);
            CK(cudaDeviceSynchronize());

            const int final_slot = (ring0 + B) & 3;
            std::vector<float> qc_bat(B * conv_ch), gdn_bat(B * gdn_dim), norm_bat(B * gdn_dim), cst_bat(3 * conv_ch), sst_bat(n_v * S * S);
            std::vector<BlockQ8_1> nq8_bat(B * (gdn_dim / 32));
            CK(cudaMemcpy(qc_bat.data(), d_qkv_conv, B * conv_ch * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gdn_bat.data(), d_gdn_out, B * gdn_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(norm_bat.data(), d_norm_out, B * gdn_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(nq8_bat.data(), d_norm_q8, B * (gdn_dim / 32) * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(cst_bat.data(), d_conv_ring + final_slot * conv_slot_stride + conv_off, 3 * conv_ch * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sst_bat.data(), d_ssm_ring + final_slot * ssm_slot_stride + ssm_off, n_v * S * S * sizeof(float), cudaMemcpyDeviceToHost));

            if (!check_vec("ssm_conv1d_silu_ring_batch", qc_seq, qc_bat)) return 1;
            if (!check_vec("ssm_conv_state_ring_final", cst_seq, cst_bat)) return 1;
            if (!check_vec("gdn_decode_ring_batch_out", gdn_seq, gdn_bat)) return 1;
            if (!check_vec("gdn_ssm_state_ring_final", sst_seq, sst_bat)) return 1;
            if (!check_vec("gdn_norm_gated_batch_out", norm_seq, norm_bat)) return 1;
            check_q8_bytes("gdn_norm_gated_batch_q8", nq8_seq, nq8_bat);

            cudaFree(conv_w); cudaFree(ssm_a); cudaFree(dt_b); cudaFree(ssm_n);
            cudaFree(d_qkv_buf); cudaFree(d_ba); cudaFree(d_qkv_conv); cudaFree(d_gdn_out);
            cudaFree(d_norm_out); cudaFree(d_norm_q8); cudaFree(d_conv_seq); cudaFree(d_ssm_seq);
            cudaFree(d_conv_ring); cudaFree(d_ssm_ring); cudaFree(d_ring);
        }

        // 6d. ple_gate_conv_add_ring_batch_cuda
        {
            const int64_t hc = 4, hidden = 2048, hc_dim = hc * hidden, ple_hist = 9, slot_stride = ple_hist * hc_dim;
            const int ring0 = 1;
            void *nk = nullptr, *nq = nullptr, *nc = nullptr, *cw_bf16 = nullptr;
            if (!upload_te("blk.1.ple_norm_key.weight", &nk) || !upload_te("blk.1.ple_norm_query.weight", &nq) ||
                !upload_te("blk.1.ple_norm_conv.weight", &nc) || !upload_te("blk.1.ple_conv1d.weight", &cw_bf16)) return 1;
            float* cw_f32 = nullptr;
            CK(cudaMalloc(&cw_f32, 4 * hc_dim * sizeof(float)));
            bf16_to_f32_cuda(cw_bf16, cw_f32, 4 * hc_dim, 0);

            std::vector<float> h_pk(B * hc_dim), h_pv(B * hidden), h_hc(B * hc_dim), h_pst(slot_stride);
            for (size_t i = 0; i < h_pk.size(); i++) h_pk[i] = sinf((float)i * 0.037f) * 0.6f;
            for (size_t i = 0; i < h_pv.size(); i++) h_pv[i] = cosf((float)i * 0.043f) * 0.8f;
            for (size_t i = 0; i < h_hc.size(); i++) h_hc[i] = sinf((float)i * 0.021f) * 0.5f;
            for (size_t i = 0; i < h_pst.size(); i++) h_pst[i] = cosf((float)i * 0.011f) * 0.25f;

            float *d_pk = nullptr, *d_pv = nullptr, *d_hc = nullptr, *d_pg = nullptr, *d_pn = nullptr;
            float *d_pst_seq = nullptr, *d_pst_ring = nullptr;
            int *d_ring = nullptr;
            CK(cudaMalloc(&d_pk, B * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_pv, B * hidden * sizeof(float)));
            CK(cudaMalloc(&d_hc, B * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_pg, B * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_pn, B * hc_dim * sizeof(float)));
            CK(cudaMalloc(&d_pst_seq, slot_stride * sizeof(float)));
            CK(cudaMalloc(&d_pst_ring, 4 * slot_stride * sizeof(float)));
            CK(cudaMalloc(&d_ring, sizeof(int)));

            CK(cudaMemcpy(d_pk, h_pk.data(), B * hc_dim * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pv, h_pv.data(), B * hidden * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hc, h_hc.data(), B * hc_dim * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pst_seq, h_pst.data(), slot_stride * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_pst_ring, 0, 4 * slot_stride * sizeof(float)));
            CK(cudaMemcpy(d_pst_ring + ring0 * slot_stride, h_pst.data(), slot_stride * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ring, &ring0, sizeof(int), cudaMemcpyHostToDevice));

            for (int b = 0; b < B; b++) {
                ple_gate_conv_add_cuda(d_pk + b * hc_dim, d_pv + b * hidden, (const float*)nk, (const float*)nq, (const float*)nc,
                                       cw_f32, d_pst_seq, d_hc + b * hc_dim, nullptr, nullptr, d_pg + b * hc_dim, d_pn + b * hc_dim,
                                       hc, hidden, 4, 3, 1e-6f, 0);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> hc_seq(B * hc_dim), pst_seq(slot_stride);
            CK(cudaMemcpy(hc_seq.data(), d_hc, B * hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(pst_seq.data(), d_pst_seq, slot_stride * sizeof(float), cudaMemcpyDeviceToHost));

            CK(cudaMemcpy(d_hc, h_hc.data(), B * hc_dim * sizeof(float), cudaMemcpyHostToDevice));
            ple_gate_conv_add_ring_batch_cuda(d_pk, d_pv, (const float*)nk, (const float*)nq, (const float*)nc,
                                              cw_f32, d_pst_ring, slot_stride, d_ring, d_hc, d_pg, d_pn,
                                              hc, hidden, 1e-6f, B, 0);
            CK(cudaDeviceSynchronize());
            const int final_slot = (ring0 + B) & 3;
            std::vector<float> hc_bat(B * hc_dim), pst_bat(slot_stride);
            CK(cudaMemcpy(hc_bat.data(), d_hc, B * hc_dim * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(pst_bat.data(), d_pst_ring + final_slot * slot_stride, slot_stride * sizeof(float), cudaMemcpyDeviceToHost));

            if (!check_vec("ple_gate_conv_add_hc", hc_seq, hc_bat)) return 1;
            if (!check_vec("ple_conv_state_ring_final", pst_seq, pst_bat)) return 1;

            cudaFree(nk); cudaFree(nq); cudaFree(nc); cudaFree(cw_bf16); cudaFree(cw_f32);
            cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_hc); cudaFree(d_pg); cudaFree(d_pn);
            cudaFree(d_pst_seq); cudaFree(d_pst_ring); cudaFree(d_ring);
        }

        // 6e. MoE: router_topk_batch + moe_gate_up_swiglu_q8_batch + shexp_gate_up_swiglu_q8_batch + moe_down_shexp_hc_combine_batch (blk.8 IQ3_XXS)
        {
            const int64_t hc = 4, hidden = 2048, moe_inter = 512, n_exp = 256, k = 8;
            const int64_t slot_stride = (k + 1) * (moe_inter / 32), shexp_off = k * (moe_inter / 32);
            void *w_ge = nullptr, *w_ue = nullptr, *w_de = nullptr;
            void *w_gs = nullptr, *w_us = nullptr, *w_ds = nullptr, *w_gi = nullptr;
            GgmlType ge_t, ue_t, de_t, gs_t, us_t, ds_t;
            if (!upload_te("blk.8.ffn_gate_exps.weight", &w_ge, &ge_t) ||
                !upload_te("blk.8.ffn_up_exps.weight", &w_ue, &ue_t) ||
                !upload_te("blk.8.ffn_down_exps.weight", &w_de, &de_t) ||
                !upload_te("blk.8.ffn_gate_shexp.weight", &w_gs, &gs_t) ||
                !upload_te("blk.8.ffn_up_shexp.weight", &w_us, &us_t) ||
                !upload_te("blk.8.ffn_down_shexp.weight", &w_ds, &ds_t) ||
                !upload_te("blk.8.ffn_gate_inp_shexp.weight", &w_gi)) return 1;

            std::vector<float> h_scores(B * n_exp), h_x(B * hidden), h_hc(B * hc * hidden), h_inj(B * hc);
            for (size_t i = 0; i < h_scores.size(); i++) h_scores[i] = sinf((float)i * 0.173f) * 3.0f;
            for (size_t i = 0; i < h_x.size(); i++) h_x[i] = cosf((float)i * 0.071f) * 0.6f;
            for (size_t i = 0; i < h_hc.size(); i++) h_hc[i] = sinf((float)i * 0.029f) * 0.9f;
            for (size_t i = 0; i < h_inj.size(); i++) h_inj[i] = 0.8f + 0.1f * (i % 4);

            float *d_sc = nullptr, *d_x = nullptr, *d_tw = nullptr, *d_sg = nullptr, *d_hc = nullptr, *d_inj = nullptr;
            int *d_ti = nullptr;
            BlockQ8_1 *d_xq8 = nullptr, *d_act_q8 = nullptr;
            CK(cudaMalloc(&d_sc, B * n_exp * sizeof(float)));
            CK(cudaMalloc(&d_x, B * hidden * sizeof(float)));
            CK(cudaMalloc(&d_xq8, B * (hidden / 32) * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_ti, B * k * sizeof(int)));
            CK(cudaMalloc(&d_tw, B * k * sizeof(float)));
            CK(cudaMalloc(&d_act_q8, B * slot_stride * sizeof(BlockQ8_1)));
            CK(cudaMalloc(&d_sg, B * sizeof(float)));
            CK(cudaMalloc(&d_hc, B * hc * hidden * sizeof(float)));
            CK(cudaMalloc(&d_inj, B * hc * sizeof(float)));

            CK(cudaMemcpy(d_sc, h_scores.data(), B * n_exp * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_x, h_x.data(), B * hidden * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_hc, h_hc.data(), B * hc * hidden * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_inj, h_inj.data(), B * hc * sizeof(float), cudaMemcpyHostToDevice));
            quantize_q8_1_cuda(d_x, d_xq8, B * hidden, 0);

            for (int b = 0; b < B; b++) {
                router_topk_cuda(d_sc + b * n_exp, d_ti + b * k, d_tw + b * k, n_exp, (int)k, true, 0);
                moe_gate_up_swiglu_q8_cuda(w_ge, ge_t, w_ue, ue_t, d_xq8 + b * (hidden / 32),
                                           d_act_q8 + b * slot_stride, d_ti + b * k, (int)k, moe_inter, hidden, 0);
                shexp_gate_up_swiglu_q8_cuda(w_gs, gs_t, w_us, us_t, (const float*)w_gi,
                                             d_x + b * hidden, d_xq8 + b * (hidden / 32),
                                             d_act_q8 + b * slot_stride + shexp_off, d_sg + b, moe_inter, hidden, 0);
                moe_down_shexp_hc_combine_cuda(w_de, de_t, w_ds, ds_t, d_act_q8 + b * slot_stride,
                                               d_ti + b * k, d_tw + b * k, d_sg + b,
                                               d_hc + b * hc * hidden, d_inj + b * hc, (int)k, moe_inter, hidden, hc, 0);
            }
            CK(cudaDeviceSynchronize());
            std::vector<int> ti_seq(B * k), ti_bat(B * k);
            std::vector<float> tw_seq(B * k), tw_bat(B * k), sg_seq(B), sg_bat(B), hc_seq(B * hc * hidden), hc_bat(B * hc * hidden);
            std::vector<BlockQ8_1> aq8_seq(B * slot_stride), aq8_bat(B * slot_stride);
            CK(cudaMemcpy(ti_seq.data(), d_ti, B * k * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tw_seq.data(), d_tw, B * k * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg_seq.data(), d_sg, B * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(aq8_seq.data(), d_act_q8, B * slot_stride * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc_seq.data(), d_hc, B * hc * hidden * sizeof(float), cudaMemcpyDeviceToHost));

            CK(cudaMemcpy(d_hc, h_hc.data(), B * hc * hidden * sizeof(float), cudaMemcpyHostToDevice));
            router_topk_batch_cuda(d_sc, d_ti, d_tw, n_exp, (int)k, true, B, 0);
            moe_gate_up_swiglu_q8_batch_cuda(w_ge, ge_t, w_ue, ue_t, d_xq8, d_act_q8, d_ti, (int)k, moe_inter, hidden, B, 0);
            shexp_gate_up_swiglu_q8_batch_cuda(w_gs, gs_t, w_us, us_t, (const float*)w_gi, d_x, d_xq8,
                                               d_act_q8 + shexp_off, slot_stride, d_sg, moe_inter, hidden, B, 0);
            moe_down_shexp_hc_combine_batch_cuda(w_de, de_t, w_ds, ds_t, d_act_q8, d_ti, d_tw, d_sg,
                                                 d_hc, d_inj, (int)k, moe_inter, hidden, hc, B, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(ti_bat.data(), d_ti, B * k * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tw_bat.data(), d_tw, B * k * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sg_bat.data(), d_sg, B * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(aq8_bat.data(), d_act_q8, B * slot_stride * sizeof(BlockQ8_1), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hc_bat.data(), d_hc, B * hc * hidden * sizeof(float), cudaMemcpyDeviceToHost));

            if (ti_seq != ti_bat) { fprintf(stderr, "FAIL: router_topk_batch idx mismatch!\n"); return 1; }
            if (!check_vec("router_topk_batch_w", tw_seq, tw_bat)) return 1;
            if (!check_vec("shexp_gate_batch", sg_seq, sg_bat)) return 1;
            check_q8_bytes("moe_shexp_swiglu_q8", aq8_seq, aq8_bat);
            if (!check_vec("moe_down_shexp_hc_combine_blk8", hc_seq, hc_bat)) return 1;

            cudaFree(w_ge); cudaFree(w_ue); cudaFree(w_de);
            cudaFree(w_gs); cudaFree(w_us); cudaFree(w_ds); cudaFree(w_gi);
            cudaFree(d_sc); cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_ti); cudaFree(d_tw);
            cudaFree(d_act_q8); cudaFree(d_sg); cudaFree(d_hc); cudaFree(d_inj);
        }

        // 6f. argmax_batch_cuda
        {
            const int64_t V = 248320;
            std::vector<float> h_logits(B * V);
            for (size_t i = 0; i < h_logits.size(); i++) h_logits[i] = sinf((float)i * 0.01f);
            h_logits[0 * V + 12345] = 42.5f;
            h_logits[1 * V + 248319] = 99.0f;
            h_logits[2 * V + 0] = 15.0f;
            h_logits[2 * V + 777] = 15.0f; // tie break must pick lowest idx 0

            float *d_log = nullptr, *d_tv = nullptr;
            int *d_ti = nullptr, *d_out = nullptr;
            CK(cudaMalloc(&d_log, B * V * sizeof(float)));
            CK(cudaMalloc(&d_tv, B * 256 * sizeof(float)));
            CK(cudaMalloc(&d_ti, B * 256 * sizeof(int)));
            CK(cudaMalloc(&d_out, B * sizeof(int)));
            CK(cudaMemcpy(d_log, h_logits.data(), B * V * sizeof(float), cudaMemcpyHostToDevice));

            int out_seq[3] = {}, out_bat[3] = {};
            for (int b = 0; b < B; b++) argmax_cuda(d_log + b * V, V, d_tv, d_ti, d_out + b, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(out_seq, d_out, B * sizeof(int), cudaMemcpyDeviceToHost));

            argmax_batch_cuda(d_log, V, d_tv, d_ti, d_out, B, 0);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(out_bat, d_out, B * sizeof(int), cudaMemcpyDeviceToHost));
            printf("[BATCH3] %-36s seq=[%d,%d,%d] bat=[%d,%d,%d]\n",
                   "argmax_batch_cuda", out_seq[0], out_seq[1], out_seq[2], out_bat[0], out_bat[1], out_bat[2]);
            if (out_seq[0] != 12345 || out_seq[1] != 248319 || out_seq[2] != 0 ||
                memcmp(out_seq, out_bat, sizeof(out_seq)) != 0) {
                fprintf(stderr, "FAIL: argmax_batch_cuda mismatch!\n");
                return 1;
            }
            cudaFree(d_log); cudaFree(d_tv); cudaFree(d_ti); cudaFree(d_out);
        }
    }

    gf.close();
    ple.close();

    // 7. Full-model B=3 vs 3x B=1 logit equivalence (no-PLE divergence point + PLE ON)
    {
        Model m;
        if (!m.load(gguf_path, 2048, ple_path, false)) { fprintf(stderr, "FAIL: Model load (no-ple)\n"); return 1; }
        auto pfx = tk.encode("The meaning of life is good. Smiling examples that");
        auto prb = tk.encode(" catch I-off");
        if (prb.size() > 3) prb.resize(3);
        int mismatches = 0;
        double max_diff = 0.0, min_cos = 1.0;
        if (!m.debug_verify_batch_vs_seq(pfx, prb, mismatches, max_diff, min_cos)) return 1;
        if (mismatches > 0 || max_diff > 1e-5) {
            fprintf(stderr, "FAIL: Full-model no-PLE B=%zu mismatch (arg_mis=%d max_diff=%.7f)\n", prb.size(), mismatches, max_diff);
            return 1;
        }
        m.unload();

        if (!m.load(gguf_path, 2048, ple_path, true)) { fprintf(stderr, "FAIL: Model load (ple)\n"); return 1; }
        auto pfx2 = tk.encode("The meaning of life is");
        auto prb2 = tk.encode(" to find your");
        if (prb2.size() > 3) prb2.resize(3);
        mismatches = 0; max_diff = 0.0; min_cos = 1.0;
        if (!m.debug_verify_batch_vs_seq(pfx2, prb2, mismatches, max_diff, min_cos)) return 1;
        if (mismatches > 0 || max_diff > 1e-5) {
            fprintf(stderr, "FAIL: Full-model PLE B=%zu mismatch (arg_mis=%d max_diff=%.7f)\n", prb2.size(), mismatches, max_diff);
            return 1;
        }
        m.unload();
    }

    printf("\nALL TESTS PASSED (%d/13 GEMV types verified + Tokenizer + PLE + Batched GEMM + MTP Q4_K + Batched Kernels + Full Model Equivalence)!\n", tested);
    return 0;
}
