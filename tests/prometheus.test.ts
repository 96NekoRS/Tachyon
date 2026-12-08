import { describe, expect, test } from "bun:test";
import { parsePrometheusMetrics } from "../server/src/telemetry/prometheus.ts";

describe("Prometheus metrics parser", () => {
  test("parses llama-server throughput and MTP speculative decoding metrics", () => {
    const sample = `
# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 2450
llamacpp:prompt_tokens_cached_total 1.38428e+06
llamacpp:prompt_seconds_total 1.25
llamacpp:tokens_predicted_total 1120
llamacpp:tokens_predicted_seconds_total 8.0
llamacpp:n_tokens_max 127999
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:spec_decode_num_draft_tokens_total 640
llamacpp:spec_decode_num_accepted_tokens_total 512
llamacpp:spec_decode_num_drafts_total 320
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="0"} 290
llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="1"} 222
`;

    const parsed = parsePrometheusMetrics(sample);
    expect(parsed.promptTokensTotal).toBe(2450);
    expect(parsed.promptTokensCachedTotal).toBe(1384280);
    expect(parsed.promptSecondsTotal).toBe(1.25);
    expect(parsed.tokensPredictedTotal).toBe(1120);
    expect(parsed.tokensPredictedSecondsTotal).toBe(8.0);
    expect(parsed.maxSequenceTokens).toBe(127999);
    expect(parsed.requestsProcessing).toBe(1);
    expect(parsed.specDraftTokensTotal).toBe(640);
    expect(parsed.specAcceptedTokensTotal).toBe(512);
    expect(parsed.specDraftsTotal).toBe(320);
    expect(parsed.specAcceptedPerPos).toEqual({ 0: 290, 1: 222 });
  });
});
