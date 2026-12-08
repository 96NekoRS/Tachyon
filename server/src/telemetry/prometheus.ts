export interface ParsedPrometheusMetrics {
  promptTokensTotal: number;
  promptTokensCachedTotal: number;
  promptSecondsTotal: number;
  tokensPredictedTotal: number;
  tokensPredictedSecondsTotal: number;
  maxSequenceTokens: number;
  requestsProcessing: number;
  requestsDeferred: number;
  specDraftTokensTotal: number;
  specAcceptedTokensTotal: number;
  specDraftsTotal: number;
  specAcceptedPerPos: Record<number, number>;
}

export function parsePrometheusMetrics(text: string): ParsedPrometheusMetrics {
  const out: ParsedPrometheusMetrics = {
    promptTokensTotal: 0,
    promptTokensCachedTotal: 0,
    promptSecondsTotal: 0,
    tokensPredictedTotal: 0,
    tokensPredictedSecondsTotal: 0,
    maxSequenceTokens: 0,
    requestsProcessing: 0,
    requestsDeferred: 0,
    specDraftTokensTotal: 0,
    specAcceptedTokensTotal: 0,
    specDraftsTotal: 0,
    specAcceptedPerPos: {},
  };

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;

    // Match metric_name{optional="labels"} value
    const match = line.match(/^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$/);
    if (!match) continue;

    const metric = match[1].replace(/^llamacpp[:_]/, "");
    const labels = match[2] ?? "";
    const val = Number.parseFloat(match[3]);
    if (!Number.isFinite(val)) continue;

    switch (metric) {
      case "prompt_tokens_total":
        out.promptTokensTotal = val;
        break;
      case "prompt_tokens_cached_total":
        out.promptTokensCachedTotal = val;
        break;
      case "n_tokens_max":
        out.maxSequenceTokens = val;
        break;
      case "prompt_seconds_total":
        out.promptSecondsTotal = val;
        break;
      case "tokens_predicted_total":
        out.tokensPredictedTotal = val;
        break;
      case "tokens_predicted_seconds_total":
        out.tokensPredictedSecondsTotal = val;
        break;
      case "requests_processing":
        out.requestsProcessing = val;
        break;
      case "requests_deferred":
        out.requestsDeferred = val;
        break;
      case "spec_decode_num_draft_tokens_total":
        out.specDraftTokensTotal = val;
        break;
      case "spec_decode_num_accepted_tokens_total":
        out.specAcceptedTokensTotal = val;
        break;
      case "spec_decode_num_drafts_total":
        out.specDraftsTotal = val;
        break;
      case "spec_decode_num_accepted_tokens_per_pos_total": {
        const posMatch = labels.match(/position="(\d+)"/);
        if (posMatch) {
          out.specAcceptedPerPos[Number.parseInt(posMatch[1], 10)] = val;
        }
        break;
      }
    }
  }

  return out;
}
