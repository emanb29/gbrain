import type { Recipe } from '../types.ts';

/**
 * Featherless AI hosts open-weights models (DeepSeek, Qwen, Llama, etc.) behind
 * a single OpenAI-compatible `/v1` endpoint. One key, any model in their
 * catalog, addressed by its HuggingFace-style repo id
 * (`organization/model-name`, e.g. `deepseek-ai/DeepSeek-V4-Pro`).
 *
 * Why this recipe declares an `expansion` touchpoint (unlike deepseek/groq/
 * together, which are chat-only): `resolveExpansionProvider()` in gateway.ts
 * calls `assertTouchpoint(recipe, 'expansion', …)`, which throws when the
 * recipe has no `expansion` touchpoint — even for openai-compat recipes, where
 * the model-list check itself is skipped. A provider can therefore only serve
 * `expansion_model` if it declares the touchpoint. Featherless is intended as a
 * full LLM backend (query expansion under tokenmax + the provider-agnostic
 * subagent loop via `agent.use_gateway_loop`), so it declares both.
 *
 * `supports_tools: true` matters for the subagent path: `classifyCapabilities`
 * returns `degraded:no_caching` (Featherless has no Anthropic-style prompt
 * cache) rather than `unusable:no_tools`, so `enforceSubagentCapable` does NOT
 * fall back to the Anthropic tier default. The subagent loop runs on Featherless
 * once `agent.use_gateway_loop` is enabled and `models.tier.subagent` points
 * here. Tool-call reliability across long loops is model-dependent — validate
 * per model, not assumed from this flag.
 *
 * Pricing is intentionally omitted (no `cost_per_1m_*`): Featherless bills a
 * flat monthly subscription, not per token, so any per-token number would be
 * fiction. `canonicalLookup` misses return undefined and cost estimators
 * degrade gracefully (unknown-cost), which is the honest result here.
 *
 * The empty `models: []` lists are advisory: the openai-compat tier accepts
 * arbitrary model ids at the gateway (the provider surfaces `model_not_found`
 * if the id is wrong), and a config-selected model is additionally registered
 * into the gateway's extended-model allowlist at configure time.
 */
export const featherless: Recipe = {
  id: 'featherless',
  name: 'Featherless AI',
  tier: 'openai-compat',
  implementation: 'openai-compatible',
  base_url_default: 'https://api.featherless.ai/v1',
  auth_env: {
    required: ['FEATHERLESS_API_KEY'],
    optional: ['FEATHERLESS_BASE_URL'],
    setup_url: 'https://featherless.ai/account/api-keys',
  },
  touchpoints: {
    expansion: {
      // Empty = user-provided; openai-compat accepts arbitrary HF-style ids.
      models: [],
    },
    chat: {
      // Advisory entry point; any Featherless catalog id is accepted at runtime.
      models: ['deepseek-ai/DeepSeek-V4-Pro'],
      supports_tools: true,
      // Enables the provider-agnostic subagent loop (agent.use_gateway_loop).
      // Reliability across replays is model-dependent; treated as best-effort.
      supports_subagent_loop: true,
      // Featherless has no Anthropic-style ephemeral prompt cache.
      supports_prompt_cache: false,
    },
  },
  // Featherless subscription tiers cap concurrent in-flight calls per model
  // (e.g. one DeepSeek-V4-Pro request at a time). Serialize outbound calls to
  // this provider so fan-out paths (dream, batch enrichment, parallel queries)
  // degrade to sequential instead of 429-storming. Enforced at the fetch layer
  // (leaf, non-reentrant → deadlock-free). Raise if your plan allows more.
  max_concurrency: 1,
  setup_hint:
    'Get an API key at https://featherless.ai/account/api-keys, then `export FEATHERLESS_API_KEY=...` and use `featherless:<org>/<model>` (HuggingFace-style id). Optional: FEATHERLESS_BASE_URL to override the endpoint.',
};
