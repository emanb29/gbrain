/**
 * Regression: extract_atoms built its BudgetTracker without the operator's
 * `pricing.overrides`, unlike enrich / embed-backfill / conversation-facts.
 * With a priced extract model the phase applies its default cap, and a capped
 * tracker hard-fails (`no_pricing`) on any model missing from the shipped
 * tables — so an embedding model priced ONLY via `pricing.overrides` (e.g.
 * `google:gemini-embedding-2`) made every atom write throw, and the phase
 * reported its pages as budget-skipped. The override must reach the tracker.
 */
import { describe, test, expect, beforeAll, afterAll } from 'bun:test';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import { runPhaseExtractAtoms } from '../src/core/cycle/extract-atoms.ts';
import { configureGateway, resetGateway, getCurrentBudgetTracker } from '../src/core/ai/gateway.ts';
import type { ChatResult, ChatOpts } from '../src/core/ai/gateway.ts';

const OVERRIDE_ONLY_EMBED = 'acme-example:override-only-embed';

describe('extract_atoms budget tracker honors pricing.overrides', () => {
  let engine: PGLiteEngine;
  beforeAll(async () => {
    configureGateway({ embedding_model: 'openai:text-embedding-3-large', embedding_dimensions: 1536, env: {} });
    engine = new PGLiteEngine();
    await engine.connect({});
    await engine.initSchema();
  });
  afterAll(async () => {
    await engine.disconnect();
    resetGateway();
  });

  async function reserveOverrideOnlyEmbedInsidePhase(): Promise<unknown> {
    let reserveError: unknown = 'chat stub never ran';
    const chat = async (_o: ChatOpts): Promise<ChatResult> => {
      const tracker = getCurrentBudgetTracker();
      reserveError = null;
      try {
        tracker!.reserve({ modelId: OVERRIDE_ONLY_EMBED, kind: 'embed', estimatedInputTokens: 100, maxOutputTokens: 0 });
      } catch (err) {
        reserveError = err;
      }
      return {
        text: '[]',
        blocks: [{ type: 'text', text: '' }],
        stopReason: 'end',
        usage: { input_tokens: 10, output_tokens: 2, cache_read_tokens: 0, cache_creation_tokens: 0 },
        model: 'anthropic:claude-haiku-4-5',
        providerId: 'anthropic',
      };
    };
    await runPhaseExtractAtoms(engine, {
      _transcripts: [{ filePath: '/fake/note.txt', content: 'transcript content', contentHash: 'feedfacecafe0001' }],
      _pages: [],
      _chat: chat,
    });
    return reserveError;
  }

  test('a model priced only via pricing.overrides is reservable under the phase cap', async () => {
    await engine.setConfig('pricing.overrides', JSON.stringify({ [OVERRIDE_ONLY_EMBED]: 0.2 }));
    expect(await reserveOverrideOnlyEmbedInsidePhase()).toBeNull();
  }, 60000);

  test('without an override the same model still fails closed', async () => {
    await engine.setConfig('pricing.overrides', '{}');
    const err = await reserveOverrideOnlyEmbedInsidePhase();
    expect((err as { reason?: string } | null)?.reason).toBe('no_pricing');
  }, 60000);
});
