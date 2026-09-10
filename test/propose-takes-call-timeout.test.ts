/**
 * propose_takes extractor per-call timeout is configurable.
 *
 * The extractor call was bounded by a hardcoded 90s. DeepSeek-V4-Pro on
 * Featherless was measured at 68s for a one-paragraph note and past 90s for a
 * ~4K-character page, so every non-trivial page timed out, five consecutive
 * failures tripped the streak halt, and the nightly phase aborted with zero
 * proposals.
 *
 * dream.propose_takes.call_timeout_ms now overrides the default (floor 10s),
 * threads into the extractor the same way the #4494 token caps do, and is
 * clamped to the phase's remaining budget so one slow call can't overrun the
 * deadline the loop only checks between pages.
 */

import { describe, test, expect } from 'bun:test';
import {
  runPhaseProposeTakes,
  EXTRACTOR_CALL_TIMEOUT_MS,
  EXTRACTOR_CALL_TIMEOUT_FLOOR_MS,
  type ProposeTakesExtractor,
} from '../src/core/cycle/propose-takes.ts';
import type { OperationContext } from '../src/core/operations.ts';
import type { BrainEngine } from '../src/core/engine.ts';

function buildMockEngine(config: Record<string, string>): BrainEngine {
  return {
    kind: 'pglite',
    async getConfig(key: string): Promise<string | null> {
      return config[key] ?? null;
    },
    async executeRaw<T>(sql: string): Promise<T[]> {
      if (sql.includes('SELECT slug, source_id, compiled_truth')) {
        return [{
          slug: 'wiki/page-0',
          source_id: 'default',
          compiled_truth: 'prose with a bold claim in it',
        }] as T[];
      }
      if (sql.includes('SELECT id FROM take_proposals')) return [];
      if (sql.includes('INSERT INTO take_proposals')) return [{ id: 1 } as unknown as T];
      return [];
    },
  } as unknown as BrainEngine;
}

function buildCtx(engine: BrainEngine): OperationContext {
  return {
    engine,
    config: {} as never,
    logger: { info() {}, warn() {}, error() {} } as never,
    dryRun: false,
    remote: false,
    sourceId: 'default',
  };
}

async function timeoutSeen(config: Record<string, string>, deadlineMs = 30 * 60 * 1000): Promise<number | undefined> {
  let seen: number | undefined;
  const extractor: ProposeTakesExtractor = async (input) => {
    seen = input.callTimeoutMs;
    return [];
  };
  await runPhaseProposeTakes(buildCtx(buildMockEngine(config)), { extractor, deadlineMs });
  return seen;
}

describe('runPhaseProposeTakes threads dream.propose_takes.call_timeout_ms', () => {
  test('a configured timeout reaches the extractor', async () => {
    expect(await timeoutSeen({ 'dream.propose_takes.call_timeout_ms': '240000' })).toBe(240_000);
  });

  test('unset config keeps the default', async () => {
    expect(await timeoutSeen({})).toBe(EXTRACTOR_CALL_TIMEOUT_MS);
  });

  test('values below the floor are raised to it', async () => {
    expect(await timeoutSeen({ 'dream.propose_takes.call_timeout_ms': '5' })).toBe(EXTRACTOR_CALL_TIMEOUT_FLOOR_MS);
  });

  test('garbage values fall back to the default', async () => {
    expect(await timeoutSeen({ 'dream.propose_takes.call_timeout_ms': 'banana' })).toBe(EXTRACTOR_CALL_TIMEOUT_MS);
  });

  test('clamped to the phase budget so one call cannot overrun the deadline', async () => {
    const seen = await timeoutSeen({ 'dream.propose_takes.call_timeout_ms': '240000' }, 60_000);
    expect(seen).toBeDefined();
    expect(seen!).toBeLessThanOrEqual(60_000);
    expect(seen!).toBeGreaterThanOrEqual(EXTRACTOR_CALL_TIMEOUT_FLOOR_MS);
  });
});
