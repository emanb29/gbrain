// resolveEmbedConcurrency: embed worker count is capped to the DB pool.
//
// More embed workers than pool connections deadlocks the drain (it embeds a
// few pages, then stalls until the #4599 watchdog kills it). The defaults —
// 20 workers against a pool of 10 — hit that on every nightly `embed --stale`.

import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import { resolveEmbedConcurrency } from '../src/commands/embed.ts';

describe('resolveEmbedConcurrency', () => {
  let saved: string | undefined;
  beforeEach(() => {
    saved = process.env.GBRAIN_EMBED_CONCURRENCY;
    delete process.env.GBRAIN_EMBED_CONCURRENCY;
  });
  afterEach(() => {
    if (saved === undefined) delete process.env.GBRAIN_EMBED_CONCURRENCY;
    else process.env.GBRAIN_EMBED_CONCURRENCY = saved;
  });

  test('default 20 workers is capped below the default pool of 10', () => {
    expect(resolveEmbedConcurrency(undefined, 10)).toBe(9);
  });

  test('a pool large enough for the request leaves it untouched', () => {
    expect(resolveEmbedConcurrency(undefined, 25)).toBe(20);
  });

  test('an explicit env request is still capped to the pool', () => {
    process.env.GBRAIN_EMBED_CONCURRENCY = '50';
    expect(resolveEmbedConcurrency(undefined, 10)).toBe(9);
    expect(resolveEmbedConcurrency(undefined, 100)).toBe(50);
  });

  test('pacing only ever lowers the count', () => {
    expect(resolveEmbedConcurrency(4, 25)).toBe(4);
    expect(resolveEmbedConcurrency(40, 25)).toBe(20);
  });

  test('never drops below one worker, even on a one-connection pool', () => {
    expect(resolveEmbedConcurrency(undefined, 1)).toBe(1);
  });

  test('a malformed env value falls back to the default instead of NaN', () => {
    process.env.GBRAIN_EMBED_CONCURRENCY = 'lots';
    expect(resolveEmbedConcurrency(undefined, 25)).toBe(20);
  });
});
