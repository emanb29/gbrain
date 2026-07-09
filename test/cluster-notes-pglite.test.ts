/**
 * v0.42 — cycle phase `cluster_notes`: real-pglite (no-seam) tests.
 *
 * Complements test/cluster-notes.test.ts (mocked-engine unit tests over the
 * _corpusStat/_noteVecs seams) by exercising the phase against a real
 * PGLite engine: the live corpus-hash SQL gate, the embedding::text mean-pool
 * JOIN query, real putPage/addLink writes, and idempotent re-runs. Only the
 * LLM call is stubbed via `_chat` — no gateway/network in tests.
 *
 * Pins:
 *   (a) corpus-hash gate: unchanged note set -> 'skipped', no clustering
 *   (b) debounce: newest inbox note within the window -> 'skipped'
 *   (c) clustering: obviously-related notes group; unrelated notes stay singletons
 *   (d) dry-run: writes no pages/links
 *   (e) one new note only re-labels the affected cluster (member-hash gate)
 *   (f) idempotent re-run: no duplicate concept pages or links
 */

import { describe, test, expect, beforeAll, afterAll, beforeEach } from 'bun:test';
import { PGLiteEngine } from '../src/core/pglite-engine.ts';
import { configureGateway } from '../src/core/ai/gateway.ts';
import { runPhaseClusterNotes } from '../src/core/cycle/cluster-notes.ts';
import { resetPgliteState } from './helpers/reset-pglite.ts';
import type { ChatOpts, ChatResult } from '../src/core/ai/gateway.ts';

let engine: PGLiteEngine;

beforeAll(async () => {
  engine = new PGLiteEngine();
  await engine.connect({});
  // Pin the legacy 1536-d schema regardless of shard neighbors (mirrors
  // test/cycle-consolidate.test.ts's rationale).
  configureGateway({
    embedding_model: 'openai:text-embedding-3-large',
    embedding_dimensions: 1536,
    env: { ...process.env },
  });
  await engine.initSchema();
}, 60000);

afterAll(async () => {
  await engine.disconnect();
});

beforeEach(async () => {
  await resetPgliteState(engine);
});

// ─── Helpers ─────────────────────────────────────────────────────────

/** Build a 1536-d pgvector literal with the given sparse (index -> value) entries. */
function vec(entries: Record<number, number>): string {
  const dims = 1536;
  const arr = new Array(dims).fill(0);
  for (const [i, v] of Object.entries(entries)) arr[Number(i)] = v;
  return '[' + arr.join(',') + ']';
}

/** Seed an inbox note page, backdated by `ageMinutes` (default: past the 20m debounce). */
async function seedNote(slug: string, title: string, body: string, ageMinutes = 30): Promise<number> {
  const page = await engine.putPage(slug, { type: 'note', title, compiled_truth: body });
  if (ageMinutes !== 0) {
    await engine.executeRaw(
      `UPDATE pages SET updated_at = now() - ($2 || ' minutes')::interval WHERE slug = $1`,
      [slug, ageMinutes],
    );
  }
  return page.id;
}

async function addChunk(pageId: number, vector: string, model = 'test-model'): Promise<void> {
  await engine.executeRaw(
    `INSERT INTO content_chunks (page_id, chunk_index, chunk_text, chunk_source, embedding, model, modality)
     VALUES ($1, 0, 'chunk', 'compiled_truth', $2::vector, $3, 'text')`,
    [pageId, vector, model],
  );
}

/** Two obviously-related "alpha" notes + two obviously-related "beta" notes + one singleton. */
async function seedTwoClustersAndSingleton(ageMinutes = 30): Promise<void> {
  const a1 = await seedNote('inbox/alpha-1', 'Alpha One', 'Notes about the alpha project kickoff.', ageMinutes);
  const a2 = await seedNote('inbox/alpha-2', 'Alpha Two', 'More notes about the alpha project.', ageMinutes);
  const b1 = await seedNote('inbox/beta-1', 'Beta One', 'Notes about the beta redesign.', ageMinutes);
  const b2 = await seedNote('inbox/beta-2', 'Beta Two', 'More notes about the beta redesign.', ageMinutes);
  const g1 = await seedNote('inbox/gamma-1', 'Gamma', 'An unrelated one-off thought.', ageMinutes);
  await addChunk(a1, vec({ 0: 1 }));
  await addChunk(a2, vec({ 0: 0.95, 5: 0.05 }));
  await addChunk(b1, vec({ 1: 1 }));
  await addChunk(b2, vec({ 1: 0.95, 6: 0.05 }));
  await addChunk(g1, vec({ 2: 1 }));
}

function stubChat(labels: Array<{ label: string; slug: string }>): (opts: ChatOpts) => Promise<ChatResult> {
  let i = 0;
  return async (_opts: ChatOpts) => {
    const pick = labels[Math.min(i, labels.length - 1)];
    i++;
    return {
      text: JSON.stringify(pick),
      blocks: [{ type: 'text', text: JSON.stringify(pick) }],
      stopReason: 'end',
      usage: { input_tokens: 50, output_tokens: 20, cache_read_tokens: 0, cache_creation_tokens: 0 },
      model: 'test:model',
      providerId: 'test',
    };
  };
}

async function setLive(): Promise<void> {
  await engine.setConfig('cycle.cluster_notes.dry_run', 'false');
}

async function conceptPages(): Promise<Array<{ slug: string; frontmatter: Record<string, unknown> }>> {
  const rows = await engine.executeRaw<{ slug: string; frontmatter: Record<string, unknown> }>(
    `SELECT slug, frontmatter FROM pages WHERE type = 'concept' AND deleted_at IS NULL ORDER BY slug`,
  );
  return rows;
}

async function clusterLinks(): Promise<Array<{ from_slug: string; to_slug: string }>> {
  const rows = await engine.executeRaw<{ from_slug: string; to_slug: string }>(
    `SELECT f.slug AS from_slug, t.slug AS to_slug
       FROM links l JOIN pages f ON f.id = l.from_page_id JOIN pages t ON t.id = l.to_page_id
      WHERE l.link_source = 'cluster' ORDER BY from_slug, to_slug`,
  );
  return rows;
}

const ALPHA_BETA_LABELS = [
  { label: 'Alpha Project', slug: 'alpha-project' },
  { label: 'Beta Redesign', slug: 'beta-redesign' },
];

describe('cluster_notes — real pglite (no seams beyond _chat)', () => {
  test('(a) corpus-hash gate: unchanged note set -> skipped, no clustering', async () => {
    await seedTwoClustersAndSingleton();
    await setLive();
    const chat = stubChat(ALPHA_BETA_LABELS);

    const first = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(first.status).toBe('ok');
    expect(first.details.concepts_written).toBe(2);
    const afterFirst = await conceptPages();
    expect(afterFirst.length).toBe(2);

    const second = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(second.status).toBe('skipped');
    expect(second.details.reason).toBe('corpus_unchanged');
    expect(second.details.clusters_total).toBeUndefined();

    const afterSecond = await conceptPages();
    expect(afterSecond.length).toBe(2); // unchanged — no reclustering happened
  });

  test('(b) debounce: newest inbox note within the window -> skipped', async () => {
    // ageMinutes=0 leaves updated_at at "now" (< default 20m debounce).
    await seedTwoClustersAndSingleton(0);
    await setLive();
    const chat = stubChat(ALPHA_BETA_LABELS);

    const r = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(r.status).toBe('skipped');
    expect(r.details.reason).toBe('debounce');

    const pages = await conceptPages();
    expect(pages.length).toBe(0);
  });

  test('(c) clustering groups related notes; unrelated notes stay singletons', async () => {
    await seedTwoClustersAndSingleton();
    await setLive();
    const chat = stubChat(ALPHA_BETA_LABELS);

    const r = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(r.status).toBe('ok');
    expect(r.details.clusters_total).toBe(2); // alpha + beta; gamma is a singleton, unclustered

    const pages = await conceptPages();
    expect(pages.length).toBe(2);
    const memberCounts = pages.map((p) => p.frontmatter.member_count).sort();
    expect(memberCounts).toEqual([2, 2]);

    const links = await clusterLinks();
    expect(links.length).toBe(4); // 2 members x 2 clusters
    const linkedSlugs = new Set(links.map((l) => l.from_slug));
    expect(linkedSlugs.has('inbox/alpha-1')).toBe(true);
    expect(linkedSlugs.has('inbox/alpha-2')).toBe(true);
    expect(linkedSlugs.has('inbox/beta-1')).toBe(true);
    expect(linkedSlugs.has('inbox/beta-2')).toBe(true);
    // The singleton never got a cluster link.
    expect(linkedSlugs.has('inbox/gamma-1')).toBe(false);
    // Each note pair points to the SAME concept — grouping, not just linking.
    const byTarget = new Map<string, string[]>();
    for (const l of links) byTarget.set(l.to_slug, [...(byTarget.get(l.to_slug) ?? []), l.from_slug]);
    expect(byTarget.size).toBe(2);
    const groups = [...byTarget.values()].map((g) => g.sort());
    expect(groups).toContainEqual(['inbox/alpha-1', 'inbox/alpha-2']);
    expect(groups).toContainEqual(['inbox/beta-1', 'inbox/beta-2']);
  });

  test('(d) dry-run writes nothing', async () => {
    await seedTwoClustersAndSingleton();
    // dry_run left at its default (true) — do NOT call setLive().
    const chat = stubChat(ALPHA_BETA_LABELS);

    const r = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(r.status).toBe('ok');
    expect(r.details.dry_run).toBe(true);
    expect(r.details.clusters_total).toBe(2);

    const pages = await conceptPages();
    expect(pages.length).toBe(0);
    const links = await clusterLinks();
    expect(links.length).toBe(0);
  });

  test('(e) a new note only re-labels the affected cluster (member-hash gate)', async () => {
    await seedTwoClustersAndSingleton();
    await setLive();
    const chat1 = stubChat(ALPHA_BETA_LABELS);

    const first = await runPhaseClusterNotes(engine, { _chat: chat1 });
    expect(first.status).toBe('ok');
    expect(first.details.llm_calls).toBe(2); // both clusters new -> both labeled

    // Add a third alpha-family note. This changes alpha's member-hash (and
    // the corpus hash) but leaves beta untouched.
    const a3 = await seedNote('inbox/alpha-3', 'Alpha Three', 'Yet more alpha project notes.', 30);
    await addChunk(a3, vec({ 0: 0.9, 7: 0.1 }));

    const chat2 = stubChat([{ label: 'Alpha Project (updated)', slug: 'alpha-project' }]);
    const second = await runPhaseClusterNotes(engine, { _chat: chat2 });
    expect(second.status).toBe('ok');
    expect(second.details.clusters_total).toBe(2);
    expect(second.details.llm_calls).toBe(1); // only alpha (changed) hit the LLM
    expect(second.details.clusters_cached).toBe(1); // beta reused its cached label

    const pages = await conceptPages();
    expect(pages.length).toBe(2); // still exactly one concept page per cluster
    const alphaPage = pages.find((p) => p.slug === 'concepts/alpha-project')!;
    expect(alphaPage).toBeDefined();
    expect(alphaPage.frontmatter.member_count).toBe(3);
    expect((alphaPage.frontmatter.members as string[]).sort()).toEqual([
      'inbox/alpha-1',
      'inbox/alpha-2',
      'inbox/alpha-3',
    ]);
  });

  test('(f) idempotent re-run creates no duplicate concept pages or links', async () => {
    await seedTwoClustersAndSingleton();
    await setLive();
    const chat = stubChat(ALPHA_BETA_LABELS);

    const first = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(first.status).toBe('ok');
    expect(first.details.concepts_written).toBe(2);
    expect(first.details.links_added).toBe(4);

    const pagesAfterFirst = await conceptPages();
    const linksAfterFirst = await clusterLinks();
    expect(pagesAfterFirst.length).toBe(2);
    expect(linksAfterFirst.length).toBe(4);

    // Force a second write pass over the SAME clusters (simulates a re-run
    // triggered outside the corpus-hash gate) by clearing only the corpus
    // stamp; the member-hash label cache is untouched, so this should be a
    // pure idempotency check on putPage/addLink, not a re-label.
    await engine.unsetConfig('cycle.cluster_notes.corpus_hash');
    const second = await runPhaseClusterNotes(engine, { _chat: stubChat(ALPHA_BETA_LABELS) });
    expect(second.status).toBe('ok');
    expect(second.details.llm_calls).toBe(0); // both clusters still cached
    expect(second.details.concepts_written).toBe(2); // re-upserted, not re-created
    expect(second.details.links_added).toBe(4); // re-added idempotently (ON CONFLICT)

    const pagesAfterSecond = await conceptPages();
    const linksAfterSecond = await clusterLinks();
    expect(pagesAfterSecond.length).toBe(2); // no duplicate concept pages
    expect(pagesAfterSecond.map((p) => p.slug).sort()).toEqual(pagesAfterFirst.map((p) => p.slug).sort());
    expect(linksAfterSecond.length).toBe(4); // no duplicate links
  });
});
