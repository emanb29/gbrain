/**
 * v0.42 — cycle phase `cluster_notes`: collision / cache-merge regression tests.
 *
 * Real-pglite (no seams beyond `_chat`) reproductions for two high-severity
 * data-integrity bugs:
 *
 *   BUG 1 (data loss): a concept-slug collision silently overwrites a
 *     pre-existing `concepts/<slug>` page owned by another writer
 *     (synthesize_concepts). The fix must never clobber a page cluster_notes
 *     does not own; it disambiguates to a fresh slug and stays idempotent for
 *     the same member set.
 *
 *   BUG 2 (duplicate pages + orphans): the `cluster_hashes` label cache is
 *     OVERWRITTEN with only the clusters that fully formed this run, so a
 *     transiently-unembedded cluster's entry is evicted; when it re-forms it
 *     misses the cache, gets a fresh nondeterministic label, and writes a
 *     SECOND concept page for the same member set. The fix must MERGE the
 *     cache, never evicting an unchanged cluster's entry.
 *
 * Harness mirrors test/cluster-notes-pglite.test.ts verbatim (shared PGLite
 * engine + resetPgliteState per test; only the LLM is stubbed via `_chat`).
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

// ─── Helpers (copied from test/cluster-notes-pglite.test.ts) ──────────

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

/** All live concept pages with their frontmatter + body. */
async function conceptPages(): Promise<Array<{ slug: string; compiled_truth: string; frontmatter: Record<string, unknown> }>> {
  return engine.executeRaw<{ slug: string; compiled_truth: string; frontmatter: Record<string, unknown> }>(
    `SELECT slug, compiled_truth, frontmatter FROM pages WHERE type = 'concept' AND deleted_at IS NULL ORDER BY slug`,
  );
}

/** Just the concept pages cluster_notes owns (synthesized_by = 'cluster_notes'). */
async function clusterNotesPages(): Promise<Array<{ slug: string; frontmatter: Record<string, unknown> }>> {
  const rows = await conceptPages();
  return rows.filter((r) => r.frontmatter?.synthesized_by === 'cluster_notes');
}

/** The persisted label/lineage cache (member-hash -> {slug,label,members}). */
async function clusterHashCache(): Promise<Record<string, { slug: string; label: string; members?: string[] }>> {
  const raw = await engine.getConfig('cycle.cluster_notes.cluster_hashes');
  return raw ? JSON.parse(raw) : {};
}

// ─── BUG 1: slug collision must not overwrite a foreign page ──────────

describe('cluster_notes BUG 1 — concept-slug collision must not clobber a pre-existing page', () => {
  test('a colliding slug is disambiguated; the synthesize_concepts page survives untouched', async () => {
    // Pre-existing page written by the IMMEDIATELY-PRECEDING synthesize_concepts
    // phase into the SAME concepts/ namespace.
    await engine.putPage('concepts/work-notes', {
      type: 'concept',
      title: 'Work Notes',
      compiled_truth: 'IMPORTANT PRE-EXISTING CONTENT',
      frontmatter: {
        type: 'concept',
        synthesized_by: 'synthesize_concepts-v0.41',
        tier: 'gold',
        composite_score: 99,
      },
      timeline: '',
    });

    // Two inbox notes that cluster together and whose LLM label slugifies to
    // the SAME 'work-notes' slug.
    const w1 = await seedNote('inbox/work-1', 'Work One', 'Notes about the work project.', 30);
    const w2 = await seedNote('inbox/work-2', 'Work Two', 'More notes about the work project.', 30);
    await addChunk(w1, vec({ 0: 1 }));
    await addChunk(w2, vec({ 0: 0.97, 3: 0.03 }));

    await setLive();
    const chat = stubChat([{ label: 'Work Notes', slug: 'work-notes' }]);

    const r = await runPhaseClusterNotes(engine, { _chat: chat });
    expect(r.status).toBe('ok');
    expect(r.details.clusters_total).toBe(1);
    expect(r.details.concepts_written).toBe(1);

    // The pre-existing foreign page MUST be untouched (BUG 1 core assertion).
    const preexisting = await engine.getPage('concepts/work-notes');
    expect(preexisting).not.toBeNull();
    expect(preexisting!.frontmatter.synthesized_by).toBe('synthesize_concepts-v0.41');
    expect(preexisting!.frontmatter.tier).toBe('gold');
    expect(preexisting!.frontmatter.composite_score).toBe(99);
    expect(preexisting!.compiled_truth).toBe('IMPORTANT PRE-EXISTING CONTENT');

    // cluster_notes wrote its concept to a DISAMBIGUATED slug instead.
    const ours = await clusterNotesPages();
    expect(ours.length).toBe(1);
    expect(ours[0].slug).not.toBe('concepts/work-notes');
    expect(ours[0].slug).toBe('concepts/work-notes-2');
    expect(ours[0].frontmatter.member_count).toBe(2);
    expect((ours[0].frontmatter.members as string[]).slice().sort()).toEqual([
      'inbox/work-1',
      'inbox/work-2',
    ]);
  });

  test('re-running the SAME cluster lands on the SAME disambiguated page (idempotent, no churn)', async () => {
    await engine.putPage('concepts/work-notes', {
      type: 'concept',
      title: 'Work Notes',
      compiled_truth: 'IMPORTANT PRE-EXISTING CONTENT',
      frontmatter: { type: 'concept', synthesized_by: 'synthesize_concepts-v0.41', tier: 'gold', composite_score: 99 },
      timeline: '',
    });
    const w1 = await seedNote('inbox/work-1', 'Work One', 'Notes about the work project.', 30);
    const w2 = await seedNote('inbox/work-2', 'Work Two', 'More notes about the work project.', 30);
    await addChunk(w1, vec({ 0: 1 }));
    await addChunk(w2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    const first = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Work Notes', slug: 'work-notes' }]) });
    expect(first.status).toBe('ok');

    // Force a second write pass over the SAME cluster by clearing only the
    // corpus stamp (member-hash label cache untouched).
    await engine.unsetConfig('cycle.cluster_notes.corpus_hash');
    const second = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Work Notes', slug: 'work-notes' }]) });
    expect(second.status).toBe('ok');

    // Still exactly ONE cluster_notes page, still at work-notes-2 — no
    // work-notes-3 churn — and the foreign page is still intact.
    const ours = await clusterNotesPages();
    expect(ours.length).toBe(1);
    expect(ours[0].slug).toBe('concepts/work-notes-2');
    const preexisting = await engine.getPage('concepts/work-notes');
    expect(preexisting!.frontmatter.synthesized_by).toBe('synthesize_concepts-v0.41');
    expect(preexisting!.compiled_truth).toBe('IMPORTANT PRE-EXISTING CONTENT');
  });

  test('a slug owned by a DIFFERENT live cluster is not clobbered even when the colliding cluster resolves first', async () => {
    // Run 1: cluster Z claims 'concepts/shared'.
    const z1 = await seedNote('inbox/z1', 'Zeta One', 'Notes about the zeta theme.', 30);
    const z2 = await seedNote('inbox/z2', 'Zeta Two', 'More notes about the zeta theme.', 30);
    await addChunk(z1, vec({ 0: 1 }));
    await addChunk(z2, vec({ 0: 0.97, 5: 0.03 }));
    await setLive();

    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Shared', slug: 'shared' }]) });
    expect(run1.status).toBe('ok');
    const zPage1 = await engine.getPage('concepts/shared');
    expect((zPage1!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/z1', 'inbox/z2']);

    // Run 2: a NEW cluster A whose LLM label also slugifies to 'shared'. 'inbox/a1'
    // sorts before 'inbox/z1', so A is processed FIRST — usedSlugs is still empty
    // when A resolves, so only the currentMemberHashes guard (rule 5) stops A from
    // clobbering Z's still-live page.
    const a1 = await seedNote('inbox/a1', 'Alpha One', 'Notes about the alpha theme.', 30);
    const a2 = await seedNote('inbox/a2', 'Alpha Two', 'More notes about the alpha theme.', 30);
    await addChunk(a1, vec({ 1: 1 }));
    await addChunk(a2, vec({ 1: 0.97, 6: 0.03 }));

    const run2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Shared', slug: 'shared' }]) });
    expect(run2.status).toBe('ok');
    expect(run2.details.clusters_total).toBe(2);
    expect(run2.details.llm_calls).toBe(1); // only the new cluster A hit the LLM
    expect(run2.details.clusters_cached).toBe(1); // Z reused its cached label

    // Z still owns 'concepts/shared' with its ORIGINAL member set — untouched.
    const zPage2 = await engine.getPage('concepts/shared');
    expect((zPage2!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/z1', 'inbox/z2']);
    // A was disambiguated to a fresh slug instead of clobbering Z.
    const aPage = await engine.getPage('concepts/shared-2');
    expect(aPage).not.toBeNull();
    expect(aPage!.frontmatter.synthesized_by).toBe('cluster_notes');
    expect((aPage!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/a1', 'inbox/a2']);

    // Exactly two cluster_notes pages, one per live cluster — no orphan.
    const ours = await clusterNotesPages();
    expect(ours.map((p) => p.slug).sort()).toEqual(['concepts/shared', 'concepts/shared-2']);
  });
});

// ─── BUG 2: label cache must be merged, not overwritten ───────────────

describe('cluster_notes BUG 2 — cluster_hashes cache must merge, not evict transiently-absent clusters', () => {
  // NOTE: all three steps share one test body — resetPgliteState runs per-test
  // (beforeEach), so splitting the steps would wipe the step-1 concept page and
  // the persisted cache the later steps depend on.
  test('a transient re-chunk gap must not orphan a re-forming cluster into a duplicate page', async () => {
    // Step 1: two related notes form cluster A; label + cache it.
    const a1 = await seedNote('inbox/a1', 'Alpha One', 'Notes about topic A.', 30);
    const a2 = await seedNote('inbox/a2', 'Alpha Two', 'More notes about topic A.', 30);
    await addChunk(a1, vec({ 0: 1 }));
    await addChunk(a2, vec({ 0: 0.97, 4: 0.03 }));
    await setLive();

    const step1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Topic A', slug: 'topic-a' }]) });
    expect(step1.status).toBe('ok');
    expect(step1.details.clusters_total).toBe(1);
    expect(step1.details.concepts_written).toBe(1);
    let pages = await conceptPages();
    expect(pages.length).toBe(1);
    expect(pages[0].slug).toBe('concepts/topic-a');

    // Step 2: add an unrelated note (changes corpus_hash) AND drop a1's chunk
    // (transient re-chunk gap). Now only a2 + b1 are embedded and they don't
    // cluster -> zero clusters this run. The buggy code overwrites the cache
    // with {} here, evicting H(a1,a2) even though a1/a2 are unchanged.
    const b1 = await seedNote('inbox/b1', 'Beta One', 'An unrelated one-off thought.', 30);
    await addChunk(b1, vec({ 1: 1 }));
    await engine.executeRaw(`DELETE FROM content_chunks WHERE page_id = $1`, [a1]);

    const step2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Nope', slug: 'nope' }]) });
    // Sanity: the repro really did produce a coverage-incomplete, zero-cluster run.
    expect(step2.details.coverage_complete).toBe(false);
    expect(step2.details.clusters_total).toBe(0);

    // Step 3: restore a1's embedding. a1+a2 re-form the SAME cluster (same
    // member_hash). With a MERGED cache the cached 'Topic A' label is reused
    // (no LLM, no new page). With the buggy overwrite the cache miss forces a
    // fresh label -> a SECOND concept page for one unchanged cluster.
    await addChunk(a1, vec({ 0: 1 }));
    const step3 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Topic A Renamed', slug: 'topic-a-renamed' }]) });
    expect(step3.status).toBe('ok');
    expect(step3.details.clusters_total).toBe(1);
    // Behavioral core of BUG 2: the re-formed cluster reused its cached label.
    expect(step3.details.llm_calls).toBe(0);
    expect(step3.details.clusters_cached).toBe(1);

    // Exactly ONE concept page for the one unchanged cluster — no orphan.
    pages = await conceptPages();
    expect(pages.length).toBe(1);
    expect(pages[0].slug).toBe('concepts/topic-a');
  });
});

// ─── R1: a drifted (grown/shrunk) cluster reconciles by member-set lineage ────

describe('cluster_notes R1 — a drifted cluster updates its page in place, never duplicates', () => {
  test('growth + a DIFFERENT relabel reconciles by lineage (no second page, no orphan, cache pruned)', async () => {
    // A theme of two notes — clustered, labeled, and cached at slug S1.
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about the growth theme.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about the growth theme.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Growth Theme', slug: 'growth-theme' }]) });
    expect(run1.status).toBe('ok');
    expect(run1.details.concepts_written).toBe(1);

    const afterRun1 = await clusterNotesPages();
    expect(afterRun1.length).toBe(1);
    expect(afterRun1[0].slug).toBe('concepts/growth-theme');
    expect(afterRun1[0].frontmatter.member_count).toBe(2);

    const cache1 = await clusterHashCache();
    const keys1 = Object.keys(cache1);
    expect(keys1.length).toBe(1);
    const oldHash = keys1[0];
    expect(cache1[oldHash].slug).toBe('growth-theme');
    // Lineage is persisted on the cache entry — the R1 reconciliation key.
    expect((cache1[oldHash].members ?? []).slice().sort()).toEqual(['inbox/g1', 'inbox/g2']);

    // The theme GROWS by one member -> member_hash changes -> exact cache MISS.
    // The LLM is stubbed to relabel to a DIFFERENT slug. Pre-fix, this minted a
    // SECOND concepts/ page and orphaned the original (the R1 bug).
    const g3 = await seedNote('inbox/g3', 'Growth Three', 'Yet more growth theme notes.', 30);
    await addChunk(g3, vec({ 0: 0.9, 7: 0.1 }));

    const run2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Growth Renamed', slug: 'growth-renamed' }]) });
    expect(run2.status).toBe('ok');
    expect(run2.details.clusters_total).toBe(1);
    expect(run2.details.llm_calls).toBe(1); // drift -> a fresh label is proposed
    expect(run2.details.concepts_written).toBe(1);

    // R1 core: still exactly ONE cluster_notes page, still at the ORIGINAL slug,
    // now carrying the grown member set + a REFRESHED label — updated in place.
    const ours = await clusterNotesPages();
    expect(ours.length).toBe(1);
    expect(ours[0].slug).toBe('concepts/growth-theme'); // lineage slug kept, NOT the relabel
    expect(ours[0].frontmatter.member_count).toBe(3);
    expect((ours[0].frontmatter.members as string[]).slice().sort()).toEqual([
      'inbox/g1',
      'inbox/g2',
      'inbox/g3',
    ]);
    expect(ours[0].frontmatter.theme_label).toBe('Growth Renamed'); // label refreshed in place
    // The would-be duplicate under the drifted slug was NEVER written.
    expect(await engine.getPage('concepts/growth-renamed')).toBeNull();

    // Cache pruning: the old member-hash was reconciled away -> dropped; the new
    // one took its place at the SAME slug. Bounded under drift, not accumulating.
    const cache2 = await clusterHashCache();
    const keys2 = Object.keys(cache2);
    expect(keys2.length).toBe(1);
    expect(keys2[0]).not.toBe(oldHash); // drifted to a new member-hash
    expect(cache2[oldHash]).toBeUndefined(); // old entry pruned (supersession)
    expect(cache2[keys2[0]].slug).toBe('growth-theme'); // lineage slug preserved
  });

  test('a SHRUNK cluster (member drops out) also reconciles in place, not just growth', async () => {
    // g1,g2,g3 cluster together and get labeled/written.
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about the shrink theme.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about the shrink theme.', 30);
    const g3 = await seedNote('inbox/g3', 'Growth Three', 'Yet more shrink theme notes.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));
    await addChunk(g3, vec({ 0: 0.9, 3: 0.1 }));
    await setLive();

    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Shrink Theme', slug: 'shrink-theme' }]) });
    expect(run1.status).toBe('ok');
    expect(run1.details.concepts_written).toBe(1);
    const afterRun1 = await clusterNotesPages();
    expect(afterRun1.length).toBe(1);
    expect(afterRun1[0].frontmatter.member_count).toBe(3);

    // g3 drifts far away in embedding space -> only g1,g2 cluster this run.
    // member_hash changes (2-member set) -> cache MISS -> LLM relabels to a
    // DIFFERENT slug. jaccard({g1,g2}, {g1,g2,g3}) = 2/3 >= 0.5 -> reconcile.
    await engine.executeRaw(`DELETE FROM content_chunks WHERE page_id = $1`, [g3]);
    await addChunk(g3, vec({ 20: 1 }));
    // Page content_hash is unaffected by an embedding-only change — force a
    // re-run past the cheap corpus-unchanged skip gate.
    await engine.unsetConfig('cycle.cluster_notes.corpus_hash');

    const run2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Shrink Renamed', slug: 'shrink-renamed' }]) });
    expect(run2.status).toBe('ok');
    expect(run2.details.llm_calls).toBe(1);

    const ours = await clusterNotesPages();
    expect(ours.length).toBe(1);
    expect(ours[0].slug).toBe('concepts/shrink-theme'); // original slug kept
    expect(ours[0].frontmatter.member_count).toBe(2);
    expect((ours[0].frontmatter.members as string[]).slice().sort()).toEqual(['inbox/g1', 'inbox/g2']);
    expect(ours[0].frontmatter.theme_label).toBe('Shrink Renamed');
    expect(await engine.getPage('concepts/shrink-renamed')).toBeNull();

    const cache = await clusterHashCache();
    expect(Object.keys(cache).length).toBe(1); // old 3-member entry pruned

    // R1-in-context transient-absence: g3 RETURNS to the cluster. Its old
    // 3-member cache entry was PRUNED by run2's supersession, so this is a
    // fresh cache MISS that must re-reconcile by lineage — not mint a
    // duplicate — proving pruning didn't reopen Bug 2 for a member that comes
    // back after being (from the cache's view) transiently absent.
    await engine.executeRaw(`DELETE FROM content_chunks WHERE page_id = $1`, [g3]);
    await addChunk(g3, vec({ 0: 0.9, 3: 0.1 }));
    await engine.unsetConfig('cycle.cluster_notes.corpus_hash');

    const run3 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Shrink Regrown', slug: 'shrink-regrown' }]) });
    expect(run3.status).toBe('ok');
    expect(run3.details.llm_calls).toBe(1);

    const finalPages = await clusterNotesPages();
    expect(finalPages.length).toBe(1); // still exactly one page — no duplicate
    expect(finalPages[0].slug).toBe('concepts/shrink-theme'); // identity preserved across shrink+regrow
    expect(finalPages[0].frontmatter.member_count).toBe(3);
    expect((finalPages[0].frontmatter.members as string[]).slice().sort()).toEqual(['inbox/g1', 'inbox/g2', 'inbox/g3']);
    expect(await engine.getPage('concepts/shrink-regrown')).toBeNull(); // no orphan under the fresh relabel

    const finalCache = await clusterHashCache();
    expect(Object.keys(finalCache).length).toBe(1); // still bounded, not accumulating
  });

  test('a genuinely DIFFERENT cluster (zero member overlap) does not reconcile with an unrelated lineage', async () => {
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about theme G.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about theme G.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Theme G', slug: 'theme-g' }]) });
    expect(run1.status).toBe('ok');

    // A wholly unrelated pair — no member overlap with g1/g2 whatsoever.
    const d1 = await seedNote('inbox/d1', 'Delta One', 'Notes about theme D.', 30);
    const d2 = await seedNote('inbox/d2', 'Delta Two', 'More notes about theme D.', 30);
    await addChunk(d1, vec({ 10: 1 }));
    await addChunk(d2, vec({ 10: 0.97, 13: 0.03 }));

    // G is a cache hit (unchanged) -> no LLM call for it; only D (new) calls the
    // LLM, regardless of which cluster is processed first alphabetically.
    const run2 = await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Theme D', slug: 'theme-d' }]),
    });
    expect(run2.status).toBe('ok');
    expect(run2.details.clusters_total).toBe(2);
    // The new cluster D mints its OWN page — it must not adopt G's slug/lineage.
    const ours = await clusterNotesPages();
    expect(ours.length).toBe(2);
    const gPage = ours.find((p) => (p.frontmatter.members as string[]).includes('inbox/g1'));
    const dPage = ours.find((p) => (p.frontmatter.members as string[]).includes('inbox/d1'));
    expect(gPage!.slug).toBe('concepts/theme-g');
    expect(dPage!.slug).toBe('concepts/theme-d');
    expect((dPage!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/d1', 'inbox/d2']);
  });

  test('a BELOW-THRESHOLD member swap (Jaccard < 0.5) does not reconcile — new page, old page untouched', async () => {
    // {g1,g2} labeled+written.
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about theme G.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about theme G.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();
    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Theme G', slug: 'theme-g' }]) });
    expect(run1.status).toBe('ok');

    // g2 leaves, x1/x2 join: new cluster {g1,x1,x2}. jaccard({g1,x1,x2},{g1,g2})
    // = 1/4 = 0.25 < 0.5 -> must NOT reconcile to theme-g's page; g1 also stops
    // clustering with g2 (g2 now sits alone, unclustered — a singleton, so it
    // simply drops out of this run's live clusters).
    const x1 = await seedNote('inbox/x1', 'Xi One', 'Notes about theme G, evolved far.', 30);
    const x2 = await seedNote('inbox/x2', 'Xi Two', 'More notes, theme G evolved far.', 30);
    await addChunk(x1, vec({ 9: 1 }));
    await addChunk(x2, vec({ 9: 0.97, 10: 0.03 }));
    // Move g1 itself onto x1/x2's axis (fully orthogonal to g2's axis) so g1
    // clusters with x1/x2 instead, and g2 is left a singleton (unclustered,
    // contract point 3) — no shared dimension means cos(g1,g2) = 0.
    await engine.executeRaw(`DELETE FROM content_chunks WHERE page_id = $1`, [g1]);
    await addChunk(g1, vec({ 9: 0.95, 11: 0.05 }));
    await engine.unsetConfig('cycle.cluster_notes.corpus_hash');

    const run2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Theme G Swapped', slug: 'theme-g-swapped' }]) });
    expect(run2.status).toBe('ok');
    expect(run2.details.llm_calls).toBe(1); // {g1,x1,x2} is a cache miss

    const ours = await clusterNotesPages();
    // theme-g's ORIGINAL page (still {g1,g2} on disk) untouched, plus a NEW
    // page for the swapped cluster — no in-place reconciliation across them.
    expect(ours.map((p) => p.slug).sort()).toEqual(['concepts/theme-g', 'concepts/theme-g-swapped']);
    const gPage = ours.find((p) => p.slug === 'concepts/theme-g')!;
    expect((gPage.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/g1', 'inbox/g2']);
    const swappedPage = ours.find((p) => p.slug === 'concepts/theme-g-swapped')!;
    expect((swappedPage.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/g1', 'inbox/x1', 'inbox/x2']);
  });

  test('cache pruning stays bounded across repeated drift cycles, not accumulating forever', async () => {
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about the bounded theme.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about the bounded theme.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Bounded V1', slug: 'bounded-v1' }]) });
    let cache = await clusterHashCache();
    expect(Object.keys(cache).length).toBe(1);

    // Drift the cluster three more times (adding one member each time, relabeling
    // each time). The cache must never grow past one live lineage entry.
    const extraSlugs = ['inbox/g3', 'inbox/g4', 'inbox/g5'];
    for (let i = 0; i < extraSlugs.length; i++) {
      const id = await seedNote(extraSlugs[i], `Growth ${i + 3}`, 'More bounded theme notes.', 30);
      await addChunk(id, vec({ 0: 0.9 - i * 0.05, [8 + i]: 0.1 + i * 0.05 }));
      await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: `Bounded V${i + 2}`, slug: `bounded-v${i + 2}` }]) });
      cache = await clusterHashCache();
      expect(Object.keys(cache).length).toBe(1); // never accumulates
    }

    const ours = await clusterNotesPages();
    expect(ours.length).toBe(1); // still exactly one page across all drift cycles
    expect(ours[0].slug).toBe('concepts/bounded-v1'); // original identity preserved
    expect(ours[0].frontmatter.member_count).toBe(5);
  });
});

// ─── R1 dry-run + legacy handling ──────────────────────────────────────

describe('cluster_notes R1 — dry-run inertness and legacy-page graceful handling', () => {
  test('dry-run: lineage reconciliation is computed/proposed and the cache/members are persisted, but ZERO pages/links are written', async () => {
    // dry_run defaults to true — do NOT call setLive().
    const g1 = await seedNote('inbox/g1', 'Growth One', 'Notes about the dry theme.', 30);
    const g2 = await seedNote('inbox/g2', 'Growth Two', 'More notes about the dry theme.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));

    const run1 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Dry Theme', slug: 'dry-theme' }]) });
    expect(run1.status).toBe('ok');
    expect(run1.details.dry_run).toBe(true);
    expect(run1.details.concepts_written).toBe(0);
    expect((await conceptPages()).length).toBe(0);

    const cache1 = await clusterHashCache();
    const keys1 = Object.keys(cache1);
    expect(keys1.length).toBe(1);
    expect(cache1[keys1[0]].slug).toBe('dry-theme');
    expect((cache1[keys1[0]].members ?? []).slice().sort()).toEqual(['inbox/g1', 'inbox/g2']);

    // Grow + drift-relabel, still in dry-run.
    const g3 = await seedNote('inbox/g3', 'Growth Three', 'Yet more dry theme notes.', 30);
    await addChunk(g3, vec({ 0: 0.9, 7: 0.1 }));

    const run2 = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'Dry Renamed', slug: 'dry-renamed' }]) });
    expect(run2.status).toBe('ok');
    expect(run2.details.dry_run).toBe(true);
    // Still zero page/link writes — the whole point of dry-run inertness.
    expect(run2.details.concepts_written).toBe(0);
    expect(run2.details.links_added).toBe(0);
    expect((await conceptPages()).length).toBe(0);

    // The lineage RESOLUTION still ran (bookkeeping/reporting), and the proposed
    // slug for the drifted cluster is the ORIGINAL lineage slug, not the fresh
    // relabel — proving dry-run mirrors exactly what a live flip would write.
    const proposed = run2.details.proposed as Array<{ slug: string; label: string; members: string[] }>;
    expect(proposed.length).toBe(1);
    expect(proposed[0].slug).toBe('dry-theme');
    expect(proposed[0].label).toBe('Dry Renamed');
    expect(proposed[0].members.slice().sort()).toEqual(['inbox/g1', 'inbox/g2', 'inbox/g3']);

    // Cache still updates + prunes in dry-run (bookkeeping, not a page write).
    const cache2 = await clusterHashCache();
    const keys2 = Object.keys(cache2);
    expect(keys2.length).toBe(1);
    expect(keys2[0]).not.toBe(keys1[0]);
    expect(cache2[keys2[0]].slug).toBe('dry-theme');
  });

  test('a legacy cache entry with no persisted member set is skipped gracefully — no crash, no mass-orphan', async () => {
    // Simulate a pre-R1 page + cache entry that predates lineage tracking: a
    // real concept page cluster_notes owns, but its cache entry has no `members`.
    await engine.putPage('concepts/legacy-theme', {
      type: 'concept',
      title: 'Legacy Theme',
      compiled_truth: 'legacy body',
      frontmatter: {
        type: 'concept',
        synthesized_by: 'cluster_notes',
        theme_label: 'Legacy Theme',
        member_count: 2,
        members: ['inbox/leg1', 'inbox/leg2'],
        member_hash: 'legacy-hash-does-not-match-anything',
      },
      timeline: '',
    });
    await engine.setConfig(
      'cycle.cluster_notes.cluster_hashes',
      JSON.stringify({ 'legacy-hash-does-not-match-anything': { slug: 'legacy-theme', label: 'Legacy Theme' } }),
    );

    // A brand-new, unrelated cluster forms this run.
    const n1 = await seedNote('inbox/n1', 'New One', 'Notes about a new theme.', 30);
    const n2 = await seedNote('inbox/n2', 'New Two', 'More notes about a new theme.', 30);
    await addChunk(n1, vec({ 15: 1 }));
    await addChunk(n2, vec({ 15: 0.97, 18: 0.03 }));
    await setLive();

    const run = await runPhaseClusterNotes(engine, { _chat: stubChat([{ label: 'New Theme', slug: 'new-theme' }]) });
    expect(run.status).toBe('ok'); // no crash

    // The legacy page is untouched (no mass-orphan, no clobber).
    const legacy = await engine.getPage('concepts/legacy-theme');
    expect(legacy).not.toBeNull();
    expect(legacy!.compiled_truth).toBe('legacy body');
    expect((legacy!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/leg1', 'inbox/leg2']);

    // The new cluster got its own fresh page — legacy's slug was never touched.
    const newPage = await engine.getPage('concepts/new-theme');
    expect(newPage).not.toBeNull();
    expect((newPage!.frontmatter.members as string[]).slice().sort()).toEqual(['inbox/n1', 'inbox/n2']);

    // The legacy (members-less) cache entry survives the merge untouched.
    const cache = await clusterHashCache();
    expect(cache['legacy-hash-does-not-match-anything']).toBeDefined();
    expect(cache['legacy-hash-does-not-match-anything'].slug).toBe('legacy-theme');
  });
});

// ─── R1-adjacent: rule-4 slug coincidence must not take over a dormant page ──

describe('cluster_notes rule 4 — an unrelated cluster must not claim a dormant cluster\'s page by slug coincidence', () => {
  test('a zero-overlap cluster whose label slugifies identically is disambiguated; the dormant page survives', async () => {
    // ── Run 1: cluster B forms and writes concepts/shared-name.
    const b1 = await seedNote('inbox/b1', 'B One', 'Beta theme, first note.', 30);
    const b2 = await seedNote('inbox/b2', 'B Two', 'Beta theme, second note.', 30);
    await addChunk(b1, vec({ 0: 1 }));
    await addChunk(b2, vec({ 0: 0.97, 3: 0.03 }));

    await setLive();
    const r1 = await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Shared Name', slug: 'shared-name' }]),
    });
    expect(r1.status).toBe('ok');

    const bPage = await engine.getPage('concepts/shared-name');
    expect(bPage).not.toBeNull();
    expect(bPage!.frontmatter.members).toEqual(['inbox/b1', 'inbox/b2']);

    // ── B goes DORMANT: its notes leave the inbox corpus entirely, so B's
    // cluster does not form this run. Its page persists (phase is additive).
    await engine.executeRaw(`UPDATE pages SET deleted_at = now() WHERE slug IN ('inbox/b1','inbox/b2')`);

    // ── Run 2: an UNRELATED cluster X (zero member overlap with B) whose fresh
    // LLM label happens to slugify to the very same 'shared-name'.
    const x1 = await seedNote('inbox/x1', 'X One', 'Xi theme, wholly unrelated.', 30);
    const x2 = await seedNote('inbox/x2', 'X Two', 'Xi theme, also unrelated.', 30);
    await addChunk(x1, vec({ 900: 1 }));
    await addChunk(x2, vec({ 900: 0.97, 903: 0.03 }));

    const r2 = await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Shared Name', slug: 'shared-name' }]),
    });
    expect(r2.status).toBe('ok');
    expect(r2.details.clusters_total).toBe(1);

    // CORE ASSERTION: B's dormant page is untouched — X must NOT have claimed it.
    const bAfter = await engine.getPage('concepts/shared-name');
    expect(bAfter).not.toBeNull();
    expect(bAfter!.frontmatter.members).toEqual(['inbox/b1', 'inbox/b2']);
    expect(bAfter!.frontmatter.member_count).toBe(2);
    expect(bAfter!.frontmatter.member_hash).toBe(bPage!.frontmatter.member_hash);

    // X was disambiguated onto its own page.
    const xAfter = await engine.getPage('concepts/shared-name-2');
    expect(xAfter).not.toBeNull();
    expect(xAfter!.frontmatter.members).toEqual(['inbox/x1', 'inbox/x2']);

    // Exactly two cluster_notes pages: no clobber, no merge.
    const owned = await clusterNotesPages();
    expect(owned.map((p) => p.slug).sort()).toEqual(['concepts/shared-name', 'concepts/shared-name-2']);
  });

  test('a DRIFTED cluster (high overlap) still reconciles in place — the guard does not block lineage', async () => {
    // Guard must not over-fire: a grown cluster whose label drifts to a NEW slug
    // still inherits its old page via lineage, and rule 4 must let it claim.
    const g1 = await seedNote('inbox/g1', 'G One', 'Gamma theme note one.', 30);
    const g2 = await seedNote('inbox/g2', 'G Two', 'Gamma theme note two.', 30);
    await addChunk(g1, vec({ 0: 1 }));
    await addChunk(g2, vec({ 0: 0.97, 3: 0.03 }));

    await setLive();
    await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Morning Pages', slug: 'morning-pages' }]),
    });
    expect((await engine.getPage('concepts/morning-pages'))).not.toBeNull();

    // Cluster GROWS (2 -> 3, Jaccard 2/3 = 0.67 >= 0.5) and the label DRIFTS.
    const g3 = await seedNote('inbox/g3', 'G Three', 'Gamma theme note three.', 30);
    await addChunk(g3, vec({ 0: 0.96, 3: 0.04 }));

    const r = await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Daily Journaling', slug: 'daily-journaling' }]),
    });
    expect(r.status).toBe('ok');

    // ONE page, pinned at the original slug, updated in place. Zero orphans.
    const owned = await clusterNotesPages();
    expect(owned.map((p) => p.slug)).toEqual(['concepts/morning-pages']);
    const page = await engine.getPage('concepts/morning-pages');
    expect(page!.frontmatter.member_count).toBe(3);
    expect(page!.frontmatter.members).toEqual(['inbox/g1', 'inbox/g2', 'inbox/g3']);
    expect(page!.frontmatter.theme_label).toBe('Daily Journaling');
    expect(await engine.getPage('concepts/daily-journaling')).toBeNull();
  });
});

// ─── Degraded-label integrity: never persist a fallback label ─────────

describe('cluster_notes — a cluster with no trustworthy label is DEFERRED, never guessed', () => {
  test('chat unavailable: no page, no cache entry, no corpus stamp; retried and labeled once chat returns', async () => {
    const n1 = await seedNote('inbox/d1', 'Having the first symbol along a slotline be required for the big win', 'Slot anticipation note one.', 30);
    const n2 = await seedNote('inbox/d2', 'Wilds trigger a respin on the final reel', 'Slot anticipation note two.', 30);
    await addChunk(n1, vec({ 0: 1 }));
    await addChunk(n2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    // ── Run 1: NO `_chat` seam and no configured chat model -> chat unavailable.
    // Pre-fix this minted `concepts/having-the-first-symbol-along-a-slotline-...`
    // from deterministicLabel() and cached it forever.
    const r1 = await runPhaseClusterNotes(engine, {});
    expect(r1.status).toBe('warn');
    expect(r1.details.chat_available).toBe(false);
    expect(r1.details.clusters_total).toBe(1);
    expect(r1.details.clusters_deferred).toBe(1);
    expect((r1.details.deferred as Array<{ reason: string }>)[0].reason).toBe('chat_unavailable');

    // Nothing written, nothing cached, nothing named.
    expect(r1.details.concepts_written).toBe(0);
    expect(await clusterNotesPages()).toHaveLength(0);
    expect(await clusterHashCache()).toEqual({});

    // CRITICAL: the corpus stamp is WITHHELD, so the next run does not
    // short-circuit on `corpus_unchanged` and strand the cluster forever.
    expect(await engine.getConfig('cycle.cluster_notes.corpus_hash')).toBeNull();

    // ── Run 2: chat is back. The SAME corpus must be reprocessed and labeled.
    const r2 = await runPhaseClusterNotes(engine, {
      _chat: stubChat([{ label: 'Anticipatory Slot Mechanics', slug: 'anticipatory-slot-mechanics' }]),
    });
    expect(r2.status).toBe('ok');
    expect(r2.details.clusters_deferred).toBe(0);
    expect(r2.details.llm_calls).toBe(1);
    expect(r2.details.concepts_written).toBe(1);

    // The good label wins, and no garbage slug was ever minted.
    const owned = await clusterNotesPages();
    expect(owned.map((p) => p.slug)).toEqual(['concepts/anticipatory-slot-mechanics']);
    expect(await engine.getPage('concepts/having-the-first-symbol-along-a-slotline-be-required-for-the')).toBeNull();

    // Now that every cluster is labeled, the stamp lands and the run is stable.
    expect(await engine.getConfig('cycle.cluster_notes.corpus_hash')).not.toBeNull();
  });

  test('a per-cluster LLM failure defers that cluster instead of caching a guessed label', async () => {
    const n1 = await seedNote('inbox/e1', 'Theme note one', 'Body one.', 30);
    const n2 = await seedNote('inbox/e2', 'Theme note two', 'Body two.', 30);
    await addChunk(n1, vec({ 0: 1 }));
    await addChunk(n2, vec({ 0: 0.97, 3: 0.03 }));
    await setLive();

    const throwingChat = async () => { throw new Error('featherless 503'); };
    const r = await runPhaseClusterNotes(engine, { _chat: throwingChat as never });
    expect(r.status).toBe('warn');
    expect(r.details.clusters_deferred).toBe(1);
    expect((r.details.deferred as Array<{ reason: string }>)[0].reason).toBe('label_failed');
    expect(r.details.concepts_written).toBe(0);
    expect(await clusterNotesPages()).toHaveLength(0);
    expect(await clusterHashCache()).toEqual({});
    expect(await engine.getConfig('cycle.cluster_notes.corpus_hash')).toBeNull();
  });
});
