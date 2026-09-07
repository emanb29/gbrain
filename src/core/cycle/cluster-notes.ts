/**
 * v0.42 — cycle phase `cluster_notes` (global, pack-gated).
 *
 * Groups `inbox/*` notes by theme and upserts one labeled `concepts/<slug>`
 * page per cluster, linking each member note to the concept via a
 * `relates_to` edge (link_source='cluster'). Additive only: never deletes,
 * moves, or touches non-inbox pages. Dry-run by DEFAULT — writes nothing
 * (no pages, no links) until `cycle.cluster_notes.dry_run` is set false.
 *
 * Control flow (seven-point contract):
 *   1. Skip gate (BEFORE embeddings/LLM): corpus_hash = md5 over the sorted
 *      (slug, content_hash) pairs of inbox notes. One query. Stored WITH the
 *      mode it ran under ("<hash>:dry" | "<hash>:live") so a dry->live flip
 *      reads as changed and forces a real write pass. Unchanged -> 'skipped'.
 *   2. Debounce: skip if the newest inbox-note edit is within debounce_min
 *      minutes — lets a capture burst settle before clustering once.
 *   3. Cluster: mean-pool page-level chunk embeddings (pgvector), greedy cosine
 *      agglomeration against each cluster's running CENTROID at `threshold`
 *      (themes, looser than dedup), with a `diameter_floor` guard bounding
 *      cluster spread. See `clusterByCentroid`. Singletons stay unclustered.
 *   4. Per-cluster member-hash gate: md5 of each cluster's sorted member
 *      content_hashes keys a persisted label cache (`cluster_hashes`). The LLM
 *      is called ONLY for member-hashes not already in the cache — cost scales
 *      with CHANGED themes, not note count. The cache is persisted in BOTH
 *      modes, so a dry-run's proposed labels are reused for free on flip.
 *   5. Label + write (live mode): one gateway chat() call (configured
 *      chat_model — never hardcoded) yields a short theme label + slug; upsert
 *      `concepts/<slug>` (deterministic body/frontmatter → idempotent, no
 *      version churn) and add `relates_to` links (ON CONFLICT idempotent).
 *   6. Dry-run reports proposed clusters + labels and writes NO pages/links.
 *      Config bookkeeping (the corpus_hash + cluster_hashes gate state that
 *      point 1 and 4 themselves mandate) is still persisted — that is the gate
 *      mechanism, not a page write.
 *   7. Declared in gbrain-base-v2.yaml `phases:`; dispatched pack-gated +
 *      PHASE_SCOPE='global' + run-once, mirroring synthesize_concepts.
 *
 * Config keys (defaults explicit; convention mirrors `cycle.enrich_thin.*`):
 *   cycle.cluster_notes.dry_run       (true)   compute + report only; no page/link writes
 *   cycle.cluster_notes.debounce_min  (20)     skip if inbox edited within this many minutes
 *   cycle.cluster_notes.threshold      (0.76)  cosine-to-centroid threshold to join a theme
 *   cycle.cluster_notes.diameter_floor (0.70)  candidate must be within this of EVERY member
 *
 * Runtime state keys (persisted by the phase, not user config):
 *   cycle.cluster_notes.corpus_hash     "<md5>:<dry|live>" deterministic skip gate
 *   cycle.cluster_notes.cluster_hashes  JSON map member-hash -> {slug,label,members}
 *      label cache AND cluster-lineage store. `members` is the exact member
 *      note-slug SET the entry was written for — it lets a drifted (grown/shrunk)
 *      cluster reconcile to its EXISTING page by member-set overlap (R1 fix)
 *      instead of minting a duplicate. Superseded entries are pruned so the map
 *      stays bounded under nightly member-by-member drift.
 */

import { createHash } from "node:crypto";
import type { BrainEngine } from "../engine.ts";
import type { PhaseResult } from "../cycle.ts";
import type { ProgressReporter } from "../progress.ts";
import { chat as gatewayChat, isAvailable } from "../ai/gateway.ts";
import { tryParseEmbedding } from "../utils.ts";
import { cosineSimilarity } from "../facts/classify.ts";

const CFG_PREFIX = "cycle.cluster_notes";

export const DEFAULT_CLUSTER_NOTES_DRY_RUN = true;
export const DEFAULT_CLUSTER_NOTES_DEBOUNCE_MIN = 20;
export const DEFAULT_CLUSTER_NOTES_THRESHOLD = 0.76;

/**
 * Diameter guard for clusterByCentroid: a candidate must be within this cosine
 * of EVERY existing member. Bounds cluster diameter and breaks the centroid
 * chaining feedback loop. All-pairs baseline on a real 107-note inbox was mean
 * 0.638 / p99 0.737, so 0.70 constrains without being noise.
 */
export const DEFAULT_CLUSTER_NOTES_DIAMETER_FLOOR = 0.70;

/**
 * Jaccard threshold for reconciling a CHANGED cluster to a PRIOR cluster's page
 * by member-set overlap (R1 lineage fix). At/above it, a cluster whose exact
 * member-hash missed the cache is treated as the SAME theme evolved (grown or
 * shrunk) -> update its existing page in place, keep its slug. Below it, it is a
 * genuinely different cluster -> mint a new page.
 *
 * 0.5 = "more members shared than not". Rationale: clusters accrete member by
 * member across nights, so a theme growing from n to n+1 members has Jaccard
 * n/(n+1) >= 0.5 for every n >= 1 (smallest real cluster is 2 -> 2/3 ~= 0.67);
 * a single-swap or a >2x membership churn drops below 0.5 and is (correctly)
 * treated as a new theme. Jaccard is symmetric, so it guards equally against
 * spurious ADDS and DROPS — the exact false-merge/clobber class R1 must avoid.
 *
 * Note the deliberate asymmetry: the member-hash keys on member CONTENT hashes,
 * while lineage keys on member SLUGS. So a cluster whose membership is unchanged
 * but whose notes were EDITED also misses the cache and lands on this path — at
 * Jaccard 1.0, reconciling in place. An unchanged-and-unedited cluster hits the
 * cache and never reaches here.
 */
export const CLUSTER_NOTES_LINEAGE_OVERLAP = 0.5;

export interface ClusterNotesResolvedConfig {
  dryRun: boolean;
  debounceMin: number;
  threshold: number;
  diameterFloor: number;
}

async function loadCfg(engine: BrainEngine): Promise<ClusterNotesResolvedConfig> {
  const get = (k: string) => engine.getConfig(`${CFG_PREFIX}.${k}`);
  const [dryRunRaw, debounceRaw, thresholdRaw, floorRaw] = await Promise.all([
    get("dry_run"),
    get("debounce_min"),
    get("threshold"),
    get("diameter_floor"),
  ]);

  const dryRun = (() => {
    if (dryRunRaw == null) return DEFAULT_CLUSTER_NOTES_DRY_RUN;
    const v = dryRunRaw.trim().toLowerCase();
    return !["false", "0", "no", "off", ""].includes(v);
  })();

  const parseFloatOrDefault = (raw: string | null, fallback: number): number => {
    if (raw == null) return fallback;
    const n = parseFloat(raw);
    return Number.isFinite(n) && n > 0 ? n : fallback;
  };
  const parseIntOrDefault = (raw: string | null, fallback: number): number => {
    if (raw == null) return fallback;
    const n = parseInt(raw, 10);
    return Number.isFinite(n) && n >= 0 ? n : fallback;
  };

  return {
    dryRun,
    debounceMin: parseIntOrDefault(debounceRaw, DEFAULT_CLUSTER_NOTES_DEBOUNCE_MIN),
    threshold: parseFloatOrDefault(thresholdRaw, DEFAULT_CLUSTER_NOTES_THRESHOLD),
    diameterFloor: parseFloatOrDefault(floorRaw, DEFAULT_CLUSTER_NOTES_DIAMETER_FLOOR),
  };
}

// ─── Shapes ──────────────────────────────────────────────────────────

/** Cheap skip-gate stat computed in one query (points 1 + 2). */
interface CorpusStat {
  /** md5 over sorted `slug:content_hash` pairs of inbox notes. */
  corpusHash: string;
  /** Count of inbox notes (type='note', slug LIKE 'inbox/%', not deleted). */
  noteCount: number;
  /** Epoch-ms of the newest inbox-note `updated_at`; null when no notes. */
  maxUpdatedMs: number | null;
}

/** One inbox note reduced to a single mean-pooled page vector. */
interface NoteVec {
  slug: string;
  contentHash: string;
  /** Embedding model/column the vector lives in (cross-model cosine is meaningless). */
  model: string;
  title: string;
  snippet: string;
  vector: Float32Array;
}

interface ClusterLabel {
  slug: string;
  label: string;
}

/**
 * One `cluster_hashes` entry: a cached LLM label AND the cluster's lineage.
 * `members` is the exact member note-slug SET the entry was written for; it is
 * the persistent cluster identity used to reconcile a drifted cluster to this
 * entry's page (see resolveLineage). Absent on entries written before the R1
 * fix (legacy) — treated as unknown lineage (slug-based fallback, never crash).
 */
interface ClusterCacheEntry extends ClusterLabel {
  members?: string[];
}
type ClusterHashMap = Record<string, ClusterCacheEntry>;

export interface ClusterNotesPhaseOpts {
  dryRun?: boolean;
  yieldDuringPhase?: (() => Promise<void>) | undefined;
  progress?: ProgressReporter;
  /** Test seam: alternative chat function. */
  _chat?: typeof gatewayChat;
  /** Test seam: skip the corpus-stat query. */
  _corpusStat?: CorpusStat;
  /** Test seam: skip the embedding pull; cluster these note vectors directly. */
  _noteVecs?: NoteVec[];
}

const LABEL_SYSTEM = `You name a cluster of related personal notes with a short, specific theme.
Reply with ONLY a compact JSON object and nothing else:
{"label": "<2-5 word Title Case theme>", "slug": "<lowercase-kebab-case-slug>"}
The slug MUST be lowercase kebab-case derived from the label. No prose, no markdown fences.`;

// ─── Phase ───────────────────────────────────────────────────────────

export async function runPhaseClusterNotes(
  engine: BrainEngine,
  opts: ClusterNotesPhaseOpts = {},
): Promise<PhaseResult> {
  const chat = opts._chat ?? gatewayChat;
  const cfg = await loadCfg(engine);
  // Effective dry-run: honor BOTH the phase config gate (default TRUE) and the
  // cycle-wide `--dry-run`. Writes require the phase to be explicitly enabled
  // AND the cycle not to be in dry-run.
  const dryRun = cfg.dryRun || opts.dryRun === true;

  const skipped = (reason: string, summary: string, extra: Record<string, unknown> = {}): PhaseResult => ({
    phase: "cluster_notes",
    status: "skipped",
    duration_ms: 0,
    summary,
    details: { reason, dry_run: dryRun, ...extra },
  });

  // 1. Skip gate + debounce stat — one query, BEFORE any embeddings/LLM.
  let stat: CorpusStat;
  if (opts._corpusStat) {
    stat = opts._corpusStat;
  } else {
    try {
      const rows = await engine.executeRaw<{
        corpus_hash: string | null;
        note_count: number | string | null;
        max_updated_epoch: number | string | null;
      }>(
        `SELECT md5(string_agg(slug || ':' || COALESCE(content_hash, ''), ',' ORDER BY slug)) AS corpus_hash,
                COUNT(*)::int AS note_count,
                EXTRACT(EPOCH FROM MAX(updated_at)) AS max_updated_epoch
           FROM pages
          WHERE type = 'note' AND slug LIKE 'inbox/%' AND deleted_at IS NULL`,
      );
      const r = rows[0];
      stat = {
        corpusHash: r?.corpus_hash ?? "",
        noteCount: Number(r?.note_count ?? 0),
        maxUpdatedMs: r?.max_updated_epoch != null ? Number(r.max_updated_epoch) * 1000 : null,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return {
        phase: "cluster_notes",
        status: "fail",
        duration_ms: 0,
        summary: "cluster_notes: inbox corpus scan failed",
        details: { error: message, dry_run: dryRun },
        error: { class: "DatabaseError", code: "cluster_notes_scan_failed", message },
      };
    }
  }

  if (stat.noteCount === 0) {
    return skipped("no_inbox_notes", "cluster_notes: no inbox notes to cluster");
  }

  // Deterministic skip: stored "<hash>:<mode>" matches the current one. The
  // mode tag makes a dry->live flip read as changed (forcing a write pass).
  const modeTag = dryRun ? "dry" : "live";
  const currentStamp = `${stat.corpusHash}:${modeTag}`;
  const storedStamp = await engine.getConfig(`${CFG_PREFIX}.corpus_hash`);
  if (storedStamp != null && storedStamp === currentStamp) {
    return skipped(
      "corpus_unchanged",
      `cluster_notes: corpus unchanged (${stat.noteCount} inbox notes)`,
      { corpus_hash: stat.corpusHash, note_count: stat.noteCount },
    );
  }

  // Debounce: don't cluster mid-burst.
  if (stat.maxUpdatedMs != null) {
    const ageMs = Date.now() - stat.maxUpdatedMs;
    const debounceMs = cfg.debounceMin * 60_000;
    if (ageMs < debounceMs) {
      return skipped(
        "debounce",
        `cluster_notes: debounced (newest inbox edit ${Math.round(ageMs / 1000)}s ago < ${cfg.debounceMin}m)`,
        { debounce_min: cfg.debounceMin, seconds_since_last_edit: Math.round(ageMs / 1000) },
      );
    }
  }

  // 3. Pull page-level embeddings + cluster.
  let noteVecs: NoteVec[];
  try {
    noteVecs = opts._noteVecs ?? (await loadInboxNoteVectors(engine));
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      phase: "cluster_notes",
      status: "fail",
      duration_ms: 0,
      summary: "cluster_notes: embedding pull failed",
      details: { error: message, dry_run: dryRun },
      error: { class: "DatabaseError", code: "cluster_notes_embedding_failed", message },
    };
  }

  // Coverage: only stamp the corpus (enabling the cheap skip) once EVERY inbox
  // note is embedded. Otherwise a note captured this cycle (embed runs AFTER
  // cluster_notes) would be locked out until its content changed. Incomplete
  // coverage -> revisit next cycle; the LLM cache still prevents re-labeling.
  const coverageComplete = noteVecs.length === stat.noteCount;

  if (noteVecs.length < 2) {
    return skipped(
      "insufficient_embeddings",
      `cluster_notes: only ${noteVecs.length}/${stat.noteCount} inbox notes embedded — nothing to cluster yet`,
      { note_count: stat.noteCount, embedded_notes: noteVecs.length, coverage_complete: coverageComplete },
    );
  }

  // Partition by embedding model (same-space only), sort by slug for a
  // deterministic greedy grouping, then reuse consolidate's helper.
  const byModel = new Map<string, NoteVec[]>();
  for (const nv of noteVecs) {
    const arr = byModel.get(nv.model) ?? [];
    arr.push(nv);
    byModel.set(nv.model, arr);
  }
  const clusters: NoteVec[][] = [];
  for (const group of byModel.values()) {
    const sorted = [...group].sort((a, b) => a.slug.localeCompare(b.slug));
    for (const c of clusterByCentroid(sorted, (nv) => nv.vector, cfg.threshold, cfg.diameterFloor)) {
      if (c.length >= 2) clusters.push(c); // singletons left unclustered (contract 3)
    }
  }
  // Stable cluster order (by lowest member slug) for deterministic reporting.
  clusters.sort((a, b) => a[0].slug.localeCompare(b[0].slug));

  // 4. Per-cluster member-hash gate over the persisted label cache.
  const oldCache = await readClusterHashes(engine);
  const newCache: ClusterHashMap = {};
  const usedSlugs = new Set<string>();
  // Old cache entries reconciled-away by lineage this run (a drifted cluster
  // adopted their slug). Their member-hash no longer maps to any live cluster or
  // page, so they are pruned from the merged cache — this is what keeps the map
  // bounded under nightly drift. See the cache-write step.
  const supersededHashes = new Set<string>();
  // Member-hashes of EVERY cluster forming this run. Lets the slug resolver
  // tell a page owned by a still-live DIFFERENT cluster (must not clobber)
  // apart from a stale/evolved page of a cluster that no longer exists (safe
  // to update in place). See resolveConceptSlug.
  const currentMemberHashes = new Set(
    clusters.map((c) => md5(c.map((x) => x.contentHash).sort().join(","))),
  );
  // An injected `_chat` (tests) is always attemptable; production falls back to
  // the gateway-availability check so we don't fire N doomed calls with no
  // configured chat_model.
  const chatAvailable = opts._chat != null || isAvailable("chat");

  let llmCalls = 0;
  let cachedLabels = 0;
  let conceptsWritten = 0;
  let linksAdded = 0;
  const failures: Array<{ members: string[]; error: string }> = [];
  const proposed: Array<{ members: string[]; label: string; slug: string; changed: boolean }> = [];
  // Clusters skipped this run because no trustworthy label could be minted. They
  // write no page and no cache entry, and they withhold the corpus stamp so the
  // next run retries them. See the labeling block.
  const deferred: Array<{ members: string[]; reason: string }> = [];

  let lastYieldMs = Date.now();
  const maybeYield = async (): Promise<void> => {
    if (!opts.yieldDuringPhase) return;
    const now = Date.now();
    if (now - lastYieldMs < 30_000) return;
    lastYieldMs = now;
    try {
      await opts.yieldDuringPhase();
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`[cluster_notes] yieldDuringPhase failed (non-fatal): ${message}`);
    }
  };

  for (const cluster of clusters) {
    const members = cluster.map((c) => c.slug);
    const memberHash = md5(cluster.map((c) => c.contentHash).sort().join(","));

    let label: string;
    let slug: string;
    let changed: boolean;
    const cached = oldCache[memberHash];
    if (cached) {
      // Member-hash unchanged -> reuse the cached label, NO LLM (contract 4).
      label = cached.label;
      slug = cached.slug;
      changed = false;
      cachedLabels++;
    } else {
      // New/changed theme -> label it. NEVER persist a degraded label.
      //
      // A concept page's SLUG is sticky: once minted, R1 lineage deliberately
      // re-adopts it on every relabel — that is the entire point of lineage. So
      // a slug derived from a fallback label is PERMANENT: a later good label
      // refreshes the page title but can never rename the page. Worse, the
      // unconditional cache write below would store that fallback label, and the
      // next run's exact-hash cache HIT would suppress the very LLM call that
      // could have fixed it. One night of gateway unavailability would pin
      // `concepts/having-the-first-symbol-along-a-slotline-be-required-for-the`
      // forever. Observed live: a mis-resolved chat_model (TIER_DEFAULTS.reasoning
      // silently overriding a non-Anthropic chat_model) left five such labels
      // cached in a real brain.
      //
      // The phase is ADDITIVE, so deferring a cluster costs nothing: it re-forms
      // next run and gets a real label once chat is back. Defer, never guess.
      // The corpus stamp is withheld below so that retry actually happens.
      changed = true;
      if (!chatAvailable) {
        deferred.push({ members, reason: "chat_unavailable" });
        continue;
      }
      try {
        const res = await labelCluster(chat, cluster);
        label = res.label;
        slug = res.slug;
        llmCalls++;
        await maybeYield();
      } catch (err) {
        failures.push({ members, error: err instanceof Error ? err.message : String(err) });
        deferred.push({ members, reason: "label_failed" });
        continue;
      }

      // R1 lineage reconciliation. An exact-hash MISS means either a brand-new
      // theme OR the SAME theme that drifted (grew/shrank) — whose new label may
      // slugify differently. Without this, the drifted cluster would mint a
      // SECOND page and orphan its old one. Find a prior cluster whose member
      // SET still overlaps this one (>= CLUSTER_NOTES_LINEAGE_OVERLAP) and adopt
      // its slug, so resolveConceptSlug updates that page IN PLACE (rule 4) with
      // the refreshed label/body/members. The fresh LLM label is kept as the
      // page title; only the identity (slug) is inherited. The adopted entry is
      // then pruned (supersededHashes).
      //
      // A cluster that merely SHRANK (a member's embedding lagged) also misses
      // the exact hash and lands here — it reconciles in place, and when the
      // member returns, lineage steers it back to the same page. The invariant
      // therefore holds by reconcile-in-place, NOT because such clusters skip
      // this path. A cluster that vanishes ENTIRELY (drops below the 2-member
      // floor) never forms, is never superseded, and so survives the cache
      // merge untouched — that is what keeps BUG 2 fixed.
      const lineage = resolveLineage(oldCache, members, currentMemberHashes);
      if (lineage) {
        slug = lineage.slug;
        supersededHashes.add(lineage.hash);
      }
    }

    // Resolve to a slug we can safely OWN: never clobber a page cluster_notes
    // does not own (BUG 1 — synthesize_concepts writes the same concepts/
    // namespace immediately before this phase), never clobber another live
    // cluster's page, but DO update our own page in place (idempotent for the
    // same member set; also refreshes an evolved/grown cluster via lineage,
    // rule 4). Runs in both modes so the dry-run's proposed slug matches what a
    // live flip writes.
    slug = await resolveConceptSlug(engine, slug || "cluster", memberHash, usedSlugs, currentMemberHashes, new Set(members));
    usedSlugs.add(slug);
    // Persist the member SET on the cache entry (not just the label): this is
    // the lineage the NEXT run reconciles against. Written on the exact-hit path
    // too, so legacy members-less entries are upgraded on first touch.
    newCache[memberHash] = { slug, label, members };
    proposed.push({ members, label, slug, changed });

    // 5. Write (live only). Idempotent for EVERY current cluster — writes are
    // NOT gated on the member-hash cache (that cache gates only the LLM).
    if (!dryRun) {
      try {
        await engine.putPage(`concepts/${slug}`, {
          type: "concept",
          title: label,
          compiled_truth: deterministicBody(label, cluster),
          frontmatter: {
            type: "concept",
            synthesized_by: "cluster_notes",
            theme_label: label,
            member_count: cluster.length,
            members,
            member_hash: memberHash,
          },
          timeline: "",
        });
        conceptsWritten++;
        for (const m of cluster) {
          await engine.addLink(m.slug, `concepts/${slug}`, "", "relates_to", "cluster");
          linksAdded++;
        }
      } catch (err) {
        failures.push({ members, error: err instanceof Error ? err.message : String(err) });
      }
    }

    opts.progress?.tick(1, `${proposed.length} clusters`);
    await maybeYield();
  }

  // 6. Persist gate state (config bookkeeping — NOT a page/link write; safe in
  // dry-run). Label cache always refreshes so a dry run's proposed labels are
  // reused for free on the dry->live flip. Corpus stamp only when coverage is
  // complete (see above) so unembedded notes aren't locked out.
  //
  // BUG 2 fix: MERGE this run's entries into the persisted cache — never
  // overwrite with only the clusters that fully formed THIS run. A cluster
  // whose members are transiently unembedded (a re-chunk gap) simply doesn't
  // appear in `newCache`; overwriting would evict its still-valid entry, so
  // when it re-forms it would miss the cache, get a fresh nondeterministic
  // label, and write a DUPLICATE concept page (orphaning the first). Entries
  // are keyed by member-hash, so a stale entry is only ever consulted on an
  // exact member-set match — harmless to retain. New entries win on collision.
  //
  // R1 pruning: the ONLY entries dropped are ones a drifted cluster reconciled
  // AWAY from this run (supersededHashes) — their member-hash now maps to no
  // live cluster (superseded by the new hash) and no live page (that page was
  // updated in place to the new member set). Dropping them bounds the cache
  // under member-by-member drift WITHOUT touching a transiently-absent entry: a
  // dissolved/absent cluster is never lineage-matched, so it is never in
  // supersededHashes and survives the merge (BUG 2 stays fixed). The `newCache`
  // guard keeps a hash that also formed as a live cluster this run.
  const mergedCache: ClusterHashMap = { ...oldCache, ...newCache };
  for (const h of supersededHashes) {
    if (!(h in newCache)) delete mergedCache[h];
  }
  await engine.setConfig(`${CFG_PREFIX}.cluster_hashes`, JSON.stringify(mergedCache));
  // Withhold the corpus stamp when any cluster was deferred. Stamping would make
  // the NEXT run short-circuit on `corpus_unchanged` and strand those clusters
  // unlabeled until the corpus happens to change again — turning a transient
  // gateway outage into an indefinite gap.
  if (coverageComplete && deferred.length === 0) {
    await engine.setConfig(`${CFG_PREFIX}.corpus_hash`, currentStamp);
  }

  const changedCount = proposed.filter((p) => p.changed).length;
  const status: PhaseResult["status"] = failures.length > 0 || deferred.length > 0 ? "warn" : "ok";
  const deferredNote = deferred.length > 0 ? `, ${deferred.length} deferred (unlabeled)` : "";
  const summary = dryRun
    ? `cluster_notes (dry-run): ${clusters.length} clusters (${changedCount} changed), ${llmCalls} labels proposed${deferredNote} — no writes`
    : `cluster_notes: ${clusters.length} clusters (${changedCount} changed) → ${conceptsWritten} concept pages, ${linksAdded} links${deferredNote}`;

  return {
    phase: "cluster_notes",
    status,
    duration_ms: 0,
    summary,
    details: {
      dry_run: dryRun,
      note_count: stat.noteCount,
      embedded_notes: noteVecs.length,
      coverage_complete: coverageComplete,
      clusters_total: clusters.length,
      clusters_changed: changedCount,
      clusters_cached: cachedLabels,
      clusters_deferred: deferred.length,
      deferred,
      llm_calls: llmCalls,
      concepts_written: conceptsWritten,
      links_added: linksAdded,
      threshold: cfg.threshold,
      debounce_min: cfg.debounceMin,
      corpus_hash: stat.corpusHash,
      chat_available: chatAvailable,
      failures,
      // Only surfaced in dry-run so an operator can review before enabling.
      proposed: dryRun ? proposed : undefined,
    },
  };
}

// ─── Helpers ─────────────────────────────────────────────────────────

/**
 * Load one mean-pooled page vector per embedded inbox note. Chunks are grouped
 * by (slug, model); each note is reduced over its majority-model chunks so the
 * pooled vector lives in a single embedding space.
 */
async function loadInboxNoteVectors(engine: BrainEngine): Promise<NoteVec[]> {
  const rows = await engine.executeRaw<{
    slug: string;
    content_hash: string;
    title: string;
    snippet: string;
    model: string;
    embedding: string | null;
  }>(
    `SELECT p.slug AS slug,
            COALESCE(p.content_hash, '') AS content_hash,
            p.title AS title,
            LEFT(p.compiled_truth, 400) AS snippet,
            c.model AS model,
            c.embedding::text AS embedding
       FROM pages p
       JOIN content_chunks c ON c.page_id = p.id
      WHERE p.type = 'note'
        AND p.slug LIKE 'inbox/%'
        AND p.deleted_at IS NULL
        AND c.embedding IS NOT NULL
        AND c.modality = 'text'`,
  );

  interface Acc {
    title: string;
    snippet: string;
    contentHash: string;
    byModel: Map<string, Float32Array[]>;
  }
  const bySlug = new Map<string, Acc>();
  for (const r of rows) {
    const vec = tryParseEmbedding(r.embedding);
    if (!vec || vec.length === 0) continue;
    let acc = bySlug.get(r.slug);
    if (!acc) {
      acc = { title: r.title ?? "", snippet: r.snippet ?? "", contentHash: r.content_hash ?? "", byModel: new Map() };
      bySlug.set(r.slug, acc);
    }
    const arr = acc.byModel.get(r.model) ?? [];
    arr.push(vec);
    acc.byModel.set(r.model, arr);
  }

  const out: NoteVec[] = [];
  for (const [slug, acc] of bySlug) {
    let bestModel = "";
    let bestVecs: Float32Array[] = [];
    for (const [model, vecs] of acc.byModel) {
      if (vecs.length > bestVecs.length) {
        bestModel = model;
        bestVecs = vecs;
      }
    }
    if (bestVecs.length === 0) continue;
    out.push({
      slug,
      contentHash: acc.contentHash,
      model: bestModel,
      title: acc.title,
      snippet: acc.snippet,
      vector: meanPool(bestVecs),
    });
  }
  return out;
}

/** Mean-pool same-space vectors into one representative. Cosine normalizes, so an un-normalized mean is fine. */
function meanPool(vectors: Float32Array[]): Float32Array {
  const dim = vectors[0].length;
  const out = new Float32Array(dim);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) out[i] += v[i];
  }
  for (let i = 0; i < dim; i++) out[i] /= vectors.length;
  return out;
}

/**
 * One gateway chat() call (configured chat_model — model intentionally omitted
 * so the gateway routes to `config.chat_model`; never hardcoded) that names the
 * cluster's shared theme. Returns a validated {label, slug}; throws on an
 * unparseable reply so the caller falls back deterministically.
 */
async function labelCluster(
  chat: typeof gatewayChat,
  cluster: NoteVec[],
): Promise<ClusterLabel> {
  const memberLines = cluster
    .map((c) => {
      const title = c.title ? ` — ${c.title}` : "";
      const snippet = c.snippet ? `\n    ${c.snippet.replace(/\s+/g, " ").slice(0, 240)}` : "";
      return `- ${c.slug}${title}${snippet}`;
    })
    .join("\n");

  const res = await chat({
    system: LABEL_SYSTEM,
    messages: [
      {
        role: "user",
        content: `These ${cluster.length} inbox notes cluster into one theme. Name it.\n\n${memberLines}`,
      },
    ],
    maxTokens: 120,
  });

  const parsed = parseLabelReply(res.text);
  if (!parsed) throw new Error("cluster_notes: unparseable label reply");
  return parsed;
}

/** Parse the LLM reply into {label, slug}. Returns null on any problem (caller falls back). */
function parseLabelReply(reply: string): ClusterLabel | null {
  const start = reply.indexOf("{");
  const end = reply.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) return null;
  let obj: unknown;
  try {
    obj = JSON.parse(reply.slice(start, end + 1));
  } catch {
    return null;
  }
  if (!obj || typeof obj !== "object") return null;
  const label = typeof (obj as { label?: unknown }).label === "string" ? (obj as { label: string }).label.trim() : "";
  if (!label) return null;
  const rawSlug = typeof (obj as { slug?: unknown }).slug === "string" ? (obj as { slug: string }).slug : "";
  const slug = slugify(rawSlug) || slugify(label);
  if (!slug) return null;
  return { label: label.slice(0, 80), slug };
}

/** Deterministic concept-page body — no timestamps, so re-upsert is idempotent (no version churn). */
function deterministicBody(label: string, cluster: NoteVec[]): string {
  const lines = cluster
    .map((c) => `- ${c.slug}${c.title ? ` — ${c.title}` : ""}`)
    .join("\n");
  return `${label}\n\nTheme clustered from ${cluster.length} inbox notes:\n${lines}`;
}

function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60);
}

/**
 * Greedy clustering by cosine to the running CENTROID, with a diameter guard.
 *
 * Why not `greedyClusterByEmbedding` (which this replaces here, and which
 * `clusterFacts` still uses — do not "unify" them): that helper compares each
 * candidate to `c[0]`, the cluster's chronologically-first note. That anchor is
 * arbitrary, and it silently rejects notes that plainly belong. Measured on a
 * real 107-note inbox: four notes scored >= 0.78 against a cluster CENTROID yet
 * sat outside the cluster, among them "Designing slot machine payoffs by
 * combining pre-chunked portions of the final reels" (0.764 to head, 0.797 to
 * centroid) against a slot-mechanics cluster. Head admitted 0/4; complete-link
 * (min over members) admitted 0/4; single-link (max over members) 1/4; centroid
 * 4/4.
 *
 * Why the diameter guard: for unit vectors,
 *     cos(x, centroid) = avg_i cos(x, m_i) / ||mean(m_i)||
 * i.e. centroid similarity is average-link divided by cluster TIGHTNESS. As a
 * cluster spreads, the denominator shrinks, so every candidate scores higher,
 * so more are admitted, so it spreads further — a positive feedback loop
 * (classic chaining). The guard breaks it: a candidate is refused unless it is
 * within `diameterFloor` of EVERY existing member, which inductively bounds the
 * cluster's diameter. Baseline all-pairs cosine on that corpus was mean 0.638 /
 * p99 0.737, so a 0.70 floor is a real constraint, not noise.
 *
 * Also argmax, not first-match: `greedyClusterByEmbedding` `break`s on the first
 * cluster over threshold, so a note 0.79-similar to an older cluster and
 * 0.95-similar to a newer one joins the OLDER one purely by age. Here the best
 * scoring admissible cluster wins.
 *
 * Deterministic: `items` must arrive in a stable order (callers sort by slug).
 * Still a hard partition — a note joins at most one cluster.
 */
export function clusterByCentroid<T>(
  items: readonly T[],
  getEmbedding: (item: T) => Float32Array | null,
  theta: number,
  diameterFloor: number,
): T[][] {
  interface Cell { members: T[]; vecs: Float32Array[]; sum: Float64Array; centroid: Float32Array }
  const cells: Cell[] = [];

  const normalized = (sum: Float64Array): Float32Array => {
    let n = 0;
    for (let i = 0; i < sum.length; i++) n += sum[i] * sum[i];
    n = Math.sqrt(n) || 1;
    const out = new Float32Array(sum.length);
    for (let i = 0; i < sum.length; i++) out[i] = sum[i] / n;
    return out;
  };

  for (const item of items) {
    const emb = getEmbedding(item);
    if (!emb) {
      continue; // unembedded notes cluster with nothing
    }
    let best: Cell | null = null;
    let bestScore = -Infinity;
    for (const cell of cells) {
      const score = cosineSimilarity(emb, cell.centroid);
      if (score < theta) continue;
      // Diameter guard: must be within the floor of EVERY current member.
      let ok = true;
      for (const v of cell.vecs) {
        if (cosineSimilarity(emb, v) < diameterFloor) { ok = false; break; }
      }
      if (!ok) continue;
      if (score > bestScore) { best = cell; bestScore = score; }
    }
    if (best) {
      best.members.push(item);
      best.vecs.push(emb);
      for (let i = 0; i < emb.length; i++) best.sum[i] += emb[i];
      best.centroid = normalized(best.sum);
    } else {
      const sum = new Float64Array(emb.length);
      for (let i = 0; i < emb.length; i++) sum[i] = emb[i];
      cells.push({ members: [item], vecs: [emb], sum, centroid: normalized(sum) });
    }
  }
  return cells.map((c) => c.members);
}

/** Jaccard similarity of two slug sets: |A ∩ B| / |A ∪ B|. Empty ∪ empty → 0. */
function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

/**
 * R1 lineage match: find the PRIOR cluster (a cached entry) that this changed
 * cluster is the drifted continuation of, by member-set overlap. Returns the
 * best-overlapping entry's {hash, slug} at/above CLUSTER_NOTES_LINEAGE_OVERLAP,
 * else null (a genuinely new cluster). The adopted slug steers resolveConceptSlug
 * to update that entry's existing page IN PLACE instead of minting a duplicate.
 *
 * Excludes entries whose member-hash is a still-live cluster this run
 * (`currentMemberHashes`): that exact set belongs to some other cluster which
 * will claim it via the member-hash cache, so we must never steal its slug.
 * Entries with no persisted `members` (legacy, pre-R1) are skipped — unknown
 * lineage falls back to slug-based reconciliation (resolveConceptSlug rules),
 * never crashing. Ties break on the lexically-lowest hash for determinism.
 */
function resolveLineage(
  oldCache: ClusterHashMap,
  members: string[],
  currentMemberHashes: Set<string>,
): { hash: string; slug: string } | null {
  const cur = new Set(members);
  let best: { hash: string; slug: string; score: number } | null = null;
  for (const [hash, entry] of Object.entries(oldCache)) {
    if (currentMemberHashes.has(hash)) continue; // a still-live cluster owns this exact set
    if (!Array.isArray(entry.members) || entry.members.length === 0) continue; // legacy → slug fallback
    const score = jaccard(cur, new Set(entry.members));
    if (score < CLUSTER_NOTES_LINEAGE_OVERLAP) continue;
    if (!best || score > best.score || (score === best.score && hash < best.hash)) {
      best = { hash, slug: entry.slug, score };
    }
  }
  return best ? { hash: best.hash, slug: best.slug } : null;
}

/**
 * Resolve a concept slug this phase can safely own, WITHOUT clobbering a page
 * it didn't write (BUG 1). Walks `base`, `base-2`, `base-3`, … and returns the
 * first candidate that is claimable under these rules (order is load-bearing):
 *
 *   1. No page at `concepts/<candidate>`               → claim (free).
 *   2. cluster_notes-owned AND member_hash === selfHash → claim (idempotent:
 *      the SAME cluster's own page — upsert in place, no churn). Checked
 *      BEFORE rule 4 so an unchanged re-run always lands on its own page.
 *   3. NOT cluster_notes-owned                          → skip (never overwrite
 *      a foreign page, e.g. one written by synthesize_concepts).
 *   4. cluster_notes-owned AND member_hash ∉ current    → claim (a stale or
 *      evolved page whose cluster no longer exists this run — same concept,
 *      update in place).
 *   5. cluster_notes-owned AND member_hash ∈ current    → skip (belongs to a
 *      DIFFERENT cluster that is still live this run — disambiguate away).
 *
 * `used` guards against two current clusters resolving to the same slug within
 * one run (checked first, so a candidate already claimed this run is skipped
 * without a DB round-trip).
 */
async function resolveConceptSlug(
  engine: BrainEngine,
  base: string,
  selfHash: string,
  used: Set<string>,
  currentMemberHashes: Set<string>,
  currentMembers: Set<string>,
): Promise<string> {
  for (let i = 1; ; i++) {
    const candidate = i === 1 ? base : `${base}-${i}`;
    if (used.has(candidate)) continue;
    const existing = await engine.getPage(`concepts/${candidate}`);
    if (!existing) return candidate; // rule 1
    const fm = existing.frontmatter ?? {};
    if (fm.synthesized_by === "cluster_notes") {
      const existingHash = typeof fm.member_hash === "string" ? fm.member_hash : "";
      if (existingHash === selfHash) return candidate; // rule 2
      if (!currentMemberHashes.has(existingHash) && sameLineage(fm, currentMembers)) return candidate; // rule 4
      // rule 5: a different live cluster owns it, OR a dormant cluster of ours
      // that this cluster has no lineage claim on — keep walking.
    }
    // rule 3 (foreign page) / rule 5 — try the next candidate.
  }
}

/**
 * Rule-4 lineage guard. A cluster_notes page whose cluster is not live this run
 * is only ours to REUSE when its persisted member SET still overlaps the cluster
 * asking for the slug. Without this check, an UNRELATED cluster whose fresh LLM
 * label happens to slugify identically claims a DORMANT cluster's page and
 * overwrites its content — verified live: dormant {b1,b2}@concepts/shared-name
 * taken over by {x1,x2} at zero member overlap, relocating b to shared-name-2
 * and leaving every external reference to the original slug pointing at the
 * wrong theme. Lineage cannot intervene there (0 overlap), so the guard must
 * live here, in the slug walk itself.
 *
 * Legacy pages written before the R1 fix carry no `members` array. We cannot
 * prove lineage either way for those, so we preserve the pre-R1 behaviour
 * (claim) rather than orphan them wholesale. Moot in practice: dry_run has been
 * true for this phase's entire life, so no such pages exist yet.
 */
function sameLineage(fm: Record<string, unknown>, currentMembers: Set<string>): boolean {
  const raw = fm.members;
  if (!Array.isArray(raw)) return true; // legacy page — no lineage recorded
  const prior = new Set(raw.filter((m): m is string => typeof m === "string"));
  if (prior.size === 0) return true;
  return jaccard(prior, currentMembers) >= CLUSTER_NOTES_LINEAGE_OVERLAP;
}

async function readClusterHashes(engine: BrainEngine): Promise<ClusterHashMap> {
  const raw = await engine.getConfig(`${CFG_PREFIX}.cluster_hashes`);
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return parsed as ClusterHashMap;
    }
  } catch {
    /* corrupt cache -> start fresh */
  }
  return {};
}

function md5(s: string): string {
  return createHash("md5").update(s).digest("hex");
}

export const __internal = { CFG_PREFIX, loadCfg, parseLabelReply, slugify, labelCluster };
