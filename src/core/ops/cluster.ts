/**
 * Cluster operation module (near-duplicate detection, #2169 part A).
 *
 * Moved out of operations.ts during the v0.46.x barrel refactor, which split
 * that file into per-domain `ops/*.ts` modules. Op consts stay module-private;
 * `clusterOperations` below lists them in EXACTLY the order they appear in the
 * canonical `operations` array in ../operations.ts. Never import from
 * '../operations.ts' here (cycle).
 */

import { OperationError, type Operation } from './contract.ts';
import { sourceScopeOpts } from './context.ts';
import { clampSearchLimit } from '../engine.ts';
import type { PageType } from '../types.ts';
import {
  DEFAULT_CLUSTER_THRESHOLD,
  DEFAULT_MIN_CLUSTER_SIZE,
  meanPool,
  connectedComponents,
  buildClusterRecord,
  guardCluster,
  type PageVector,
  type ClusterRecord,
  type GuardChatFn,
} from '../cluster/index.ts';

// --- Cluster (near-duplicate detection, #2169 part A) ---

const cluster_pages: Operation = {
  name: 'cluster_pages',
  description:
    'READ-ONLY near-duplicate detection. Groups pages by cosine similarity of their EXISTING embeddings ' +
    '(connected-components above a threshold; default 0.86 or the cluster.threshold config key) and prints ' +
    'clusters as JSON — members, pairwise similarity, and a suggested canonical page. Scope with --slug-prefix ' +
    'and/or --type. Optional --guard asks the configured chat_model whether a candidate cluster is truly one ' +
    'restated idea vs distinct ideas and splits it if not (local CLI only). Never writes, moves, or deletes ' +
    'any page or link; it only reads embeddings. The JSON is the stable contract downstream merge tooling consumes.',
  params: {
    threshold: { type: 'number', description: 'Cosine similarity threshold in (0,1]. Overrides the cluster.threshold config key and the 0.86 default.' },
    slug_prefix: { type: 'string', description: 'Scope: only pages whose slug starts with this prefix (e.g. "companies/").' },
    type: { type: 'string', description: 'Scope: only pages of this page type (e.g. "person", "concept").' },
    guard: { type: 'boolean', description: 'Enable the LLM distinctness guard: split candidate clusters whose members are genuinely distinct ideas. Local CLI only (ignored for remote callers). Default false.' },
    guard_model: { type: 'string', description: 'Override the chat model used by the guard ("provider:model"). Defaults to the configured chat_model.' },
    min_cluster_size: { type: 'number', description: 'Minimum members for a cluster to be emitted (default 2; a singleton is not a duplicate).' },
    limit: { type: 'number', description: 'Max pages to scan (safety cap; default 1000, max 5000).' },
  },
  handler: async (ctx, p) => {
    const scope = sourceScopeOpts(ctx);

    // Threshold KNOB: flag > config(cluster.threshold) > DEFAULT. The value is
    // always passed as an explicit parameter into the pure grouping logic —
    // never a magic number baked into the loop.
    let threshold = DEFAULT_CLUSTER_THRESHOLD;
    const cfgThreshold = await ctx.engine.getConfig('cluster.threshold');
    if (cfgThreshold != null && Number.isFinite(Number(cfgThreshold))) {
      threshold = Number(cfgThreshold);
    }
    if (typeof p.threshold === 'number' && Number.isFinite(p.threshold)) {
      threshold = p.threshold as number;
    }
    if (!(threshold > 0 && threshold <= 1)) {
      throw new OperationError('invalid_params', `threshold must be in (0, 1], got ${threshold}`);
    }

    const minClusterSize = Math.max(2, Math.floor((p.min_cluster_size as number) || DEFAULT_MIN_CLUSTER_SIZE));

    // Guard is a LOCAL-only knob: a costly per-cluster LLM fan-out over the
    // corpus must not be triggerable by a remote read-token holder (mirrors
    // search's per-call-mode gate). Remote callers passing guard:true get it
    // silently ignored.
    const guardRequested = (p.guard as boolean) === true;
    const guardEnabled = guardRequested && ctx.remote === false;

    // Scope via the engine's native filters so a narrow request never loads the
    // whole corpus.
    const typeFilter = typeof p.type === 'string' && p.type ? (p.type as PageType) : undefined;
    const slugPrefix = typeof p.slug_prefix === 'string' && p.slug_prefix ? (p.slug_prefix as string) : undefined;
    const maxPages = clampSearchLimit(p.limit as number | undefined, 1000, 5000);

    const pages = await ctx.engine.listPages({
      type: typeFilter,
      slugPrefix,
      limit: maxPages,
      sort: 'slug',
      ...scope,
    });

    // One same-space vector per page from EXISTING embeddings only — NO
    // re-embed here. Pages with no embedded chunk sit out (the `embed --stale`
    // boundary).
    const vectors: PageVector[] = [];
    let skippedNoEmbedding = 0;
    for (const pg of pages) {
      const chunks = await ctx.engine.getChunksWithEmbeddings(pg.slug, { sourceId: pg.source_id });
      const embedded = chunks.filter((c) => c.embedding && c.embedding.length > 0);
      if (embedded.length === 0) { skippedNoEmbedding++; continue; }
      // Single embedding space per page: pool only chunks sharing the page's
      // primary model (its first embedded chunk). Cross-model cosine is
      // meaningless, so mixed-model chunks never contaminate the page vector.
      const model = embedded[0].model;
      const sameSpace = embedded.filter((c) => c.model === model);
      vectors.push({
        slug: pg.slug,
        type: pg.type,
        model,
        vector: meanPool(sameSpace.map((c) => c.embedding as Float32Array)),
        title: pg.title || null,
        snippet: sameSpace[0].chunk_text || '',
      });
    }

    // Connected-components over the threshold graph → candidate clusters.
    const components = connectedComponents(vectors, threshold);
    const bySlug = new Map(vectors.map((v) => [v.slug, v] as const));

    // Guard chat surface: routes through the CONFIGURED chat_model (getChatModel
    // reads _config.chat_model; --guard-model overrides). chat() is read-only —
    // it does not write to the brain.
    let guardModel: string | undefined;
    let chatFn: GuardChatFn | null = null;
    if (guardEnabled) {
      const { chat, getChatModel } = await import('../ai/gateway.ts');
      guardModel = (typeof p.guard_model === 'string' && p.guard_model) ? (p.guard_model as string) : getChatModel();
      const model = guardModel;
      chatFn = async (system, user) => {
        const res = await chat({ model, system, messages: [{ role: 'user', content: user }], maxTokens: 1024 });
        return res.text;
      };
    }

    let guardSplits = 0;
    const clusters: ClusterRecord[] = [];

    for (const comp of components) {
      if (comp.length < 2) continue; // singleton — not a duplicate
      const members = comp.map((i) => vectors[i]);

      if (chatFn) {
        // Similarity proposes, judgment disposes. Fail-open: guardCluster never
        // throws — on LLM/parse failure it returns the original group with
        // ok:false, which we keep and mark unguarded.
        const outcome = await guardCluster(members, chatFn);
        if (outcome.ok && outcome.groups.length > 1) guardSplits++;
        for (const group of outcome.groups) {
          if (group.length < minClusterSize) continue;
          const rec = buildClusterRecord(group.map((s) => bySlug.get(s) as PageVector));
          rec.guarded = outcome.ok;
          clusters.push(rec);
        }
      } else {
        if (members.length < minClusterSize) continue;
        clusters.push(buildClusterRecord(members));
      }
    }

    // Stable ordering: tightest clusters (highest min similarity) first, then by
    // canonical slug.
    clusters.sort((a, b) =>
      b.min_similarity - a.min_similarity ||
      a.suggested_canonical.localeCompare(b.suggested_canonical),
    );

    return {
      threshold,
      metric: 'cosine',
      method: 'connected-components',
      min_cluster_size: minClusterSize,
      scope: {
        ...(slugPrefix ? { slug_prefix: slugPrefix } : {}),
        ...(typeFilter ? { type: typeFilter } : {}),
      },
      guard: {
        enabled: guardEnabled,
        ...(guardRequested && !guardEnabled ? { ignored_reason: 'guard is local-CLI only' } : {}),
        ...(guardModel ? { model: guardModel } : {}),
        splits: guardSplits,
      },
      pages_considered: vectors.length,
      skipped_no_embedding: skippedNoEmbedding,
      cluster_count: clusters.length,
      clusters,
    };
  },
  scope: 'read',
  cliHints: { name: 'cluster' },
};

export const clusterOperations: Operation[] = [cluster_pages];
