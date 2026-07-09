/**
 * Read-only near-duplicate page clustering (#2169 part A).
 *
 * Groups pages by cosine similarity of their EXISTING embeddings. The command
 * that wires this up (`gbrain cluster`) never writes, moves, or deletes a page
 * or link — it only reads embeddings and prints the JSON contract below.
 *
 * Similarity proposes, judgment disposes: connected-components over the
 * threshold graph forms candidate clusters, and an OPTIONAL LLM distinctness
 * guard (configured chat_model) can split a candidate whose members are
 * genuinely distinct ideas rather than restatements of one.
 *
 * Reuses the shared `cosineSimilarity` primitive (the same one the consolidate
 * cycle's `clusterFacts` uses) — this module adds only the page-level plumbing,
 * connected-components grouping, and the guard.
 */

import { cosineSimilarity } from "../facts/classify.ts";

/**
 * Default near-duplicate threshold. Tuned for "these pages restate one idea,"
 * NOT loose topical similarity. This is a KNOB: callers override it via the
 * `--threshold` flag or the `cluster.threshold` config key. Nothing downstream
 * bakes a magic number into the grouping loop — the value always arrives as an
 * explicit parameter.
 */
export const DEFAULT_CLUSTER_THRESHOLD = 0.86;

/** Clusters smaller than this are dropped (a singleton is not a duplicate). */
export const DEFAULT_MIN_CLUSTER_SIZE = 2;

/**
 * One page reduced to a single embedding in a single embedding space. `model`
 * is the embedding model/column the vector lives in; cross-model cosine is
 * meaningless, so the grouping step never draws an edge between two pages whose
 * `model` differs.
 */
export interface PageVector {
  slug: string;
  type: string;
  /** Embedding model the vector lives in (e.g. the default `embedding` column's model). */
  model: string;
  /** Mean-pooled page embedding over the page's same-model chunks. */
  vector: Float32Array;
  title: string | null;
  /** Short text excerpt used only to give the optional guard something to read. */
  snippet: string;
}

export interface PairwiseSimilarity {
  a: string;
  b: string;
  similarity: number;
}

export interface ClusterRecord {
  /** Member slugs, sorted for a stable contract. */
  members: string[];
  /** Every within-cluster pair and its cosine similarity. */
  pairwise: PairwiseSimilarity[];
  min_similarity: number;
  max_similarity: number;
  /** Medoid slug (highest mean similarity to the rest), lexical-slug tiebreak. */
  suggested_canonical: string;
  /**
   * Whether the LLM distinctness guard actually evaluated this cluster.
   *   - absent  → guard disabled
   *   - true    → guard ran and accepted/produced this grouping
   *   - false   → guard was requested but failed open (kept as similarity proposed)
   */
  guarded?: boolean;
}

/** Round to 4 decimals so the JSON contract is stable and diff-friendly. */
function round4(x: number): number {
  return Math.round(x * 1e4) / 1e4;
}

/**
 * Mean-pool a set of same-space embeddings into one page vector. Cosine
 * similarity normalizes, so an un-normalized mean is fine as the page
 * representative.
 */
export function meanPool(vectors: Float32Array[]): Float32Array {
  const dim = vectors[0].length;
  const out = new Float32Array(dim);
  for (const v of vectors) {
    for (let i = 0; i < dim; i++) out[i] += v[i];
  }
  for (let i = 0; i < dim; i++) out[i] /= vectors.length;
  return out;
}

/**
 * Connected-components clustering over the threshold graph. An edge exists
 * between two pages iff they share an embedding space AND their cosine
 * similarity is >= `threshold`. Order-independent (union-find), so the result
 * does not depend on page enumeration order.
 *
 * Returns groups of INDICES into `items` (all sizes, including singletons).
 */
export function connectedComponents(items: PageVector[], threshold: number): number[][] {
  const n = items.length;
  const parent = new Array(n).fill(0).map((_, i) => i);
  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    // Path compression.
    while (parent[x] !== r) {
      const next = parent[x];
      parent[x] = r;
      x = next;
    }
    return r;
  };
  const union = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (items[i].model !== items[j].model) continue;
      if (cosineSimilarity(items[i].vector, items[j].vector) >= threshold) {
        union(i, j);
      }
    }
  }

  const groups = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    const g = groups.get(root);
    if (g) g.push(i);
    else groups.set(root, [i]);
  }
  return [...groups.values()];
}

/**
 * Build the emitted record for a candidate cluster: pairwise similarities,
 * min/max, and the medoid canonical suggestion. `members` must have >= 2
 * entries.
 */
export function buildClusterRecord(members: PageVector[]): ClusterRecord {
  const sorted = [...members].sort((a, b) => a.slug.localeCompare(b.slug));
  const pairwise: PairwiseSimilarity[] = [];
  // meanSim[i] accumulates similarity from page i to every other member — the
  // medoid is the page with the highest mean (closest to the cluster center).
  const meanSim = new Array(sorted.length).fill(0);
  let min = Infinity;
  let max = -Infinity;

  for (let i = 0; i < sorted.length; i++) {
    for (let j = i + 1; j < sorted.length; j++) {
      const sim = cosineSimilarity(sorted[i].vector, sorted[j].vector);
      pairwise.push({ a: sorted[i].slug, b: sorted[j].slug, similarity: round4(sim) });
      meanSim[i] += sim;
      meanSim[j] += sim;
      if (sim < min) min = sim;
      if (sim > max) max = sim;
    }
  }

  // Medoid: max mean similarity to the rest; lexical-slug tiebreak (sorted[]
  // is already lexical, so the first max wins deterministically).
  let bestIdx = 0;
  for (let i = 1; i < sorted.length; i++) {
    if (meanSim[i] > meanSim[bestIdx]) bestIdx = i;
  }

  return {
    members: sorted.map((m) => m.slug),
    pairwise,
    min_similarity: round4(min),
    max_similarity: round4(max),
    suggested_canonical: sorted[bestIdx].slug,
  };
}

/**
 * Distinctness-guard prompt fragments. Kept as constants so the wording is one
 * place and the operation handler stays thin.
 */
export const GUARD_SYSTEM_PROMPT =
  "You are a deduplication judge for a personal knowledge base. You are given a " +
  "candidate cluster of pages that an embedding model flagged as near-duplicates. " +
  "Decide which pages are TRUE RESTATEMENTS of a single idea versus GENUINELY " +
  "DISTINCT ideas that merely share vocabulary. Partition the pages into groups " +
  "where each group is one underlying idea. Pages about different ideas MUST go in " +
  "different groups. Reply with ONLY a JSON object of the form " +
  '{"groups": [["slug-a","slug-b"], ["slug-c"]]} — every input slug appears in ' +
  "exactly one group, no prose.";

/** Render the member list for the guard user-message. */
export function buildGuardUserMessage(members: PageVector[]): string {
  const lines = members.map((m) => {
    const title = m.title ? ` — ${m.title}` : "";
    const snippet = m.snippet ? `\n    ${m.snippet.replace(/\s+/g, " ").slice(0, 400)}` : "";
    return `- ${m.slug}${title}${snippet}`;
  });
  return `Cluster members (${members.length}):\n${lines.join("\n")}`;
}

/**
 * Parse the guard's reply into a partition of the input slugs. Fails CLOSED to
 * "no valid partition" (returns null) on any parse problem — the caller then
 * keeps the similarity-proposed cluster unchanged and marks it unguarded. A
 * returned partition is validated to be a permutation of `inputSlugs` (every
 * slug present exactly once, no strangers); otherwise null.
 */
export function parseGuardPartition(reply: string, inputSlugs: string[]): string[][] | null {
  const start = reply.indexOf("{");
  const end = reply.lastIndexOf("}");
  if (start === -1 || end === -1 || end <= start) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(reply.slice(start, end + 1));
  } catch {
    return null;
  }
  const groups = (parsed as { groups?: unknown })?.groups;
  if (!Array.isArray(groups)) return null;

  const want = new Set(inputSlugs);
  const seen = new Set<string>();
  const out: string[][] = [];
  for (const group of groups) {
    if (!Array.isArray(group)) return null;
    const g: string[] = [];
    for (const slug of group) {
      if (typeof slug !== "string") return null;
      if (!want.has(slug)) return null; // hallucinated slug
      if (seen.has(slug)) return null; // duplicate assignment
      seen.add(slug);
      g.push(slug);
    }
    if (g.length > 0) out.push(g);
  }
  if (seen.size !== want.size) return null; // dropped a slug
  return out;
}

/** Minimal chat surface the guard needs — injected so this module stays testable and gateway-free. */
export type GuardChatFn = (system: string, user: string) => Promise<string>;

export interface GuardOutcome {
  /** Resulting sub-clusters (slug groups). On failure this is the original cluster unchanged. */
  groups: string[][];
  /** True iff the guard ran and produced a valid partition; false = failed open. */
  ok: boolean;
}

/**
 * Ask the configured chat model whether a candidate cluster's members are true
 * restatements of one idea or genuinely distinct, and partition accordingly.
 *
 * FAIL-OPEN and side-effect-free: on any LLM error or unparseable output this
 * returns the original single group with `ok: false`. It never throws and never
 * writes anything.
 */
export async function guardCluster(members: PageVector[], chatFn: GuardChatFn): Promise<GuardOutcome> {
  const slugs = members.map((m) => m.slug);
  try {
    const reply = await chatFn(GUARD_SYSTEM_PROMPT, buildGuardUserMessage(members));
    const partition = parseGuardPartition(reply, slugs);
    if (!partition) return { groups: [slugs], ok: false };
    return { groups: partition, ok: true };
  } catch {
    return { groups: [slugs], ok: false };
  }
}
