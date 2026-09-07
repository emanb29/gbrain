// v0.42 — cluster_notes phase: load-bearing gate unit tests.
//
// Exercises the two contract points easiest to regress silently — the
// deterministic corpus-hash skip gate (point 1) + debounce (point 2), and the
// per-cluster member-hash LLM gate (point 4) — via the `_corpusStat`,
// `_noteVecs`, and `_chat` seams. No DB, no gateway, no git.

import { describe, test, expect } from "bun:test";
import { createHash } from "node:crypto";
import type { BrainEngine } from "../src/core/engine.ts";
import type { ChatOpts, ChatResult } from "../src/core/ai/gateway.ts";
import { runPhaseClusterNotes } from "../src/core/cycle/cluster-notes.ts";

const md5 = (s: string) => createHash("md5").update(s).digest("hex");

function fakeChat(text: string): (opts: ChatOpts) => Promise<ChatResult> {
  return async () => ({
    text,
    blocks: [],
    stopReason: "end",
    usage: { input_tokens: 10, output_tokens: 5, cache_read_tokens: 0, cache_creation_tokens: 0 },
    model: "test:model",
    providerId: "test",
  });
}

interface Rig {
  engine: BrainEngine;
  config: Map<string, string>;
  puts: Array<{ slug: string }>;
  links: Array<{ from: string; to: string; type: string; source: string }>;
}

function makeRig(seed: Record<string, string> = {}): Rig {
  const config = new Map<string, string>(Object.entries(seed));
  const puts: Rig["puts"] = [];
  const links: Rig["links"] = [];
  const engine = {
    getConfig: async (k: string) => config.get(k) ?? null,
    setConfig: async (k: string, v: string) => {
      config.set(k, v);
    },
    // The phase resolves each concept slug against the existing page (BUG 1
    // collision guard) before writing. This rig models an empty concepts/
    // namespace — no collisions — so slugs pass through unchanged.
    getPage: async () => null,
    putPage: async (slug: string) => {
      puts.push({ slug });
      return { slug } as unknown;
    },
    addLink: async (from: string, to: string, _ctx?: string, type?: string, source?: string) => {
      links.push({ from, to, type: type ?? "", source: source ?? "" });
    },
    executeRaw: async () => {
      throw new Error("executeRaw should not be called when seams are provided");
    },
  } as unknown as BrainEngine;
  return { engine, config, puts, links };
}

// Two 2-note clusters, well-separated in cosine space (threshold default 0.78).
const NOTE_VECS = [
  { slug: "inbox/a1", contentHash: "ca1", model: "m", title: "A one", snippet: "", vector: new Float32Array([1, 0, 0]) },
  { slug: "inbox/a2", contentHash: "ca2", model: "m", title: "A two", snippet: "", vector: new Float32Array([0.99, 0.02, 0]) },
  { slug: "inbox/b1", contentHash: "cb1", model: "m", title: "B one", snippet: "", vector: new Float32Array([0, 1, 0]) },
  { slug: "inbox/b2", contentHash: "cb2", model: "m", title: "B two", snippet: "", vector: new Float32Array([0.02, 0.99, 0]) },
];
const HASH_A = md5(["ca1", "ca2"].sort().join(","));
const HASH_B = md5(["cb1", "cb2"].sort().join(","));

const STALE_STAT = { corpusHash: "HASH", noteCount: 4, maxUpdatedMs: Date.now() - 60 * 60 * 1000 };

describe("cluster_notes — skip gate (point 1) + debounce (point 2)", () => {
  test("corpus unchanged (same hash + mode) returns skipped in ~1 query", async () => {
    const rig = makeRig({ "cycle.cluster_notes.corpus_hash": "HASH:dry" });
    const r = await runPhaseClusterNotes(rig.engine, {
      _corpusStat: STALE_STAT,
      _noteVecs: NOTE_VECS,
      _chat: fakeChat('{"label":"x","slug":"x"}'),
    });
    expect(r.status).toBe("skipped");
    expect(r.details.reason).toBe("corpus_unchanged");
    expect(rig.puts.length).toBe(0);
  });

  test("dry->live flip is NOT skipped even when the corpus hash matches", async () => {
    const rig = makeRig({
      "cycle.cluster_notes.corpus_hash": "HASH:dry",
      "cycle.cluster_notes.dry_run": "false", // live
      "cycle.cluster_notes.cluster_hashes": JSON.stringify({
        [HASH_A]: { slug: "theme-a", label: "Theme A" },
        [HASH_B]: { slug: "theme-b", label: "Theme B" },
      }),
    });
    const r = await runPhaseClusterNotes(rig.engine, {
      _corpusStat: STALE_STAT,
      _noteVecs: NOTE_VECS,
      _chat: fakeChat('{"label":"unused","slug":"unused"}'),
    });
    expect(r.status).toBe("ok");
    // Both clusters cached -> zero LLM, but writes still happen (live).
    expect(r.details.llm_calls).toBe(0);
    expect(r.details.concepts_written).toBe(2);
    expect(r.details.links_added).toBe(4);
    expect(rig.links.every((l) => l.source === "cluster" && l.type === "relates_to")).toBe(true);
    expect(rig.config.get("cycle.cluster_notes.corpus_hash")).toBe("HASH:live");
  });

  test("debounce: a fresh inbox edit skips the tick", async () => {
    const rig = makeRig();
    const r = await runPhaseClusterNotes(rig.engine, {
      _corpusStat: { corpusHash: "HASH", noteCount: 4, maxUpdatedMs: Date.now() },
      _noteVecs: NOTE_VECS,
      _chat: fakeChat('{"label":"x","slug":"x"}'),
    });
    expect(r.status).toBe("skipped");
    expect(r.details.reason).toBe("debounce");
  });
});

describe("cluster_notes — member-hash LLM gate (point 4) + dry-run (point 6)", () => {
  test("dry-run labels only the NEW cluster, writes nothing, persists cache", async () => {
    const rig = makeRig({
      // Cluster A already cached; only B is new -> exactly one LLM call.
      "cycle.cluster_notes.cluster_hashes": JSON.stringify({
        [HASH_A]: { slug: "theme-a", label: "Theme A" },
      }),
    });
    const r = await runPhaseClusterNotes(rig.engine, {
      _corpusStat: STALE_STAT,
      _noteVecs: NOTE_VECS,
      _chat: fakeChat('{"label":"Theme B","slug":"theme-b"}'),
    });
    expect(r.status).toBe("ok");
    expect(r.details.dry_run).toBe(true);
    expect(r.details.clusters_total).toBe(2);
    expect(r.details.clusters_cached).toBe(1); // A reused
    expect(r.details.llm_calls).toBe(1); // only B
    // Dry-run writes NO pages/links...
    expect(rig.puts.length).toBe(0);
    expect(rig.links.length).toBe(0);
    // ...but persists the gate state (the mechanism point 4 mandates).
    const cache = JSON.parse(rig.config.get("cycle.cluster_notes.cluster_hashes")!);
    expect(cache[HASH_A]).toBeDefined();
    expect(cache[HASH_B]).toBeDefined();
    expect(cache[HASH_B].slug).toBe("theme-b");
    expect(rig.config.get("cycle.cluster_notes.corpus_hash")).toBe("HASH:dry");
  });
});

// ─── clusterByCentroid: centroid admission, diameter guard, argmax ────
//
// Vectors are built in 3-D so the geometry is exact and checkable by hand.
// A, B sit symmetrically about the x-axis with cos(A,B) = 0.78, so their
// normalized centroid is exactly (1,0,0). C is placed on the x/z plane with
// cos(C,A) = cos(C,B) = 0.74 -- BELOW threshold against either member (and so
// below it against the head), but cos(C, centroid) = 0.7844, ABOVE it. This is
// the real-corpus situation in miniature: "Designing slot machine payoffs..."
// scored 0.764 to the head and 0.797 to the centroid of the slot cluster.

import { clusterByCentroid } from "../src/core/cycle/cluster-notes.ts";

const v3 = (x: number, y: number, z: number) => new Float32Array([x, y, z]);
const A_X = Math.sqrt(0.89); // 0.943398
const A_Y = Math.sqrt(0.11); // 0.331662
const A = v3(A_X, A_Y, 0);
const B = v3(A_X, -A_Y, 0); // cos(A,B) = 0.89 - 0.11 = 0.78
const C_X = 0.74 / A_X; // 0.784388 -> cos(C,A) = cos(C,B) = 0.74
const C = v3(C_X, 0, Math.sqrt(1 - C_X * C_X));

describe("clusterByCentroid", () => {
  test("admits a note the head anchor would reject (cos to members 0.74, to centroid 0.784)", () => {
    const out = clusterByCentroid([A, B, C], (v) => v, 0.78, 0.70);
    expect(out).toHaveLength(1);
    expect(out[0]).toHaveLength(3);
    // Sanity: C really is below threshold against BOTH members, so head-anchored
    // or complete-link clustering could not have admitted it.
    const cos = (p: Float32Array, q: Float32Array) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    expect(cos(C, A)).toBeCloseTo(0.74, 3);
    expect(cos(C, B)).toBeCloseTo(0.74, 3);
  });

  test("diameter guard refuses a candidate too far from an existing member", () => {
    // Identical geometry and threshold; ONLY the floor changes. It must sit
    // above C's 0.74 to the members but at/below A-B's own 0.78, or it would
    // break {A,B} apart too and prove nothing about C.
    const out = clusterByCentroid([A, B, C], (v) => v, 0.78, 0.76);
    expect(out).toHaveLength(2);
    expect(out[0]).toEqual([A, B]); // still one cluster: cos(A,B) = 0.78 >= 0.76
    expect(out[1]).toEqual([C]); // C rejected: 0.74 < 0.76, despite centroid 0.784
  });

  test("argmax, not first-match: joins the most similar cluster, not the oldest", () => {
    const rad = (d: number) => (d * Math.PI) / 180;
    const at = (deg: number) => v3(Math.cos(rad(deg)), Math.sin(rad(deg)), 0);
    const p0 = at(0); // cluster 1 head
    const p50 = at(50); // cos(p0,p50) = 0.643 -> its own cluster
    const p30 = at(30); // cos to p0 = 0.866; cos to p50 = 0.940 -> belongs with p50
    const out = clusterByCentroid([p0, p50, p30], (v) => v, 0.78, 0.70);
    expect(out).toHaveLength(2);
    expect(out[0]).toEqual([p0]); // NOT [p0, p30] -- first-match would have done that
    expect(out[1]).toEqual([p50, p30]);
  });

  test("unembedded items are dropped, never clustered", () => {
    const out = clusterByCentroid([A, B, C], (v) => (v === C ? null : v), 0.78, 0.70);
    expect(out).toHaveLength(1);
    expect(out[0]).toEqual([A, B]);
  });
});
