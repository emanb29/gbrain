/**
 * Tests for src/core/cluster/index.ts (#2169 part A — read-only near-duplicate
 * page clustering). Covers the pure logic: connected-components grouping,
 * single-embedding-space enforcement, medoid canonical selection, the guard's
 * partition parser (fail-closed on bad output), and guardCluster's fail-open
 * contract.
 */
import { describe, test, expect } from 'bun:test';
import {
  DEFAULT_CLUSTER_THRESHOLD,
  meanPool,
  connectedComponents,
  buildClusterRecord,
  parseGuardPartition,
  guardCluster,
  type PageVector,
} from '../src/core/cluster/index.ts';

function pv(slug: string, v: number[], model = 'm'): PageVector {
  return { slug, type: 'note', model, vector: new Float32Array(v), title: slug, snippet: slug };
}

describe('cluster: constants', () => {
  test('default threshold is the near-duplicate knob, not loose topical', () => {
    expect(DEFAULT_CLUSTER_THRESHOLD).toBeGreaterThan(0.8);
    expect(DEFAULT_CLUSTER_THRESHOLD).toBeLessThanOrEqual(1);
  });
});

describe('cluster: meanPool', () => {
  test('averages component-wise', () => {
    const out = meanPool([new Float32Array([2, 0]), new Float32Array([0, 4])]);
    expect([...out]).toEqual([1, 2]);
  });
});

describe('cluster: connectedComponents', () => {
  test('groups near-identical vectors, isolates far ones', () => {
    const items = [pv('a', [1, 0, 0]), pv('b', [0.99, 0.01, 0]), pv('c', [0, 0, 1])];
    const comps = connectedComponents(items, 0.9)
      .map((g) => g.map((i) => items[i].slug).sort())
      .sort((x, y) => x[0].localeCompare(y[0]));
    expect(comps).toEqual([['a', 'b'], ['c']]);
  });

  test('transitive merge via connectivity (a~b, b~c => one component)', () => {
    // a and c are NOT directly similar, but both link through b.
    const items = [pv('a', [1, 0, 0]), pv('b', [0.8, 0.6, 0]), pv('c', [0, 1, 0])];
    const comps = connectedComponents(items, 0.5);
    expect(comps.length).toBe(1);
    expect(comps[0].length).toBe(3);
  });

  test('never draws an edge across embedding models (meaningless cosine)', () => {
    const items = [pv('a', [1, 0, 0], 'voyage'), pv('b', [1, 0, 0], 'openai')];
    const comps = connectedComponents(items, 0.9);
    expect(comps.map((g) => g.length).sort()).toEqual([1, 1]);
  });

  test('order-independent (union-find, not first-centroid)', () => {
    const forward = [pv('a', [1, 0]), pv('b', [0.99, 0.01]), pv('c', [0.98, 0.02])];
    const reverse = [...forward].reverse();
    const norm = (items: PageVector[]) =>
      connectedComponents(items, 0.9)
        .map((g) => g.map((i) => items[i].slug).sort().join(','))
        .sort();
    expect(norm(forward)).toEqual(norm(reverse));
  });
});

describe('cluster: buildClusterRecord', () => {
  test('emits sorted members, pairwise sims, min/max, and medoid canonical', () => {
    // z is the centroid-most page (closest to both a and m) => canonical.
    const rec = buildClusterRecord([pv('z', [1, 0, 0]), pv('a', [0.98, 0, 0.02]), pv('m', [0.99, 0.01, 0])]);
    expect(rec.members).toEqual(['a', 'm', 'z']);
    expect(rec.pairwise.length).toBe(3); // C(3,2)
    expect(rec.suggested_canonical).toBe('z');
    expect(rec.min_similarity).toBeLessThanOrEqual(rec.max_similarity);
  });

  test('canonical tiebreak is deterministic (lexical slug)', () => {
    const rec = buildClusterRecord([pv('b', [1, 0]), pv('a', [1, 0])]);
    expect(rec.suggested_canonical).toBe('a');
  });
});

describe('cluster: parseGuardPartition', () => {
  const slugs = ['a', 'b', 'c'];
  test('parses a valid partition embedded in prose', () => {
    expect(parseGuardPartition('sure! {"groups":[["a","b"],["c"]]} done', slugs)).toEqual([['a', 'b'], ['c']]);
  });
  test('rejects a hallucinated slug', () => {
    expect(parseGuardPartition('{"groups":[["a","x"],["c"]]}', slugs)).toBeNull();
  });
  test('rejects a dropped slug', () => {
    expect(parseGuardPartition('{"groups":[["a","b"]]}', slugs)).toBeNull();
  });
  test('rejects a duplicate assignment', () => {
    expect(parseGuardPartition('{"groups":[["a","b"],["b","c"]]}', slugs)).toBeNull();
  });
  test('returns null on non-JSON', () => {
    expect(parseGuardPartition('no json at all', slugs)).toBeNull();
  });
});

describe('cluster: guardCluster', () => {
  const members = [pv('a', [1, 0, 0]), pv('b', [1, 0, 0])];

  test('happy path: model splits a distinct-idea cluster', async () => {
    const out = await guardCluster(members, async () => '{"groups":[["a"],["b"]]}');
    expect(out.ok).toBe(true);
    expect(out.groups).toEqual([['a'], ['b']]);
  });

  test('fail-open: keeps the cluster unchanged when the model throws', async () => {
    const out = await guardCluster(members, async () => {
      throw new Error('llm unavailable');
    });
    expect(out.ok).toBe(false);
    expect(out.groups).toEqual([['a', 'b']]);
  });

  test('fail-open: keeps the cluster when output is unparseable', async () => {
    const out = await guardCluster(members, async () => 'I refuse to answer.');
    expect(out.ok).toBe(false);
    expect(out.groups).toEqual([['a', 'b']]);
  });
});
