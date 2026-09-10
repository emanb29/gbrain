/**
 * printHuman surfaces a degraded phase's warnings, not just their count.
 *
 * The human summary used to print only "(6 warning(s))" after a phase line, so
 * an unattended cron log could never say WHY a phase degraded — the reasons
 * lived only in `details.warnings`, which only `--json` exposed. A nightly
 * propose_takes that aborted after 5 extractor failures left no clue in the
 * log about what those failures were.
 */

import { describe, test, expect } from 'bun:test';
import type { CycleReport, PhaseResult } from '../src/core/cycle.ts';
import { __testing as dreamTesting } from '../src/commands/dream.ts';

const { printHuman } = dreamTesting;

function totals(): CycleReport['totals'] {
  return {
    lint_fixes: 0,
    backlinks_added: 0,
    pages_synced: 0,
    pages_extracted: 0,
    pages_embedded: 0,
    orphans_found: 0,
    transcripts_processed: 0,
    synth_pages_written: 0,
    patterns_written: 0,
    pages_emotional_weight_recomputed: 0,
    edges_resolved: 0,
    edges_ambiguous: 0,
    purged_sources_count: 0,
    purged_pages_count: 0,
    facts_consolidated: 0,
    consolidate_takes_written: 0,
    phantoms_redirected: 0,
    phantoms_ambiguous: 0,
    phantoms_skipped_drift: 0,
  };
}

function phase(status: PhaseResult['status'], warnings: unknown[]): PhaseResult {
  return {
    phase: 'propose_takes',
    status,
    duration_ms: 1000,
    summary: `propose_takes: scanned 5 pages (${warnings.length} warning(s))`,
    details: { warnings },
  };
}

function render(p: PhaseResult): string[] {
  const report: CycleReport = {
    schema_version: '1',
    timestamp: new Date().toISOString(),
    duration_ms: 1000,
    status: 'partial',
    brain_dir: '/tmp/brain',
    phases: [p],
    totals: totals(),
  };
  const lines: string[] = [];
  const original = console.log;
  console.log = (...args: unknown[]) => { lines.push(args.map(String).join(' ')); };
  try {
    printHuman(report);
  } finally {
    console.log = original;
  }
  return lines;
}

describe('printHuman — phase warnings are printed, not just counted', () => {
  test('a failed phase prints each warning under its line', () => {
    const lines = render(phase('fail', [
      'inbox/a: extractor threw: Concurrency limit exceeded',
      'inbox/b: extractor threw: The operation timed out',
    ]));
    expect(lines).toContain('      ! inbox/a: extractor threw: Concurrency limit exceeded');
    expect(lines).toContain('      ! inbox/b: extractor threw: The operation timed out');
  });

  test('a warn phase prints its warnings too', () => {
    const lines = render(phase('warn', ['page x: output truncated at maxTokens=2048']));
    expect(lines.some((l) => l.includes('output truncated at maxTokens=2048'))).toBe(true);
  });

  test('an ok phase stays quiet even if details happen to carry warnings', () => {
    const lines = render(phase('ok', ['informational note']));
    expect(lines.some((l) => l.includes('informational note'))).toBe(false);
  });

  test('long lists are capped with a pointer to --json', () => {
    const many = Array.from({ length: 8 }, (_, i) => `warning ${i}`);
    const lines = render(phase('fail', many));
    expect(lines.filter((l) => /^ {6}! warning \d$/.test(l))).toHaveLength(5);
    expect(lines).toContain('      ! …and 3 more (run with --json for all)');
  });

  test('multi-line and very long warnings stay on one truncated line', () => {
    const lines = render(phase('fail', [`first line\nsecond line ${'x'.repeat(400)}`]));
    const line = lines.find((l) => l.startsWith('      ! first line second line'));
    expect(line).toBeDefined();
    expect(line!.endsWith('…')).toBe(true);
    expect(line!.length).toBeLessThanOrEqual(6 + 2 + 240 + 1);
  });
});
