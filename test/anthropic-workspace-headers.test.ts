import { describe, expect, test } from 'bun:test';
import { anthropicWorkspaceHeaders } from '../src/core/ai/anthropic-key.ts';

// Organization-level (service-account) keys are not scoped to a workspace;
// the API rejects them unless each request carries `anthropic-workspace-id`.
describe('anthropicWorkspaceHeaders', () => {
  test('returns the workspace header when ANTHROPIC_WORKSPACE_ID is set', () => {
    expect(anthropicWorkspaceHeaders({ ANTHROPIC_WORKSPACE_ID: 'wrkspc_abc' })).toEqual({
      'anthropic-workspace-id': 'wrkspc_abc',
    });
  });

  test('trims surrounding whitespace from the id', () => {
    expect(anthropicWorkspaceHeaders({ ANTHROPIC_WORKSPACE_ID: '  wrkspc_abc\n' })).toEqual({
      'anthropic-workspace-id': 'wrkspc_abc',
    });
  });

  test('returns undefined when the id is unset or blank', () => {
    expect(anthropicWorkspaceHeaders({})).toBeUndefined();
    expect(anthropicWorkspaceHeaders({ ANTHROPIC_WORKSPACE_ID: '' })).toBeUndefined();
    expect(anthropicWorkspaceHeaders({ ANTHROPIC_WORKSPACE_ID: '   ' })).toBeUndefined();
  });

  test('defaults to process.env', () => {
    const prev = process.env.ANTHROPIC_WORKSPACE_ID;
    process.env.ANTHROPIC_WORKSPACE_ID = 'wrkspc_from_env';
    try {
      expect(anthropicWorkspaceHeaders()).toEqual({ 'anthropic-workspace-id': 'wrkspc_from_env' });
    } finally {
      if (prev === undefined) delete process.env.ANTHROPIC_WORKSPACE_ID;
      else process.env.ANTHROPIC_WORKSPACE_ID = prev;
    }
  });
});
