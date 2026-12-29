import { describe, expect, it } from 'vitest';
import { parseProfile } from './profile';

const desktop = {
  version: 1,
  platform: 'darwin',
  views: ['chat', 'indexer', 'settings'],
  capabilities: ['chat', 'folders'],
  providers: ['ollama', 'openai_compatible'],
  toolModes: [],
  notices: [],
  defaults: { themePack: 'modern', webglBackground: false },
};

describe('desktop bootstrap', () => {
  it('does not reject desktop startup when hosted providers are available', () => {
    const providers = ['openai', 'anthropic', ...desktop.providers];
    expect(parseProfile({ ...desktop, providers }).providers).toEqual(providers);
  });
  it('accepts a compatible local-only view', () => {
    expect(parseProfile(desktop).views).toEqual(['chat', 'indexer', 'settings']);
  });

  it.each([
    { version: 0 },
    { views: ['chat', 'userspace'] },
    { views: ['chat', 'users'] },
    { capabilities: ['login'] },
    { providers: ['claude_code'] },
    { toolModes: ['desktop_shell'] },
    { toolModes: ['solidworks'] },
    { defaults: { themePack: 'unknown' } },
  ])('rejects incompatible capabilities %s', (override) => {
    expect(() => parseProfile({ ...desktop, ...override })).toThrow();
  });
});
