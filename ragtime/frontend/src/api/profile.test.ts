import { describe, expect, it } from 'vitest';
import {
  desktopProviderGroups,
  desktopProviderIds,
  desktopProviderLabels,
  desktopProviderSubjects,
  isDesktopProviderId,
} from '@/desktopProviders';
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
  it('keeps old profiles with legacy company capability accepted', () => {
    const legacy = { ...desktop, capabilities: ['chat', 'company', 'connections'] };
    expect(parseProfile(legacy).capabilities).toEqual(['chat', 'company', 'connections']);
  });
  it('accepts the mcp capability', () => {
    expect(parseProfile({ ...desktop, capabilities: ['chat', 'mcp'] }).capabilities).toEqual([
      'chat',
      'mcp',
    ]);
  });
  it('accepts every canonical provider ID from the shared list', () => {
    const providers = [...desktopProviderIds];
    expect(parseProfile({ ...desktop, providers }).providers).toEqual(providers);
  });

  it.each([
    { version: 0 },
    { views: ['chat', 'userspace'] },
    { views: ['chat', 'users'] },
    { capabilities: ['login'] },
    { providers: ['claude_code_pro'] },
    { providers: ['github_models'] },
    { toolModes: ['desktop_shell'] },
    { toolModes: ['solidworks'] },
    { defaults: { themePack: 'unknown' } },
  ])('rejects incompatible capabilities %s', (override) => {
    expect(() => parseProfile({ ...desktop, ...override })).toThrow();
  });
});

describe('desktop provider catalogue', () => {
  it('lists the eleven canonical provider IDs once each', () => {
    expect(desktopProviderIds).toHaveLength(11);
    expect(new Set(desktopProviderIds).size).toBe(11);
    expect(desktopProviderIds).toEqual(
      expect.arrayContaining([
        'openai',
        'anthropic',
        'openrouter',
        'ollama',
        'llama_cpp',
        'lmstudio',
        'omlx',
        'openai_compatible',
        'github_copilot',
        'openai_codex',
        'claude_code',
      ]),
    );
  });

  it('gives every canonical provider a label, group and privacy subject', () => {
    for (const id of desktopProviderIds) {
      expect(desktopProviderLabels[id]).toEqual(expect.any(String));
      expect(desktopProviderGroups[id]).toEqual(expect.any(String));
      expect(desktopProviderSubjects[id]).toEqual(expect.any(String));
    }
  });

  it('groups subscription sign-ins, API keys and local runtimes', () => {
    expect(desktopProviderGroups.claude_code).toBe('subscription');
    expect(desktopProviderGroups.github_copilot).toBe('subscription');
    expect(desktopProviderGroups.openai_codex).toBe('subscription');
    expect(desktopProviderGroups.openrouter).toBe('api_key');
    expect(desktopProviderGroups.llama_cpp).toBe('local');
    expect(desktopProviderGroups.omlx).toBe('local');
  });

  it('recognises only canonical IDs', () => {
    expect(isDesktopProviderId('openrouter')).toBe(true);
    expect(isDesktopProviderId('github_models')).toBe(false);
    expect(isDesktopProviderId('__proto__')).toBe(false);
    expect(isDesktopProviderId(undefined)).toBe(false);
  });
});
