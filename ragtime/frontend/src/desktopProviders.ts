import type { LlmProvider } from '@/types/api';

/**
 * Canonical Desktop provider IDs: the eleven LLM providers in the shared `LlmProvider` union.
 * Records keyed by `LlmProvider` fail to compile when a provider is added or removed.
 */
export type DesktopProviderId = LlmProvider;

export const desktopProviderLabels: Record<DesktopProviderId, string> = {
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  openrouter: 'OpenRouter',
  ollama: 'Ollama',
  llama_cpp: 'llama.cpp',
  lmstudio: 'LM Studio',
  omlx: 'oMLX',
  openai_compatible: 'OpenAI-compatible',
  github_copilot: 'GitHub Copilot',
  openai_codex: 'OpenAI Codex',
  claude_code: 'Claude Code',
};

export const desktopProviderIds = Object.keys(desktopProviderLabels) as DesktopProviderId[];

const desktopProviderIdSet: ReadonlySet<string> = new Set(desktopProviderIds);

export function isDesktopProviderId(value: unknown): value is DesktopProviderId {
  return typeof value === 'string' && desktopProviderIdSet.has(value);
}

export type DesktopProviderGroup = 'subscription' | 'api_key' | 'local';

export const desktopProviderGroupLabels: Record<DesktopProviderGroup, string> = {
  subscription: 'Subscription sign-in',
  api_key: 'API key or server',
  local: 'Runs on this computer',
};

export const desktopProviderGroups: Record<DesktopProviderId, DesktopProviderGroup> = {
  github_copilot: 'subscription',
  openai_codex: 'subscription',
  claude_code: 'subscription',
  openai: 'api_key',
  anthropic: 'api_key',
  openrouter: 'api_key',
  openai_compatible: 'api_key',
  ollama: 'local',
  llama_cpp: 'local',
  lmstudio: 'local',
  omlx: 'local',
};

/** Subject used in privacy copy, such as "Your messages go to OpenRouter". */
export const desktopProviderSubjects: Record<DesktopProviderId, string> = {
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  openrouter: 'OpenRouter',
  ollama: 'Ollama',
  llama_cpp: 'llama.cpp',
  lmstudio: 'LM Studio',
  omlx: 'oMLX',
  openai_compatible: 'your server',
  github_copilot: 'GitHub Copilot',
  openai_codex: 'OpenAI Codex',
  claude_code: 'Claude Code',
};

export type Provider = DesktopProviderId;

export const providerNames: Record<Provider, string> = {
  ...desktopProviderLabels,
  ollama: 'Ollama on this computer',
  openai_compatible: 'Compatible server',
};

export const providerSubjects: Record<Provider, string> = desktopProviderSubjects;

export function providerSentenceStart(provider: Provider) {
  const subject = providerSubjects[provider];
  return subject.charAt(0).toUpperCase() + subject.slice(1);
}

export const hostedProviders = {
  openai: {
    site: 'platform.openai.com',
    keys: 'platform.openai.com/api-keys',
    billing: 'platform.openai.com/settings/organization/billing',
  },
  anthropic: {
    site: 'platform.claude.com',
    keys: 'platform.claude.com/settings/keys',
    billing: 'platform.claude.com/settings/billing',
  },
  openrouter: {
    site: 'openrouter.ai',
    keys: 'openrouter.ai/settings/keys',
    billing: 'openrouter.ai/settings/credits',
  },
};

export function hostedProvider(provider: Provider) {
  return provider === 'openai' || provider === 'anthropic' || provider === 'openrouter'
    ? hostedProviders[provider]
    : null;
}
