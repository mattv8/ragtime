export const providerNames = {
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  ollama: 'Ollama on this computer',
  openai_compatible: 'Compatible server',
};

export type Provider = keyof typeof providerNames;

export const providerSubjects = {
  openai: 'OpenAI',
  anthropic: 'Anthropic',
  ollama: 'Ollama',
  openai_compatible: 'your server',
};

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
};

export function hostedProvider(provider: Provider) {
  return provider === 'openai' || provider === 'anthropic' ? hostedProviders[provider] : null;
}
