import { desktopProviderIds } from '@/desktopProviders';

const views = ['chat', 'indexer', 'tools', 'settings'] as const;
const capabilities = [
  'chat',
  'attachments',
  'branches',
  'folders',
  'connections',
  // Legacy: company history from older profiles stays accepted.
  'company',
  'mcp',
] as const;
const connections = ['postgres', 'mysql', 'mssql', 'http', 'ssh', 'odoo'] as const;
export type DesktopView = (typeof views)[number];

function oneOf<T extends string>(value: unknown, allowed: readonly T[]): T {
  if (typeof value !== 'string' || !allowed.some((item) => item === value)) {
    throw new Error('Incompatible desktop capabilities');
  }
  return value as T;
}

function allowedList<T extends string>(items: unknown, allowed: readonly T[]): T[] {
  if (!Array.isArray(items)) throw new Error('Invalid desktop capabilities');
  return items.map((item) => oneOf(item, allowed));
}

export function parseProfile(data: unknown) {
  if (!data || typeof data !== 'object') throw new Error('Missing desktop profile');
  const profile = data as Record<string, unknown>;
  const defaults = profile.defaults as Record<string, unknown> | undefined;
  if (
    profile.version !== 1 ||
    defaults?.themePack !== 'modern' ||
    defaults.webglBackground !== false
  ) {
    throw new Error('Incompatible desktop profile');
  }
  const platform = oneOf(profile.platform, ['darwin', 'win32', 'linux'] as const);
  const visible = allowedList(profile.views, views);
  if (!visible.includes('chat')) throw new Error('Desktop chat is unavailable');
  return {
    version: 1,
    platform,
    views: visible,
    capabilities: allowedList(profile.capabilities, capabilities),
    providers: allowedList(profile.providers, desktopProviderIds),
    toolModes: allowedList(
      profile.toolModes,
      platform === 'win32' ? ([...connections, 'solidworks', 'pdm'] as const) : connections,
    ),
    notices: allowedList(profile.notices, ['storage', 'update', 'folder'] as const),
    defaults: { themePack: 'modern', webglBackground: false } as const,
  };
}

export type ProfileView = ReturnType<typeof parseProfile>;
