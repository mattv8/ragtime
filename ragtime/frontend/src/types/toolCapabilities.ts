import type { ToolType } from './api';

export interface ToolsPanelCapabilities {
  allowedToolTypes: readonly ToolType[];
  allowUserAccessControl: boolean;
  allowContentProtection: boolean;
  allowMountSources: boolean;
  allowDockerContainerMode: boolean;
  allowQuickPairing: boolean;
  allowSchemaIndexing: boolean;
  allowHttpOAuthRedirect: boolean;
  liveHealthStream: boolean;
  persistFilterInUrl: boolean;
  privacyRecipientLabel?: string;
}

export const DESKTOP_ALLOWED_TOOL_TYPES: readonly ToolType[] = [
  'postgres',
  'mysql',
  'mssql',
  'http_api',
  'ssh_shell',
  'windows_shell',
  'odoo_shell',
];

export const SERVER_TOOLS_CAPABILITIES: ToolsPanelCapabilities = {
  allowedToolTypes: [
    'ssh_shell',
    'windows_shell',
    'postgres',
    'mysql',
    'mssql',
    'influxdb',
    'http_api',
    'odoo_shell',
    'filesystem_indexer',
    'solidworks',
    'solidworks_pdm',
  ],
  allowUserAccessControl: true,
  allowContentProtection: true,
  allowMountSources: true,
  allowDockerContainerMode: true,
  allowQuickPairing: true,
  allowSchemaIndexing: true,
  allowHttpOAuthRedirect: true,
  liveHealthStream: true,
  persistFilterInUrl: true,
};

export function createDesktopToolsCapabilities(options?: {
  recipient?: string;
}): ToolsPanelCapabilities {
  return {
    allowedToolTypes: DESKTOP_ALLOWED_TOOL_TYPES,
    allowUserAccessControl: false,
    allowContentProtection: false,
    allowMountSources: false,
    allowDockerContainerMode: false,
    allowQuickPairing: false,
    allowSchemaIndexing: false,
    allowHttpOAuthRedirect: false,
    liveHealthStream: false,
    persistFilterInUrl: false,
    privacyRecipientLabel: options?.recipient,
  };
}
