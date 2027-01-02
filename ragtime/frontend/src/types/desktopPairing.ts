/** Wire types for paired Ragtime servers as the Desktop shell reports them (snake_case JSON). */

export type PairedServerState = 'online' | 'offline' | 'auth_expired' | 'checking';

export type HostedUnavailableCode = 'heartbeat_missing' | 'heartbeat_failed' | 'tool_disabled';

export type PairingErrorCode =
  | 'invalid_url'
  | 'unreachable'
  | 'not_ragtime_server'
  | 'oauth_not_enabled'
  | 'origin_mismatch'
  | 'already_paired'
  | 'browser_unavailable'
  | 'access_denied'
  | 'timed_out'
  | 'cancelled'
  | 'verification_failed';

export interface PairingErrorDetail {
  code: PairingErrorCode | string;
  message: string;
  canonical_origin?: string | null;
}

export interface HostedCatalogItem {
  kind: 'tool_config' | 'document_index';
  item_id: string;
  slug: string;
  name: string;
  tool_type: string;
  description: string;
  group_id: string | null;
  group_name: string | null;
  effective_allow_write: boolean;
  available: boolean;
  unavailable_code: HostedUnavailableCode | null;
  skill_count: number;
}

export interface HostedGroupItem {
  id: string;
  name: string;
  description: string;
  sort_order: number;
}

export interface LocalPairedServerView {
  id: string;
  origin: string;
  host: string;
  state: PairedServerState;
  account_label: string;
  user_id?: string;
  last_checked_at: string;
  available_count: number;
  total_count: number;
  groups: HostedGroupItem[];
  items: HostedCatalogItem[];
}

export interface UnpairResponse {
  removed: boolean;
  partial_unpair: boolean;
  message?: string | null;
}
