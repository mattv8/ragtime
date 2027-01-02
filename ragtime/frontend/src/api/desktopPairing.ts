import type {
  LocalPairedServerView,
  PairingErrorDetail,
  UnpairResponse,
} from '../types/desktopPairing';
import { apiFetch } from './client';
import { invokeDesktop } from './desktopTransport';

const PAIRED_SERVERS_PATH = '/desktop/paired-servers';

const FALLBACK_PAIRING_ERROR: PairingErrorDetail = {
  code: 'verification_failed',
  message: 'Could not complete sign-in. Check the server address and try again.',
};

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await apiFetch(path, init);
  if (!response.ok) throw new Error(`Request failed with status ${response.status}`);
  return (await response.json()) as T;
}

export async function listPairedServers(): Promise<LocalPairedServerView[]> {
  const data = await requestJson<{ servers: LocalPairedServerView[] }>(PAIRED_SERVERS_PATH);
  return data.servers;
}

export function refreshPairedServer(serverId: string): Promise<LocalPairedServerView> {
  return requestJson<LocalPairedServerView>(
    `${PAIRED_SERVERS_PATH}/${encodeURIComponent(serverId)}/refresh`,
    { method: 'POST' },
  );
}

export function unpairServer(serverId: string): Promise<UnpairResponse> {
  return requestJson<UnpairResponse>(`${PAIRED_SERVERS_PATH}/${encodeURIComponent(serverId)}`, {
    method: 'DELETE',
  });
}

export function connectPairedServer(params: {
  resource: string;
  operationId: string;
  serverId?: string;
}): Promise<LocalPairedServerView> {
  return invokeDesktop<LocalPairedServerView>('desktop_connect_company', {
    resource: params.resource,
    operationId: params.operationId,
    serverId: params.serverId ?? null,
  });
}

export function cancelPairedServerConnect(operationId: string): Promise<void> {
  return invokeDesktop<void>('desktop_cancel_company_connect', { operationId });
}

/** True for the abort a profile or launch switch raises; callers drop these silently. */
export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function toRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value === 'string') {
    try {
      return toRecord(JSON.parse(value));
    } catch {
      return null;
    }
  }
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

/**
 * Maps a native or HTTP pairing failure to a displayable detail.
 * Accepts the JSON string the Tauri shell returns, a 422 `{ detail }` body, or an Error.
 * Rethrows abort errors so callers can drop them without showing a message.
 */
export function parsePairingError(error: unknown): PairingErrorDetail {
  if (isAbortError(error)) throw error;
  const source = toRecord(error);
  const fromDetail = toRecord(source?.detail) ?? source;
  const fromMessage = !fromDetail?.code && error instanceof Error ? toRecord(error.message) : null;
  const record = fromDetail?.code ? fromDetail : fromMessage;
  if (
    typeof record?.code === 'string' &&
    typeof record.message === 'string' &&
    record.message.trim()
  ) {
    return {
      code: record.code,
      message: record.message,
      canonical_origin:
        typeof record.canonical_origin === 'string' ? record.canonical_origin : null,
    };
  }
  return { ...FALLBACK_PAIRING_ERROR };
}
