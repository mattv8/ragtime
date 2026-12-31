import type { IndexAnalysisResult } from '@/types';
import { apiFetch } from './client';
import { invokeDesktop } from './desktopTransport';

export interface DesktopSourceOptions {
  search_mode: 'hybrid' | 'text';
  include_code: boolean;
  file_patterns: string[];
  exclude_patterns: string[];
}

export interface DesktopAnalysisResult extends IndexAnalysisResult {
  review_token: string;
  label: string;
  chunk_limit: number;
  over_limit: boolean;
  truncated?: boolean;
  skipped_files: number;
  scanned_entries: number;
  is_network: boolean;
  branch?: string;
  commit_sha?: string;
}

export interface DesktopIndexSource extends DesktopSourceOptions {
  id: string;
  source_kind: 'folder' | 'git';
  label: string;
  state: 'idle' | 'scanning' | 'ready' | 'error' | 'cancelled' | 'reselect';
  processed: number;
  skipped: number;
  total?: number;
  phase?: string;
  file_count?: number;
  chunk_count?: number;
  size_bytes?: number;
  last_indexed_at?: string | null;
  semantic_available?: boolean;
  error?: string;
  url?: string;
  branch?: string;
  commit_sha?: string | null;
  requires_token?: boolean;
}

export interface DesktopSearchMatch {
  grant_id?: string;
  source_id?: string;
  source_kind: 'folder' | 'git';
  path: string;
  ordinal: number;
  content: string;
  score: number;
  start_line?: number;
  end_line?: number;
}

export interface DesktopGitBranchResponse {
  branches: string[];
  default_branch: string | null;
  visibility: 'public' | 'private' | 'error';
  message?: string;
}

export interface DesktopGitListResponse {
  git_available: boolean;
  sources: DesktopIndexSource[];
}

export interface DesktopFolderDraftSelection {
  draft_id: string;
  label: string;
}

export interface DesktopGitDraftParams extends DesktopSourceOptions {
  draft_id?: string;
  url: string;
  branch?: string;
  git_token?: string;
}

export interface DesktopGitWizardAdapter {
  gitAvailable: boolean;
  fetchBranches: (url: string, gitToken?: string) => Promise<DesktopGitBranchResponse>;
  analyzeDraft: (
    params: DesktopGitDraftParams,
  ) => Promise<DesktopAnalysisResult & { draft_id: string }>;
  startDraft: (
    id: string,
    reviewToken: string,
    options: DesktopSourceOptions,
  ) => Promise<{ id: string }>;
  discardDraft?: (id: string) => Promise<unknown>;
  editSource?: DesktopIndexSource | null;
  analyzeSource?: (id: string, options: DesktopSourceOptions) => Promise<DesktopAnalysisResult>;
  saveSource?: (
    id: string,
    params: Partial<DesktopSourceOptions> & { git_token?: string; branch?: string },
  ) => Promise<{ id: string }>;
  onBusyChange?: (busy: boolean) => void;
}

export class DesktopRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'DesktopRequestError';
  }
}

export async function readDesktopError(response: Response, fallback: string): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (
      body &&
      typeof body === 'object' &&
      'detail' in body &&
      typeof body.detail === 'string' &&
      !/[\r\n]|traceback|stack trace/i.test(body.detail)
    ) {
      return body.detail;
    }
  } catch {
    // Ignore non-JSON error bodies.
  }
  return fallback;
}

async function request<T>(path: string, method = 'GET', body?: unknown): Promise<T> {
  const response = await apiFetch(path, {
    method,
    ...(body === undefined
      ? {}
      : {
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        }),
  });
  if (!response.ok) {
    throw new DesktopRequestError(
      await readDesktopError(response, 'Desktop request failed.'),
      response.status,
    );
  }
  return response.json() as Promise<T>;
}

const folderDraft = (id: string) => `/desktop/indexer/drafts/${encodeURIComponent(id)}`;
const folder = (id: string) => `/desktop/folders/${encodeURIComponent(id)}`;
const gitDraft = (id: string) => `/desktop/indexer/git-drafts/${encodeURIComponent(id)}`;
const git = (id: string) => `/desktop/git/${encodeURIComponent(id)}`;
type DesktopScope = { grant_id?: string; source_id?: string };

export const pickFolderDraft = () =>
  invokeDesktop<DesktopFolderDraftSelection | null>('desktop_pick_folder_draft');
export const analyzeFolderDraft = (id: string, options: DesktopSourceOptions) =>
  request<DesktopAnalysisResult>(`${folderDraft(id)}/analyze`, 'POST', options);
export const startFolderDraft = (id: string, reviewToken: string, options: DesktopSourceOptions) =>
  request<{ id: string }>(`${folderDraft(id)}/start`, 'POST', {
    review_token: reviewToken,
    ...options,
  });
export const discardFolderDraft = (id: string) => request<{ ok: true }>(folderDraft(id), 'DELETE');
export const listDesktopFolders = () => request<DesktopIndexSource[]>('/desktop/folders');
export const analyzeDesktopFolder = (id: string, options: DesktopSourceOptions) =>
  request<DesktopAnalysisResult>(`${folder(id)}/analyze`, 'POST', options);
export const scanDesktopFolder = (id: string, options?: Partial<DesktopSourceOptions>) =>
  request<null>(`${folder(id)}/scan`, 'POST', options);
export const cancelDesktopFolder = (id: string) => request<null>(`${folder(id)}/cancel`, 'POST');
export const removeDesktopFolder = (id: string) => request<null>(folder(id), 'DELETE');
export const searchDesktopSources = (query: string, scope?: DesktopScope) =>
  request<DesktopSearchMatch[]>('/desktop/folders/search', 'POST', { query, ...scope });
export const previewDesktopFile = (path: string, scope: DesktopScope) =>
  request<{ content: string }>('/desktop/folders/preview', 'POST', { path, ...scope });
export const listDesktopGitSources = () => request<DesktopGitListResponse>('/desktop/git');
export const fetchDesktopGitBranches = (url: string, gitToken?: string) =>
  request<DesktopGitBranchResponse>('/desktop/git/branches', 'POST', { url, git_token: gitToken });
export const analyzeDesktopGitDraft = (params: DesktopGitDraftParams) =>
  request<DesktopAnalysisResult & { draft_id: string }>(
    '/desktop/indexer/git-drafts/analyze',
    'POST',
    params,
  );
export const startDesktopGitDraft = (
  id: string,
  reviewToken: string,
  options: DesktopSourceOptions,
) =>
  request<{ id: string }>(`${gitDraft(id)}/start`, 'POST', {
    review_token: reviewToken,
    ...options,
  });
export const discardDesktopGitDraft = (id: string) => request<{ ok: true }>(gitDraft(id), 'DELETE');
export const analyzeDesktopGitSource = (id: string, options: DesktopSourceOptions) =>
  request<DesktopAnalysisResult>(`${git(id)}/analyze`, 'POST', options);
export const refreshDesktopGitSource = (
  id: string,
  params: Partial<DesktopSourceOptions> & { git_token?: string; branch?: string },
) => request<{ id: string }>(`${git(id)}/refresh`, 'POST', params);
export const cancelDesktopGitSource = (id: string) =>
  request<{ ok: true }>(`${git(id)}/cancel`, 'POST');
export const removeDesktopGitSource = (id: string) => request<{ ok: true }>(git(id), 'DELETE');
