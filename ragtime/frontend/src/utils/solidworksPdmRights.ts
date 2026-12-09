import type { PdmRightsItem, PdmRightsResponse } from '../api/solidworks';
import { vaultFolderKey } from './solidworksPdmLink';

export type FolderRightsState = 'write_ready' | 'missing_write' | 'not_found' | 'not_checked';

export const FOLDER_RIGHTS_LABEL: Record<Exclude<FolderRightsState, 'not_checked'>, string> = {
  write_ready: 'Folder allows add and check-out',
  missing_write: 'Missing add or check-out rights',
  not_found: 'Not found in the vault, or hidden from this PDM user',
};

export interface RightsState {
  root: 'ok' | 'no_read' | 'not_checked';
  folders: Record<string, FolderRightsState>;
  extraWriteInfo: boolean;
  rootWriteReady: boolean;
  addFolders: Record<string, boolean | null>;
  user: string | null;
}

function folderState(item: PdmRightsItem | undefined): FolderRightsState {
  if (!item?.checked) return 'not_checked';
  if (item.exists === false) return 'not_found';
  return item.write_ready ? 'write_ready' : 'missing_write';
}

export function resolveRightsState({
  response,
  allowChanges,
  folders,
}: {
  response: PdmRightsResponse | null;
  allowChanges: boolean;
  folders: string[];
}): RightsState {
  const root = response?.root;
  const items = new Map(response?.folders.map((item) => [vaultFolderKey(item.path), item]));
  const folderRights: Record<string, FolderRightsState> = {};
  const addFolders: Record<string, boolean | null> = {};
  for (const folder of folders) {
    const key = vaultFolderKey(folder);
    folderRights[key] = allowChanges ? folderState(items.get(key)) : 'not_checked';
    const item = items.get(key);
    addFolders[key] = item?.checked ? (item.rights?.add_folders ?? null) : null;
  }
  const rootState =
    !root?.checked || root.exists === null
      ? 'not_checked'
      : root.exists && root.rights?.read
        ? 'ok'
        : 'no_read';
  return {
    root: rootState,
    folders: folderRights,
    rootWriteReady: Boolean(root?.checked && root.exists && root.write_ready),
    addFolders,
    extraWriteInfo: Boolean(
      !allowChanges &&
      root?.checked &&
      root.exists &&
      (root.rights?.add_files || root.rights?.check_out),
    ),
    user: response?.user ?? null,
  };
}
