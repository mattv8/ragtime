import { useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { CheckCircle } from 'lucide-react';
import { solidworksApi, SolidworksApiError, type PdmSandboxResponse } from '../api/solidworks';
import { vaultFolderKey } from '../utils/solidworksPdmLink';
import { InfoPopover } from './shared/InfoPopover';
import { PdmMessage } from './shared/PdmMessage';
import { scopedId } from './SolidWorksFolderSuggestions';

/** What the sandbox needs from the linked tool; present only when the trigger can work. */
export interface SandboxTarget {
  toolId: string;
  pdmToolId: string;
  vaultName: string;
}

export interface SandboxParent {
  path: string;
  canAddFolders: boolean | null;
}

export interface SolidWorksPdmSandboxSetupProps {
  idScope?: string;
  target: SandboxTarget;
  parents: SandboxParent[];
  allowScripts: boolean;
  onGoToAllowScripts?: () => void;
  isNewSolidWorksTool?: boolean;
  disabled?: boolean;
  onBusyChange: (busy: boolean) => void;
  onCreated: (result: PdmSandboxResponse) => void;
}

interface Failure {
  tone: 'error' | 'warning';
  text: ReactNode;
}

const DEFAULT_NAME = 'Ragtime Sandbox';
const FORM_ID = 'solidworks-pdm-sandbox-form';
const NAME_HELP =
  "Letters, digits, spaces, dots, hyphens and underscores. Start with a letter or digit; don't end with a dot or space.";
const NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$/;
const SCRIPTS_ON =
  "Allow scripts is on. Scripts run as this computer's Windows user, so they are not limited to the sandbox folder. This setup doesn't change it.";
const MISSING_RIGHT_LABELS: Record<string, string> = {
  read: 'read',
  add_folders: 'add folders',
  add_files: 'add files',
  check_out: 'check out',
};

/** The first problem with a folder name, or null when it may be created. */
export function sandboxNameProblem(name: string): string | null {
  if (name === '') return 'Enter a folder name.';
  if (!/^[A-Za-z0-9]/.test(name)) return 'Start with a letter or digit.';
  if (!NAME_PATTERN.test(name)) {
    return 'Use only letters, digits, spaces, dots, hyphens and underscores, up to 64 characters.';
  }
  if (/[. ]$/.test(name)) return "Don't end with a dot or space.";
  return null;
}

function missingRightsText(missing: readonly string[]): string {
  const labels = missing.map((right) => MISSING_RIGHT_LABELS[right] ?? right);
  return labels.length > 0 ? `: ${labels.join(', ')}` : '';
}

/** `sandbox_exists` is a field error on the name, not a form-level failure. */
function nameConflictMessage(error: unknown): string | null {
  return error instanceof SolidworksApiError && error.code === 'sandbox_exists'
    ? error.message
    : null;
}

function describeFailure(
  error: unknown,
  parent: string,
  eligibleCount: number,
  isNewSolidWorksTool?: boolean,
): Failure {
  if (!(error instanceof SolidworksApiError)) {
    const message = error instanceof Error ? error.message : String(error);
    return { tone: 'error', text: `Could not create the folder: ${message}` };
  }
  switch (error.code) {
    case 'pdm_rights_missing':
      return {
        tone: 'error',
        text: (
          <>
            The PDM user is missing rights in <code>{parent}</code>
            {missingRightsText(error.missing)}. Grant them in the PDM Administration tool
            {eligibleCount > 1 ? ', or choose another parent' : ''}.
            {eligibleCount === 0 && ' Then use Check again.'}
          </>
        ),
      };
    case 'host_updating':
      return {
        tone: 'warning',
        text: 'The SolidWorks agent is updating. Try again in a few minutes.',
      };
    case 'host_not_running':
      return {
        tone: 'warning',
        text: "The SolidWorks agent isn't running. Go to the SolidWorks step to start it, then return and try again.",
      };
    case 'pdm_link_not_saved':
      return {
        tone: 'error',
        text: isNewSolidWorksTool
          ? 'Finish Review & Save, then reopen the tool to set up the sandbox.'
          : 'Go to the SolidWorks step and use Test Connection to save the link, then return to set up the sandbox.',
      };
    case 'tool_disabled':
      if (isNewSolidWorksTool)
        return {
          tone: 'error',
          text: 'Finish Review & Save, then reopen the tool to set up the sandbox.',
        };
      return { tone: 'error', text: error.message };
    case 'sandbox_overlap':
      return { tone: 'error', text: error.message };
    default:
      return { tone: 'error', text: `Could not create the folder: ${error.message}` };
  }
}

function goToAllowScripts() {
  const field = document.getElementById('solidworks-allow-scripts');
  field?.scrollIntoView({ block: 'center' });
  field?.focus();
}

export function SolidWorksPdmSandboxSetup({
  idScope,
  target,
  parents,
  allowScripts,
  onGoToAllowScripts,
  isNewSolidWorksTool,
  disabled,
  onBusyChange,
  onCreated,
}: SolidWorksPdmSandboxSetupProps) {
  const [open, setOpen] = useState(false);
  const [parent, setParent] = useState<string | null>(null);
  const [deniedParents, setDeniedParents] = useState<string[]>([]);
  const [name, setName] = useState(DEFAULT_NAME);
  const [nameError, setNameError] = useState<string | null>(null);
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [success, setSuccess] = useState<PdmSandboxResponse | null>(null);
  const targetKey = `${target.toolId}\n${target.pdmToolId}\n${target.vaultName}`;
  const [scope, setScope] = useState(targetKey);
  const parentsKey = JSON.stringify(
    parents.map(({ path, canAddFolders }) => [path, canAddFolders]),
  );
  const [deniedParentsKey, setDeniedParentsKey] = useState(parentsKey);
  if (deniedParentsKey !== parentsKey) {
    setDeniedParentsKey(parentsKey);
    setDeniedParents([]);
  }
  // A different tool, PDM tool or vault starts a new draft: the parent and errors belong to the old one.
  if (scope !== targetKey) {
    setScope(targetKey);
    setParent(null);
    setDeniedParents([]);
    setFailure(null);
    setNameError(null);
  }
  const triggerRef = useRef<HTMLButtonElement>(null);
  const formRef = useRef<HTMLDivElement>(null);
  const nameRef = useRef<HTMLInputElement>(null);
  const createRef = useRef<HTMLButtonElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const successRef = useRef<HTMLDivElement>(null);
  const focusParentOnOpen = useRef(false);
  const focusTriggerOnClose = useRef(false);
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const onBusyChangeRef = useRef(onBusyChange);
  onBusyChangeRef.current = onBusyChange;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (busyRef.current) {
        busyRef.current = false;
        onBusyChangeRef.current(false);
      }
    };
  }, []);

  const eligibleParents = parents.filter(
    (item) => item.canAddFolders !== false && !deniedParents.includes(vaultFolderKey(item.path)),
  );
  const selectedParent = eligibleParents.find((item) => item.path === parent) ?? eligibleParents[0];
  const selectedPath = selectedParent?.path ?? null;
  useEffect(() => {
    if (parent !== selectedPath) setParent(selectedPath);
  }, [parent, selectedPath]);
  const formVisible = open;
  const locked = busy || disabled === true;
  const problem = sandboxNameProblem(name);
  const nameInvalid = nameError !== null || (touched && problem !== null);
  const nameMessage = nameError ?? problem ?? NAME_HELP;
  const canCreate = formVisible && selectedPath !== null && problem === null && !locked;
  const phase = busy ? 'busy' : formVisible ? 'open' : success ? 'success' : 'idle';

  useEffect(() => {
    if (!formVisible || !focusParentOnOpen.current) return;
    focusParentOnOpen.current = false;
    (
      formRef.current?.querySelector<HTMLInputElement>('input[type="radio"]:checked') ??
      nameRef.current
    )?.focus();
  }, [formVisible]);

  // The trigger is unmounted while the form is open, so focus returns once it is back.
  useEffect(() => {
    if (formVisible || !focusTriggerOnClose.current) return;
    focusTriggerOnClose.current = false;
    triggerRef.current?.focus();
  }, [formVisible]);

  useEffect(() => {
    if (failure && !busy) (canCreate ? createRef.current : errorRef.current)?.focus();
  }, [failure, busy, canCreate]);

  // A name the vault already has sends focus back to the name, with the parent still chosen.
  useEffect(() => {
    if (nameError) nameRef.current?.focus();
  }, [nameError]);

  useEffect(() => {
    if (success) successRef.current?.focus();
  }, [success]);

  const setBusyState = (next: boolean) => {
    busyRef.current = next;
    setBusy(next);
    onBusyChange(next);
  };

  const openForm = () => {
    focusParentOnOpen.current = true;
    setSuccess(null);
    setFailure(null);
    setNameError(null);
    setOpen(true);
  };

  const closeForm = () => {
    focusTriggerOnClose.current = true;
    setOpen(false);
    setFailure(null);
    setNameError(null);
    setTouched(false);
  };

  const onFormKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Escape') return;
    if (formRef.current?.querySelector('[aria-expanded="true"].info-popover-trigger')) return;
    event.stopPropagation();
    if (!busy) closeForm();
  };

  const pickParent = (path: string) => {
    setParent(path);
    setFailure(null);
    setNameError(null);
  };

  const changeName = (value: string) => {
    setName(value);
    setFailure(null);
    setNameError(null);
  };

  const create = async () => {
    if (!canCreate || selectedPath === null) return;
    setBusyState(true);
    setFailure(null);
    setNameError(null);
    try {
      const result = await solidworksApi.createPdmSandbox(target.toolId, {
        pdm_tool_id: target.pdmToolId,
        parent: selectedPath,
        name,
      });
      setOpen(false);
      setTouched(false);
      setSuccess(result);
      onCreated(result);
    } catch (error) {
      const conflict = nameConflictMessage(error);
      if (conflict !== null) setNameError(conflict);
      else {
        const denied =
          error instanceof SolidworksApiError &&
          error.code === 'pdm_rights_missing' &&
          error.missing.includes('add_folders');
        if (denied) setDeniedParents((previous) => [...previous, vaultFolderKey(selectedPath)]);
        setFailure(
          describeFailure(
            error,
            selectedPath,
            eligibleParents.length - (denied ? 1 : 0),
            isNewSolidWorksTool,
          ),
        );
      }
    } finally {
      if (mountedRef.current) setBusyState(false);
    }
  };

  const createAnother = () => {
    setName(DEFAULT_NAME);
    openForm();
  };

  return (
    <section
      id={scopedId('solidworks-pdm-sandbox', idScope)}
      data-sw-sandbox="true"
      className="sw-sandbox"
      data-sw-box="sandbox"
      data-sw-sandbox-state={phase}
      role="group"
      aria-labelledby={scopedId('solidworks-pdm-sandbox-title', idScope)}
    >
      <div className="sw-box-head">
        <h5 id={scopedId('solidworks-pdm-sandbox-title', idScope)} className="sw-box-title">
          Sandbox folder
        </h5>
        <InfoPopover
          id={scopedId('solidworks-pdm-sandbox-help', idScope)}
          label="About the sandbox folder"
        >
          The new folder sits inside an approved folder, so it is already approved and needs no
          other change. Ragtime cannot delete vault folders. To remove one later, ask a PDM
          administrator.
        </InfoPopover>
      </div>
      <p id={scopedId('solidworks-pdm-sandbox-intro', idScope)} className="field-help">
        Optional. A new folder inside an approved folder for the AI to work in.
      </p>
      {!formVisible && !success && (
        <>
          <div className="sw-actions">
            <button
              id={scopedId('solidworks-pdm-sandbox-open', idScope)}
              ref={triggerRef}
              type="button"
              className="btn btn-secondary btn-sm"
              aria-describedby={
                selectedPath === null
                  ? scopedId('solidworks-pdm-sandbox-reason', idScope)
                  : undefined
              }
              disabled={disabled === true || selectedPath === null}
              onClick={openForm}
            >
              Create sandbox folder…
            </button>
          </div>
          {selectedPath === null && (
            <p id={scopedId('solidworks-pdm-sandbox-reason', idScope)} className="field-help">
              {parents.length === 1 ? (
                <>
                  The PDM user can add files and check out in <code>{parents[0].path}</code> but
                  can't add folders there. Grant the Add folder right in PDM Administration, then
                  check again.
                </>
              ) : (
                "The PDM user can add files and check out in the approved folders but can't add folders in any of them. Grant the Add folder right in PDM Administration, then check again."
              )}
            </p>
          )}
        </>
      )}
      {success && !formVisible && (
        <div
          id={scopedId('solidworks-pdm-sandbox-success', idScope)}
          data-sw-sandbox-success="true"
          role="status"
          ref={successRef}
          tabIndex={-1}
        >
          <div className="sw-check" data-tone="success">
            <CheckCircle size={14} aria-hidden="true" />
            <span>
              Created <code>{success.folder}</code>.
            </span>
          </div>
          <div className="sw-actions">
            <button
              id={scopedId('solidworks-pdm-sandbox-again', idScope)}
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={disabled === true || selectedPath === null}
              onClick={createAnother}
            >
              Create another
            </button>
          </div>
        </div>
      )}
      {formVisible && (
        <div
          id={scopedId(FORM_ID, idScope)}
          className="sw-sandbox-form"
          data-sw-sandbox-form="true"
          ref={formRef}
          role="group"
          aria-label="Create sandbox folder"
          aria-busy={busy || undefined}
          onKeyDown={onFormKeyDown}
        >
          {parents.length === 1 ? (
            <p id={scopedId('solidworks-pdm-sandbox-parent', idScope)}>
              <span className="sw-group-label">Inside</span> <code>{parents[0].path}</code>
              {eligibleParents.length === 0 && (
                <span className="sw-sandbox-parent-why"> No add-folder right</span>
              )}
            </p>
          ) : (
            <fieldset
              id={scopedId('solidworks-pdm-sandbox-parents', idScope)}
              className="sw-sandbox-parents"
            >
              <legend>Inside</legend>
              {parents.map((item) => (
                <label
                  key={vaultFolderKey(item.path)}
                  className="sw-sandbox-parent"
                  data-sw-folder={vaultFolderKey(item.path)}
                >
                  <input
                    type="radio"
                    name={scopedId('solidworks-pdm-sandbox-parent', idScope)}
                    checked={selectedPath === item.path}
                    disabled={locked || !eligibleParents.includes(item)}
                    onChange={() => pickParent(item.path)}
                  />
                  <code>{item.path}</code>
                  {!eligibleParents.includes(item) && (
                    <span className="sw-sandbox-parent-why">No add-folder right</span>
                  )}
                </label>
              ))}
            </fieldset>
          )}
          <div className="form-group">
            <label htmlFor={scopedId('solidworks-pdm-sandbox-name', idScope)}>Folder name</label>
            <input
              id={scopedId('solidworks-pdm-sandbox-name', idScope)}
              data-sw-sandbox-name="true"
              ref={nameRef}
              type="text"
              value={name}
              maxLength={64}
              autoComplete="off"
              spellCheck={false}
              disabled={locked || selectedPath === null}
              aria-invalid={nameInvalid ? true : undefined}
              aria-describedby={scopedId('solidworks-pdm-sandbox-name-help', idScope)}
              onChange={(event) => changeName(event.target.value)}
              onBlur={() => setTouched(true)}
            />
            <p
              id={scopedId('solidworks-pdm-sandbox-name-help', idScope)}
              data-sw-sandbox-name-help="true"
              className="field-help"
              role={nameError ? 'alert' : undefined}
              data-invalid={nameInvalid ? 'true' : undefined}
            >
              {nameMessage}
            </p>
          </div>
          {selectedPath !== null && problem === null && (
            <p id={scopedId('solidworks-pdm-sandbox-target', idScope)} className="sw-muted">
              Will create{' '}
              <code className="sw-sandbox-target">{`${selectedPath.replace(/\\$/, '')}\\${name}`}</code>
            </p>
          )}
          {allowScripts && (
            <div id={scopedId('solidworks-pdm-sandbox-scripts', idScope)} className="sw-muted">
              Scripts aren't limited to this folder.{' '}
              <InfoPopover
                id={scopedId('solidworks-pdm-sandbox-scripts-help', idScope)}
                label="About scripts"
              >
                {SCRIPTS_ON}{' '}
                <button
                  id={scopedId('solidworks-pdm-sandbox-scripts-link', idScope)}
                  data-sw-sandbox-scripts-link="true"
                  type="button"
                  className="sw-inline-link"
                  disabled={locked}
                  onClick={onGoToAllowScripts ?? goToAllowScripts}
                >
                  Go to Allow scripts
                </button>
              </InfoPopover>
            </div>
          )}
          <div
            id={scopedId('solidworks-pdm-sandbox-result', idScope)}
            role="status"
            aria-live="polite"
          >
            {busy && (
              <p id={scopedId('solidworks-pdm-sandbox-busy', idScope)} className="sw-muted">
                Checking rights and creating the folder…
              </p>
            )}
          </div>
          {failure && (
            <div
              id={scopedId('solidworks-pdm-sandbox-error', idScope)}
              ref={errorRef}
              tabIndex={-1}
              role="alert"
            >
              <PdmMessage tone={failure.tone}>{failure.text}</PdmMessage>
            </div>
          )}
          <div className="sw-actions">
            <button
              id={scopedId('solidworks-pdm-sandbox-create', idScope)}
              ref={createRef}
              type="button"
              className="btn btn-sm"
              disabled={!canCreate}
              onClick={() => void create()}
            >
              Create folder
            </button>
            <button
              id={scopedId('solidworks-pdm-sandbox-cancel', idScope)}
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={locked}
              onClick={closeForm}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
