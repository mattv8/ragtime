import { useEffect, useMemo, useRef, useState } from 'react';
import { LoaderCircle, X } from 'lucide-react';
import {
  solidworksApi,
  type PdmAccessChange,
  type PdmAccessError,
  type PdmAccessGrantResponse,
} from '../api/solidworks';
import { useDialogFocusTrap } from '../hooks/useDialogFocusTrap';
import { ACCESS_RIGHT_LABELS, describeAccessError } from '../utils/solidworksPdmAccess';
import { groupStateChanges } from '../utils/solidworksPdmAccessGrant';

export interface SolidWorksPdmAccessGrantProps {
  toolId: string;
  pdmToolId: string;
  vault: string;
  pdmUser: string;
  windowsAccount: string | null;
  changesOn: boolean;
  hostVersion: string | null;
  hostKeyPinned: boolean | null;
  onClose: (applied: boolean) => void;
}

function outdated(version: string | null): boolean {
  if (!version) return false;
  const match = version.match(/^v?(\d+)\.(\d+)\.(\d+)/);
  if (!match) return false;
  return Number(match[1]) === 0 && Number(match[2]) < 7;
}

function Rights({ change }: { change: PdmAccessChange }) {
  return (
    <span className="sw-access-rights">
      {change.add.map((right) => (
        <span key={`add-${right}`} className="sw-access-chip" data-tone="success">
          <span aria-hidden="true">+ </span>
          <span className="sw-access-sr">Add </span>
          {ACCESS_RIGHT_LABELS[right]}
        </span>
      ))}
      {change.remove.map((right) => (
        <span key={`remove-${right}`} className="sw-access-chip" data-tone="warning">
          <span aria-hidden="true">− </span>
          <span className="sw-access-sr">Remove </span>
          {ACCESS_RIGHT_LABELS[right]}
        </span>
      ))}
    </span>
  );
}

export function SolidWorksPdmAccessGrant({
  toolId,
  pdmToolId,
  vault,
  pdmUser,
  windowsAccount,
  changesOn,
  hostVersion,
  hostKeyPinned,
  onClose,
}: SolidWorksPdmAccessGrantProps) {
  const [step, setStep] = useState<'credentials' | 'preview' | 'result'>('credentials');
  const [adminUser, setAdminUser] = useState('');
  const [password, setPassword] = useState('');
  const [response, setResponse] = useState<PdmAccessGrantResponse | null>(null);
  const [error, setError] = useState<PdmAccessError | null>(null);
  const [busy, setBusy] = useState<'preview' | 'apply' | null>(null);
  const [ack, setAck] = useState(false);
  const [applied, setApplied] = useState(false);
  const [applyFailed, setApplyFailed] = useState(false);
  const mounted = useRef(true);
  const dialogRef = useRef<HTMLDivElement>(null);
  const userRef = useRef<HTMLInputElement>(null);
  const passwordRef = useRef<HTMLInputElement>(null);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);
  const appliedCount = useRef(0);
  const resultRef = useRef<HTMLButtonElement>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  const close = () => {
    setPassword('');
    onClose(applied);
  };
  useDialogFocusTrap(dialogRef, userRef, { onEscape: close, disableEscape: busy === 'apply' });
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  useEffect(() => {
    if (error) {
      const timer = window.setTimeout(() => {
        if (error.code === 'pdm_admin_login_failed') passwordRef.current?.focus();
        else errorRef.current?.focus();
      }, 0);
      return () => window.clearTimeout(timer);
    } else if (step === 'preview') {
      const timer = window.setTimeout(() => headingRef.current?.focus(), 0);
      return () => window.clearTimeout(timer);
    } else if (step === 'result') resultRef.current?.focus();
    else if (userRef.current?.value) passwordRef.current?.focus();
  }, [step, error]);

  const back = () => {
    setPassword('');
    setError(null);
    setAck(false);
    setApplyFailed(false);
    setStep('credentials');
  };
  const run = async (action: 'preview' | 'apply') => {
    if (busy || (action === 'apply' && (!response?.plan || (response.write_scope && !ack)))) return;
    (action === 'apply' ? headingRef : titleRef).current?.focus();
    if (action === 'apply') appliedCount.current = response?.plan?.changes.length ?? 0;
    setBusy(action);
    setError(null);
    try {
      const credentials = {
        pdm_tool_id: pdmToolId,
        admin_user: adminUser.trim(),
        admin_password: password,
      };
      const result =
        action === 'preview'
          ? await solidworksApi.previewPdmAccess(toolId, credentials)
          : await solidworksApi.applyPdmAccess(toolId, {
              ...credentials,
              plan_hash: response!.plan!.plan_hash,
              ...(response!.write_scope ? { write_scope_hash: response!.write_scope.hash } : {}),
            });
      if (!mounted.current) return;
      if (action === 'apply') setPassword('');
      if (result.error) {
        if (action === 'apply') setApplyFailed(true);
        if (
          result.error.code === 'pdm_admin_login_failed' ||
          result.error.code === 'host_update_required'
        ) {
          setPassword('');
          setStep('credentials');
        }
        setError(result.error);
      } else if (result.plan) {
        setResponse(result);
        if (action === 'apply') {
          setApplied(true);
          setStep('result');
        } else setStep('preview');
      } else setError({ code: 'other', message: 'The agent returned no access plan.' });
    } catch {
      if (mounted.current) {
        if (action === 'apply') {
          setPassword('');
          setApplyFailed(true);
        }
        setError({
          code: action === 'apply' ? 'outcome_unknown' : 'other',
          message: 'Could not contact the SolidWorks agent.',
        });
      }
    } finally {
      if (mounted.current) setBusy(null);
    }
  };
  const plan = response?.plan;
  const workflowGroups = useMemo(() => groupStateChanges(plan?.changes ?? []), [plan]);
  const scope = response?.write_scope;
  const updateRequired = outdated(hostVersion) || error?.code === 'host_update_required';
  const retry =
    error &&
    error.code !== 'host_update_required' &&
    (applyFailed ||
      ['plan_changed', 'write_scope_changed', 'outcome_unknown', 'apply_failed'].includes(
        error.code,
      ));
  const live =
    busy === 'preview'
      ? 'Logging in to PDM and reading permissions…'
      : busy === 'apply'
        ? 'Applying changes. Keep this window open.'
        : '';
  return (
    <div className="modal-overlay sw-access-overlay">
      <div
        id={`sw-pdm-access-grant-${pdmToolId}`}
        data-sw-access-step={step}
        className="modal-content sw-access-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby={`sw-pdm-access-title-${pdmToolId}`}
        ref={dialogRef}
      >
        <div className="sw-access-sr" aria-live="polite">
          {live}
        </div>
        <div className="modal-header">
          <div>
            <h3 id={`sw-pdm-access-title-${pdmToolId}`} ref={titleRef} tabIndex={-1}>
              Fix vault access for {pdmUser}
            </h3>
            <p className="sw-muted">{vault} vault</p>
          </div>
          <button
            type="button"
            className="modal-close"
            aria-label="Close"
            disabled={busy === 'apply'}
            onClick={close}
          >
            <X size={16} />
          </button>
        </div>
        <div className="modal-body sw-access-body" aria-busy={busy !== null}>
          {error && (
            <div role="alert" tabIndex={-1} ref={errorRef} className="sw-access-alert">
              {describeAccessError(error, pdmUser)}
            </div>
          )}
          {step === 'credentials' && (
            <>
              <p className="sw-access-intro">
                Ragtime gives {pdmUser} read access to this vault
                {changesOn ? ' and add and check-out rights in the approved folders' : ''}. The
                rights go on a PDM group named "Ragtime access ({pdmUser})", and {pdmUser} is added
                to it last.
              </p>
              {outdated(hostVersion) && (
                <div role="alert" className="sw-access-alert">
                  Update the SolidWorks agent to 0.7.0 or later to fix access.
                </div>
              )}
              <div className="form-group">
                <label htmlFor={`sw-pdm-access-user-${pdmToolId}`}>
                  PDM administrator user name
                </label>
                <input
                  id={`sw-pdm-access-user-${pdmToolId}`}
                  ref={userRef}
                  type="text"
                  autoComplete="off"
                  spellCheck={false}
                  autoCapitalize="off"
                  value={adminUser}
                  disabled={busy !== null}
                  onChange={(event) => setAdminUser(event.target.value)}
                />
              </div>
              <div className="form-group">
                <label htmlFor={`sw-pdm-access-password-${pdmToolId}`}>Password</label>
                <input
                  id={`sw-pdm-access-password-${pdmToolId}`}
                  ref={passwordRef}
                  type="password"
                  autoComplete="new-password"
                  value={password}
                  disabled={busy !== null}
                  onChange={(event) => setPassword(event.target.value)}
                />
              </div>
              <p className="field-help">
                The account needs Can administrate users. The password goes to the agent computer
                over SSH for the preview and again to apply, and is not saved. Use it only if you
                trust the programs that run on that computer as{' '}
                {windowsAccount ?? 'the Windows account'}.
              </p>
              {hostKeyPinned === false && (
                <p className="sw-muted">
                  The agent computer's SSH host key isn't pinned. Pairing the computer pins it.
                </p>
              )}
              {hostKeyPinned === null && (
                <p className="sw-muted" data-sw-access-pinning="unknown">
                  Ragtime couldn't confirm that the agent computer's SSH host key is pinned. Pairing
                  the computer pins it.
                </p>
              )}
            </>
          )}
          {step === 'preview' && plan && (
            <>
              <h4 tabIndex={-1} ref={headingRef}>
                Review the changes
              </h4>
              {!retry && <p className="sw-muted">Nothing has been changed yet.</p>}
              {plan.changes.length === 0 ? (
                <p>
                  {plan.notes.length
                    ? 'No changes are needed for the settings Ragtime could read.'
                    : 'Everything is already in place.'}
                </p>
              ) : (
                <>
                  <p>
                    {plan.changes.length} changes · {plan.unchanged} settings already correct
                  </p>
                  {workflowGroups.some((group) => group.uniform && group.changes.length > 3) && (
                    <p className="sw-muted">
                      Workflow states are grouped; each state counts as one change.
                    </p>
                  )}
                  <section data-sw-access-section="group">
                    <h5>Group</h5>
                    <div
                      data-sw-access-change={plan.group.exists ? 'use_group' : 'create_group'}
                      data-sw-access-target={plan.group.name}
                    >
                      {plan.group.exists ? 'Use the existing group' : '+ Create group'} "
                      {plan.group.name}"
                    </div>
                  </section>
                  {plan.changes.some((change) => change.kind === 'folder') && (
                    <section data-sw-access-section="folders">
                      <h5>Folder permissions</h5>
                      {plan.changes
                        .filter((change) => change.kind === 'folder')
                        .map((change) => (
                          <div
                            key={change.target}
                            data-sw-access-change="folder"
                            data-sw-access-target={change.target}
                          >
                            <code>{change.target}</code>
                            {change.target === '\\' && (
                              <span className="sw-muted"> (vault root)</span>
                            )}{' '}
                            <Rights change={change} />
                          </div>
                        ))}
                    </section>
                  )}
                  {workflowGroups.length > 0 && (
                    <section data-sw-access-section="workflows">
                      <h5>Workflow state permissions</h5>
                      {workflowGroups.map((group) =>
                        group.uniform && group.changes.length > 3 ? (
                          <div
                            key={group.workflow}
                            data-sw-access-change="state"
                            data-sw-access-target={group.workflow}
                          >
                            {group.workflow} ({group.changes.length} states){' '}
                            <Rights change={group.changes[0]} />
                          </div>
                        ) : (
                          <details
                            key={group.workflow}
                            data-sw-access-workflow={group.workflow}
                            open={group.changes.length <= 3}
                          >
                            <summary
                              aria-disabled={busy === 'apply' || undefined}
                              onKeyDown={(event) => {
                                if (event.key === 'Enter' || event.key === ' ') {
                                  event.preventDefault();
                                  if (busy !== 'apply') event.currentTarget.click();
                                }
                              }}
                              onClick={(event) => {
                                if (busy === 'apply') event.preventDefault();
                              }}
                            >
                              {group.workflow} ({group.changes.length} states)
                              {!group.uniform && (
                                <span className="sw-muted"> different per state</span>
                              )}
                            </summary>
                            {group.changes.map((change) => (
                              <div
                                key={change.target}
                                data-sw-access-change="state"
                                data-sw-access-target={change.target}
                              >
                                {change.target} <Rights change={change} />
                              </div>
                            ))}
                          </details>
                        ),
                      )}
                    </section>
                  )}
                  {plan.changes.some((change) => change.kind === 'add_member') && (
                    <section data-sw-access-section="membership">
                      <h5>Membership</h5>
                      <div data-sw-access-change="add_member" data-sw-access-target={pdmUser}>
                        + Add {pdmUser} to the group (last step)
                      </div>
                    </section>
                  )}
                </>
              )}
              {plan.notes.length > 0 && (
                <section data-sw-access-section="notes">
                  <h5>Notes</h5>
                  <ul data-sw-access-notes>
                    {plan.notes.map((note) => (
                      <li key={note}>{note}</li>
                    ))}
                  </ul>
                </section>
              )}
              {scope && plan.changes.length > 0 && (
                <div className="sw-access-alert" data-sw-access-write-scope>
                  <strong>Changes reach beyond the approved folders</strong>
                  <p>
                    State permissions apply to the whole vault. After this change {pdmUser} can add
                    and check out files in the first state of each workflow, in any folder where{' '}
                    {pdmUser} already has Add or rename file and Check out file.
                  </p>
                  {scope.root || scope.folders.length ? (
                    <>
                      <p>Folders found:</p>
                      <ul className="sw-access-scope-folders">
                        {scope.root && (
                          <li>
                            <code>\</code> <span className="sw-muted">vault root (everywhere)</span>
                          </li>
                        )}
                        {scope.folders.map((folder) => (
                          <li key={folder}>
                            <code>{folder}</code>
                          </li>
                        ))}
                      </ul>
                    </>
                  ) : (
                    <p>Ragtime found none among the folders it checked.</p>
                  )}
                  {!scope.complete && <p>Ragtime could not check every folder.</p>}
                  <label className="checkbox-label sw-access-ack">
                    <input
                      id={`sw-pdm-access-ack-${pdmToolId}`}
                      type="checkbox"
                      checked={ack}
                      disabled={busy !== null}
                      onChange={(event) => setAck(event.target.checked)}
                    />{' '}
                    I understand that {pdmUser} may get add and check-out rights outside the
                    approved folders.
                  </label>
                </div>
              )}
              {(hostKeyPinned === false || response?.host_key_pinned === false) && (
                <p className="sw-muted">
                  The agent computer's SSH host key isn't pinned. Pairing the computer pins it.
                </p>
              )}
              <p className="sw-muted">
                To undo later, remove {pdmUser} from the group or delete the group in PDM
                Administration.
              </p>
            </>
          )}
          {step === 'result' &&
            plan &&
            (plan.verified ? (
              <>
                <div className="sw-access-success">
                  Access fixed. {pdmUser} is now in {plan.group.name}.
                </div>
                <p className="sw-muted">
                  {appliedCount.current} {appliedCount.current === 1 ? 'change' : 'changes'}{' '}
                  applied.
                </p>
                <p className="sw-muted">
                  File access and write access are checked again when you close this window.
                </p>
              </>
            ) : (
              <div className="sw-access-alert">
                The changes were applied, but PDM still reports differences. Preview again to see
                what is left.{' '}
                <button type="button" className="btn btn-secondary btn-sm" onClick={back}>
                  Preview again
                </button>
              </div>
            ))}
        </div>
        <div className="modal-footer">
          {step === 'credentials' && (
            <>
              <button type="button" className="btn btn-secondary" onClick={close}>
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!adminUser.trim() || busy !== null || updateRequired}
                onClick={() => void run('preview')}
              >
                {busy === 'preview' && <LoaderCircle size={14} className="spin" />}{' '}
                {busy === 'preview' ? 'Checking…' : 'Preview changes'}
              </button>
            </>
          )}
          {step === 'preview' && plan && (
            <>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={busy !== null}
                onClick={back}
              >
                Back
              </button>
              {retry ? (
                <button type="button" className="btn btn-primary" onClick={back}>
                  Preview again
                </button>
              ) : plan.changes.length === 0 ? (
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    setPassword('');
                    onClose(true);
                  }}
                >
                  Done
                </button>
              ) : (
                <>
                  {scope && !ack && (
                    <span
                      id={`sw-pdm-access-ack-hint-${pdmToolId}`}
                      className="sw-muted sw-access-ack-hint"
                    >
                      Tick the confirmation above to apply.
                    </span>
                  )}
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={busy !== null || (!!scope && !ack) || !!retry}
                    aria-describedby={
                      scope && !ack ? `sw-pdm-access-ack-hint-${pdmToolId}` : undefined
                    }
                    onClick={() => void run('apply')}
                  >
                    {busy === 'apply' && <LoaderCircle size={14} className="spin" />}{' '}
                    {busy === 'apply'
                      ? 'Applying…'
                      : `Apply ${plan.changes.length} ${plan.changes.length === 1 ? 'change' : 'changes'}`}
                  </button>
                </>
              )}
            </>
          )}
          {step === 'result' && (
            <button ref={resultRef} type="button" className="btn btn-primary" onClick={close}>
              Close
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
