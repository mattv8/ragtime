import type { ReactNode, Ref } from 'react';
import { AnimatedCreateButton } from './AnimatedCreateButton';

export interface IndexSectionHeaderProps {
  title: string;
  headingId?: string;
  /** Optional badge rendered next to the title (e.g. storage estimate) */
  badge?: ReactNode;
  /** Optional extra actions rendered before the create/close button */
  extraActions?: ReactNode;
  isExpanded: boolean;
  onAction: () => void;
  actionLabel: string;
  closeLabel?: string;
  actionButtonId?: string;
  actionDisabled?: boolean;
  actionButtonRef?: Ref<HTMLButtonElement>;
  actionDescribedBy?: string;
}

/**
 * Shared section header for Indexer panels: title, optional badge, and the
 * create/close toggle. Keeps the web and desktop panels on one DOM structure.
 */
export function IndexSectionHeader({
  title,
  headingId,
  badge,
  extraActions,
  isExpanded,
  onAction,
  actionLabel,
  closeLabel,
  actionButtonId,
  actionDisabled,
  actionButtonRef,
  actionDescribedBy,
}: IndexSectionHeaderProps) {
  const toggle = (
    <AnimatedCreateButton
      ref={actionButtonRef}
      id={actionButtonId}
      isExpanded={isExpanded}
      onClick={onAction}
      label={actionLabel}
      closeLabel={closeLabel}
      disabled={actionDisabled}
      ariaDescribedBy={actionDescribedBy}
    />
  );

  return (
    <div className="section-header">
      <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
        <h2 id={headingId}>{title}</h2>
        {badge}
      </div>
      {extraActions ? (
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
          {extraActions}
          {toggle}
        </div>
      ) : (
        toggle
      )}
    </div>
  );
}
