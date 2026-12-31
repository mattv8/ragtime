import type { ReactNode, Ref } from 'react';
import { TOOL_TYPE_INFO } from '@/types';
import { Icon, getToolIconType } from './Icon';
import '@/styles/desktop-paired-servers.css';

export interface ToolCardShellProps {
  id?: string;
  dataToolSource?: 'local' | 'hosted';
  dataToolAvailability?: 'available' | 'unavailable' | 'offline' | 'auth_expired';
  toolType?: string;
  title?: ReactNode;
  subtitle?: ReactNode;
  description?: string;
  health?: ReactNode;
  allowWrite?: boolean;
  skillCount?: number;
  children?: ReactNode;
  header?: ReactNode;
  className?: string;
  cardRef?: Ref<HTMLDivElement>;
  tabIndex?: number;
}

export function ToolCardShell({
  id,
  dataToolSource,
  dataToolAvailability,
  toolType,
  title,
  subtitle,
  description,
  health,
  allowWrite,
  skillCount,
  children,
  header,
  className = '',
  cardRef,
  tabIndex,
}: ToolCardShellProps) {
  const typeInfo = toolType ? TOOL_TYPE_INFO[toolType as keyof typeof TOOL_TYPE_INFO] : undefined;
  return (
    <div
      ref={cardRef}
      id={id}
      tabIndex={tabIndex}
      data-tool-type={toolType}
      data-tool-source={dataToolSource}
      data-tool-availability={dataToolAvailability}
      className={`tool-card ${className}`}
    >
      {header ?? (
        <div className="tool-card-header">
          <div className="tool-card-icon">
            <Icon name={getToolIconType(typeInfo?.icon)} size={22} />
          </div>
          <div className="tool-card-header-content">
            <div className="tool-card-header-main">
              <div className="tool-card-title">
                <h3>{title}</h3>
              </div>
            </div>
            <code className="tool-card-connection-sub">
              {subtitle ??
                typeInfo?.name ??
                (toolType === 'filesystem_indexer'
                  ? 'Knowledge Index'
                  : toolType === 'git_indexer'
                    ? 'Git Repository Index'
                    : toolType)}
            </code>
          </div>
        </div>
      )}
      {(health || allowWrite !== undefined || skillCount !== undefined) && (
        <div className="tool-card-meta-row">
          <div className="tool-card-badges">
            {health}
            {allowWrite !== undefined && (
              <span className="tool-badge">{allowWrite ? 'Write eligible' : 'Read-only'}</span>
            )}
            {skillCount !== undefined && (
              <span className="tool-badge">
                {skillCount} {skillCount === 1 ? 'skill' : 'skills'}
              </span>
            )}
          </div>
        </div>
      )}
      {description && (
        <div className="tool-card-description-region">
          <p className="tool-card-description">{description}</p>
        </div>
      )}
      {children}
    </div>
  );
}
