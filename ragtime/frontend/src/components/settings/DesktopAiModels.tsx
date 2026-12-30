import { useCallback, useState } from 'react';
import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import { DesktopModelSetup, type ProviderDestination } from '../DesktopModelSetup';
import { DesktopModelCatalog } from './DesktopModelCatalog';

export function DesktopAiModels({
  initial,
  onboardingActive = false,
  onContinueSetup,
  onConnected,
  onSelectionChanged,
}: {
  initial?: ProviderDestination;
  onboardingActive?: boolean;
  onContinueSetup?: () => void;
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  /** Called after the chat model selection or its availability changes. */
  onSelectionChanged?: () => void;
}) {
  const [revision, setRevision] = useState(0);
  const { refresh } = useAvailableModels();
  const handleChanged = useCallback(() => {
    refresh(true);
    onSelectionChanged?.();
  }, [refresh, onSelectionChanged]);
  return (
    <>
      {onboardingActive ? (
        <section id="desktop-setup-pointer" aria-labelledby="desktop-provider-settings-title">
          <h3 id="desktop-provider-settings-title">Connect a model</h3>
          <p>Finish connecting your first model on the setup page.</p>
          <button
            id="desktop-setup-continue"
            type="button"
            className="btn btn-sm btn-primary"
            onClick={onContinueSetup}
          >
            Continue setup
          </button>
        </section>
      ) : (
        <DesktopModelSetup
          context="settings"
          initial={initial}
          onConnected={(name, destination) => {
            onConnected(name, destination);
            setRevision((current) => current + 1);
          }}
          onDisconnected={() => {
            setRevision((current) => current + 1);
            handleChanged();
          }}
        />
      )}
      <DesktopModelCatalog revision={revision} onChanged={handleChanged} />
    </>
  );
}
