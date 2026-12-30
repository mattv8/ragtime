import { useCallback, useState } from 'react';
import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import { DesktopModelSetup, type ProviderDestination } from '../DesktopModelSetup';
import { DesktopModelCatalog } from './DesktopModelCatalog';

export function DesktopAiModels({
  initial,
  onConnected,
  onSelectionChanged,
}: {
  initial?: ProviderDestination;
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
      <DesktopModelCatalog revision={revision} onChanged={handleChanged} />
    </>
  );
}
