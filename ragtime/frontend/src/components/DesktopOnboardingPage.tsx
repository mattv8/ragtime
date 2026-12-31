import { DesktopModelSetup, type ProviderDestination } from './DesktopModelSetup';

export interface DesktopOnboardingPageProps {
  initial?: ProviderDestination;
  hasExistingProfile: boolean;
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  onDisconnected?: () => void;
  onOpenBackupRestore: () => void;
  onViewExistingChats: () => void;
}

export function DesktopOnboardingPage({
  initial,
  hasExistingProfile,
  onConnected,
  onDisconnected,
  onOpenBackupRestore,
  onViewExistingChats,
}: DesktopOnboardingPageProps): JSX.Element {
  return (
    <main id="desktop-onboarding-page" aria-labelledby="desktop-onboarding-title">
      <header id="desktop-onboarding-header">
        <h1 id="desktop-onboarding-title">Connect a model</h1>
        <p id="desktop-onboarding-intro">
          {initial?.needs === 'openai_key'
            ? 'Your OpenAI connection needs its API key again.'
            : 'Ragtime needs an AI model to answer. You can change it later in Settings.'}
        </p>
      </header>
      <DesktopModelSetup
        initial={initial}
        onConnected={onConnected}
        onDisconnected={onDisconnected}
      />
      <footer id="desktop-onboarding-alternatives">
        {hasExistingProfile ? (
          <>
            <span>Your existing conversations remain available offline.</span>
            <button
              id="desktop-onboarding-view-chats"
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={onViewExistingChats}
            >
              View existing chats
            </button>
          </>
        ) : (
          <>
            <span>Have a Ragtime backup? Restore it before you connect a model.</span>
            <button
              id="desktop-onboarding-restore"
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={onOpenBackupRestore}
            >
              Open Data &amp; backups
            </button>
          </>
        )}
      </footer>
    </main>
  );
}
