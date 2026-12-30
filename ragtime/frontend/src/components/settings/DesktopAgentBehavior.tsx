import { useEffect, useState } from 'react';
import { apiFetch } from '@/api/client';
import type { UpdateSettingsRequest } from '@/types';
import { AgentBehaviorFields } from './AgentBehaviorSettingsSection';

export function DesktopAgentBehavior(): JSX.Element {
  const [formData, setFormData] = useState<UpdateSettingsRequest>({});
  const [loaded, setLoaded] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    async function load(): Promise<void> {
      try {
        const response = await apiFetch('/desktop/agent-settings', { signal: controller.signal });
        if (!response.ok) throw new Error();
        const settings: UpdateSettingsRequest = await response.json();
        if (!controller.signal.aborted) {
          setFormData(settings);
          setLoaded(true);
        }
      } catch {
        if (!controller.signal.aborted) setError('Unable to load agent settings.');
      }
    }
    void load();
    return () => controller.abort();
  }, []);

  async function save(): Promise<void> {
    if (!loaded || saving) return;
    setSaving(true);
    setError('');
    try {
      const response = await apiFetch('/desktop/agent-settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData),
      });
      if (!response.ok) throw new Error();
    } catch {
      setError('Unable to save agent settings.');
    } finally {
      setSaving(false);
    }
  }

  return (
    <section id="desktop-agent-behavior">
      {error && (
        <p role="alert" className="field-error">
          {error}
        </p>
      )}
      {loaded && (
        <>
          <AgentBehaviorFields formData={formData} setFormData={setFormData} desktop />
          <div className="form-actions">
            <button type="button" className="btn" onClick={() => void save()} disabled={saving}>
              {saving ? 'Saving...' : 'Save agent behavior'}
            </button>
          </div>
        </>
      )}
    </section>
  );
}
