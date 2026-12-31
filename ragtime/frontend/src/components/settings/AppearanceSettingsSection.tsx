import type { Dispatch, SetStateAction } from 'react';
import type { AppSettings, UpdateSettingsRequest } from '@/types';
import type { ThemePackId } from '@/theme';
import { SettingsAccordionSection } from './SettingsAccordionSection';
import type { SettingsAccordionSectionId } from './settingsAccordionState';
import { ThemePackPicker } from './ThemePackPicker';

interface AppearanceSettingsSectionProps {
  open: boolean;
  onToggle: (id: SettingsAccordionSectionId) => void;
  formData: UpdateSettingsRequest;
  settings: AppSettings | null;
  setFormData: Dispatch<SetStateAction<UpdateSettingsRequest>>;
  defaultThemePack: ThemePackId;
  setDefaultThemePack: Dispatch<SetStateAction<ThemePackId>>;
  isAdmin: boolean;
  highlightSetting?: string | null;
  handleSaveBranding: () => void | Promise<void>;
  brandingSaving: boolean;
}

export function AppearanceSettingsSection(props: AppearanceSettingsSectionProps): JSX.Element {
  const {
    open,
    onToggle,
    formData,
    settings,
    setFormData,
    defaultThemePack,
    setDefaultThemePack,
    isAdmin,
    highlightSetting,
    handleSaveBranding,
    brandingSaving,
  } = props;

  return (
    <SettingsAccordionSection id="appearance" title="Appearance" open={open} onToggle={onToggle}>
      <fieldset
        id="setting-appearance"
        className={highlightSetting === 'appearance' ? 'highlight-setting' : ''}
      >
        <legend>Appearance</legend>
        <p className="fieldset-help">
          Choose the instance-wide default theme and customize server branding. The default theme
          applies app-wide for users who have not picked their own theme from the user menu. Each
          theme has matching light and dark modes.
        </p>

        <div className="settings-appearance-layout" id="settings-appearance-layout">
          <div className="form-group">
            <label>Default theme</label>
            <ThemePackPicker
              value={defaultThemePack}
              onChange={setDefaultThemePack}
              disabled={!isAdmin}
            />
            <p className="field-help">
              Set your own theme from the user menu in the top-right corner; that personal choice
              overrides this default.
            </p>
          </div>

          <div
            id="setting-server_branding"
            className={highlightSetting === 'server_branding' ? 'highlight-setting' : ''}
          >
            <div className="settings-branding-grid" data-settings-boundary="branding-controls">
              <div className="form-group">
                <label>Server Name</label>
                <input
                  type="text"
                  value={formData.server_name ?? settings?.server_name ?? 'Ragtime'}
                  onChange={(e) => setFormData({ ...formData, server_name: e.target.value })}
                  placeholder="Ragtime"
                />
              </div>

              <div className="form-group">
                <label
                  className="chat-toggle-control"
                  style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}
                >
                  <label className="toggle-switch">
                    <input
                      type="checkbox"
                      checked={
                        formData.authenticated_webgl_background_enabled ??
                        settings?.authenticated_webgl_background_enabled ??
                        true
                      }
                      onChange={(e) =>
                        setFormData({
                          ...formData,
                          authenticated_webgl_background_enabled: e.target.checked,
                        })
                      }
                    />
                    <span className="toggle-slider"></span>
                  </label>
                  <span>Animated Background After Login</span>
                </label>
                <p className="field-help">
                  Show the WebGL gradient behind authenticated app pages. Disable this to use the
                  static theme background after login.
                </p>
              </div>

              <div className="form-group">
                <label
                  className="chat-toggle-control"
                  style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}
                >
                  <label className="toggle-switch">
                    <input
                      type="checkbox"
                      checked={
                        formData.openapi_model_prefix_enabled ??
                        settings?.openapi_model_prefix_enabled ??
                        true
                      }
                      onChange={(e) =>
                        setFormData({
                          ...formData,
                          openapi_model_prefix_enabled: e.target.checked,
                        })
                      }
                    />
                    <span className="toggle-slider"></span>
                  </label>
                  <span>Prefix API Model Names</span>
                </label>
                <p className="field-help">
                  Add the server name before models listed by the OpenAI-compatible API.
                </p>
              </div>

              <div className="form-group">
                <label
                  className="chat-toggle-control"
                  style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}
                >
                  <label className="toggle-switch">
                    <input
                      type="checkbox"
                      checked={
                        formData.show_tool_card_footer_actions ??
                        settings?.show_tool_card_footer_actions ??
                        false
                      }
                      onChange={(e) =>
                        setFormData({
                          ...formData,
                          show_tool_card_footer_actions: e.target.checked,
                        })
                      }
                    />
                    <span className="toggle-slider"></span>
                  </label>
                  <span>Show Tool Card Action Buttons</span>
                </label>
                <p className="field-help">
                  Display action buttons directly on tool cards. When disabled, actions stay in the
                  right-click menu.
                </p>
              </div>
            </div>
          </div>
        </div>

        <div className="form-actions">
          {isAdmin && (
            <button
              type="button"
              className="btn"
              disabled={brandingSaving}
              onClick={handleSaveBranding}
            >
              {brandingSaving ? 'Saving...' : 'Save Appearance'}
            </button>
          )}
        </div>
      </fieldset>
    </SettingsAccordionSection>
  );
}
