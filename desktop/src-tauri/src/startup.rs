#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_startup_requires_login_and_an_available_tray() {
        assert!(validate_preferences(
            StartupPreferences {
                at_login: false,
                hidden: true
            },
            true
        )
        .is_err());
        assert!(validate_preferences(
            StartupPreferences {
                at_login: true,
                hidden: true
            },
            false
        )
        .is_err());
        assert!(validate_preferences(
            StartupPreferences {
                at_login: true,
                hidden: true
            },
            true
        )
        .is_ok());
    }

    #[test]
    fn only_a_confirmed_hidden_login_launch_is_hidden() {
        let preferences = StartupPreferences {
            at_login: true,
            hidden: true,
        };
        assert!(start_hidden(true, Some(preferences)));
        assert!(!start_hidden(false, Some(preferences)));
        assert!(!start_hidden(true, None));
        assert!(!start_hidden(
            true,
            Some(StartupPreferences {
                at_login: false,
                hidden: true
            })
        ));
    }

    #[test]
    fn preferences_use_the_documented_wire_names() {
        let preferences = StartupPreferences {
            at_login: true,
            hidden: false,
        };
        assert_eq!(
            serde_json::to_value(preferences).unwrap(),
            serde_json::json!({"at_login": true, "hidden": false})
        );
    }

    #[derive(Default)]
    struct Fake {
        login: bool,
        tray: bool,
        hidden: bool,
        login_writes: usize,
        fail_save: bool,
        fail_login_after_change: bool,
        fail_login_without_status_change: bool,
        partial_registration: bool,
        fail_rollback: bool,
        fail_tray_after_change: bool,
    }

    impl StartupBackend for Fake {
        fn login(&self) -> Result<bool, String> {
            Ok(self.login)
        }
        fn hidden(&self) -> bool {
            self.hidden
        }
        fn tray(&self) -> bool {
            self.tray
        }
        fn set_tray(&mut self, value: bool) -> Result<(), String> {
            self.tray = value;
            if value && self.fail_tray_after_change {
                return Err("tray".into());
            }
            Ok(())
        }
        fn set_login(&mut self, value: bool) -> Result<(), String> {
            self.login_writes += 1;
            if self.fail_rollback && self.login_writes > 1 {
                return Err("rollback".into());
            }
            if self.fail_login_without_status_change && self.login_writes == 1 {
                self.partial_registration = true;
                return Err("partial registration".into());
            }
            self.partial_registration = false;
            self.login = value;
            if self.fail_login_after_change && self.login_writes == 1 {
                return Err("login".into());
            }
            Ok(())
        }
        fn save(&mut self, value: StartupPreferences) -> Result<(), String> {
            if self.fail_save {
                return Err("save".into());
            }
            self.hidden = value.hidden;
            Ok(())
        }
    }

    #[test]
    fn unchanged_login_is_not_registered_again() {
        let mut backend = Fake {
            login: true,
            ..Default::default()
        };
        apply_preferences(
            &mut backend,
            StartupPreferences {
                at_login: true,
                hidden: false,
            },
        )
        .unwrap();
        assert_eq!(backend.login_writes, 0);
    }

    #[test]
    fn failures_restore_tray_and_reconcile_changed_login() {
        for save_failure in [false, true] {
            let mut backend = Fake {
                fail_save: save_failure,
                fail_login_after_change: !save_failure,
                ..Default::default()
            };
            let error = apply_preferences(
                &mut backend,
                StartupPreferences {
                    at_login: true,
                    hidden: true,
                },
            )
            .unwrap_err();
            assert!(!backend.login && !backend.tray && !backend.hidden);
            assert!(error.contains("at_login=false") && error.contains("hidden=false"));
        }
    }

    #[test]
    fn failed_rollback_reports_actual_registration() {
        let mut backend = Fake {
            fail_save: true,
            fail_rollback: true,
            ..Default::default()
        };
        let error = apply_preferences(
            &mut backend,
            StartupPreferences {
                at_login: true,
                hidden: true,
            },
        )
        .unwrap_err();
        assert!(backend.login && !backend.tray);
        assert!(error.contains("at_login=true") && error.contains("hidden=false"));
    }

    #[test]
    fn failed_partial_registration_is_restored_even_when_status_is_unchanged() {
        for fail_rollback in [false, true] {
            let mut backend = Fake {
                fail_login_without_status_change: true,
                fail_rollback,
                ..Default::default()
            };
            let error = apply_preferences(
                &mut backend,
                StartupPreferences {
                    at_login: true,
                    hidden: true,
                },
            )
            .unwrap_err();
            assert_eq!(backend.login_writes, 2);
            assert!(!backend.login && !backend.tray);
            assert_eq!(backend.partial_registration, fail_rollback);
            assert_eq!(
                error.contains("registration rollback could not be verified"),
                fail_rollback
            );
        }
    }

    #[test]
    fn tray_failure_restores_tray_without_registering_login() {
        let mut backend = Fake {
            fail_tray_after_change: true,
            ..Default::default()
        };
        assert!(apply_preferences(
            &mut backend,
            StartupPreferences {
                at_login: true,
                hidden: true
            }
        )
        .is_err());
        assert!(!backend.tray);
        assert_eq!(backend.login_writes, 0);
    }

    #[test]
    fn atomic_save_replaces_complete_file_and_preserves_failed_destination() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../.sessions/desktop-settings")
            .join(format!("startup-test-{:032x}", rand::random::<u128>()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("startup.json");
        std::fs::write(&path, b"old").unwrap();
        atomic_save(
            &path,
            StartupPreferences {
                at_login: true,
                hidden: false,
            },
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap(),
            br#"{"at_login":true,"hidden":false}"#
        );
        let blocked = dir.join("blocked");
        std::fs::create_dir(&blocked).unwrap();
        std::fs::write(blocked.join("keep"), b"old").unwrap();
        assert!(atomic_save(
            &blocked,
            StartupPreferences {
                at_login: false,
                hidden: false
            }
        )
        .is_err());
        assert_eq!(std::fs::read(blocked.join("keep")).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, State};
use tauri_plugin_autostart::ManagerExt;

use crate::Shared;

const ERROR: &str = "Startup preferences are unavailable";

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub(crate) struct StartupPreferences {
    at_login: bool,
    hidden: bool,
}

fn validate_preferences(
    preferences: StartupPreferences,
    tray_available: bool,
) -> Result<(), String> {
    if preferences.hidden && (!preferences.at_login || !tray_available) {
        return Err("Hidden startup requires launch at login and an available system tray".into());
    }
    Ok(())
}

fn preferences_path(app: &AppHandle) -> Result<std::path::PathBuf, String> {
    app.path()
        .app_config_dir()
        .map(|path| path.join("startup.json"))
        .map_err(|_| ERROR.into())
}

fn read_hidden(app: &AppHandle) -> bool {
    preferences_path(app)
        .ok()
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|data| serde_json::from_slice::<StartupPreferences>(&data).ok())
        .is_some_and(|preferences| preferences.hidden)
}

trait StartupBackend {
    fn login(&self) -> Result<bool, String>;
    fn hidden(&self) -> bool;
    fn tray(&self) -> bool;
    fn set_tray(&mut self, value: bool) -> Result<(), String>;
    fn set_login(&mut self, value: bool) -> Result<(), String>;
    fn save(&mut self, value: StartupPreferences) -> Result<(), String>;
}

struct NativeBackend<'a> {
    app: &'a AppHandle,
    state: &'a Shared,
}

impl StartupBackend for NativeBackend<'_> {
    fn login(&self) -> Result<bool, String> {
        self.app.autolaunch().is_enabled().map_err(|_| ERROR.into())
    }

    fn hidden(&self) -> bool {
        read_hidden(self.app)
    }

    fn tray(&self) -> bool {
        self.state.tray.load(std::sync::atomic::Ordering::Acquire)
    }

    fn set_tray(&mut self, value: bool) -> Result<(), String> {
        #[cfg(not(target_os = "linux"))]
        {
            crate::desktop_tray(self.app.clone(), self.app.state::<Shared>(), value)
        }
        #[cfg(target_os = "linux")]
        {
            crate::desktop_tray(value)
        }
    }

    fn set_login(&mut self, value: bool) -> Result<(), String> {
        let manager = self.app.autolaunch();
        if value {
            manager.enable()
        } else {
            manager.disable()
        }
        .map_err(|_| ERROR.into())
    }

    fn save(&mut self, value: StartupPreferences) -> Result<(), String> {
        atomic_save(&preferences_path(self.app)?, value)
    }
}

fn atomic_save(path: &std::path::Path, value: StartupPreferences) -> Result<(), String> {
    use std::io::Write;
    let dir = path.parent().ok_or(ERROR)?;
    std::fs::create_dir_all(dir).map_err(|_| ERROR)?;
    let mut file = tempfile::NamedTempFile::new_in(dir).map_err(|_| ERROR)?;
    serde_json::to_writer(&mut file, &value).map_err(|_| ERROR)?;
    file.flush()
        .and_then(|_| file.as_file().sync_all())
        .map_err(|_| ERROR)?;
    file.persist(path).map_err(|_| ERROR)?;
    Ok(())
}

fn apply_preferences(
    backend: &mut impl StartupBackend,
    preferences: StartupPreferences,
) -> Result<StartupPreferences, String> {
    let previous_login = backend.login().map_err(|_| {
        format!(
            "{ERROR}; actual state: at_login=unknown, hidden=unknown, tray={}",
            backend.tray()
        )
    })?;
    let previous_tray = backend.tray();
    let mut login_attempted = false;
    let result = (|| {
        if preferences.hidden && !previous_tray {
            backend.set_tray(true)?;
        }
        if preferences.at_login != previous_login {
            login_attempted = true;
            backend.set_login(preferences.at_login)?;
            if backend.login()? != preferences.at_login {
                return Err(ERROR.into());
            }
        }
        backend.save(preferences)?;
        Ok(preferences)
    })();
    if result.is_err() {
        let rollback_failed = login_attempted && backend.set_login(previous_login).is_err();
        if backend.tray() != previous_tray {
            let _ = backend.set_tray(previous_tray);
        }
        let actual = match backend.login() {
            Ok(login) => format!(
                "at_login={login}, hidden={}, tray={}",
                login && backend.hidden(),
                backend.tray()
            ),
            Err(_) => format!("at_login=unknown, hidden=unknown, tray={}", backend.tray()),
        };
        let warning = if rollback_failed {
            "; registration rollback could not be verified"
        } else {
            ""
        };
        return Err(format!("{ERROR}; actual state: {actual}{warning}"));
    }
    result
}

#[tauri::command]
pub(crate) fn desktop_startup_status(app: AppHandle) -> Result<StartupPreferences, String> {
    let at_login = app.autolaunch().is_enabled().map_err(|_| ERROR)?;
    Ok(StartupPreferences {
        at_login,
        hidden: at_login && read_hidden(&app),
    })
}

#[tauri::command]
pub(crate) fn desktop_set_startup(
    app: AppHandle,
    state: State<'_, Shared>,
    preferences: StartupPreferences,
) -> Result<StartupPreferences, String> {
    validate_preferences(preferences, !cfg!(target_os = "linux"))?;
    let _guard = state.startup_change.lock().map_err(|_| ERROR)?;
    apply_preferences(
        &mut NativeBackend {
            app: &app,
            state: &state,
        },
        preferences,
    )
}

pub(crate) fn should_start_hidden(app: &AppHandle) -> bool {
    start_hidden(
        std::env::args().any(|arg| arg == "--ragtime-login"),
        desktop_startup_status(app.clone()).ok(),
    )
}

fn start_hidden(from_login: bool, preferences: Option<StartupPreferences>) -> bool {
    from_login && preferences.is_some_and(|value| value.at_login && value.hidden)
}
