use crate::{local_request, profiles, resources, secrets, updates, Shared, UNAVAILABLE};
use reqwest::Method;
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Stdio,
    sync::atomic::Ordering,
    time::Duration,
};
use tauri::{AppHandle, Manager, State};
use tokio::process::Command;

pub(crate) const BUSY: &str = "Finish the current operation and try again.";
const INVALID: &str = "This recovery option is no longer available.";

fn data_base(app: &AppHandle) -> Result<PathBuf, String> {
    #[cfg(windows)]
    return app.path().app_local_data_dir().map_err(|_| INVALID.into());
    #[cfg(not(windows))]
    crate::data_base(app)
}

fn logs(app: &AppHandle) -> Result<PathBuf, String> {
    let directory = data_base(app)?.join("logs");
    profiles::private_dir(&directory)?;
    Ok(directory)
}

fn record_diagnostic(directory: PathBuf, step: &'static str) -> Result<(), String> {
    let path = directory.join("last-startup-failure.json");
    if path
        .symlink_metadata()
        .is_ok_and(|file| profiles::linked(&file) || !file.is_file())
    {
        return Err(INVALID.into());
    }
    let details =
        json!({"version":env!("CARGO_PKG_VERSION"),"platform":std::env::consts::OS,"step":step});
    let mut file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .map_err(|_| INVALID)?;
    file.write_all(details.to_string().as_bytes())
        .map_err(|_| INVALID.into())
}

/// This runs only while the caller holds both the native profile lock and the
/// lifecycle mutex with no running service. Signed bytes alone are insufficient.
async fn eligible(app: &AppHandle, root: PathBuf) -> Result<String, String> {
    profiles::guard_target(&root)?;
    let payload = app
        .path()
        .resource_dir()
        .map_err(|_| INVALID)?
        .join("payload");
    let (payload, root, previous) = tauri::async_runtime::spawn_blocking(move || {
        let previous = updates::verified_previous(&root)?;
        resources::verify_payload(&payload)?;
        Ok::<_, String>((payload, root, previous))
    })
    .await
    .map_err(|_| INVALID)??;
    profiles::guard_target(&root)?;
    let python = if cfg!(windows) {
        "python/python.exe"
    } else {
        "python/bin/python3"
    };
    let mut check = Command::new(payload.join(python));
    check
        .env_clear()
        .env("RAGTIME_DESKTOP_VERSION", env!("CARGO_PKG_VERSION"))
        .env("RAGTIME_ROLLBACK_VERSION", &previous)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .args(["-I", "-B", "-m", "ragtime.desktop", "--check-rollback"])
        .kill_on_drop(true);
    #[cfg(windows)]
    if let Some(system_root) = std::env::var_os("SystemRoot") {
        check.env("SystemRoot", system_root);
    }
    let status = tokio::time::timeout(Duration::from_secs(600), check.status())
        .await
        .map_err(|_| INVALID)?
        .map_err(|_| INVALID)?;
    if !status.success() {
        return Err(INVALID.into());
    }
    Ok(previous)
}

pub async fn record_failure(app: &AppHandle, state: &Shared, error: String) {
    record_failure_at(state, error, logs(app), |root| eligible(app, root)).await;
}

pub(crate) async fn record_failure_at<F: std::future::Future<Output = Result<String, String>>>(
    state: &Shared,
    error: String,
    directory: Result<PathBuf, String>,
    check: impl FnOnce(PathBuf) -> F,
) {
    let step = *state.step.lock().unwrap();
    let _ = directory.and_then(|directory| record_diagnostic(directory, step));
    let root = {
        let runtime = state.runtime.lock().await;
        runtime
            .root
            .clone()
            .filter(|_| runtime.service.is_none() && runtime.profile_lock.is_some())
    };
    let previous = match root {
        Some(root) => check(root).await.ok(),
        None => None,
    };
    let mut runtime = state.runtime.lock().await;
    runtime.error = Some(error);
    runtime.previous = previous;
}

async fn check_launch(state: &Shared, launch_id: &str) -> Result<Value, String> {
    let activity: Value = local_request(state, Method::GET, "/desktop/activity")
        .await?
        .timeout(Duration::from_secs(15))
        .send()
        .await
        .map_err(|_| UNAVAILABLE)?
        .error_for_status()
        .map_err(|_| UNAVAILABLE)?
        .json()
        .await
        .map_err(|_| UNAVAILABLE)?;
    if activity["launch_id"] != launch_id || activity["mode"] != "upgrade" {
        return Err(INVALID.into());
    }
    Ok(activity)
}

#[tauri::command]
pub async fn desktop_ui_ready(state: State<'_, Shared>, launch_id: String) -> Result<(), String> {
    let _operation = state.operation.try_lock().map_err(|_| BUSY)?;
    let activity = check_launch(&state, &launch_id).await?;
    if activity["pending"] == false {
        return Ok(());
    }
    let response = local_request(&state, Method::POST, "/desktop/activate")
        .await?
        .json(&json!({"launch_id":launch_id}))
        .timeout(Duration::from_secs(120))
        .send()
        .await
        .map_err(|_| UNAVAILABLE)?;
    if !response.status().is_success() {
        return Err(INVALID.into());
    }
    Ok(())
}

#[tauri::command]
pub async fn desktop_start_failed(
    app: AppHandle,
    state: State<'_, Shared>,
    launch_id: String,
) -> Result<(), String> {
    let operation = state.operation.clone().try_lock_owned().map_err(|_| BUSY)?;
    if check_launch(&state, &launch_id).await?["pending"] != true {
        return Err(INVALID.into());
    }
    let owner = state.inner().clone();
    let report = async move {
        record_failure(
            &app,
            &owner,
            "The new profile could not finish opening.".into(),
        )
        .await;
    };
    let _operation = crate::stop_then(
        &state,
        operation,
        crate::AfterStop::RecordFailure(Box::pin(report)),
    )
    .await?;
    Ok(())
}

async fn confirmed(app: &AppHandle, message: String) -> bool {
    crate::dialogs::show(
        app,
        "Ragtime recovery",
        message,
        crate::dialogs::Buttons::YesNo,
    )
    .await
}

#[tauri::command]
pub async fn desktop_install_previous(
    app: AppHandle,
    state: State<'_, Shared>,
    version: String,
) -> Result<bool, String> {
    let _operation = state.operation.try_lock().map_err(|_| BUSY)?;
    let root = {
        let runtime = state.runtime.lock().await;
        if runtime.service.is_some()
            || runtime.profile_lock.is_none()
            || runtime.previous.as_ref() != Some(&version)
        {
            return Err(INVALID.into());
        }
        runtime.root.clone().ok_or(INVALID)?
    };
    if !confirmed(
        &app,
        format!("Reinstall verified Ragtime {version} and reopen the unchanged previous profile?"),
    )
    .await
    {
        return Ok(false);
    }
    if eligible(&app, root.clone()).await? != version {
        return Err(INVALID.into());
    }
    state.closing.store(true, Ordering::Release);
    let handle = app.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        tauri::async_runtime::block_on(updates::install_previous(&handle, &root))
    })
    .await;
    if !matches!(result, Ok(Ok(()))) {
        state.closing.store(false, Ordering::Release);
        return Err(INVALID.into());
    }
    app.restart()
}

#[tauri::command]
pub fn desktop_open_folder(app: AppHandle, kind: String) -> Result<(), String> {
    let path = match kind.as_str() {
        "data" => profiles::selected(&data_base(&app)?)?,
        "logs" => logs(&app)?,
        _ => return Err(INVALID.into()),
    };
    if !path.is_dir() || profiles::linked(&path.symlink_metadata().map_err(|_| INVALID)?) {
        return Err(INVALID.into());
    }
    open::that_detached(path).map_err(|_| INVALID.into())
}

pub(crate) fn choose_target(base: &Path, action: &str) -> Result<PathBuf, String> {
    profiles::window_guard(base)?;
    let target = match action {
        "empty" => profiles::fresh(base)?,
        "original" => base.join("stable"),
        _ if action.starts_with("resume:") => profiles::resume(base, &action[7..])?,
        _ => return Err(INVALID.into()),
    };
    profiles::guard_choice(&target)?;
    if !target.is_dir() || profiles::linked(&target.symlink_metadata().map_err(|_| INVALID)?) {
        return Err(INVALID.into());
    }
    Ok(target)
}

#[tauri::command]
pub async fn desktop_switch_profile(
    app: AppHandle,
    state: State<'_, Shared>,
    action: String,
    launch_id: Option<String>,
) -> Result<bool, String> {
    let operation = crate::profile_operation(&state, launch_id.as_deref()).await?;
    let base = data_base(&app)?;
    let message = match action.as_str() {
        "empty" => "Restart in a new empty profile? The current profile and keys will be kept. Use Settings to restore an encrypted backup.",
        "original" => "Restart in the original profile? Your recovery profile and its files will be kept.",
        _ if action.starts_with("resume:") => "Reopen this retained recovery profile? Your current data and keys will be kept.",
        _ => return Err(INVALID.into()),
    };
    if !confirmed(&app, message.into()).await {
        return Ok(false);
    }
    state.runtime.lock().await.begin_profile_switch(&action);
    let directory = base.clone();
    let service = app.config().identifier.clone();
    let target = tauri::async_runtime::spawn_blocking(move || {
        let target = choose_target(&directory, &action)?;
        secrets::load_or_create(&service, &target)?;
        Ok::<_, String>(target)
    })
    .await
    .map_err(|_| INVALID)??;
    let running = state
        .runtime
        .lock()
        .await
        .service
        .as_mut()
        .is_some_and(|service| service.alive());
    if running
        && !crate::stop_admission(&state, "/desktop/quiesce")
            .await?
            .is_success()
    {
        return Err(BUSY.into());
    }
    let operation = crate::stop_service(&state, operation).await?;
    state.closing.store(true, Ordering::Release);
    if let Err(error) = profiles::save_selection(&base, &target) {
        // A failed directory sync may follow a successful pointer replacement.
        // Reacquire the lock for the actual durable selection before retrying.
        {
            let mut runtime = state.runtime.lock().await;
            runtime.profile_lock = None;
            runtime.root = None;
        }
        state.closing.store(false, Ordering::Release);
        crate::launch_locked(&app, &state, operation).await;
        return Err(error);
    }
    app.restart()
}
