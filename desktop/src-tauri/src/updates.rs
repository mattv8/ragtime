use crate::{local_request, profiles, update_policy, Shared};
use reqwest::{Method, Url};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tauri::{AppHandle, Manager, State};
use tauri_plugin_updater::{Update, UpdaterExt};
use tokio::process::{Child, Command};
use tokio::sync::OwnedMutexGuard;
use tokio::time::timeout;
use update_policy::{INVALID, STORAGE};

const UNAVAILABLE: &str = "This build has no trusted update publisher";
const CONTROL_TIMEOUT: Duration = Duration::from_secs(10);
const COLD_COPY_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const STORAGE_RESERVE: u64 = 64 * 1024 * 1024;
const COPY_UNCONFIRMED: &str = "Could not confirm that upgrade preparation stopped";

#[derive(Default, PartialEq)]
pub enum CopyState {
    #[default]
    Idle,
    Settling,
    Stopped,
}

pub struct Pending {
    launch_id: String,
    update: Update,
    manifest: Value,
}

fn target() -> Result<&'static str, String> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Ok("darwin-aarch64"),
        ("windows", "x86_64") => Ok("windows-x86_64"),
        ("linux", "x86_64") => Ok("linux-x86_64"),
        _ => Err(UNAVAILABLE.into()),
    }
}

fn signed_manifest(key: &str, candidate: &Update, feed: &Url) -> Result<Value, String> {
    let release = update_policy::manifest(key, &candidate.raw_json)?;
    if !update_policy::accepts(&release, env!("CARGO_PKG_VERSION"), target()?)
        || release["version"] != candidate.version
        || candidate.download_url.origin() != feed.origin()
        || release["url"] != candidate.download_url.as_str()
        || release["signature"] != candidate.signature
    {
        return Err(INVALID.into());
    }
    Ok(release)
}

fn publisher() -> Result<(&'static str, Url), String> {
    let key = option_env!("RAGTIME_UPDATE_PUBLIC_KEY").ok_or(UNAVAILABLE)?;
    let feed = Url::parse(option_env!("RAGTIME_UPDATE_FEED").ok_or(UNAVAILABLE)?)
        .map_err(|_| UNAVAILABLE)?;
    if key.trim().is_empty()
        || feed.scheme() != "https"
        || !feed.username().is_empty()
        || feed.password().is_some()
        || feed.fragment().is_some()
    {
        return Err(UNAVAILABLE.into());
    }
    Ok((key, feed))
}

pub fn verified_previous(root: &Path) -> Result<String, String> {
    let (key, feed) = publisher()?;
    let (artifact, _) = update_policy::previous(
        &root.join("updates"),
        env!("CARGO_PKG_VERSION"),
        target()?,
        key,
        &feed,
    )?;
    Ok(artifact["version"].as_str().ok_or(INVALID)?.to_owned())
}

pub async fn install_previous(app: &AppHandle, root: &Path) -> Result<(), String> {
    profiles::guard_target(root)?;
    let (key, feed) = publisher()?;
    let target = target()?;
    let (artifact, bytes) = update_policy::previous(
        &root.join("updates"),
        env!("CARGO_PKG_VERSION"),
        target,
        key,
        &feed,
    )?;
    let version = artifact["version"].as_str().ok_or(INVALID)?.to_owned();
    let updater = app
        .updater_builder()
        .pubkey(key)
        .target(target)
        .endpoints(vec![feed])
        .map_err(|_| UNAVAILABLE)?
        .version_comparator(move |running, release| {
            running.to_string() == env!("CARGO_PKG_VERSION")
                && release.version.to_string() == version
        })
        .build()
        .map_err(|_| UNAVAILABLE)?;
    // Reconstruct only the authenticated platform entry, never check or download.
    let update = updater
        .restore_update(json!({
            "version":artifact["version"],
            "platforms":{(target):{"url":artifact["url"],"signature":artifact["signature"]}}
        }))
        .map_err(|_| INVALID)?
        .ok_or(INVALID)?;
    update.install(bytes).map_err(|_| INVALID.into())
}

#[tauri::command]
pub async fn desktop_check_update(
    app: AppHandle,
    state: State<'_, Shared>,
    launch_id: String,
) -> Result<Option<Value>, String> {
    let _operation = crate::profile_operation(&state, Some(&launch_id)).await?;
    let (key, feed) = publisher()?;
    let mut pending = state.update.lock().await;
    *pending = None;
    let updater = app
        .updater_builder()
        .pubkey(key)
        .endpoints(vec![feed.clone()])
        .map_err(|_| UNAVAILABLE)?
        .timeout(Duration::from_secs(120))
        .configure_client(|client| client.redirect(reqwest::redirect::Policy::none()))
        .build()
        .map_err(|_| UNAVAILABLE)?;
    let Some(candidate) = updater.check().await.map_err(|_| INVALID)? else {
        return Ok(None);
    };
    let manifest = signed_manifest(key, &candidate, &feed)?;
    let info = json!({"version":candidate.version,"size":manifest["size"]});
    *pending = Some(Pending {
        launch_id,
        update: candidate,
        manifest,
    });
    Ok(Some(info))
}

async fn download_for_retention(
    client: &reqwest::Client,
    artifact: &Value,
    root: &Path,
) -> Result<Vec<u8>, String> {
    let size = artifact["size"].as_u64().ok_or(INVALID)?;
    let mut response = client
        .get(artifact["url"].as_str().ok_or(INVALID)?)
        .send()
        .await
        .map_err(|_| INVALID)?;
    if response.status() != reqwest::StatusCode::OK
        || response
            .content_length()
            .is_some_and(|length| length != size)
    {
        return Err(INVALID.into());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| INVALID)? {
        update_policy::append_chunk(&mut bytes, &chunk, size)?;
    }
    // retain() writes immediately after this await; recheck after network I/O.
    profiles::guard_target(root)?;
    Ok(bytes)
}

#[tauri::command]
pub async fn desktop_install_update(
    app: AppHandle,
    state: State<'_, Shared>,
    launch_id: String,
) -> Result<(), String> {
    let operation = crate::profile_operation(&state, Some(&launch_id)).await?;
    let pending = state.update.lock().await.take().ok_or(INVALID)?;
    if pending.launch_id != launch_id {
        return Err(INVALID.into());
    }
    let root = state.runtime.lock().await.root.clone().ok_or(STORAGE)?;
    profiles::guard_target(&root)?;
    let activity: Value = local_request(&state, Method::GET, "/desktop/activity")
        .await?
        .timeout(CONTROL_TIMEOUT)
        .send()
        .await
        .map_err(|_| STORAGE)?
        .error_for_status()
        .map_err(|_| STORAGE)?
        .json()
        .await
        .map_err(|_| STORAGE)?;
    if activity["pending"] != false || activity["restart"] != false {
        return Err("Complete startup or restart before installing an update".into());
    }
    let payload = app
        .path()
        .resource_dir()
        .map_err(|_| STORAGE)?
        .join("payload");
    let size = pending.manifest["size"].as_u64().ok_or(INVALID)?;
    let previous = &pending.manifest["previous"];
    if fs2::available_space(&root).map_err(|_| STORAGE)?
        < size * 2 + previous["size"].as_u64().ok_or(INVALID)? + STORAGE_RESERVE
    {
        return Err(STORAGE.into());
    }
    let key = option_env!("RAGTIME_UPDATE_PUBLIC_KEY").ok_or(UNAVAILABLE)?;
    let client = reqwest::Client::builder()
        .https_only(true)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(120))
        .build()
        .map_err(|_| UNAVAILABLE)?;
    let directory = root.join("updates");
    let receipt = |artifact: &Value| {
        json!({
            "from":env!("CARGO_PKG_VERSION"), "to":pending.update.version,
            "metadata":{
                "ragtime":pending.update.raw_json["ragtime"],
                "ragtime_signature":pending.update.raw_json["ragtime_signature"]
            },
            "artifactSignature":artifact["signature"],
        })
    };
    profiles::guard_target(&root)?;
    update_policy::retain(
        &directory,
        previous,
        &receipt(previous),
        download_for_retention(&client, previous, &root),
        key,
    )
    .await?;
    profiles::guard_target(&root)?;
    let bytes = update_policy::retain(
        &directory,
        &pending.manifest,
        &receipt(&pending.manifest),
        download_for_retention(&client, &pending.manifest, &root),
        key,
    )
    .await?;
    let response = local_request(&state, Method::POST, "/desktop/quiesce")
        .await?
        .timeout(CONTROL_TIMEOUT)
        .send()
        .await
        .map_err(|_| STORAGE)?;
    if !response.status().is_success() || state.closing.swap(true, Ordering::AcqRel) {
        return Err("Wait for current work to finish".into());
    }
    let operation = crate::stop_service(&state, operation).await?;
    let state = state.inner().clone();
    // The renderer can go away here. Keep ownership through the entire copy,
    // including the handoff of an unconfirmed child to its sole waiter.
    tokio::spawn(async move {
        state.closing.store(true, Ordering::Release);
        let mut unconfirmed = None;
        let result = async {
            profiles::guard_target(&root)?;
            let python = if cfg!(windows) {
                "python/python.exe"
            } else {
                "python/bin/python3"
            };
            let mut command = Command::new(payload.join(python));
            command.env_clear();
            #[cfg(windows)]
            if let Some(system_root) = std::env::var_os("SystemRoot") {
                command.env("SystemRoot", system_root);
            }
            let mut copy = command
                .current_dir(&root)
                .args([
                    "-I",
                    "-B",
                    "-m",
                    "ragtime.desktop_generations",
                    &pending.update.version,
                ])
                .kill_on_drop(true)
                .spawn()
                .map_err(|_| STORAGE)?;
            // This child only stages the cold copy. Migration runs during the next startup.
            match timeout(COLD_COPY_TIMEOUT, copy.wait()).await {
                Ok(Ok(status)) if status.success() => (),
                Ok(Ok(_)) => return Err(String::from(STORAGE)),
                _ => {
                    let _ = copy.start_kill();
                    if let Some(worker) = unfinished_copy(copy, Duration::from_secs(45)).await {
                        unconfirmed = Some(worker);
                        return Err(String::from(COPY_UNCONFIRMED));
                    }
                    // Existing startup reconciliation handles interrupted pending/staged copies.
                    return Err(String::from(STORAGE));
                }
            }
            profiles::guard_target(&root)?;
            if fs2::available_space(&root).map_err(|_| STORAGE)? < size + STORAGE_RESERVE {
                return Err(String::from(STORAGE));
            }
            pending
                .update
                .install(bytes)
                .map_err(|_| String::from(INVALID))
        }
        .await;
        if let Some(worker) = unconfirmed {
            retain_copy(state, operation, worker).await;
            return result;
        }
        if result.is_err() {
            state.closing.store(false, Ordering::Release);
            crate::launch_locked(&app, &state, operation).await;
            return result;
        }
        app.restart();
    })
    .await
    .map_err(|_| STORAGE)?
}

async fn unfinished_copy(mut copy: Child, grace: Duration) -> Option<Child> {
    match timeout(grace, copy.wait()).await {
        Ok(Ok(_)) => None,
        _ => Some(copy),
    }
}

async fn retain_copy(state: Shared, operation: OwnedMutexGuard<()>, mut worker: Child) {
    let mut runtime = state.runtime.lock().await;
    runtime.copy = CopyState::Settling;
    runtime.error = None;
    state.closing.store(false, Ordering::Release);
    drop(runtime);
    // Only the original child handle may establish exit. Status and retry never signal it.
    tokio::spawn(async move {
        while worker.wait().await.is_err() {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        let mut runtime = state.runtime.lock().await;
        runtime.error =
            Some("Update preparation stopped. Try again to reopen your profile.".into());
        runtime.copy = CopyState::Stopped;
        drop(operation);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;
    use tokio::io::{AsyncBufReadExt, BufReader};

    #[test]
    #[ignore = "private helper launched by the settlement test"]
    fn copy_worker() {
        println!("waiting-for-copy");
        let _ = std::io::stdin().read_line(&mut String::new());
    }

    #[tokio::test]
    async fn unconfirmed_copy_is_retained_until_the_same_worker_exits() {
        let state: Shared = Default::default();
        let operation = state.operation.clone().try_lock_owned().unwrap();
        let lock = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        state.runtime.lock().await.profile_lock = Some(lock);
        state.closing.store(true, Ordering::Release);
        let mut worker = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "updates::tests::copy_worker",
                "--nocapture",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let release = worker.stdin.take().unwrap();
        let mut output = BufReader::new(worker.stdout.take().unwrap()).lines();
        timeout(Duration::from_secs(5), async {
            while let Some(line) = output.next_line().await.unwrap() {
                if line.ends_with("waiting-for-copy") {
                    return;
                }
            }
            panic!("worker not ready");
        })
        .await
        .unwrap();
        let id = worker.id().unwrap();
        let worker = unfinished_copy(worker, Duration::ZERO).await.unwrap();
        assert_eq!(worker.id(), Some(id));
        retain_copy(state.clone(), operation, worker).await;
        assert!(
            !state.closing.load(Ordering::Acquire),
            "a recoverable timeout must not strand the shell in closing"
        );
        for _ in 0..3 {
            let runtime = state.runtime.lock().await;
            assert!(runtime.copy == CopyState::Settling && runtime.error.is_none());
            assert!(runtime.profile_lock.is_some());
            assert!(state.operation.try_lock().is_err());
        }
        drop(release);
        let _retry = timeout(Duration::from_secs(5), state.operation.lock())
            .await
            .unwrap();
        let runtime = state.runtime.lock().await;
        assert!(runtime.copy == CopyState::Stopped && runtime.error.is_some());
        assert!(runtime.profile_lock.is_some());
        assert!(runtime.service.is_none());
        assert!(state.operation.try_lock().is_err());
    }
}
