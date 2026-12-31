#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod company;
mod dialogs;
#[cfg(target_os = "macos")]
mod mac_quit;
mod permissions;
#[cfg(windows)]
mod process_job;
mod profiles;
mod recovery;
mod resources;
mod secrets;
mod startup;
mod supervisor;
mod update_policy;
mod updates;
mod window;

use base64::{engine::general_purpose::STANDARD, Engine};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, VecDeque},
    fs::{File, OpenOptions},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use supervisor::{DesktopService, ShutdownFailure};
use tauri::{ipc::Channel, AppHandle, Emitter, Manager, State};
use tokio::sync::{oneshot, Mutex, OwnedMutexGuard};

const MAX_BODY: usize = 32 * 1024 * 1024;
const UNAVAILABLE: &str = "The local service is unavailable";
const RETIRED_LAUNCH: &str = "DESKTOP_LAUNCH_RETIRED";

#[derive(Default)]
struct Runtime {
    service: Option<DesktopService>,
    generation: u64,
    launch_id: Option<String>,
    failed_launch_id: Option<String>,
    stopping: bool,
    copy: updates::CopyState,
    profile_lock: Option<File>,
    root: Option<PathBuf>,
    offer_original: bool,
    original_attempted: bool,
    recoveries: Vec<String>,
    error: Option<String>,
    previous: Option<String>,
}

#[derive(Default)]
struct Desktop {
    operation: Arc<Mutex<()>>,
    step: std::sync::Mutex<&'static str>,
    update: Mutex<Option<updates::Pending>>,
    runtime: Mutex<Runtime>,
    requests: Mutex<HashMap<String, oneshot::Sender<()>>>,
    pub(crate) pairing_cancels: Mutex<HashMap<String, oneshot::Sender<()>>>,
    starting: AtomicBool,
    closing: AtomicBool,
    prompting: AtomicBool,
    tray: AtomicBool,
    menu_actions: std::sync::Mutex<VecDeque<String>>,
    startup_change: std::sync::Mutex<()>,
}

type Shared = Arc<Desktop>;

impl Desktop {
    fn queue_menu_action(&self, action: &str) {
        let mut actions = self.menu_actions.lock().unwrap_or_else(|e| e.into_inner());
        if actions.len() == 64 {
            actions.pop_front();
        }
        actions.push_back(action.to_owned());
    }

    fn take_menu_actions(&self) -> Vec<String> {
        self.menu_actions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect()
    }

    fn has_menu_actions(&self) -> bool {
        !self
            .menu_actions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }
}

#[tauri::command]
fn desktop_take_menu_actions(state: State<'_, Shared>) -> Vec<String> {
    state.take_menu_actions()
}

enum AfterStop {
    Continue,
    RecordFailure(std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>),
    Exit(Box<dyn FnOnce() + Send>),
}

async fn stop_service(
    state: &Shared,
    operation: OwnedMutexGuard<()>,
) -> Result<OwnedMutexGuard<()>, String> {
    stop_then(state, operation, AfterStop::Continue).await
}

async fn stop_for_exit(
    state: &Shared,
    operation: OwnedMutexGuard<()>,
    restart: bool,
    dispatch: impl FnOnce(bool) + Send + 'static,
) {
    let exit = AfterStop::Exit(Box::new(move || dispatch(restart)));
    // The wait owner keeps this continuation even if the 95s caller detaches.
    let _ = stop_then(state, operation, exit).await;
}

async fn stop_then(
    state: &Shared,
    operation: OwnedMutexGuard<()>,
    after_reap: AfterStop,
) -> Result<OwnedMutexGuard<()>, String> {
    // A WebView may disappear while its command is awaiting shutdown. The task
    // owns the child and the exclusive guard independently of that command.
    let owner = state.clone();
    let task = tokio::spawn(async move {
        let mut runtime = owner.runtime.lock().await;
        runtime.stopping = true;
        runtime.failed_launch_id = None;
        runtime.launch_id = None;
        let mut service = runtime.service.take();
        drop(runtime);
        owner.requests.lock().await.clear();
        // Pairing flows belong to this launch; stopping must close their loopback listeners.
        let pending: Vec<_> = owner
            .pairing_cancels
            .lock()
            .await
            .drain()
            .map(|(_, cancel)| cancel)
            .collect();
        for cancel in pending {
            let _ = cancel.send(());
        }
        let result = match service.as_mut() {
            Some(service) => service.shutdown().await,
            None => Ok(()),
        };
        finish_stop(&owner, operation, service, result, after_reap).await
    });
    // Timeout detaches the caller, never the child from its wait owner.
    tokio::time::timeout(std::time::Duration::from_secs(95), task)
        .await
        .map_err(|_| UNAVAILABLE)?
        .map_err(|_| UNAVAILABLE)?
}

async fn finish_stop(
    owner: &Shared,
    operation: OwnedMutexGuard<()>,
    mut service: Option<DesktopService>,
    result: Result<(), ShutdownFailure>,
    after_reap: AfterStop,
) -> Result<OwnedMutexGuard<()>, String> {
    if result == Err(ShutdownFailure::Unconfirmed) {
        service.as_mut().ok_or(UNAVAILABLE)?.reconcile().await;
    }
    drop(service);
    let mut runtime = owner.runtime.lock().await;
    runtime.stopping = false;
    if let AfterStop::Exit(dispatch) = after_reap {
        // A reaped unclean exit permits closing, never installing or switching.
        if result.is_err() {
            eprintln!("The local service exited uncleanly during shutdown.");
        }
        runtime.profile_lock = None;
        drop(runtime);
        owner.prompting.store(false, Ordering::Release);
        dispatch();
        return Ok(operation);
    }
    // Also leave a usable state if the originating command was cancelled.
    runtime.error = Some("The local service stopped. Try again to reopen your profile.".into());
    owner.closing.store(false, Ordering::Release);
    drop(runtime);
    // Failure recording needs proof of exit, not a successful exit code. Keep
    // the operation exclusive until the rollback decision has been published.
    if let AfterStop::RecordFailure(report) = after_reap {
        report.await;
    }
    result
        .map(|_| operation)
        .map_err(|_| String::from(UNAVAILABLE))
}

#[cfg(all(test, unix))]
mod service_tests {
    use super::*;
    use std::{process::Stdio, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, BufReader},
        process::{ChildStdin, Command},
        time::timeout,
    };

    async fn held_service() -> (Shared, ChildStdin) {
        let state: Shared = Default::default();
        let mut child = Command::new("/bin/sh")
            .process_group(0)
            .env_clear()
            .args(["-c", "echo ready; read line; exit 7"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let release = child.stdin.take().unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("ready"));
        let mut runtime = state.runtime.lock().await;
        runtime.service = Some(DesktopService::fixture(child));
        runtime.launch_id = Some("old".into());
        runtime.profile_lock = Some(File::open(std::env::current_exe().unwrap()).unwrap());
        drop(runtime);
        (state, release)
    }

    #[tokio::test]
    async fn cancelling_the_caller_cannot_abandon_a_live_service_or_release_its_operation() {
        let (state, release) = held_service().await;
        let guard = state.operation.clone().try_lock_owned().unwrap();
        let service_state = state.clone();
        let caller = tokio::spawn(async move { stop_service(&service_state, guard).await });
        timeout(Duration::from_secs(2), async {
            while state.runtime.lock().await.service.is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        caller.abort();
        let _ = caller.await;
        assert!(
            state.operation.try_lock().is_err(),
            "lost operation while original process still runs"
        );
        assert!(state.runtime.lock().await.profile_lock.is_some());
        drop(release);
        let _retry = timeout(Duration::from_secs(3), state.operation.lock())
            .await
            .unwrap();
        let runtime = state.runtime.lock().await;
        assert!(runtime.error.is_some() && runtime.service.is_none());
        assert!(runtime.profile_lock.is_some() && !state.closing.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn a_reaped_nonzero_exit_allows_recovery_but_never_continues_installation() {
        let (state, release) = held_service().await;
        drop(release);
        let operation = state.operation.clone().try_lock_owned().unwrap();
        assert!(stop_service(&state, operation).await.is_err());
        assert!(state.operation.try_lock().is_ok());
        let runtime = state.runtime.lock().await;
        assert!(runtime.error.is_some() && runtime.service.is_none());
        assert!(runtime.profile_lock.is_some());
    }

    #[tokio::test]
    async fn child_exit_during_quiesce_or_confirmed_stop_allows_exit() {
        async fn lost_reply(
            state: &Shared,
            release: ChildStdin,
        ) -> Result<reqwest::StatusCode, String> {
            drop(release);
            timeout(Duration::from_secs(3), async {
                while state.runtime.lock().await.service.as_mut().unwrap().alive() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap();
            Err("lost reply".into())
        }
        use std::future::ready;
        let (state, release) = held_service().await;
        let decision = exit_decision(
            &state,
            lost_reply(&state, release),
            ready(false),
            ready(Err(String::new())),
        )
        .await;
        assert_eq!(decision, ExitDecision::Proceed);
        let (state, release) = held_service().await;
        let conflict = || ready(Ok(reqwest::StatusCode::CONFLICT));
        let decision =
            exit_decision(&state, conflict(), ready(true), lost_reply(&state, release)).await;
        assert_eq!(decision, ExitDecision::Proceed);
    }

    #[tokio::test]
    async fn lost_admission_with_a_live_child_or_declined_stop_stays_open() {
        use std::future::ready;
        let (state, release) = held_service().await;
        let decision = exit_decision(
            &state,
            ready(Err(String::new())),
            ready(true),
            ready(Ok(reqwest::StatusCode::OK)),
        )
        .await;
        assert_eq!(decision, ExitDecision::Busy);
        let decision = exit_decision(
            &state,
            ready(Ok(reqwest::StatusCode::CONFLICT)),
            ready(false),
            async { panic!("stop without consent") },
        )
        .await;
        assert_eq!(decision, ExitDecision::KeepWorking);
        assert!(state.runtime.lock().await.profile_lock.is_some());
        drop(release);
        let permit = state.operation.clone().try_lock_owned().unwrap();
        assert!(stop_service(&state, permit).await.is_err());
    }

    #[tokio::test]
    async fn quit_and_restart_finish_on_proven_nonzero_exit_without_an_error_screen() {
        for restart in [false, true] {
            let (state, release) = held_service().await;
            state.closing.store(true, Ordering::Release);
            let operation = state.operation.clone().try_lock_owned().unwrap();
            let (tx, mut rx) = oneshot::channel();
            let worker = state.clone();
            let caller = tokio::spawn(async move {
                stop_for_exit(&worker, operation, restart, move |action| {
                    tx.send(action).unwrap();
                })
                .await
            });
            timeout(Duration::from_secs(2), async {
                while !state.runtime.lock().await.stopping {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
            assert!(state.runtime.lock().await.profile_lock.is_some());
            assert!(rx.try_recv().is_err());
            drop(release);
            timeout(Duration::from_secs(3), caller)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(rx.await.unwrap(), restart);
            let runtime = state.runtime.lock().await;
            assert!(runtime.profile_lock.is_none() && runtime.error.is_none());
            assert!(state.closing.load(Ordering::Acquire));
        }
    }

    #[tokio::test]
    async fn exit_waits_for_the_original_child_even_after_the_caller_leaves() {
        for restart in [false, true] {
            let (state, release) = held_service().await;
            state.closing.store(true, Ordering::Release);
            let operation = state.operation.clone().try_lock_owned().unwrap();
            let mut runtime = state.runtime.lock().await;
            runtime.stopping = true;
            let service = runtime.service.take();
            drop(runtime);
            let (tx, mut rx) = oneshot::channel();
            let owner = state.clone();
            let mut task = tokio::spawn(async move {
                finish_stop(
                    &owner,
                    operation,
                    service,
                    Err(ShutdownFailure::Unconfirmed),
                    AfterStop::Exit(Box::new(move || tx.send(restart).unwrap())),
                )
                .await
            });
            assert!(timeout(Duration::from_millis(75), &mut task).await.is_err());
            drop(task);
            assert!(rx.try_recv().is_err());
            assert!(state.operation.try_lock().is_err());
            assert!(state.runtime.lock().await.profile_lock.is_some());
            drop(release);
            assert_eq!(
                timeout(Duration::from_secs(3), rx).await.unwrap().unwrap(),
                restart
            );
            assert!(state.runtime.lock().await.profile_lock.is_none());
        }
    }

    #[tokio::test]
    async fn failed_upgrade_records_recovery_only_after_reap_even_when_the_caller_leaves() {
        for delayed in [false, true] {
            for eligible in [true, false] {
                let (state, release) = held_service().await;
                let root =
                    std::env::temp_dir().join(format!("ragtime-upgrade-{}", rand::random::<u64>()));
                std::fs::create_dir(&root).unwrap();
                let journal = root.join("upgrade.json");
                std::fs::write(&journal, b"pending").unwrap();
                state.runtime.lock().await.root = Some(root.clone());
                *state.step.lock().unwrap() = "upgrade";
                let operation = state.operation.clone().try_lock_owned().unwrap();
                let owner = state.clone();
                let directory = root.clone();
                let report = async move {
                    let active = &owner;
                    recovery::record_failure_at(
                        &owner,
                        "Not logged: sensitive detail".into(),
                        Ok(directory),
                        |profile| async move {
                            assert!(active.operation.try_lock().is_err());
                            let runtime = active.runtime.lock().await;
                            assert!(runtime.profile_lock.is_some() && runtime.service.is_none());
                            assert_eq!(runtime.root.as_ref(), Some(&profile));
                            eligible
                                .then(|| "0.1.0".into())
                                .ok_or_else(|| "not eligible".into())
                        },
                    )
                    .await;
                };
                let worker = state.clone();
                let caller = tokio::spawn(async move {
                    stop_then(
                        &worker,
                        operation,
                        AfterStop::RecordFailure(Box::pin(report)),
                    )
                    .await
                });
                let diagnostic = root.join("last-startup-failure.json");
                if delayed {
                    timeout(Duration::from_secs(2), async {
                        while state.runtime.lock().await.service.is_some() {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .unwrap();
                    caller.abort();
                    assert!(!diagnostic.exists() && state.operation.try_lock().is_err());
                }
                drop(release);
                if !delayed {
                    assert!(caller.await.unwrap().is_err());
                }
                let _settled = timeout(Duration::from_secs(3), state.operation.lock())
                    .await
                    .unwrap();
                let runtime = state.runtime.lock().await;
                assert_eq!(runtime.previous.as_deref(), eligible.then_some("0.1.0"));
                assert_eq!(std::fs::read(journal).unwrap(), b"pending");
                let details: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(diagnostic).unwrap()).unwrap();
                assert_eq!(
                    details,
                    serde_json::json!({"version":env!("CARGO_PKG_VERSION"),"platform":std::env::consts::OS,"step":"upgrade"})
                );
                std::fs::remove_dir_all(root).unwrap();
            }
        }
    }

    #[tokio::test]
    async fn unconfirmed_shutdown_remains_exclusive_until_the_original_child_is_reaped() {
        let (state, release) = held_service().await;
        let operation = state.operation.clone().try_lock_owned().unwrap();
        let mut runtime = state.runtime.lock().await;
        runtime.stopping = true;
        let service = runtime.service.take();
        drop(runtime);
        let mut proof = Box::pin(finish_stop(
            &state,
            operation,
            service,
            Err(ShutdownFailure::Unconfirmed),
            AfterStop::Continue,
        ));
        assert!(timeout(Duration::from_millis(75), &mut proof)
            .await
            .is_err());
        assert!(state.runtime.lock().await.stopping);
        assert!(state.operation.try_lock().is_err());
        assert!(profile_operation(&state, None).await.is_err());
        assert!(profile_operation(&state, Some("old")).await.is_err());
        assert!(take_reaped_service(&state).await.is_none());
        drop(release);
        assert!(timeout(Duration::from_secs(3), proof)
            .await
            .unwrap()
            .is_err());
        let runtime = state.runtime.lock().await;
        assert!(!runtime.stopping && runtime.profile_lock.is_some());
        assert!(runtime.error.is_some() && runtime.service.is_none());
        assert!(state.operation.try_lock().is_ok());
    }

    #[tokio::test]
    async fn death_during_a_picker_is_reconciled_once_and_bound_to_the_failed_launch() {
        let (state, release) = held_service().await;
        assert!(
            matches!(request_for_launch(&state,reqwest::Method::POST,"/indexes/conversations/old/messages/background",Some("retired")).await,
            Err(message) if message == "DESKTOP_LAUNCH_RETIRED")
        );
        let picker = profile_operation(&state, Some("old")).await.unwrap();
        drop(release);
        timeout(Duration::from_secs(3), async {
            while state.runtime.lock().await.service.as_mut().unwrap().alive() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(take_reaped_service(&state).await.is_none());
        assert!(state.runtime.lock().await.service.is_some());
        assert!(
            local_request(&state, reqwest::Method::POST, "/desktop/folders/grant")
                .await
                .is_err()
        );
        drop(picker);
        drop(take_reaped_service(&state).await.unwrap());
        assert!(take_reaped_service(&state).await.is_none());
        let mut runtime = state.runtime.lock().await;
        assert!(runtime.can_retry(Some("old")));
        assert!(!runtime.can_retry(Some("replacement")));
        runtime.failed_launch_id = Some("replacement".into());
        assert!(!runtime.can_retry(Some("old")));
        assert!(runtime.can_retry(Some("replacement")));
    }
}

async fn profile_operation(
    state: &Shared,
    expected: Option<&str>,
) -> Result<tokio::sync::OwnedMutexGuard<()>, String> {
    let operation = state
        .operation
        .clone()
        .try_lock_owned()
        .map_err(|_| UNAVAILABLE)?;
    let mut runtime = state.runtime.lock().await;
    let admitted = match expected {
        Some(id) => {
            runtime.launch_id.as_deref() == Some(id)
                && runtime.service.as_mut().is_some_and(DesktopService::alive)
        }
        // Only startup recovery can switch profiles without a live launch.
        None => runtime.service.is_none() && runtime.error.is_some(),
    };
    if !admitted || state.closing.load(Ordering::Acquire) {
        return Err(UNAVAILABLE.into());
    }
    Ok(operation)
}

#[derive(Serialize)]
struct DesktopStatus {
    state: &'static str,
    error: Option<String>,
    failed_launch_id: Option<String>,
    activity: Option<serde_json::Value>,
    platform: &'static str,
    version: &'static str,
    step: &'static str,
    previous: Option<String>,
    recovered: bool,
    recoveries: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct NativeRequest {
    id: String,
    launch_id: String,
    method: String,
    path: String,
    content_type: Option<String>,
    body: Option<String>,
}

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum ResponseEvent {
    Head {
        status: u16,
        #[serde(rename = "contentType")]
        content_type: Option<String>,
        #[serde(rename = "contentDisposition")]
        content_disposition: Option<String>,
    },
    Chunk {
        data: String,
    },
    End,
}

fn data_base<R: tauri::Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|_| "Missing local data folder")?;
    profiles::window_guard(&base)?;
    Ok(base)
}

fn open_profile(base: &std::path::Path, runtime: &mut Runtime) -> Result<(), String> {
    runtime.offer_original = false;
    #[cfg(windows)]
    profiles::private_dir(base)?;
    let selection = profiles::guard(base).and_then(|_| profiles::selected(base));
    #[cfg(unix)]
    {
        profiles::window_guard(base)?;
        let current = selection.as_deref().unwrap_or(base);
        runtime.offer_original =
            !current.ends_with("stable") && recovery::choose_target(base, "original").is_ok();
        runtime.recoveries = profiles::recoveries(base, current);
    }
    let path = selection?;
    #[cfg(unix)]
    profiles::private_dir(base)?;
    profiles::private_dir(&path)?;
    let lock_path = path.join("profile.lock");
    if lock_path
        .symlink_metadata()
        .is_ok_and(|m| !m.is_file() || profiles::linked(&m))
    {
        return Err("Cannot verify the local profile lock".into());
    }
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)
        .map_err(|_| "Cannot open the profile lock")?;
    lock.try_lock_exclusive()
        .map_err(|_| "This local profile is already open")?;
    #[cfg(windows)]
    {
        runtime.recoveries = profiles::recoveries(base, &path);
        runtime.offer_original = !path.ends_with("stable");
    }
    runtime.profile_lock = Some(lock);
    runtime.root = Some(path);
    Ok(())
}

async fn start(app: &AppHandle, state: &Shared) -> Result<(), String> {
    let payload = resources::payload_dir(app).map_err(|_| UNAVAILABLE)?;
    let root = {
        let mut runtime = state.runtime.lock().await;
        if runtime.profile_lock.is_none() {
            open_profile(&data_base(app)?, &mut runtime)?;
        }
        runtime.root.clone().ok_or(UNAVAILABLE)?
    };
    let steps = state.clone();
    let service = app.config().identifier.clone();
    let launch = tauri::async_runtime::spawn_blocking(move || {
        profiles::guard_target(&root)?;
        resources::verify_payload(&payload)?;
        *steps.step.lock().unwrap() = "key";
        profiles::guard_target(&root)?;
        let keys = secrets::load_or_create(&service, &root)?;
        Ok::<_, String>((root, payload, keys))
    })
    .await
    .map_err(|_| UNAVAILABLE)??;
    profiles::guard_target(&launch.0)?;
    let service = DesktopService::start_with_progress(&launch.0, &launch.1, launch.2, |step| {
        *state.step.lock().unwrap() = step;
    })
    .await?;
    let mut runtime = state.runtime.lock().await;
    runtime.generation += 1;
    runtime.launch_id = None;
    runtime.failed_launch_id = None;
    runtime.service = Some(service);
    runtime.error = None;
    Ok(())
}

impl Runtime {
    fn begin_profile_switch(&mut self, action: &str) {
        if cfg!(unix) && action == "original" {
            // A failed attempt must offer an empty profile instead of looping.
            self.original_attempted = true;
        }
    }

    fn recovered(&self) -> bool {
        self.offer_original && !self.original_attempted
    }

    fn can_retry(&self, failed_id: Option<&str>) -> bool {
        self.service.is_none()
            && !self.stopping
            && (failed_id.is_none() || self.failed_launch_id.as_deref() == failed_id)
    }
}

async fn take_reaped_service(state: &Shared) -> Option<OwnedMutexGuard<()>> {
    let operation = state.operation.clone().try_lock_owned().ok()?;
    let mut runtime = state.runtime.lock().await;
    if state.closing.load(Ordering::Acquire)
        || !matches!(runtime.service.as_mut()?.try_exit(), Ok(Some(_)))
    {
        return None;
    }
    runtime.service = None;
    runtime.failed_launch_id = runtime.launch_id.take();
    Some(operation)
}

#[tauri::command]
async fn desktop_status(app: AppHandle, state: State<'_, Shared>) -> Result<DesktopStatus, String> {
    if let Some(_operation) = take_reaped_service(&state).await {
        recovery::record_failure(
            &app,
            &state,
            "The local service stopped. Try reopening Ragtime.".into(),
        )
        .await;
    }
    let mut runtime = state.runtime.lock().await;
    let generation = runtime.generation;
    let mut step = *state.step.lock().unwrap();
    let status =
        if runtime.stopping || (state.starting.load(Ordering::Acquire) && step == "settling") {
            step = "service";
            "settling"
        } else if runtime.copy == updates::CopyState::Settling {
            step = "copy";
            "settling"
        } else if state.closing.load(Ordering::Acquire) {
            "closing"
        } else if runtime.copy == updates::CopyState::Stopped {
            "copy-stopped"
        } else if runtime
            .service
            .as_mut()
            .is_some_and(|service| service.alive())
        {
            "ready"
        } else if runtime.service.is_some() {
            // A picker may own the operation while death is first observed. Keep
            // the service attached until reconciliation can record that exact exit.
            step = "busy";
            "settling"
        } else if state.starting.load(Ordering::Acquire)
            || (runtime.root.is_none() && runtime.error.is_none())
        {
            "starting"
        } else if state.operation.try_lock().is_err() {
            step = if runtime.failed_launch_id.is_some() {
                "busy"
            } else {
                "service"
            };
            "settling"
        } else {
            "error"
        };
    let error = runtime.error.clone();
    let failed_launch_id = runtime.failed_launch_id.clone();
    let recovered = runtime.recovered();
    let previous = runtime.previous.clone();
    let recoveries = runtime.recoveries.clone();
    drop(runtime);
    let activity = if status == "ready" {
        let response = local_request(&state, reqwest::Method::GET, "/desktop/activity")
            .await?
            .timeout(std::time::Duration::from_secs(10))
            .send()
            .await
            .map_err(|_| UNAVAILABLE)?
            .error_for_status()
            .map_err(|_| UNAVAILABLE)?;
        let activity: serde_json::Value = response.json().await.map_err(|_| UNAVAILABLE)?;
        let id = activity["launch_id"]
            .as_str()
            .filter(|id| !id.is_empty())
            .ok_or(UNAVAILABLE)?;
        let mut runtime = state.runtime.lock().await;
        if generation != runtime.generation
            || runtime.service.is_none()
            || state.closing.load(Ordering::Acquire)
        {
            return Err(UNAVAILABLE.into());
        }
        runtime.launch_id = Some(id.to_owned());
        Some(activity)
    } else {
        None
    };
    Ok(DesktopStatus {
        state: status,
        failed_launch_id,
        error,
        activity,
        platform: std::env::consts::OS,
        version: env!("CARGO_PKG_VERSION"),
        step,
        previous,
        recovered,
        recoveries,
    })
}

async fn launch(app: AppHandle, state: Shared) {
    let operation = state.operation.clone().lock_owned().await;
    // The pre-window recovery dialog owns its own Quit button. Native quit
    // must not race it or steal the initial launch's operation lock.
    #[cfg(target_os = "macos")]
    {
        let handle = app.clone();
        mac_quit::arm(move || request_exit(&handle, false));
    }
    launch_locked(&app, &state, operation).await;
}

async fn launch_locked(app: &AppHandle, state: &Shared, operation: OwnedMutexGuard<()>) {
    let app = app.clone();
    let state = state.clone();
    let _ = tokio::spawn(async move {
        let _operation = operation;
        launch_service(&app, &state).await;
    })
    .await;
}

async fn launch_service(app: &AppHandle, state: &Shared) {
    if state.closing.load(Ordering::Acquire) {
        return;
    }
    if state.starting.swap(true, Ordering::AcqRel) {
        return;
    }
    {
        let mut runtime = state.runtime.lock().await;
        if runtime.service.is_some() || runtime.stopping {
            state.starting.store(false, Ordering::Release);
            return;
        }
        runtime.failed_launch_id = None;
        runtime.copy = updates::CopyState::Idle;
        runtime.error = None;
        runtime.previous = None;
    }
    *state.step.lock().unwrap() = "integrity";
    if let Err(error) = start(app, state).await {
        recovery::record_failure(app, state, error).await;
    }
    state.starting.store(false, Ordering::Release);
}

#[tauri::command]
async fn desktop_retry(
    app: AppHandle,
    state: State<'_, Shared>,
    launch_id: Option<String>,
    failed_launch_id: Option<String>,
) -> Result<(), String> {
    let operation = state
        .operation
        .clone()
        .try_lock_owned()
        .map_err(|_| recovery::BUSY)?;
    if state.closing.load(Ordering::Acquire) {
        return Err(UNAVAILABLE.into());
    }
    let operation = if let Some(id) = launch_id {
        let matches_launch = state.runtime.lock().await.launch_id.as_deref() == Some(&id);
        if failed_launch_id.is_some()
            || !matches_launch
            || !stop_admission(&state, "/desktop/quiesce")
                .await?
                .is_success()
        {
            return Err(UNAVAILABLE.into());
        }
        stop_service(&state, operation).await?
    } else {
        let runtime = state.runtime.lock().await;
        if !runtime.can_retry(failed_launch_id.as_deref()) {
            return Err(UNAVAILABLE.into());
        }
        operation
    };
    launch_locked(&app, &state, operation).await;
    Ok(())
}

#[tauri::command]
async fn desktop_data_transfer(
    app: AppHandle,
    operation: String,
    password: String,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<Option<serde_json::Value>, String> {
    let _operation = profile_operation(&state, Some(&launch_id)).await?;
    let picker = match operation.as_str() {
        "backup" => dialogs::Picker::Save("Ragtime.ragtime"),
        "restore" => dialogs::Picker::Open {
            filter: "Encrypted backup",
            extension: "ragtime",
        },
        "export" => dialogs::Picker::Save("Ragtime-chats.json"),
        "import" => dialogs::Picker::Open {
            filter: "Chat history",
            extension: "json",
        },
        _ => return Err("Unknown data operation".into()),
    };
    let Some(file) = dialogs::pick(&app, picker).await? else {
        return Ok(None);
    };
    let response = local_request(&state, reqwest::Method::POST, "/desktop/data/transfer")
        .await?
        .json(&serde_json::json!({"operation": operation,"path":file,"password":password}))
        .send()
        .await
        .map_err(|_| "Could not communicate with the data service")?
        .error_for_status()
        .map_err(|_| "Could not complete the data operation")?;
    response
        .json()
        .await
        .map(Some)
        .map_err(|_| "Invalid data service response".into())
}

#[tauri::command]
async fn desktop_pick_document(
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<serde_json::Value, String> {
    let _operation = profile_operation(&state, Some(&launch_id)).await?;
    if !cfg!(windows) {
        return Err("SolidWorks requires Windows".into());
    }
    let Some(document) = rfd::AsyncFileDialog::new()
        .add_filter("SolidWorks part", &["sldprt"])
        .pick_file()
        .await
    else {
        return Err("No document selected".into());
    };
    local_request(
        &state,
        reqwest::Method::POST,
        "/desktop/engineering/document",
    )
    .await?
    .json(&serde_json::json!({"path": document.path()}))
    .send()
    .await
    .map_err(|_| UNAVAILABLE)?
    .json()
    .await
    .map_err(|_| UNAVAILABLE.into())
}

#[tauri::command]
async fn desktop_save_artifact(
    id: String,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<bool, String> {
    let _operation = profile_operation(&state, Some(&launch_id)).await?;
    if !cfg!(windows) || id.len() != 32 || !id.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("Invalid artifact".into());
    }
    let path = format!("/desktop/engineering/artifact/{id}");
    let Some(output) = rfd::AsyncFileDialog::new()
        .set_title("Save SolidWorks export")
        .save_file()
        .await
    else {
        return Ok(false);
    };
    let response = local_request(&state, reqwest::Method::GET, &path)
        .await?
        .send()
        .await
        .map_err(|_| UNAVAILABLE)?
        .error_for_status()
        .map_err(|_| "This export is no longer available")?;
    let data = response.bytes().await.map_err(|_| UNAVAILABLE)?;
    tauri::async_runtime::spawn_blocking(move || {
        use std::io::Write;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output.path())
            .map_err(|_| "Choose a new file name")?;
        file.write_all(&data)
            .and_then(|_| file.sync_all())
            .map_err(|_| "Cannot write this export")?;
        Ok::<bool, String>(true)
    })
    .await
    .map_err(|_| UNAVAILABLE)?
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum FolderSearchMode {
    Hybrid,
    Text,
}

#[derive(Serialize)]
struct FolderGrantRequest {
    path: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_mode: Option<FolderSearchMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    include_code: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct FolderDraftSelection {
    draft_id: String,
    label: String,
}

#[derive(serde::Serialize)]
struct FolderDraftRequest {
    path: PathBuf,
}

#[cfg(test)]
mod folder_request_tests {
    use super::*;
    use serde_json::{from_str, json, to_value};

    #[test]
    fn renewal_omits_options_and_explicit_scan_choices_survive() {
        let mut request = FolderGrantRequest {
            path: PathBuf::from("notes"),
            search_mode: None,
            include_code: None,
        };
        assert_eq!(to_value(&request).unwrap(), json!({"path": "notes"}));
        request.search_mode = Some(from_str(r#""text""#).unwrap());
        request.include_code = Some(false);
        assert_eq!(
            to_value(&request).unwrap(),
            json!({"path": "notes", "search_mode": "text", "include_code": false})
        );
        assert!(from_str::<FolderSearchMode>(r#""unknown""#).is_err());
    }

    #[test]
    fn folder_draft_selection_round_trips() {
        let selection = FolderDraftSelection {
            draft_id: "draft_123".into(),
            label: "Notes".into(),
        };
        assert_eq!(
            serde_json::from_value::<FolderDraftSelection>(to_value(&selection).unwrap()).unwrap(),
            selection
        );
        assert_eq!(
            to_value(FolderDraftRequest {
                path: PathBuf::from("notes")
            })
            .unwrap(),
            json!({"path": "notes"})
        );
    }
}

#[tauri::command]
async fn desktop_pick_folder(
    app: AppHandle,
    launch_id: String,
    search_mode: Option<FolderSearchMode>,
    include_code: Option<bool>,
    state: State<'_, Shared>,
) -> Result<bool, String> {
    let _operation = profile_operation(&state, Some(&launch_id)).await?;
    let Some(folder) = dialogs::pick(&app, dialogs::Picker::Folder).await? else {
        return Ok(false);
    };
    let response = local_request(&state, reqwest::Method::POST, "/desktop/folders/grant")
        .await?
        .json(&FolderGrantRequest {
            path: folder,
            search_mode,
            include_code,
        })
        .send()
        .await
        .map_err(|_| UNAVAILABLE)?;
    if !response.status().is_success() {
        return Err("Choose a local folder outside the application data directory".into());
    }
    Ok(true)
}

#[tauri::command]
async fn desktop_pick_folder_draft(
    window: tauri::WebviewWindow,
    app: AppHandle,
    launch_id: String,
    state: State<'_, Shared>,
) -> Result<Option<FolderDraftSelection>, String> {
    if window.label() != "main" {
        return Err("This operation is unavailable on desktop".into());
    }
    let _operation = profile_operation(&state, Some(&launch_id)).await?;
    let Some(folder) = dialogs::pick(&app, dialogs::Picker::Folder).await? else {
        return Ok(None);
    };
    let response = local_request(&state, reqwest::Method::POST, "/desktop/indexer/drafts")
        .await?
        .json(&FolderDraftRequest { path: folder })
        .send()
        .await
        .map_err(|_| UNAVAILABLE)?;
    if !response.status().is_success() {
        let body = response.json::<serde_json::Value>().await.ok();
        let detail = body
            .as_ref()
            .and_then(|value| value.get("detail"))
            .and_then(serde_json::Value::as_str)
            .filter(|detail| !detail.is_empty())
            .map(|detail| detail.chars().take(400).collect())
            .unwrap_or_else(|| {
                "Choose a local folder outside the application data directory".into()
            });
        return Err(detail);
    }
    let selection = response.json().await.map_err(|_| UNAVAILABLE)?;
    Ok(Some(selection))
}

#[tauri::command]
async fn desktop_cancel(id: String, state: State<'_, Shared>) -> Result<(), String> {
    if let Some(cancel) = state.requests.lock().await.remove(&id) {
        let _ = cancel.send(());
    }
    Ok(())
}

async fn local_request(
    state: &Shared,
    method: reqwest::Method,
    path: &str,
) -> Result<reqwest::RequestBuilder, String> {
    request_for_launch(state, method, path, None).await
}

async fn request_for_launch(
    state: &Shared,
    method: reqwest::Method,
    path: &str,
    launch_id: Option<&str>,
) -> Result<reqwest::RequestBuilder, String> {
    let mut runtime = state.runtime.lock().await;
    // Bind the request to the same service under the lock that selects its TLS client.
    // Only pre-dispatch refusals can prove there was no lost acknowledgement.
    let unavailable = if launch_id.is_some() {
        RETIRED_LAUNCH
    } else {
        UNAVAILABLE
    };
    if launch_id.is_some() && launch_id != runtime.launch_id.as_deref() {
        return Err(RETIRED_LAUNCH.into());
    }
    let service = runtime.service.as_mut().ok_or(unavailable)?;
    if !service.alive() || state.closing.load(Ordering::Acquire) {
        return Err(unavailable.into());
    }
    service.request(method, path)
}

async fn stream(
    request: NativeRequest,
    events: Channel<ResponseEvent>,
    state: &Shared,
) -> Result<(), String> {
    let method = reqwest::Method::from_bytes(request.method.as_bytes())
        .map_err(|_| "Invalid request method")?;
    let mut outgoing =
        request_for_launch(state, method, &request.path, Some(&request.launch_id)).await?;
    if let Some(content_type) = request.content_type {
        if content_type.len() > 256
            || !(content_type == "application/json"
                || content_type.starts_with("multipart/form-data; boundary="))
        {
            return Err("Invalid request format".into());
        }
        outgoing = outgoing.header(reqwest::header::CONTENT_TYPE, content_type);
    }
    if let Some(body) = request.body {
        if body.len() > MAX_BODY.div_ceil(3) * 4 {
            return Err("Request exceeds the attachment limit".into());
        }
        outgoing = outgoing.body(STANDARD.decode(body).map_err(|_| "Invalid request body")?);
    }
    let mut response = outgoing.send().await.map_err(|_| UNAVAILABLE)?;
    let value = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|item| item.to_str().ok())
            .map(String::from)
    };
    events
        .send(ResponseEvent::Head {
            status: response.status().as_u16(),
            content_type: value("content-type"),
            content_disposition: value("content-disposition"),
        })
        .map_err(|_| UNAVAILABLE)?;
    while let Some(chunk) = response.chunk().await.map_err(|_| UNAVAILABLE)? {
        events
            .send(ResponseEvent::Chunk {
                data: STANDARD.encode(chunk),
            })
            .map_err(|_| UNAVAILABLE)?;
    }
    events
        .send(ResponseEvent::End)
        .map_err(|_| UNAVAILABLE.to_owned())
}

#[tauri::command]
async fn desktop_request(
    window: tauri::WebviewWindow,
    request: NativeRequest,
    events: Channel<ResponseEvent>,
    state: State<'_, Shared>,
) -> Result<(), String> {
    if window.label() != "main"
        || !permissions::admitted(&request.method, &request.path)
        || request.id.len() != 36
    {
        return Err("This operation is unavailable on desktop".into());
    }
    let id = request.id.clone();
    let (sender, receiver) = oneshot::channel();
    {
        let mut active = state.requests.lock().await;
        if active.len() >= 64 || active.contains_key(&id) {
            return Err("Too many pending requests".into());
        }
        active.insert(id.clone(), sender);
    }
    let result = tokio::select! {
        result = stream(request, events, &state) => result,
        _ = receiver => Err("Request cancelled".into()),
    };
    state.requests.lock().await.remove(&id);
    result
}

#[tauri::command]
fn desktop_zoom(window: tauri::WebviewWindow, scale: f64) -> Result<(), String> {
    if window.label() != "main" || !(0.8..=2.0).contains(&scale) {
        return Err("Invalid zoom level".into());
    }
    window
        .set_zoom(scale)
        .map_err(|_| "Zoom unavailable".into())
}

fn show_main<R: tauri::Runtime>(app: &AppHandle<R>) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn desktop_menu_action(app: &AppHandle, id: &str) {
    match id {
        "show" => show_main(app),
        "quit" => request_exit(app, false),
        "about" | "check-updates" | "settings" => {
            show_main(app);
            app.state::<Shared>().queue_menu_action(id);
            let _ = app.emit("ragtime-desktop-menu", id);
        }
        _ => (),
    }
}

#[cfg(target_os = "macos")]
fn install_app_menu(app: &AppHandle) -> tauri::Result<()> {
    use tauri::menu::{Menu, MenuItem};
    let menu = Menu::default(app)?;
    let items = menu.items()?;
    let application = items
        .first()
        .and_then(|item| item.as_submenu())
        .ok_or(tauri::Error::WindowNotFound)?;
    application.remove_at(0)?;
    let about = MenuItem::with_id(app, "about", "About Ragtime", true, None::<&str>)?;
    let updates =
        MenuItem::with_id(app, "check-updates", "Check for Updates", true, None::<&str>)?;
    let settings = MenuItem::with_id(app, "settings", "Settings", true, Some("CmdOrCtrl+,"))?;
    application.insert_items(&[&about, &updates, &settings], 0)?;
    app.set_menu(menu)?;
    Ok(())
}

const TRAY_UNAVAILABLE: &str = "The system tray is unavailable";

fn closes_to_tray(state: &Shared) -> bool {
    // Without a tray icon a hidden window could never come back.
    cfg!(not(target_os = "linux")) && state.tray.load(Ordering::Acquire)
}

#[cfg(target_os = "linux")]
#[tauri::command]
fn desktop_tray(enabled: bool) -> Result<(), String> {
    if enabled {
        return Err(TRAY_UNAVAILABLE.into());
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
#[tauri::command]
fn desktop_tray(app: AppHandle, state: State<'_, Shared>, enabled: bool) -> Result<(), String> {
    use tauri::{
        menu::{Menu, MenuItem},
        tray::TrayIconBuilder,
    };
    const ERROR: &str = TRAY_UNAVAILABLE;
    if !enabled {
        if state.tray.load(Ordering::Acquire) {
            show_main(&app);
        }
        state.tray.store(false, Ordering::Release);
        app.remove_tray_by_id("ragtime");
        return Ok(());
    }
    if app.tray_by_id("ragtime").is_none() {
        let show = MenuItem::with_id(&app, "show", "Show Ragtime", true, None::<&str>)
            .map_err(|_| ERROR)?;
        let about = MenuItem::with_id(&app, "about", "About Ragtime", true, None::<&str>)
            .map_err(|_| ERROR)?;
        let updates =
            MenuItem::with_id(&app, "check-updates", "Check for Updates", true, None::<&str>)
                .map_err(|_| ERROR)?;
        let settings = MenuItem::with_id(&app, "settings", "Settings", true, None::<&str>)
            .map_err(|_| ERROR)?;
        let quit = MenuItem::with_id(&app, "quit", "Quit Ragtime", true, None::<&str>)
            .map_err(|_| ERROR)?;
        let menu =
            Menu::with_items(&app, &[&show, &about, &updates, &settings, &quit]).map_err(|_| ERROR)?;
        TrayIconBuilder::with_id("ragtime")
            .icon(app.default_window_icon().ok_or(ERROR)?.clone())
            .tooltip("Ragtime")
            .menu(&menu)
            .build(&app)
            .map_err(|_| ERROR)?;
    }
    state.tray.store(true, Ordering::Release);
    Ok(())
}

async fn stop_admission(state: &Shared, path: &str) -> Result<reqwest::StatusCode, String> {
    local_request(state, reqwest::Method::POST, path)
        .await?
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map(|result| result.status())
        .map_err(|_| UNAVAILABLE.into())
}

#[derive(Debug, PartialEq)]
enum ExitDecision {
    Proceed,
    KeepWorking,
    Busy,
}

async fn service_exited(state: &Shared) -> bool {
    let mut runtime = state.runtime.lock().await;
    match runtime.service.as_mut() {
        Some(service) => matches!(service.try_exit(), Ok(Some(_))),
        None => !runtime.stopping,
    }
}

async fn exit_decision(
    state: &Shared,
    quiesce: impl std::future::Future<Output = Result<reqwest::StatusCode, String>>,
    confirm: impl std::future::Future<Output = bool>,
    stop: impl std::future::Future<Output = Result<reqwest::StatusCode, String>>,
) -> ExitDecision {
    if service_exited(state).await {
        return ExitDecision::Proceed;
    }
    match quiesce.await {
        Ok(status) if status.is_success() => return ExitDecision::Proceed,
        Ok(reqwest::StatusCode::CONFLICT) => {
            if !confirm.await {
                return ExitDecision::KeepWorking;
            }
            if stop.await.is_ok_and(|status| status.is_success()) {
                return ExitDecision::Proceed;
            }
        }
        _ => (),
    }
    // A lost reply is not consent or exit proof. The original child handle
    // can still confirm that the service exited while handling the request.
    if service_exited(state).await {
        ExitDecision::Proceed
    } else {
        ExitDecision::Busy
    }
}

async fn may_exit(app: &AppHandle, state: &Shared) -> bool {
    use dialogs::{show, Buttons};
    if state.starting.load(Ordering::Acquire) {
        show(
            app,
            "Starting Ragtime",
            "Wait for local storage to finish opening before quitting.",
            Buttons::Notice,
        )
        .await;
        return false;
    }
    let decision = exit_decision(
        state,
        stop_admission(state, "/desktop/quiesce"),
        show(app, "Ragtime is still working",
            "Stopping interrupts active replies and scans. Interrupted work won’t run again automatically.",
            Buttons::Stop),
        stop_admission(state, "/desktop/stop"),
    ).await;
    match decision {
        ExitDecision::Proceed => return true,
        ExitDecision::KeepWorking => return false,
        ExitDecision::Busy => (),
    }
    show(app, "Ragtime is busy",
        "The local service could not confirm a safe stop. Wait for any data transfer to finish, then try again.",
        Buttons::Notice).await;
    false
}

fn request_exit(app: &AppHandle, restart: bool) {
    let state = app.state::<Shared>().inner().clone();
    if state.closing.load(Ordering::Acquire) || state.prompting.swap(true, Ordering::AcqRel) {
        return;
    }
    let handle = app.clone();
    tauri::async_runtime::spawn(async move {
        let Ok(operation) = state.operation.clone().try_lock_owned() else {
            dialogs::show(
                &handle,
                "Ragtime is busy",
                "Wait for startup or recovery to finish before quitting.",
                dialogs::Buttons::Notice,
            )
            .await;
            state.prompting.store(false, Ordering::Release);
            return;
        };
        if !may_exit(&handle, &state).await || state.closing.swap(true, Ordering::AcqRel) {
            state.prompting.store(false, Ordering::Release);
            return;
        }
        window::save(&handle);
        stop_for_exit(&state, operation, restart, move |restart| {
            if restart {
                handle.restart();
            }
            handle.exit(0);
        })
        .await;
    });
}

#[tauri::command]
fn desktop_restart(app: AppHandle) {
    request_exit(&app, true);
}

#[tauri::command]
fn desktop_close(window: tauri::WebviewWindow) -> Result<(), String> {
    window.close().map_err(|_| UNAVAILABLE.into())
}

#[cfg(test)]
fn build_desktop<R: tauri::Runtime>(builder: tauri::Builder<R>) -> tauri::Result<tauri::App<R>> {
    build_desktop_with_context(builder, desktop_context())
}

fn desktop_context<R: tauri::Runtime>() -> tauri::Context<R> {
    tauri::generate_context!()
}

fn build_desktop_with_context<R: tauri::Runtime>(
    builder: tauri::Builder<R>,
    context: tauri::Context<R>,
) -> tauri::Result<tauri::App<R>> {
    #[cfg(test)]
    let context = {
        // A test must never signal a running desktop instance or open its profile.
        let mut isolated = context;
        isolated
            .config_mut()
            .identifier
            .push_str(&format!(".test{}", std::process::id()));
        isolated
    };
    builder
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            show_main(app);
        }))
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(
            tauri_plugin_autostart::Builder::new()
                .arg("--ragtime-login")
                .build(),
        )
        .manage(Arc::new(Desktop::default()))
        .build(context)
}

#[test]
fn shipped_configuration_initializes_plugins_and_main_window() {
    let app = build_desktop(tauri::test::mock_builder())
        .expect("the shipped configuration must initialize every desktop plugin");
    assert!(
        app.config().app.windows.iter().all(|window| !window.create),
        "automatic WebViews would open storage before the profile check"
    );
    let config = &app.config().plugins.0["updater"];
    assert_eq!(config["pubkey"], "");
    assert_eq!(config["endpoints"], serde_json::json!([]));
    if option_env!("RAGTIME_UPDATE_PUBLIC_KEY").is_none() {
        assert_eq!(
            updates::verified_previous(&std::env::temp_dir()).unwrap_err(),
            "This build has no trusted update publisher"
        );
        assert!(update_policy::verify("", b"unsigned", "").is_err());
    }
    window::create(app.handle(), true).expect("the configured main window must be creatable");
    assert!(app.get_webview_window("main").is_some());
    tauri_plugin_single_instance::destroy(&app);
}

fn write_startup_log(base: &std::path::Path, message: &str) -> Option<PathBuf> {
    use std::io::Write;
    profiles::guard(base).ok()?;
    let logs = base.join("logs");
    profiles::private_dir(base).ok()?;
    profiles::private_dir(&logs).ok()?;
    let path = logs.join("last-shell-failure.txt");
    if let Ok(info) = path.symlink_metadata() {
        if profiles::linked(&info) || !info.is_file() {
            return None;
        }
        // Never truncate an existing file: a second hard link could refer outside this directory.
        std::fs::remove_file(&path).ok()?;
    }
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&path).ok()?;
    let bounded = message.floor_char_boundary(8192);
    file.write_all(&message.as_bytes()[..bounded]).ok()?;
    file.sync_all().ok()?;
    Some(path)
}

fn startup_message(base: Option<&std::path::Path>, stage: &str, error: &str) -> String {
    let mut message = format!("Ragtime could not {stage}: {error}");
    if let Some(path) = base.and_then(|dir| write_startup_log(dir, &message)) {
        message.push_str(&format!("\n\nLocal log: {}", path.display()));
    }
    message
}

#[cfg(target_os = "linux")]
fn retry_dialog(message: &str) -> bool {
    use gtk::prelude::*;
    let dialog = gtk::MessageDialog::new(
        None::<&gtk::Window>,
        gtk::DialogFlags::MODAL,
        gtk::MessageType::Error,
        gtk::ButtonsType::None,
        message,
    );
    dialog.set_title("Ragtime could not start");
    dialog.add_button("Quit", gtk::ResponseType::Cancel);
    dialog.add_button("Try again", gtk::ResponseType::Accept);
    dialog.set_default_response(gtk::ResponseType::Accept);
    let response = dialog.run();
    // close() queues a delete event that can outlive the nested dialog loop.
    // SAFETY: the dialog is local and never accessed again after destruction.
    unsafe { dialog.destroy() };
    response == gtk::ResponseType::Accept
}

#[cfg(target_os = "macos")]
fn retry_dialog(message: &str) -> bool {
    rfd::MessageDialog::new()
        .set_title("Ragtime could not start")
        .set_description(message)
        .set_level(rfd::MessageLevel::Error)
        .set_buttons(rfd::MessageButtons::OkCancelCustom(
            "Try again".into(),
            "Quit".into(),
        ))
        .show()
        == rfd::MessageDialogResult::Custom("Try again".into())
}

#[cfg(target_os = "linux")]
fn startup_dialog(message: &str) {
    use gtk::prelude::*;
    if !gtk::is_initialized_main_thread() {
        return;
    }
    let dialog = gtk::MessageDialog::new(
        None::<&gtk::Window>,
        gtk::DialogFlags::MODAL,
        gtk::MessageType::Error,
        gtk::ButtonsType::Close,
        message,
    );
    dialog.set_title("Ragtime could not start");
    dialog.run();
    dialog.close();
}

#[cfg(not(target_os = "linux"))]
fn startup_dialog(message: &str) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::StationsAndDesktops::{
            CloseDesktop, OpenInputDesktop, DESKTOP_READOBJECTS,
        };
        // Do not block in a modal dialog on a service or inaccessible desktop.
        let desktop = unsafe { OpenInputDesktop(0, 0, DESKTOP_READOBJECTS) };
        if desktop.is_null() {
            return;
        }
        unsafe { CloseDesktop(desktop) };
    }
    #[cfg(target_os = "macos")]
    if !std::process::Command::new("/bin/launchctl")
        .args(["print", &format!("gui/{}", unsafe { libc::getuid() })])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
    {
        return;
    }
    let message = message.to_owned();
    let show = move || {
        rfd::MessageDialog::new()
            .set_title("Ragtime could not start")
            .set_description(message)
            .set_level(rfd::MessageLevel::Error)
            .show();
    };
    #[cfg(windows)]
    {
        // OpenInputDesktop can succeed for a disconnected session. Never let
        // an invisible dialog keep a failing process alive indefinitely.
        let (done, received) = std::sync::mpsc::channel();
        if std::thread::Builder::new()
            .spawn(move || {
                show();
                let _ = done.send(());
            })
            .is_ok()
        {
            let _ = received.recv_timeout(std::time::Duration::from_secs(30));
        }
    }
    #[cfg(not(windows))]
    show();
}

static APP_IDENTIFIER: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn app_identifier() -> &'static str {
    APP_IDENTIFIER
        .get()
        .map(String::as_str)
        .unwrap_or("com.ragtime.desktop")
}

fn startup_log_base(local_data: Option<PathBuf>, identifier: &str) -> Option<PathBuf> {
    local_data.map(|dir| dir.join(identifier))
}

fn startup_failure(stage: &str, error: impl std::fmt::Display) -> ! {
    use std::io::Write;
    let base = startup_log_base(dirs::data_local_dir(), app_identifier());
    let message = startup_message(base.as_deref(), stage, &error.to_string());
    let _ = writeln!(std::io::stderr(), "{message}");
    startup_dialog(&message);
    std::process::exit(1)
}

#[cfg(test)]
mod startup_tests {
    use super::*;

    #[test]
    fn menu_actions_are_bounded_and_drained_in_order() {
        let state: Shared = Default::default();
        for _ in 0..70 {
            state.queue_menu_action("settings");
        }
        let pending = state.take_menu_actions();
        assert_eq!(pending.len(), 64);
        assert!(pending.iter().all(|action| action == "settings"));
        state.queue_menu_action("about");
        state.queue_menu_action("check-updates");
        assert_eq!(state.take_menu_actions(), vec!["about", "check-updates"]);
        assert!(state.take_menu_actions().is_empty());
    }

    #[test]
    fn closing_only_hides_the_window_where_a_tray_icon_can_bring_it_back() {
        let state: Shared = Default::default();
        assert!(!closes_to_tray(&state));
        state.tray.store(true, Ordering::Release);
        assert_eq!(closes_to_tray(&state), !cfg!(target_os = "linux"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_saved_tray_setting_is_refused_without_a_tray() {
        assert_eq!(desktop_tray(true), Err(TRAY_UNAVAILABLE.into()));
        assert_eq!(desktop_tray(false), Ok(()));
    }

    #[test]
    fn startup_failure_is_private_bounded_and_replaces_previous_error() {
        let dir = std::env::temp_dir().join(format!("rt-log-{:032x}", rand::random::<u128>()));
        let file = write_startup_log(&dir, "first failure").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "first failure");
        let next = "second failure: ".to_owned() + &"é".repeat(5000);
        assert_eq!(write_startup_log(&dir, &next).unwrap(), file);
        let saved = std::fs::read_to_string(&file).unwrap();
        assert!(saved.starts_with("second failure: ") && saved.len() <= 8192);
        assert!(!saved.contains("first failure"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for path in [file.as_path(), file.parent().unwrap()] {
                assert_eq!(
                    std::fs::metadata(path).unwrap().permissions().mode() & 0o077,
                    0
                );
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn startup_failure_survives_an_unwritable_log_location() {
        let file = std::env::temp_dir().join(format!("rt-blocked-{:032x}", rand::random::<u128>()));
        std::fs::write(&file, "keep").unwrap();
        let message = startup_message(Some(&file), "open the main window", "no display");
        assert!(message.contains("open the main window") && message.contains("no display"));
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "keep");
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn production_and_dev_startup_logs_are_distinct_siblings() {
        let local = PathBuf::from("/tmp/local");
        let production = startup_log_base(Some(local.clone()), "com.ragtime.desktop");
        let dev = startup_log_base(Some(local.clone()), "com.ragtime.desktop.dev");
        assert_eq!(production, Some(local.join("com.ragtime.desktop")));
        assert_eq!(dev, Some(local.join("com.ragtime.desktop.dev")));
        assert_ne!(production, dev);
        assert_eq!(startup_log_base(None, "com.ragtime.desktop"), None);
        assert_eq!(app_identifier(), "com.ragtime.desktop");
    }
}

fn main() {
    let context = desktop_context();
    let _ = APP_IDENTIFIER.set(context.config().identifier.clone());
    // The pinned Tao backend expects GTK initialization to succeed and otherwise panics.
    #[cfg(target_os = "linux")]
    gtk::init().unwrap_or_else(|error| startup_failure("connect to the graphical display", error));
    let builder = tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            desktop_status,
            window::desktop_open_link,
            window::desktop_enable_window_chrome,
            desktop_close,
            recovery::desktop_ui_ready,
            recovery::desktop_start_failed,
            recovery::desktop_install_previous,
            recovery::desktop_switch_profile,
            recovery::desktop_open_folder,
            desktop_retry,
            desktop_zoom,
            desktop_tray,
            desktop_take_menu_actions,
            startup::desktop_startup_status,
            startup::desktop_set_startup,
            desktop_restart,
            desktop_pick_folder,
            desktop_pick_folder_draft,
            desktop_pick_document,
            desktop_data_transfer,
            updates::desktop_check_update,
            updates::desktop_install_update,
            company::desktop_connect_company,
            company::desktop_cancel_company_connect,
            desktop_save_artifact,
            desktop_request,
            desktop_cancel
        ])
        .on_menu_event(|app, event| desktop_menu_action(app, event.id().as_ref()))
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                if closes_to_tray(window.state::<Shared>().inner()) {
                    window::save(window.app_handle());
                    let _ = window.hide();
                } else {
                    request_exit(window.app_handle(), false);
                }
            }
        })
        .setup(move |app| {
            #[cfg(target_os = "macos")]
            install_app_menu(app.handle())?;
            // On Linux Tauri creates persistent WebKit storage during window
            // construction. Only the native dialog may run before admission.
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            while let Err(message) = data_base(app.handle()) {
                if !retry_dialog(&message) {
                    app.handle().exit(1);
                    return Ok(());
                }
            }
            #[cfg(not(target_os = "linux"))]
            let hidden = startup::should_start_hidden(app.handle())
                && desktop_tray(app.handle().clone(), app.state::<Shared>(), true).is_ok();
            #[cfg(target_os = "linux")]
            let hidden = false;
            window::create(app.handle(), !hidden)
                .unwrap_or_else(|error| startup_failure("open the main window", error));
            if hidden && app.state::<Shared>().has_menu_actions() {
                show_main(app.handle());
            }
            tauri::async_runtime::spawn(launch(
                app.handle().clone(),
                app.state::<Shared>().inner().clone(),
            ));
            Ok(())
        });
    let app = build_desktop_with_context(builder, context)
        .unwrap_or_else(|error| startup_failure("initialize the desktop application", error));
    #[cfg(target_os = "macos")]
    mac_quit::install()
        .unwrap_or_else(|error| startup_failure("coordinate application quit", error));
    app.run(|app, event| {
        if let tauri::RunEvent::ExitRequested {
            api, code: None, ..
        } = event
        {
            api.prevent_exit();
            request_exit(app, false);
        }
    });
}
