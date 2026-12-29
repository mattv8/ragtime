#[cfg(windows)]
use crate::process_job::{ensure_not_elevated, ProcessJob};
use crate::secrets::DesktopSecrets;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use rand::{rngs::OsRng, RngCore};
use reqwest::{Client, Method, RequestBuilder, Url};
use serde::{Deserialize, Serialize};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::{
    fs,
    io::Write,
    num::NonZeroU16,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, Command},
    time::{timeout, timeout_at, Instant},
};

const START_ERROR: &str = "Desktop service failed to start";
const START_TIMED_OUT: &str = "Desktop service did not respond in time.";
const TLS_ERROR: &str = "Cannot secure desktop connection";
const STOP_ERROR: &str = "Desktop service did not shut down cleanly";
const START_TIMEOUT: Duration = Duration::from_secs(120);
const STORAGE_TIMEOUT: Duration = Duration::from_secs(60 * 60);
// Allow the service's 60-second shutdown budget plus five seconds of headroom.
const STOP_TIMEOUT: Duration = Duration::from_secs(65);
const FORCE_REAP_TIMEOUT: Duration = Duration::from_secs(45);

#[derive(Debug, PartialEq)]
pub enum ShutdownFailure {
    Reaped,
    Unconfirmed,
}

pub struct DesktopService {
    child: Child,
    #[cfg(windows)]
    _job: ProcessJob,
    client: Client,
    port: u16,
    token: String,
}

#[derive(Serialize)]
struct Launch<'a> {
    version: u8,
    profile_root: &'a Path,
    payload_root: &'a Path,
    launch_token: &'a str,
    encryption_key: String,
    database_secret: String,
    tls_cert: &'a Path,
    tls_key: &'a Path,
}

impl DesktopService {
    #[cfg(all(test, unix))]
    pub(crate) fn fixture(child: Child) -> Self {
        Self {
            child,
            client: Client::new(),
            port: 0,
            token: String::new(),
        }
    }
    pub async fn start_with_progress(
        root: &Path,
        payload: &Path,
        secrets: DesktopSecrets,
        progress: impl Fn(&'static str) + Send + Sync,
    ) -> Result<Self, String> {
        if !root.is_absolute() || !payload.is_absolute() {
            return Err(START_ERROR.into());
        }
        #[cfg(windows)]
        ensure_not_elevated()?;
        let tls = LaunchTls::create(root)?;
        let token = random_id()?;
        let mut frame = serde_json::to_vec(&Launch {
            version: 1,
            profile_root: root,
            payload_root: payload,
            launch_token: &token,
            encryption_key: secrets.encryption_key,
            database_secret: secrets.database_secret,
            tls_cert: &tls.cert,
            tls_key: &tls.key,
        })
        .map_err(|_| START_ERROR)?;
        frame.push(b'\n');
        if frame.len() > 16_384 {
            return Err(START_ERROR.into());
        }

        let python = if cfg!(windows) {
            "python/python.exe"
        } else {
            "python/bin/python3"
        };
        let mut command = Command::new(payload.join(python));
        command.env_clear();
        command.env("RAGTIME_DESKTOP_VERSION", env!("CARGO_PKG_VERSION"));
        #[cfg(unix)]
        command.process_group(0);
        #[cfg(windows)]
        if let Some(system_root) = std::env::var_os("SystemRoot") {
            command.env("SystemRoot", system_root);
        }
        let child = command
            .args(["-I", "-B", "-u", "-m", "ragtime.desktop"])
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| START_ERROR)?;
        // Keep Python blocked on the launch frame until its descendants are contained.
        #[cfg(windows)]
        let job = match ProcessJob::attach(&child) {
            Ok(job) => job,
            Err(error) => {
                let mut child = child;
                if terminate(&mut child).await.is_err() {
                    progress("settling");
                    reconcile(&mut child).await;
                }
                return Err(error);
            }
        };
        let mut service = Self {
            child,
            #[cfg(windows)]
            _job: job,
            client: tls.client.clone(),
            port: 0,
            token,
        };
        let mut startup = Startup::new();
        if let Err(error) = service.handshake(&frame, &mut startup, &progress).await {
            // EOF lets storage settle before either platform tears down the tree.
            drop(service.child.stdin.take());
            if !matches!(
                timeout(startup.stop_grace(), wait_for_exit(&mut service.child)).await,
                Ok(Ok(_))
            ) && terminate(&mut service.child).await.is_err()
            {
                progress("settling");
                service.reconcile().await;
            }
            return Err(error);
        }
        // Python has loaded its TLS identity. Delete the files before publishing readiness.
        drop(tls);
        Ok(service)
    }

    async fn handshake(
        &mut self,
        frame: &[u8],
        startup: &mut Startup,
        progress: impl Fn(&'static str),
    ) -> Result<(), String> {
        let stdin = self.child.stdin.as_mut().ok_or(START_ERROR)?;
        timeout_at(startup.deadline, stdin.write_all(frame))
            .await
            .map_err(|_| START_TIMED_OUT)?
            .map_err(|_| START_ERROR)?;
        let stdout = self.child.stdout.as_mut().ok_or(START_ERROR)?;
        self.port = ready_port(BufReader::new(stdout), startup, progress).await?;
        let health = self
            .request(Method::GET, "/health")?
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|_| START_ERROR)?;
        if health.status() != reqwest::StatusCode::OK || !self.alive() {
            return Err(START_ERROR.into());
        }
        Ok(())
    }

    pub fn request(&self, method: Method, path: &str) -> Result<RequestBuilder, String> {
        let url = local_url(self.port, path)?;
        Ok(self
            .client
            .request(method, url)
            .header(reqwest::header::HOST, format!("127.0.0.1:{}", self.port))
            .bearer_auth(&self.token))
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.try_exit(), Ok(None))
    }

    pub fn try_exit(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        #[cfg(unix)]
        if !clean_group(&self.child, false)? {
            return Ok(None);
        }
        self.child.try_wait()
    }

    pub async fn reconcile(&mut self) {
        reconcile(&mut self.child).await;
    }

    pub async fn shutdown(&mut self) -> Result<(), ShutdownFailure> {
        let graceful = async {
            if let Some(mut stdin) = self.child.stdin.take() {
                // EOF also signals shutdown if the control write fails.
                let _ = stdin.write_all(b"{\"operation\":\"shutdown\"}\n").await;
            }
            wait_for_exit(&mut self.child).await
        };
        match timeout(STOP_TIMEOUT, graceful).await {
            Ok(Ok(status)) if status.success() => Ok(()),
            Ok(Ok(_)) => Err(ShutdownFailure::Reaped),
            Ok(Err(_)) => Err(ShutdownFailure::Unconfirmed),
            Err(_) => match terminate(&mut self.child).await {
                Ok(()) => Err(ShutdownFailure::Reaped),
                Err(_) => Err(ShutdownFailure::Unconfirmed),
            },
        }
    }
}

#[cfg(unix)]
fn clean_group(child: &Child, force: bool) -> std::io::Result<bool> {
    let Some(pid) = child.id().filter(|&pid| pid > 1) else {
        return Ok(true);
    };
    // process_group(0) made this child its own group leader. WNOWAIT verifies
    // parentage and keeps its PID reserved until after the group signal.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    loop {
        let flags = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
        if unsafe { libc::waitid(libc::P_PID, pid, &mut info, flags) } == 0 {
            break;
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    if !force && unsafe { info.si_pid() } != pid as libc::pid_t {
        return Ok(false);
    }
    if unsafe { libc::killpg(pid as libc::pid_t, libc::SIGKILL) } != 0 {
        let error = std::io::Error::last_os_error();
        #[cfg(target_os = "macos")]
        if error.raw_os_error() == Some(libc::EPERM)
            && unsafe { info.si_pid() } == pid as libc::pid_t
            && only_group_leader_remains(pid as libc::pid_t)
        {
            return Ok(true);
        }
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Err(error);
        }
    }
    Ok(true)
}

// Darwin returns EPERM when the only group member is the unreaped leader.
// Require a positive match; a failed query or any other member is not safe.
#[cfg(target_os = "macos")]
fn only_group_leader_remains(pid: libc::pid_t) -> bool {
    let mut members = [0 as libc::pid_t; 2];
    let count = unsafe {
        libc::proc_listpgrppids(
            pid,
            members.as_mut_ptr().cast(),
            std::mem::size_of_val(&members) as libc::c_int,
        )
    };
    count == 1 && members[0] == pid
}

async fn wait_for_exit(child: &mut Child) -> std::io::Result<std::process::ExitStatus> {
    #[cfg(unix)]
    while !clean_group(child, false)? {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    child.wait().await
}

async fn terminate(child: &mut Child) -> Result<(), String> {
    drop(child.stdin.take());
    #[cfg(unix)]
    clean_group(child, true).map_err(|_| STOP_ERROR)?;
    #[cfg(windows)]
    let _ = child.start_kill();
    timeout(FORCE_REAP_TIMEOUT, child.wait())
        .await
        .map_err(|_| STOP_ERROR)?
        .map_err(|_| STOP_ERROR)?;
    Ok(())
}

async fn reconcile(child: &mut Child) {
    // Wait errors and elapsed deadlines are not evidence of exit. Never issue
    // another forced signal or look up a replacement process by numeric PID.
    while !matches!(
        timeout(Duration::from_secs(1), wait_for_exit(child)).await,
        Ok(Ok(_))
    ) {
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

fn local_url(port: u16, path: &str) -> Result<Url, String> {
    const INVALID: &str = "Invalid desktop path";
    if !path.starts_with('/')
        || path.starts_with("//")
        || path.contains(['\\', '#'])
        || path.chars().any(char::is_control)
    {
        return Err(INVALID.into());
    }
    // Never resolve renderer input as a URL reference, even after validation.
    let url = Url::parse(&format!("https://127.0.0.1:{port}{path}")).map_err(|_| INVALID)?;
    if url.path() != path.split('?').next().unwrap_or_default() {
        return Err(INVALID.into());
    }
    Ok(url)
}

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "lowercase", deny_unknown_fields)]
enum Event {
    Progress { step: String },
    Ready { port: NonZeroU16 },
    Error { code: String },
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Phase {
    Initial,
    Storage,
    Service,
}

struct Startup {
    phase: Phase,
    deadline: Instant,
}

impl Startup {
    fn new() -> Self {
        Self {
            phase: Phase::Initial,
            deadline: Instant::now() + START_TIMEOUT,
        }
    }

    fn advance(&mut self, phase: Phase) {
        // Repeated or out-of-order progress must not extend a deadline.
        if phase > self.phase {
            self.deadline = Instant::now()
                + if phase == Phase::Storage {
                    STORAGE_TIMEOUT
                } else {
                    START_TIMEOUT
                };
            self.phase = phase;
        }
    }

    fn stop_grace(&self) -> Duration {
        if self.phase == Phase::Storage {
            STORAGE_TIMEOUT
        } else {
            STOP_TIMEOUT
        }
    }
}

fn launch_error(code: &str, phase: &Phase) -> &'static str {
    match (code, phase) {
        ("current_copy_unknown", Phase::Storage) => concat!(
            "Ragtime found your saved data but can't tell which copy is current. Nothing was deleted. ",
            "Put the missing upgrade.json file back and select Try again, or restore a Ragtime backup into an empty profile."
        ),
        ("service", _) => "The local service could not start.",
        ("upgrade_rolled_back", _) => "The upgrade failed and was rolled back.",
        ("key", _) => "Could not unlock the local encryption key.",
        ("activation_failed", _) => "Could not activate the local profile.",
        ("storage", _) | (_, Phase::Storage) => "Could not open local storage.",
        _ => START_ERROR,
    }
}

async fn ready_port(
    mut reader: impl AsyncBufRead + Unpin,
    startup: &mut Startup,
    progress: impl Fn(&'static str),
) -> Result<u16, String> {
    let mut line = Vec::new();
    loop {
        let timed_out = match startup.phase {
            Phase::Storage => "Preparing local storage timed out.",
            _ => START_TIMED_OUT,
        };
        if Instant::now() >= startup.deadline {
            return Err(timed_out.into());
        }
        line.clear();
        let mut bounded = (&mut reader).take(4096);
        timeout_at(startup.deadline, bounded.read_until(b'\n', &mut line))
            .await
            .map_err(|_| timed_out)?
            .map_err(|_| START_ERROR)?;
        if line.is_empty() {
            return Err("The local service closed before it was ready.".into());
        }
        if !line.ends_with(b"\n") {
            return Err(START_ERROR.into());
        }
        match serde_json::from_slice(&line) {
            Ok(Event::Progress { step }) => {
                let step = ["storage", "upgrade", "first", "ordinary", "service"]
                    .into_iter()
                    .find(|&known| step == known)
                    .ok_or(START_ERROR)?;
                startup.advance(if step == "service" {
                    Phase::Service
                } else {
                    Phase::Storage
                });
                progress(step);
            }
            Ok(Event::Ready { port }) => {
                startup.advance(Phase::Service);
                return Ok(port.get());
            }
            Ok(Event::Error { code }) => return Err(launch_error(&code, &startup.phase).into()),
            _ => return Err(START_ERROR.into()),
        }
    }
}

fn random_id() -> Result<String, String> {
    let mut bytes = [0; 32];
    OsRng.try_fill_bytes(&mut bytes).map_err(|_| TLS_ERROR)?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

struct LaunchTls {
    cert: PathBuf,
    key: PathBuf,
    client: Client,
}

impl LaunchTls {
    fn create(root: &Path) -> Result<Self, String> {
        let identity =
            rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).map_err(|_| TLS_ERROR)?;
        let pin = reqwest::Certificate::from_der(identity.cert.der()).map_err(|_| TLS_ERROR)?;
        let client = Client::builder()
            .tls_backend_rustls()
            .tls_certs_only([pin])
            .https_only(true)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| TLS_ERROR)?;

        let launch = root.join("launch");
        let dirs = &mut fs::DirBuilder::new();
        #[cfg(unix)]
        dirs.mode(0o700);
        if let Err(error) = dirs.create(&launch) {
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(TLS_ERROR.into());
            }
            let metadata = launch.symlink_metadata().map_err(|_| TLS_ERROR)?;
            if !metadata.is_dir() {
                return Err(TLS_ERROR.into());
            }
            #[cfg(unix)]
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(TLS_ERROR.into());
            }
        }
        let dir = launch.join(random_id()?);
        dirs.create(&dir).map_err(|_| TLS_ERROR)?;
        let tls = Self {
            cert: dir.join("cert.pem"),
            key: dir.join("key.pem"),
            client,
        };
        write_private(&tls.cert, identity.cert.pem())?;
        write_private(&tls.key, identity.key_pair.serialize_pem())?;
        Ok(tls)
    }
}

fn write_private(path: &Path, pem: String) -> Result<(), String> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    options
        .open(path)
        .and_then(|mut file| file.write_all(pem.as_bytes()))
        .map_err(|_| TLS_ERROR.into())
}

impl Drop for LaunchTls {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.key);
        let _ = fs::remove_file(&self.cert);
        if let Some(dir) = self.key.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;
    use tokio_rustls::{rustls::ServerConfig, TlsAcceptor};

    #[cfg(unix)]
    #[tokio::test]
    async fn lone_group_leader_is_reaped_with_its_original_exit_status() {
        for code in [0, 7] {
            let mut child = Command::new("/bin/sh")
                .env_clear()
                .process_group(0)
                .args(["-c", &format!("exit {code}")])
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let status = timeout(Duration::from_secs(2), wait_for_exit(&mut child))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(status.code(), Some(code));
            assert!(child.id().is_none());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unexpected_exit_and_forced_stop_close_descendant_pipe() {
        for force in [false, true] {
            let mut child = Command::new("/bin/sh")
                .env_clear()
                .process_group(0)
                .args(["-c", "/bin/sleep 4 & echo ready; read line; exit 1"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
            let mut service = DesktopService {
                child,
                client: Client::new(),
                port: 0,
                token: String::new(),
            };
            timeout(Duration::from_secs(2), async {
                assert_eq!(lines.next_line().await.unwrap().as_deref(), Some("ready"));
                assert!(service.alive());
                if force {
                    terminate(&mut service.child).await.unwrap();
                } else {
                    drop(service.child.stdin.take());
                    while service.alive() {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                }
                assert!(!service.alive());
                assert!(lines.next_line().await.unwrap().is_none());
            })
            .await
            .expect("descendant held the pipe open");
        }
    }

    fn launch_acceptor(tls: &LaunchTls) -> TlsAcceptor {
        let certs = rustls_pemfile::certs(&mut fs::read(&tls.cert).unwrap().as_slice())
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let key = rustls_pemfile::private_key(&mut fs::read(&tls.key).unwrap().as_slice())
            .unwrap()
            .unwrap();
        let provider = tokio_rustls::rustls::crypto::aws_lc_rs::default_provider();
        let config = ServerConfig::builder_with_provider(provider.into())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .unwrap();
        TlsAcceptor::from(std::sync::Arc::new(config))
    }

    #[tokio::test]
    async fn launch_client_rejects_sibling_certificate_and_returns_redirect_unfollowed() {
        let root = std::env::temp_dir().join(format!("ragtime-test-{}", rand::random::<u64>()));
        fs::create_dir(&root).unwrap();
        let launch = LaunchTls::create(&root).unwrap();
        let sibling = LaunchTls::create(&root).unwrap();
        let wrong = launch_acceptor(&sibling);
        let pinned = launch_acceptor(&launch);
        let client = launch.client.clone();
        drop(sibling);
        drop(launch);
        fs::remove_dir(root.join("launch")).unwrap();
        fs::remove_dir(root).unwrap();

        timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = local_url(listener.local_addr().unwrap().port(), "/health").unwrap();
            let server = async {
                let (socket, _) = listener.accept().await.unwrap();
                assert!(wrong.accept(socket).await.is_err());
                let (socket, _) = listener.accept().await.unwrap();
                let mut stream = pinned.accept(socket).await.unwrap();
                let mut headers = BufReader::new(&mut stream).lines();
                while !headers.next_line().await.unwrap().unwrap().is_empty() {}
                stream
                    .write_all(b"HTTP/1.1 302 Found\r\nLocation: https://127.0.0.1:0/redirect\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                stream.shutdown().await.unwrap();
            };
            let requests = async {
                let error = client.get(url.clone()).send().await.unwrap_err();
                assert!(error.is_connect(), "{error:?}");
                let response = client.get(url).send().await.unwrap();
                assert_eq!(response.status(), reqwest::StatusCode::FOUND);
            };
            tokio::join!(server, requests);
        })
        .await
        .expect("loopback TLS test timed out");
    }

    #[test]
    fn only_local_paths_keep_the_authenticated_origin() {
        assert_eq!(
            local_url(3456, "/items?q=a%20b").unwrap().as_str(),
            "https://127.0.0.1:3456/items?q=a%20b"
        );
        for path in [
            "",
            "items",
            "https://example.org/",
            "//example.org",
            "/\\example.org",
            "/a#b",
            "/a\nb",
            "/a/../b",
            "/%2e%2e/b",
        ] {
            assert!(local_url(3456, path).is_err(), "{path:?}");
        }
    }

    async fn read_launch(input: &[u8]) -> Result<u16, String> {
        ready_port(input, &mut Startup::new(), |_| {}).await
    }

    #[tokio::test]
    async fn launch_errors_use_only_fixed_diagnostics() {
        for (code, hint) in [
            ("storage", "storage"),
            ("service", "service"),
            ("upgrade_rolled_back", "rolled back"),
            ("key", "key"),
            ("activation_failed", "activate"),
        ] {
            let frame = format!("{{\"event\":\"error\",\"code\":\"{code}\"}}\n");
            let message = read_launch(frame.as_bytes()).await.unwrap_err();
            assert_ne!(message, START_ERROR);
            assert!(message.contains(hint), "{message}");
        }
    }

    #[tokio::test]
    async fn missing_current_copy_reports_recovery_without_echoing_unknown_codes() {
        for (code, expected) in [
            (
                "current_copy_unknown",
                "Ragtime found your saved data but can't tell which copy is current. Nothing was deleted. Put the missing upgrade.json file back and select Try again, or restore a Ragtime backup into an empty profile.",
            ),
            ("private-unrecognized-code", "Could not open local storage."),
        ] {
            let frames = format!(
                "{{\"event\":\"progress\",\"step\":\"storage\"}}\n{{\"event\":\"error\",\"code\":\"{code}\"}}\n"
            );
            let mut startup = Startup::new();
            let error = ready_port(frames.as_bytes(), &mut startup, |_| {}).await.unwrap_err();
            assert_eq!(error, expected);
            assert!(startup.phase == Phase::Storage);
        }
    }

    #[tokio::test]
    async fn missing_copy_code_outside_storage_never_suggests_journal_repair() {
        for prefix in [
            "",
            "{\"event\":\"progress\",\"step\":\"storage\"}\n{\"event\":\"progress\",\"step\":\"service\"}\n",
        ] {
            let frames = format!("{prefix}{{\"event\":\"error\",\"code\":\"current_copy_unknown\"}}\n");
            assert_eq!(read_launch(frames.as_bytes()).await.unwrap_err(), START_ERROR);
        }
    }

    #[tokio::test]
    async fn launch_accepts_each_storage_mode() {
        for mode in ["first", "upgrade", "ordinary"] {
            let frames = format!(
                "{{\"event\":\"progress\",\"step\":\"{mode}\"}}\n{{\"event\":\"ready\",\"port\":3456}}\n"
            );
            let seen = std::sync::Mutex::new(Vec::new());
            let port = ready_port(frames.as_bytes(), &mut Startup::new(), |step| {
                seen.lock().unwrap().push(step)
            })
            .await
            .unwrap();
            assert_eq!(port, 3456);
            assert_eq!(seen.into_inner().unwrap(), [mode]);
        }
    }

    #[tokio::test]
    async fn progress_then_ready_returns_the_bound_port() {
        let stream = b"{\"event\":\"progress\",\"step\":\"storage\"}\n{\"event\":\"progress\",\"step\":\"service\"}\n{\"event\":\"ready\",\"port\":3456}\n";
        let seen = std::sync::Mutex::new(Vec::new());
        let port = ready_port(&stream[..], &mut Startup::new(), |step| {
            seen.lock().unwrap().push(step)
        })
        .await
        .unwrap();
        assert_eq!(port, 3456);
        assert_eq!(seen.into_inner().unwrap(), ["storage", "service"]);
    }

    #[tokio::test]
    async fn storage_eof_preserves_migration_grace_and_progress_cannot_renew_deadlines() {
        let mut startup = Startup::new();
        let initial = startup.deadline;
        let storage = b"{\"event\":\"progress\",\"step\":\"storage\"}\n";
        let error = ready_port(&storage[..], &mut startup, |_| {})
            .await
            .unwrap_err();
        assert!(error.contains("closed"));
        assert!(startup.deadline > initial);
        assert!(startup.stop_grace() >= Duration::from_secs(1800));
        let migration = startup.deadline;
        startup.advance(Phase::Storage);
        assert_eq!(startup.deadline, migration);
        startup.advance(Phase::Service);
        let service = startup.deadline;
        assert!(service < migration);
        assert_eq!(startup.stop_grace(), STOP_TIMEOUT);
        startup.advance(Phase::Storage);
        startup.advance(Phase::Service);
        assert_eq!(startup.deadline, service);
        startup.deadline = Instant::now();
        let (reader, _writer) = tokio::io::duplex(32);
        let error = ready_port(BufReader::new(reader), &mut startup, |_| {})
            .await
            .unwrap_err();
        assert!(error.contains("in time"));
    }

    #[tokio::test]
    async fn invalid_events_are_terminal_and_never_echo_child_output() {
        let ready = r#"{"event":"ready","port":3456}"#;
        assert!(read_launch(&b""[..]).await.is_err());
        assert!(read_launch(ready.as_bytes()).await.is_err());
        for line in [
            "invalid",
            r#"{"event":"ready","port":0}"#,
            r#"{"event":"ready","port":65536}"#,
            r#"{"event":"error","code":"private"}"#,
            r#"{"event":"progress","step":"other"}"#,
            &format!("{}{ready}", " ".repeat(8192)),
        ] {
            let input = format!("{line}\n{ready}\n");
            assert!(!read_launch(input.as_bytes())
                .await
                .unwrap_err()
                .contains("private"));
        }
    }

    #[test]
    fn tls_material_is_private_fresh_and_scoped_to_one_launch() {
        let root = std::env::temp_dir().join(format!("ragtime-test-{}", rand::random::<u64>()));
        fs::create_dir(&root).unwrap();
        let first = LaunchTls::create(&root).unwrap();
        let second = LaunchTls::create(&root).unwrap();
        assert_ne!(
            fs::read(&first.cert).unwrap(),
            fs::read(&second.cert).unwrap()
        );
        assert_ne!(
            fs::read(&first.key).unwrap(),
            fs::read(&second.key).unwrap()
        );
        let paths = [first.cert.clone(), first.key.clone()];
        for path in &paths {
            assert!(path.starts_with(root.join("launch")));
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                for entry in [path.as_path(), path.parent().unwrap()] {
                    assert_eq!(fs::metadata(entry).unwrap().permissions().mode() & 0o077, 0);
                }
            }
        }
        drop(first);
        assert!(paths.iter().all(|path| !path.exists()));
        assert!(second.key.exists());
        drop(second);
        fs::remove_dir(root.join("launch")).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
