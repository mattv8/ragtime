#![cfg(windows)]

use std::{
    mem::size_of,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr::{null, null_mut},
};
use windows_sys::Win32::{
    Security::{GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY},
    System::{
        JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_BREAKAWAY_OK, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        },
        Threading::{GetCurrentProcess, OpenProcessToken},
    },
};

const TOKEN_ERROR: &str = "Cannot verify desktop process privileges";
const JOB_ERROR: &str = "Cannot isolate desktop service";

pub fn ensure_not_elevated() -> Result<(), String> {
    let mut raw = null_mut();
    // SAFETY: the process pseudo-handle is borrowed; success returns a new token handle.
    let token = unsafe {
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) == 0 || raw.is_null() {
            return Err(TOKEN_ERROR.into());
        }
        OwnedHandle::from_raw_handle(raw)
    };
    let mut elevation = TOKEN_ELEVATION::default();
    let size = size_of::<TOKEN_ELEVATION>() as u32;
    let mut returned = 0;
    // SAFETY: the output buffer matches TokenElevation and the token stays open.
    let ok = unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenElevation,
            (&raw mut elevation).cast(),
            size,
            &mut returned,
        )
    };
    if ok == 0 || returned != size {
        return Err(TOKEN_ERROR.into());
    }
    if elevation.TokenIsElevated != 0 {
        return Err("Run Ragtime without administrator privileges".into());
    }
    Ok(())
}

pub struct ProcessJob {
    _handle: OwnedHandle,
}

impl ProcessJob {
    pub fn attach(child: &tokio::process::Child) -> Result<Self, String> {
        let process = child.raw_handle().ok_or(JOB_ERROR)?;
        // SAFETY: null attributes and name create a fresh, non-inheritable job.
        // Its only handle transfers to OwnedHandle, including on later errors.
        let job = unsafe {
            let raw = CreateJobObjectW(null(), null());
            if raw.is_null() {
                return Err(JOB_ERROR.into());
            }
            OwnedHandle::from_raw_handle(raw)
        };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        // Only the independently supervised CAD host asks for explicit breakaway.
        // A silent breakaway would also strand the database on a wrapper crash.
        limits.BasicLimitInformation.LimitFlags =
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
        // SAFETY: both handles remain live and the buffer matches the job info class.
        unsafe {
            if SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            ) == 0
                || AssignProcessToJobObject(job.as_raw_handle(), process) == 0
            {
                return Err(JOB_ERROR.into());
            }
        }
        Ok(Self { _handle: job })
    }
}

#[cfg(test)]
mod tests {
    use super::ProcessJob;
    use std::{process::Stdio, time::Duration};
    use tokio::{
        io::{AsyncBufReadExt, BufReader},
        process::Command,
        time::timeout,
    };

    #[test]
    #[ignore = "only run as a child of the job lifecycle test"]
    fn waiting_child() {
        println!("job-child-ready");
        std::thread::sleep(Duration::from_secs(30));
    }

    #[tokio::test]
    async fn owned_cad_host_can_explicitly_leave_while_ordinary_children_remain_contained() {
        let mut parent = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--nocapture",
                "--exact",
                "process_job::tests::breakaway_parent",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let job = ProcessJob::attach(&parent).unwrap();
        drop(parent.stdin.take());
        let mut lines = BufReader::new(parent.stdout.take().unwrap()).lines();
        timeout(Duration::from_secs(8), async {
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.ends_with("job-child-ready") {
                    drop(job);
                    while let Some(result) = lines.next_line().await.unwrap() {
                        if result.ends_with("cad-child-survived") {
                            return;
                        }
                    }
                    break;
                }
            }
            panic!("explicitly separated child did not survive job closure");
        })
        .await
        .unwrap();
        parent.wait().await.unwrap();
    }

    #[test]
    #[ignore = "only run as a child of the job lifecycle test"]
    fn breakaway_parent() {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::Threading::CREATE_BREAKAWAY_FROM_JOB;
        std::io::stdin().read_line(&mut String::new()).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--nocapture",
                "--exact",
                "process_job::tests::cad_child",
            ])
            .creation_flags(CREATE_BREAKAWAY_FROM_JOB)
            .spawn()
            .unwrap();
        child.wait().unwrap();
    }

    #[test]
    #[ignore = "only run as a child of the job lifecycle test"]
    fn cad_child() {
        println!("job-child-ready");
        std::thread::sleep(Duration::from_millis(400));
        println!("cad-child-survived");
    }

    #[tokio::test]
    async fn closing_job_terminates_its_running_child() {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--nocapture",
                "--exact",
                "process_job::tests::waiting_child",
            ])
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let job = ProcessJob::attach(&child).unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        timeout(Duration::from_secs(5), async {
            while let Some(line) = lines.next_line().await.unwrap() {
                if line.ends_with("job-child-ready") {
                    return;
                }
            }
            panic!("test helper exited before signaling readiness");
        })
        .await
        .unwrap();
        assert!(child.try_wait().unwrap().is_none());
        drop(job);
        timeout(Duration::from_secs(5), child.wait())
            .await
            .expect("child survived job close")
            .unwrap();
    }
}
