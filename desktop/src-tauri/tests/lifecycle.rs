// This opt-in native test uses a disposable root and random credentials. It
// exercises the same private child path as the shell without touching a keyring.
#[cfg(windows)]
#[path = "../src/process_job.rs"]
mod process_job;
#[path = "../src/secrets.rs"]
mod secrets;
#[path = "../src/supervisor.rs"]
mod supervisor;

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use rand::{rngs::OsRng, RngCore};
use std::path::PathBuf;

fn random_key() -> String {
    let mut value = [0; 32];
    OsRng.fill_bytes(&mut value);
    URL_SAFE_NO_PAD.encode(value)
}

#[tokio::test]
#[ignore = "requires the packaged native payload and disposable app-data root"]
async fn private_lifecycle() {
    let payload = PathBuf::from(std::env::var_os("RAGTIME_DESKTOP_TEST_PAYLOAD").unwrap());
    let parent = PathBuf::from(std::env::var_os("RAGTIME_DESKTOP_TEST_SCRATCH").unwrap());
    let root = parent.join(format!("Ragtime test Å {}", random_key()));
    std::fs::create_dir(&root).unwrap();
    let encryption_key = random_key();
    let database_secret = random_key();
    let mut owner = None;
    let mut previous_launch = None;
    for expected_mode in ["first", "ordinary"] {
        let keys = secrets::DesktopSecrets {
            encryption_key: encryption_key.clone(),
            database_secret: database_secret.clone(),
        };
        let steps = std::sync::Mutex::new(Vec::new());
        let mut service =
            supervisor::DesktopService::start_with_progress(&root, &payload, keys, |step| {
                steps.lock().unwrap().push(step)
            })
            .await
            .unwrap();
        assert_eq!(steps.into_inner().unwrap(), ["storage", "service"]);
        assert!(service.alive());
        let response = service
            .request(reqwest::Method::GET, "/auth/me")
            .unwrap()
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        let identity = response["id"].as_str().unwrap().to_string();
        if let Some(previous) = &owner {
            assert_eq!(previous, &identity);
        }
        owner = Some(identity);
        let activity = service
            .request(reqwest::Method::GET, "/desktop/activity")
            .unwrap()
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert_eq!(activity["transfer"], false);
        assert_eq!(activity["mode"], expected_mode);
        assert_eq!(activity["pending"], false);
        assert_eq!(activity["launch_id"].as_str().unwrap().len(), 48);
        let launch = activity["launch_id"].as_str().unwrap().to_string();
        assert_ne!(previous_launch.as_ref(), Some(&launch));
        previous_launch = Some(launch);
        assert_eq!(activity["locked"], serde_json::json!([]));
        service
            .request(reqwest::Method::POST, "/desktop/quiesce")
            .unwrap()
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let rejected = service
            .request(reqwest::Method::POST, "/indexes/conversations")
            .unwrap()
            .json(&serde_json::json!({"title":"Late write"}))
            .send()
            .await
            .unwrap();
        assert_eq!(rejected.status(), reqwest::StatusCode::CONFLICT);
        service.shutdown().await.unwrap();
        assert!(!service.alive());
        assert!(!root.join("postgres/postmaster.pid").exists());
    }
    std::fs::remove_dir_all(root).unwrap();
}
