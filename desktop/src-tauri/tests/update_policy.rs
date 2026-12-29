#[path = "../src/update_policy.rs"]
mod update_policy;
use serde_json::{json, Value};
use std::fs;

// Disposable minisign key. Both manifests are authentic; the second signs "bad" instead of "old".
const KEY: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IGZpeHR1cmUKUldReE1qTTBOVFkzT0RBb2NiMituaG95WlBoYTc0NkV2R2FxNnhLSkoyTUQ2dU9sc0UzVTdYZ3Q=";
const OLD: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IGZpeHR1cmUKUlVReE1qTTBOVFkzT09JSGtITUxpSWJUT2JsY3FTMEZoa2JyWDlOR1MrVlRCWVNOQmRZalhqeHBjZ3g2UDVFSlVxOFFZcm5Dam9jaUNkenNPMXZEano5eGRhQkU4Ump6QkFBPQp0cnVzdGVkIGNvbW1lbnQ6IHZlcnNpb246MC4xLjAKaUJGOEI0SFdrRkJrcHVRQ0s4ckZjM29mYTMvZU5xVlQ4cEdvR0o1SXBtbDdGN2dmYjRzUytmd1hFQTFma0pyR1I3V3Z5Ync1cVlZMG5GcDBMMnhKRFE9PQ==";
const MANIFEST: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IGZpeHR1cmUKUlVReE1qTTBOVFkzT1BvTTNkT0lhUCtQQ3JZWlYrd0J2SDRMQ1RLTkdDZ1RVeVlHOGdlQ0pNSWR6RHNzRE9NcWdpbHh2R0FhZjBMcFVNQ1NIa29IRHlKVG5vay9COFdWc0FnPQp0cnVzdGVkIGNvbW1lbnQ6IG1hbmlmZXN0CjY0VjF3MVJ1VGYwV3dhVHo1WTZtVStCQXVtNGdSeWx3UHpFSXhOZk15WDcrVS9NREJFWWFNazFNcGl3bmJ1UEZpTG1COHNiU1pXVVZ2TlliMVZyZ0F3PT0=";
const BAD: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IGZpeHR1cmUKUlVReE1qTTBOVFkzT0tFLy9JZEZ6M1Zmd0JOWVJWb1dWamx6ZnBZSjMzMFZidVhNekdzMVFlVXFvYWlPbStDdFdUdGtzUXlVbjVmdk8zeW5yeWVBdFNnU2ovUjZ4NUo5N0E4PQp0cnVzdGVkIGNvbW1lbnQ6IHZlcnNpb246MC4xLjAKbVhCMXhUQVlSV1lqMUVZWjBhSkVIQ3o2KzJJZlpnVjdUOHZ3VjlQaDRWc1pYMkUzQWh1STkxZEtUdUNSYS9kaTZXdExBZXg0UW1GSDUzOG1JbDlvQ2c9PQ==";
const BAD_MANIFEST: &str = "dW50cnVzdGVkIGNvbW1lbnQ6IGZpeHR1cmUKUlVReE1qTTBOVFkzT0hDWWl0bmFXcFdnTlo4NlVlNEdiSGhLOU43VDNpb2E1dFNxTzFtRmhvckhUQjJjdExycmYyc3RLVEJ6RkJaVHBQU1kzWFBuWWNhRklsbVQwclBNdGcwPQp0cnVzdGVkIGNvbW1lbnQ6IG1hbmlmZXN0CnZwOFhQeWdBUEc2dDlVcXYzenRSUWt5aXEzRTRtYWQ0VXVkZmVGVWpHN3BkTWYvK2tYWk9LTVJ0UlltRi9BVjkzY0VKd0VvTDVzNVUybFcxTmlBckN3PT0=";

fn receipt(signature: &str, metadata_signature: &str) -> Value {
    let mut manifest = release();
    manifest["previous"]["signature"] = signature.into();
    manifest.sort_all_objects();
    json!({"from":"0.1.0","to":"0.2.0","artifactSignature":signature,
        "metadata":{"ragtime":manifest.to_string(),"ragtime_signature":metadata_signature}})
}

#[tokio::test]
async fn forward_retention_requires_a_verified_matching_version_before_writing() {
    use sha2::{Digest, Sha256};
    let directory = std::env::temp_dir().join(format!("ragtime-forward-{}", rand::random::<u64>()));
    // The signed manifest is an authentic payload whose trusted comment has no version.
    let metadata = receipt(OLD, MANIFEST)["metadata"]["ragtime"]
        .as_str()
        .unwrap()
        .to_owned();
    for (version, bytes, signature) in [
        ("0.1.0", metadata.as_bytes(), MANIFEST),
        ("0.2.0", b"old".as_slice(), OLD),
        ("0.1.0", b"old".as_slice(), OLD),
    ] {
        update_policy::verify(KEY, bytes, signature).unwrap();
        let artifact = json!({"version":version, "size":bytes.len(),
            "sha256":format!("{:x}", Sha256::digest(bytes)), "signature":signature});
        let result = update_policy::retain(
            &directory,
            &artifact,
            &receipt(OLD, MANIFEST),
            async { Ok(bytes.to_vec()) },
            KEY,
        )
        .await;
        if signature == OLD && version == "0.1.0" {
            assert_eq!(result.unwrap(), b"old");
        } else {
            assert!(
                result.is_err(),
                "accepted wrong or missing signed version for {version}"
            );
            assert_eq!(fs::read_dir(&directory).unwrap().count(), 0);
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn offline_recovery_verifies_receipt_manifest_and_installer_on_each_read() {
    let directory =
        std::env::temp_dir().join(format!("ragtime-recovery-{}", rand::random::<u64>()));
    fs::create_dir(&directory).unwrap();
    let record = directory.join("0.1.0.rollback-for-0.2.0.json");
    let installer = directory.join("0.1.0.installer");
    let feed = reqwest::Url::parse("https://updates.example/feed").unwrap();
    let recover = || update_policy::previous(&directory, "0.2.0", "darwin-aarch64", KEY, &feed);
    let valid = receipt(OLD, MANIFEST);
    fs::write(&record, valid.to_string()).unwrap();
    assert!(recover().is_err());
    fs::write(&installer, b"old").unwrap();
    let (artifact, bytes) = recover().unwrap();
    assert_eq!(artifact["version"], "0.1.0");
    assert_eq!(bytes, b"old");
    assert!(update_policy::previous(&directory, "0.2.0", "windows-x86_64", KEY, &feed).is_err());
    assert!(update_policy::previous(
        &directory,
        "0.2.0",
        "darwin-aarch64",
        KEY,
        &"https://other.example".parse().unwrap()
    )
    .is_err());
    assert!(update_policy::previous(&directory, "0.2.0", "darwin-aarch64", "", &feed).is_err());
    let duplicate = directory.join("0.0.1.rollback-for-0.2.0.json");
    fs::copy(&record, &duplicate).unwrap();
    assert!(recover().is_err());
    fs::remove_file(duplicate).unwrap();
    let mut replay = valid.clone();
    replay["to"] = "0.3.0".into();
    fs::write(
        directory.join("0.1.0.rollback-for-0.3.0.json"),
        replay.to_string(),
    )
    .unwrap();
    assert!(update_policy::previous(&directory, "0.3.0", "darwin-aarch64", KEY, &feed).is_err());
    assert!(recover().is_ok());
    for pointer in [
        "/from",
        "/to",
        "/artifactSignature",
        "/metadata/ragtime_signature",
    ] {
        let mut changed = valid.clone();
        *changed.pointer_mut(pointer).unwrap() = "0.0.1".into();
        fs::write(&record, changed.to_string()).unwrap();
        assert!(recover().is_err(), "{pointer}");
    }
    fs::write(&record, valid.to_string().replace("/new", "/other")).unwrap();
    assert!(recover().is_err());
    let mismatched = receipt(BAD, BAD_MANIFEST);
    update_policy::manifest(KEY, &mismatched["metadata"]).unwrap();
    update_policy::verify(KEY, b"bad", BAD).unwrap();
    fs::write(&record, mismatched.to_string()).unwrap();
    assert!(recover().is_err());
    fs::write(&installer, b"bad").unwrap();
    assert!(recover().is_err());
    fs::write(&record, valid.to_string()).unwrap();
    assert!(recover().is_err());
    fs::remove_dir_all(directory).unwrap();
}

fn release() -> Value {
    json!({
        "version":"0.2.0","target":"darwin-aarch64","pg":18,"keyFormat":1,
        "schemaMin":1,"schemaMax":2,"url":"https://updates.example/new",
        "size":3,"sha256":"11507a0e2f5e69d5dfa40a62a1bd7b6ee57e6bcd85c67c9b8431b36fff21c437",
        "signature":"new-signature",
        "previous":{
            "version":"0.1.0","target":"darwin-aarch64","pg":18,"keyFormat":1,
            "schemaMin":1,"schemaMax":1,"url":"https://updates.example/old",
            "size":3,"sha256":"cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4",
            "signature":"old-signature"
        }
    })
}

#[test]
fn admission_requires_newer_native_signed_metadata() {
    let release = release();
    assert!(update_policy::accepts(&release, "0.1.0", "darwin-aarch64"));
    assert!(!update_policy::accepts(&release, "0.2.0", "darwin-aarch64"));
    assert!(!update_policy::accepts(&release, "0.3.0", "darwin-aarch64"));
    assert!(!update_policy::accepts(&release, "0.1.0", "windows-x86_64"));
    let mut newer_pg = release.clone();
    newer_pg["pg"] = 19.into();
    assert!(!update_policy::accepts(
        &newer_pg,
        "0.1.0",
        "darwin-aarch64"
    ));
    let mut empty = release;
    empty["size"] = 0.into();
    assert!(!update_policy::accepts(&empty, "0.1.0", "darwin-aarch64"));
}

#[test]
fn rejects_incompatible_or_missing_rollback_and_schema() {
    for (pointer, value) in [
        ("/schemaMin", json!(2)),
        ("/schemaMax", Value::Null),
        ("/previous", Value::Null),
        ("/previous/version", json!("0.0.9")),
        ("/previous/target", json!("linux-x86_64")),
        ("/previous/pg", json!(17)),
        ("/previous/schemaMax", json!(0)),
        ("/previous/keyFormat", json!(2)),
        ("/previous/size", json!(1073741825)),
        ("/previous/sha256", json!("bad")),
        ("/previous/signature", json!("")),
        ("/previous/url", json!("http://updates.example/old")),
        ("/previous/url", json!("https://other.example/old")),
        ("/previous/url", json!("https://user@updates.example/old")),
    ] {
        let mut manifest = release();
        *manifest.pointer_mut(pointer).unwrap() = value;
        assert!(
            !update_policy::accepts(&manifest, "0.1.0", "darwin-aarch64"),
            "{pointer}"
        );
    }
}

#[test]
fn oversize_chunk_is_rejected_before_buffering() {
    let mut bytes = b"ol".to_vec();
    assert!(update_policy::append_chunk(&mut bytes, b"dx", 3).is_err());
    assert_eq!(bytes, b"ol");
    update_policy::append_chunk(&mut bytes, b"d", 3).unwrap();
}

#[tokio::test]
async fn retains_both_installers_and_rechecks_cached_bytes_and_receipts() {
    use base64::{engine::general_purpose::STANDARD, Engine};
    // Tauri updater 2.14.1 offline_tests vector for "test", signed for 2.0.0.
    let new_key = STANDARD.encode("untrusted comment: minisign public key: A49EF4746FA6E6D7\nRWTX5qZvdPSepDGWg2bz8n6ArQnBMwgQK1geVosorcbLzcunD+KJ+cYe");
    let new_signature = STANDARD.encode("untrusted comment: signature from tauri secret key\nRUTX5qZvdPSepPF2zsjvP/L/TQtBLRnWRvaq+4omK1UEugtQp/USrGiI1v762sDy3id3aor7bRC9ETyeot6lMHHrWoZ5hjUM1Qc=\ntrusted comment: timestamp:1791649051\tfile:payload\tversion:2.0.0\nDDq2CLOEl5cQmC2eJRHlnZPVViOZsu1CjpPKQoei4A/XBfkDqGO0B+QMrcrHgEQ5qV3mne75tdFWhJpqUXh9AA==");
    let root = std::env::temp_dir().join(format!("ragtime-update-{}", rand::random::<u64>()));
    let manifest = json!({"version":"2.0.0","size":4,"signature":new_signature,
        "sha256":"9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"});
    let mut previous = release()["previous"].clone();
    previous["signature"] = OLD.into();
    let previous = &previous;
    let receipt =
        json!({"to":"2.0.0","ragtime":manifest.to_string(),"ragtime_signature":"synthetic"});
    use update_policy::retain;
    assert!(retain(
        &root,
        previous,
        &receipt,
        async { Ok(b"old".to_vec()) },
        &new_key
    )
    .await
    .is_err());
    assert!(!root.join("0.1.0.installer").exists());
    retain(
        &root,
        previous,
        &receipt,
        async { Ok(b"old".to_vec()) },
        KEY,
    )
    .await
    .unwrap();
    retain(
        &root,
        &manifest,
        &receipt,
        async { Ok(b"test".to_vec()) },
        &new_key,
    )
    .await
    .unwrap();
    assert_eq!(fs::read(root.join("2.0.0.installer")).unwrap(), b"test");
    let cached = || async { panic!("must not fetch over existing bytes") };
    assert_eq!(
        retain(&root, previous, &receipt, cached(), KEY)
            .await
            .unwrap(),
        b"old"
    );
    assert!(retain(&root, previous, &receipt, cached(), &new_key)
        .await
        .is_err());
    let record = root.join("0.1.0.rollback-for-2.0.0.json");
    assert_eq!(fs::read_to_string(&record).unwrap(), receipt.to_string());
    fs::write(
        &record,
        receipt.to_string().replace("synthetic", "corrupted"),
    )
    .unwrap();
    assert!(retain(&root, previous, &receipt, cached(), KEY)
        .await
        .is_err());
    fs::write(record, receipt.to_string()).unwrap();
    fs::write(root.join("0.1.0.installer"), b"bad").unwrap();
    assert!(retain(&root, previous, &receipt, cached(), KEY)
        .await
        .is_err());
    fs::remove_dir_all(root).unwrap();
}
