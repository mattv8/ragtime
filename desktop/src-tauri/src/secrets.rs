use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use keyring::Entry;
use rand::{rngs::OsRng, RngCore};
use sha2::{Digest, Sha256};
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::{fs, path::Path};

#[cfg(target_os = "macos")]
const STORE_ERROR: &str =
    "Ragtime can’t access Keychain. Unlock it and allow access, then select Try again.";
#[cfg(windows)]
const STORE_ERROR: &str =
    "Ragtime can’t access Credential Manager. Start or unlock it, then select Try again.";
#[cfg(not(any(target_os = "macos", windows)))]
const STORE_ERROR: &str = "Ragtime can’t access the system key store. Start or unlock a Secret Service such as GNOME Keyring or KWallet, then select Try again.";
const SAVED_KEY_ERROR: &str = "The saved key for this profile is missing or damaged. Open Profile recovery to see your options.";
const UNCERTAIN_KEY_ERROR: &str = "Ragtime couldn’t verify the saved key. Unlock your system key store and select Try again. If that doesn’t help, open Profile recovery.";
const PROFILE_ERROR: &str = "Cannot verify desktop profile";

pub struct DesktopSecrets {
    pub encryption_key: String,
    pub database_secret: String,
}

/// The caller holds the exclusive profile lock and owns the private root.
pub fn load_or_create(service: &str, root: &Path) -> Result<DesktopSecrets, String> {
    load_or_create_with(service, root, make_entry)
}

fn make_entry(service: &str, account: &str) -> Result<Entry, &'static str> {
    Entry::new(service, account).map_err(|_| STORE_ERROR)
}

fn load_or_create_with(
    service: &str,
    root: &Path,
    entry_for: impl FnOnce(&str, &str) -> Result<Entry, &'static str>,
) -> Result<DesktopSecrets, String> {
    if service.is_empty() || !root.is_absolute() {
        return Err(PROFILE_ERROR.into());
    }
    let root = root.canonicalize().map_err(|_| PROFILE_ERROR)?;
    let account = format!("{:x}", Sha256::digest(root.as_os_str().as_encoded_bytes()));
    let entry = entry_for(service, &account)?;
    load_record(&root, &entry)
}

fn load_record(root: &Path, entry: &Entry) -> Result<DesktopSecrets, String> {
    let record = match entry.get_password() {
        Ok(record) => record,
        Err(keyring::Error::NoEntry) if is_fresh(root).map_err(|_| PROFILE_ERROR)? => {
            let record = format!("{}.{}", random_secret()?, random_secret()?);
            entry.set_password(&record).map_err(|_| STORE_ERROR)?;
            if entry.get_password().map_err(|_| STORE_ERROR)? != record {
                return Err(STORE_ERROR.into());
            }
            record
        }
        Err(keyring::Error::NoEntry | keyring::Error::BadEncoding(_)) => {
            return Err(SAVED_KEY_ERROR.into());
        }
        Err(keyring::Error::NoStorageAccess(_) | keyring::Error::PlatformFailure(_)) => {
            return Err(STORE_ERROR.into());
        }
        Err(_) => return Err(UNCERTAIN_KEY_ERROR.into()),
    };
    let (encryption_key, database_secret) = record.split_once('.').ok_or(SAVED_KEY_ERROR)?;
    if encryption_key == database_secret
        || ![encryption_key, database_secret].iter().all(|value| {
            value.len() == 43
                && URL_SAFE_NO_PAD
                    .decode(value)
                    .is_ok_and(|bytes| bytes.len() == 32)
        })
    {
        return Err(SAVED_KEY_ERROR.into());
    }
    mark_ready(root)?;
    Ok(DesktopSecrets {
        encryption_key: encryption_key.into(),
        database_secret: database_secret.into(),
    })
}

fn random_secret() -> Result<String, String> {
    let mut bytes = [0; 32];
    OsRng
        .try_fill_bytes(&mut bytes)
        .map_err(|_| PROFILE_ERROR)?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

fn is_fresh(root: &Path) -> std::io::Result<bool> {
    for item in fs::read_dir(root)? {
        let item = item?;
        let kind = item.file_type()?;
        match item.file_name().to_str() {
            Some("profile.lock") if kind.is_file() => (),
            Some("launch") if kind.is_dir() && fs::read_dir(item.path())?.next().is_none() =>
            {
                #[cfg(unix)]
                if item.metadata()?.permissions().mode() & 0o077 != 0 {
                    return Ok(false);
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn mark_ready(root: &Path) -> Result<(), String> {
    let marker = root.join(".secrets-ready");
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600);
    match options.open(&marker) {
        Ok(file) => file.sync_all().map_err(|_| PROFILE_ERROR)?,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let metadata = marker.symlink_metadata().map_err(|_| PROFILE_ERROR)?;
            if !metadata.is_file() || metadata.len() != 0 {
                return Err(PROFILE_ERROR.into());
            }
            #[cfg(unix)]
            if metadata.permissions().mode() & 0o077 != 0 {
                return Err(PROFILE_ERROR.into());
            }
        }
        Err(_) => return Err(PROFILE_ERROR.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use keyring::mock::MockCredential;

    #[test]
    fn empty_service_is_rejected_before_accessing_the_store() {
        let result = load_or_create("", Path::new("/"));
        assert!(matches!(result, Err(error) if error == PROFILE_ERROR));
        let result = load_or_create_with("", Path::new("/"), |_, _| {
            panic!("an empty service must not reach entry construction")
        });
        assert!(matches!(result, Err(error) if error == PROFILE_ERROR));
    }

    #[test]
    fn production_and_dev_services_use_distinct_keychain_services_with_root_account() {
        for service in ["com.ragtime.desktop", "com.ragtime.desktop.dev"] {
            // Each service gets its own fresh profile: a completed load marks the root ready.
            with_profile(|root, _| {
                let canonical = root.canonicalize().unwrap();
                let expected = format!(
                    "{:x}",
                    Sha256::digest(canonical.as_os_str().as_encoded_bytes())
                );
                let mut seen = None;
                let result = load_or_create_with(service, root, |svc, account| {
                    seen = Some((svc.to_owned(), account.to_owned()));
                    Ok(Entry::new_with_credential(Box::<MockCredential>::default()))
                });
                assert!(result.is_ok());
                assert_eq!(seen, Some((service.to_owned(), expected)));
            });
        }
    }

    fn with_profile(test: impl FnOnce(&Path, &Entry)) {
        let root =
            std::env::temp_dir().join(format!("ragtime-test-{:032x}", rand::random::<u128>()));
        fs::create_dir(&root).unwrap();
        let entry = Entry::new_with_credential(Box::<MockCredential>::default());
        test(&root, &entry);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn keeps_one_pair_across_restart_and_interrupted_marker_creation() {
        with_profile(|root, entry| {
            fs::write(root.join("profile.lock"), []).unwrap();
            fs::create_dir(root.join("launch")).unwrap();
            #[cfg(unix)]
            fs::set_permissions(root.join("launch"), fs::Permissions::from_mode(0o700)).unwrap();
            let first = load_record(root, entry).unwrap();
            assert!(first.encryption_key != first.database_secret);
            for value in [&first.encryption_key, &first.database_secret] {
                assert_eq!(URL_SAFE_NO_PAD.decode(value).unwrap().len(), 32);
            }
            let marker = root.join(".secrets-ready");
            assert_eq!(fs::read_dir(root).unwrap().count(), 3);
            assert!(fs::read(&marker).unwrap().is_empty());
            #[cfg(unix)]
            {
                assert_eq!(
                    fs::metadata(&marker).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
            fs::remove_file(&marker).unwrap();
            for _ in 0..2 {
                let restored = load_record(root, entry).unwrap();
                assert!(first.encryption_key == restored.encryption_key);
                assert!(first.database_secret == restored.database_secret);
                assert!(marker.is_file());
            }
            entry.delete_credential().unwrap();
            assert!(load_record(root, entry).is_err());
            assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
        });
    }

    #[test]
    #[cfg(unix)]
    fn rejects_shared_launch_directory() {
        with_profile(|root, entry| {
            fs::create_dir(root.join("launch")).unwrap();
            fs::set_permissions(root.join("launch"), fs::Permissions::from_mode(0o755)).unwrap();
            assert!(load_record(root, entry).is_err());
            assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
        });
    }

    #[test]
    fn existing_key_is_reused_for_empty_and_populated_profiles() {
        struct SavedPair(String);

        impl keyring::credential::CredentialApi for SavedPair {
            fn get_secret(&self) -> keyring::Result<Vec<u8>> {
                Ok(self.0.as_bytes().to_vec())
            }

            fn set_secret(&self, _: &[u8]) -> keyring::Result<()> {
                panic!("attempted to write an existing key")
            }

            fn delete_credential(&self) -> keyring::Result<()> {
                panic!("attempted to delete an existing key")
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        for populated in [false, true] {
            with_profile(|root, _| {
                if populated {
                    fs::create_dir(root.join("postgres")).unwrap();
                    fs::write(root.join("upgrade.json"), b"existing journal").unwrap();
                    mark_ready(root).unwrap();
                }
                let encryption = URL_SAFE_NO_PAD.encode([17; 32]);
                let database = URL_SAFE_NO_PAD.encode([42; 32]);
                let saved = SavedPair(format!("{encryption}.{database}"));
                let entry = Entry::new_with_credential(Box::new(saved));
                let keys = load_record(root, &entry).unwrap();
                assert!(keys.encryption_key == encryption && keys.database_secret == database);
            });
        }
    }

    #[test]
    fn refuses_to_replace_missing_keys_for_existing_data() {
        for name in ["database", "launch/previous"] {
            with_profile(|root, entry| {
                fs::create_dir_all(root.join(name)).unwrap();
                let message = load_record(root, entry).err().unwrap();
                assert!(message.contains("missing or damaged"));
                assert!(message.contains("Profile recovery"));
                assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
            });
        }
    }

    #[test]
    fn inaccessible_store_names_the_platform_without_backend_details() {
        for error in [
            keyring::Error::NoStorageAccess("private backend detail".into()),
            keyring::Error::PlatformFailure("private backend detail".into()),
        ] {
            with_profile(|root, entry| {
                entry
                    .get_credential()
                    .downcast_ref::<MockCredential>()
                    .unwrap()
                    .set_error(error);
                let message = load_record(root, entry).err().unwrap();
                let platform = match std::env::consts::OS {
                    "macos" => "Keychain",
                    "windows" => "Credential Manager",
                    _ => "Secret Service",
                };
                assert!(message.contains(platform) && message.contains("Try again"));
                assert!(!message.contains("private backend detail"));
                assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
                assert!(!root.join(".secrets-ready").exists());
            });
        }
    }

    #[test]
    fn ambiguous_entry_suggests_retry_and_recovery_without_guessing() {
        with_profile(|root, entry| {
            entry
                .get_credential()
                .downcast_ref::<MockCredential>()
                .unwrap()
                .set_error(keyring::Error::Ambiguous(vec![]));
            let message = load_record(root, entry).err().unwrap();
            assert!(message.contains("Try again") && message.contains("Profile recovery"));
            assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
            assert!(!root.join(".secrets-ready").exists());
        });
    }

    #[test]
    fn damaged_key_encoding_never_discloses_material_or_creates_a_replacement() {
        with_profile(|root, entry| {
            fs::create_dir(root.join("database")).unwrap();
            entry
                .get_credential()
                .downcast_ref::<MockCredential>()
                .unwrap()
                .set_error(keyring::Error::BadEncoding(b"private key value".to_vec()));
            let message = load_record(root, entry).err().unwrap();
            assert!(message.contains("Profile recovery"));
            assert!(!message.contains("private key value"));
            assert!(matches!(entry.get_password(), Err(keyring::Error::NoEntry)));
            assert!(!root.join(".secrets-ready").exists());
        });
    }

    #[test]
    fn locked_or_invalid_store_never_marks_profile_ready() {
        with_profile(|root, entry| {
            entry
                .get_credential()
                .downcast_ref::<MockCredential>()
                .unwrap()
                .set_error(keyring::Error::NoStorageAccess("locked".into()));
            assert!(load_record(root, entry).is_err());
            let key = URL_SAFE_NO_PAD.encode([42; 32]);
            for invalid in [
                "bad".to_string(),
                format!("{key}.{key}"),
                format!("{key}.short"),
            ] {
                entry.set_password(&invalid).unwrap();
                let message = load_record(root, entry).err().unwrap();
                assert!(message.contains("Profile recovery") && !message.contains(&key));
                assert!(entry.get_password().unwrap() == invalid);
            }
            assert_eq!(fs::read_dir(root).unwrap().count(), 0);
        });
    }
}
