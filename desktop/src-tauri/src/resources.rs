use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use tauri::Manager;

const FAILURE: &str = "The Ragtime installation is incomplete or damaged";
const MANIFEST: &str = "resources.json";
const MAX_MANIFEST_BYTES: u64 = 32 * 1024 * 1024;
const MAX_FILES: usize = 100_000;
const MAX_ENTRIES: usize = 200_000;
const INTERPRETER: &str = if cfg!(windows) {
    "python/python.exe"
} else {
    "python/bin/python3"
};

#[derive(Deserialize)]
struct Resource {
    path: String,
    sha256: String,
    size: u64,
}

pub fn payload_dir(app: &tauri::AppHandle) -> tauri::Result<PathBuf> {
    Ok(payload_in(&app.path().resource_dir()?))
}

/// Tauri returns a `\\?\` path on Windows, which PostgreSQL's tools cannot use.
fn payload_in(resources: &Path) -> PathBuf {
    dunce::simplified(resources).join("payload")
}

pub fn verify_payload(payload: &Path) -> Result<(), String> {
    let pin = option_env!("RAGTIME_PAYLOAD_SHA256").ok_or(FAILURE)?;
    verify(payload, pin)
}

fn verify(payload: &Path, pin: &str) -> Result<(), String> {
    check_inventory(payload, pin).map_err(|_| FAILURE.to_owned())
}

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

fn linked(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

fn check_inventory(payload: &Path, pin: &str) -> io::Result<()> {
    for parent in payload.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        let metadata = fs::symlink_metadata(parent)?;
        if !metadata.is_dir() || linked(&metadata) {
            return Err(invalid());
        }
    }
    let manifest = payload.join(MANIFEST);
    let metadata = fs::symlink_metadata(&manifest)?;
    if !metadata.is_file() || linked(&metadata) || metadata.len() > MAX_MANIFEST_BYTES {
        return Err(invalid());
    }
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    File::open(manifest)?
        .take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != metadata.len() || format!("{:x}", Sha256::digest(&bytes)) != pin {
        return Err(invalid());
    }
    let resources: Vec<Resource> = serde_json::from_slice(&bytes)?;
    if resources.is_empty() || resources.len() > MAX_FILES {
        return Err(invalid());
    }
    let mut remaining = HashMap::with_capacity(resources.len());
    for item in &resources {
        if item.path.split('/').any(|name| !valid_name(name))
            || remaining.insert(item.path.as_str(), item).is_some()
        {
            return Err(invalid());
        }
    }
    if !remaining.contains_key(INTERPRETER) {
        return Err(invalid());
    }
    let mut budget = MAX_ENTRIES;
    check_directory(payload, "", &mut remaining, &mut budget, 0)?;
    if !remaining.is_empty() {
        return Err(invalid());
    }
    Ok(())
}

fn valid_name(name: &str) -> bool {
    if name.is_empty() || name.ends_with(['.', ' ']) || name.contains(['\\', ':', '\0']) {
        return false;
    }
    if cfg!(windows) {
        let stem = name
            .split('.')
            .next()
            .unwrap_or_default()
            .trim_end()
            .to_uppercase();
        if matches!(
            stem.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        ) || stem
            .strip_prefix("COM")
            .or_else(|| stem.strip_prefix("LPT"))
            .is_some_and(|suffix| suffix.chars().count() == 1 && "123456789¹²³".contains(suffix))
        {
            return false;
        }
    }
    true
}

fn check_directory(
    directory: &Path,
    prefix: &str,
    remaining: &mut HashMap<&str, &Resource>,
    budget: &mut usize,
    depth: usize,
) -> io::Result<()> {
    if depth > 64 {
        return Err(invalid());
    }
    let mut saw_manifest = false;
    #[cfg(windows)]
    let mut names = std::collections::HashSet::new();
    for entry in fs::read_dir(directory)? {
        *budget = budget.checked_sub(1).ok_or_else(invalid)?;
        let entry = entry?;
        let kind = entry.file_type()?;
        if !kind.is_dir() && !kind.is_file() {
            return Err(invalid());
        }
        let name = entry.file_name().into_string().map_err(|_| invalid())?;
        if !valid_name(&name) {
            return Err(invalid());
        }
        // Windows DirEntry metadata comes from directory enumeration, not another stat.
        #[cfg(windows)]
        if linked(&entry.metadata()?) || !names.insert(name.to_uppercase()) {
            return Err(invalid());
        }
        let relative = format!("{prefix}{name}");
        if kind.is_dir() {
            check_directory(
                &entry.path(),
                &format!("{relative}/"),
                remaining,
                budget,
                depth + 1,
            )?;
        } else if relative == MANIFEST {
            saw_manifest = true;
        } else {
            // Only open enumerated files, never paths supplied by the manifest.
            let item = remaining.remove(relative.as_str()).ok_or_else(invalid)?;
            let mut file = File::open(entry.path())?.take(item.size.saturating_add(1));
            let mut hash = Sha256::new();
            if io::copy(&mut file, &mut hash)? != item.size
                || format!("{:x}", hash.finalize()) != item.sha256
            {
                return Err(invalid());
            }
        }
    }
    if depth == 0 && !saw_manifest {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[cfg(windows)]
    #[test]
    fn payload_path_is_plain_for_a_canonical_folder() {
        let resources = std::env::temp_dir().canonicalize().unwrap();
        assert!(resources.to_str().unwrap().starts_with(r"\\?\"));
        let payload = payload_in(&resources);
        assert!(!payload.to_str().unwrap().starts_with(r"\\"));
        assert_eq!(payload.parent().unwrap().canonicalize().unwrap(), resources);
    }

    struct Fixture {
        root: PathBuf,
        pin: String,
    }

    impl Fixture {
        fn new() -> Self {
            static ID: AtomicUsize = AtomicUsize::new(0);
            let root = std::env::temp_dir().canonicalize().unwrap().join(format!(
                "ragtime-inventory-{}-{}",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            let payload = root.join("payload");
            fs::create_dir_all(payload.join(INTERPRETER).parent().unwrap()).unwrap();
            fs::write(payload.join(INTERPRETER), b"abc").unwrap();
            let mut fixture = Self {
                root,
                pin: String::new(),
            };
            fixture.install(json!([entry(INTERPRETER)]));
            fixture
        }

        fn payload(&self) -> PathBuf {
            self.root.join("payload")
        }

        fn install(&mut self, manifest: Value) {
            let bytes = serde_json::to_vec(&manifest).unwrap();
            self.pin = format!("{:x}", Sha256::digest(&bytes));
            fs::write(self.payload().join("resources.json"), bytes).unwrap();
        }

        fn verify(&self) -> Result<(), String> {
            verify(&self.payload(), &self.pin)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.root).unwrap();
        }
    }

    fn entry(path: &str) -> Value {
        json!({"path":path,"size":3,"sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"})
    }

    #[test]
    fn accepts_exact_inventory_only() {
        let fixture = Fixture::new();
        fixture.verify().unwrap();
        let extra = fixture.payload().join("python/extra");
        fs::write(&extra, b"abc").unwrap();
        assert!(fixture.verify().is_err());
        fs::remove_file(extra).unwrap();
        fs::remove_file(fixture.payload().join(INTERPRETER)).unwrap();
        assert!(fixture.verify().is_err());
    }

    #[test]
    fn rejects_stale_pin_wrong_length_and_same_size_corruption() {
        let mut fixture = Fixture::new();
        fs::write(
            fixture.payload().join("resources.json"),
            format!(" [{}]", entry(INTERPRETER)),
        )
        .unwrap();
        assert!(fixture.verify().is_err());
        let mut wrong = entry(INTERPRETER);
        wrong["size"] = json!(4);
        fixture.install(json!([wrong]));
        assert!(fixture.verify().is_err());
        fixture.install(json!([entry(INTERPRETER)]));
        fs::write(fixture.payload().join(INTERPRETER), b"xyz").unwrap();
        assert!(fixture.verify().is_err());
    }

    #[test]
    fn rejects_duplicates_aliases_and_missing_interpreter() {
        let mut fixture = Fixture::new();
        for alias in [
            INTERPRETER.to_owned(),
            INTERPRETER.replace('/', "/./"),
            INTERPRETER.replace('/', "//"),
        ] {
            fixture.install(json!([entry(INTERPRETER), entry(&alias)]));
            assert!(fixture.verify().is_err());
        }
        fs::rename(
            fixture.payload().join(INTERPRETER),
            fixture.payload().join("other"),
        )
        .unwrap();
        fixture.install(json!([entry("other")]));
        assert!(fixture.verify().is_err());
        fixture.install(json!([]));
        assert!(fixture.verify().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_linked_root_directory_manifest_and_file() {
        use std::os::unix::fs::symlink;
        for relative in ["", "python", "resources.json", INTERPRETER] {
            let fixture = Fixture::new();
            let link = if relative.is_empty() {
                fixture.payload()
            } else {
                fixture.payload().join(relative)
            };
            let target = fixture.root.join("outside");
            fs::rename(&link, &target).unwrap();
            symlink(target, link).unwrap();
            assert!(fixture.verify().is_err(), "{relative}");
        }
    }
}
