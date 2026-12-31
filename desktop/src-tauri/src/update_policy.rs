use base64::{engine::general_purpose::STANDARD, Engine};
use minisign_verify::{PublicKey, Signature};
use reqwest::Url;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::Path,
};

const CURRENT_SCHEMA: u64 = 1;
pub const INVALID: &str = "The update failed verification";
pub const STORAGE: &str = "Could not preserve the current installation";

fn decode(value: &str) -> Result<String, String> {
    String::from_utf8(STANDARD.decode(value).map_err(|_| INVALID)?).map_err(|_| INVALID.into())
}

pub fn verify(key: &str, bytes: &[u8], signature: &str) -> Result<Signature, String> {
    let public_key = PublicKey::decode(&decode(key)?).map_err(|_| INVALID)?;
    let signature = Signature::decode(&decode(signature)?).map_err(|_| INVALID)?;
    public_key
        .verify(bytes, &signature, false)
        .map_err(|_| INVALID)?;
    Ok(signature)
}

pub fn manifest(key: &str, metadata: &Value) -> Result<Value, String> {
    let text = metadata["ragtime"].as_str().ok_or(INVALID)?;
    verify(
        key,
        text.as_bytes(),
        metadata["ragtime_signature"].as_str().ok_or(INVALID)?,
    )?;
    serde_json::from_str(text).map_err(|_| INVALID.into())
}

fn version(value: &str) -> Option<[u32; 3]> {
    let parts = value
        .split('.')
        .map(|component| {
            if !component.bytes().all(|byte| byte.is_ascii_digit())
                || (component.starts_with('0') && component.len() != 1)
            {
                return None;
            }
            component.parse().ok()
        })
        .collect::<Option<Vec<_>>>()?;
    parts.try_into().ok()
}

pub fn accepts(release: &Value, current: &str, target: &str) -> bool {
    let Some(installed) = version(current) else {
        return false;
    };
    let previous = &release["previous"];
    let Some(url) = artifact_url(release) else {
        return false;
    };
    release["version"]
        .as_str()
        .and_then(version)
        .is_some_and(|next| next > installed)
        && previous["version"].as_str() == Some(current)
        && artifact_url(previous).is_some_and(|old| old.origin() == url.origin())
        && compatible(release, target)
        && compatible(previous, target)
        && release["sha256"] != previous["sha256"]
}

fn artifact_url(artifact: &Value) -> Option<Url> {
    let url = Url::parse(artifact["url"].as_str()?).ok()?;
    (url.scheme() == "https"
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none())
    .then_some(url)
}

fn compatible(release: &Value, target: &str) -> bool {
    release["target"].as_str() == Some(target)
        && release["pg"].as_u64() == Some(18)
        && release["keyFormat"].as_u64() == Some(1)
        && release["schemaMin"]
            .as_u64()
            .is_some_and(|min| (1..=CURRENT_SCHEMA).contains(&min))
        && release["schemaMax"]
            .as_u64()
            .is_some_and(|max| max >= CURRENT_SCHEMA)
        && release["signature"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        && release["size"]
            .as_u64()
            .is_some_and(|size| (1..=1_073_741_824).contains(&size))
        && release["sha256"].as_str().is_some_and(|hash| {
            hash.len() == 64
                && hash
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        })
}

pub fn append_chunk(bytes: &mut Vec<u8>, chunk: &[u8], size: u64) -> Result<(), String> {
    if bytes.len() as u64 + chunk.len() as u64 > size {
        return Err(INVALID.into());
    }
    bytes.extend_from_slice(chunk);
    Ok(())
}

fn cached(path: &Path, size: u64) -> Result<Option<Vec<u8>>, String> {
    let metadata = match path.symlink_metadata() {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(STORAGE.into()),
    };
    if !metadata.is_file() || metadata.len() != size {
        return Err(STORAGE.into());
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .map_err(|_| STORAGE)?
        .take(size + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| STORAGE)?;
    Ok(Some(bytes))
}

fn rollback_receipt(directory: &Path, running: &str) -> Result<Value, String> {
    const MAX_RECEIPT: u64 = 1024 * 1024;
    if !directory.symlink_metadata().map_err(|_| STORAGE)?.is_dir() {
        return Err(STORAGE.into());
    }
    let suffix = format!(".rollback-for-{running}.json");
    let mut receipt = None;
    for entry in fs::read_dir(directory).map_err(|_| STORAGE)? {
        let entry = entry.map_err(|_| STORAGE)?;
        let name = entry.file_name();
        let Some(from) = name.to_str().and_then(|s| s.strip_suffix(&suffix)) else {
            continue;
        };
        if receipt.is_some() || version(from).is_none() {
            return Err(INVALID.into());
        }
        let path = entry.path();
        let size = path.symlink_metadata().map_err(|_| STORAGE)?.len();
        if size > MAX_RECEIPT {
            return Err(INVALID.into());
        }
        let bytes = cached(&path, size)?.ok_or(STORAGE)?;
        let record: Value = serde_json::from_slice(&bytes).map_err(|_| INVALID)?;
        if record["from"] != from || record["to"] != running {
            return Err(INVALID.into());
        }
        receipt = Some(record);
    }
    receipt.ok_or_else(|| INVALID.into())
}

pub fn previous(
    directory: &Path,
    running: &str,
    target: &str,
    key: &str,
    feed: &Url,
) -> Result<(Value, Vec<u8>), String> {
    let record = rollback_receipt(directory, running)?;
    let from = record["from"].as_str().ok_or(INVALID)?;
    let release = manifest(key, &record["metadata"])?;
    let artifact = &release["previous"];
    if release["version"] != running
        || !accepts(&release, from, target)
        || artifact_url(&release).ok_or(INVALID)?.origin() != feed.origin()
        || record["artifactSignature"] != artifact["signature"]
    {
        return Err(INVALID.into());
    }
    let size = artifact["size"].as_u64().ok_or(INVALID)?;
    let bytes = cached(&directory.join(format!("{from}.installer")), size)?.ok_or(STORAGE)?;
    check_artifact(artifact, &bytes, key)?;
    Ok((artifact.clone(), bytes))
}

fn check_artifact(artifact: &Value, bytes: &[u8], key: &str) -> Result<(), String> {
    if bytes.len() as u64 != artifact["size"].as_u64().ok_or(INVALID)?
        || artifact["sha256"] != format!("{:x}", Sha256::digest(bytes))
    {
        return Err(INVALID.into());
    }
    let signature = verify(key, bytes, artifact["signature"].as_str().ok_or(INVALID)?)?;
    // Tauri restore_update requires the version in the authenticated trusted comment.
    let mut versions = signature
        .trusted_comment()
        .split('\t')
        .filter_map(|field| field.strip_prefix("version:"));
    if versions.next() != Some(artifact["version"].as_str().ok_or(INVALID)?)
        || versions.next().is_some()
    {
        return Err(INVALID.into());
    }
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|_| STORAGE)?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|_| STORAGE.into())
}

pub async fn retain(
    directory: &Path,
    artifact: &Value,
    receipt: &Value,
    download: impl std::future::Future<Output = Result<Vec<u8>, String>>,
    key: &str,
) -> Result<Vec<u8>, String> {
    fs::create_dir_all(directory).map_err(|_| STORAGE)?;
    if !directory.symlink_metadata().map_err(|_| STORAGE)?.is_dir() {
        return Err(STORAGE.into());
    }
    let installed = artifact["version"].as_str().ok_or(INVALID)?;
    let next = receipt["to"].as_str().ok_or(INVALID)?;
    let size = artifact["size"].as_u64().ok_or(INVALID)?;
    let path = directory.join(format!("{installed}.installer"));
    let local = cached(&path, size)?;
    let missing = local.is_none();
    let bytes = match local {
        Some(bytes) => bytes,
        None => download.await?,
    };
    check_artifact(artifact, &bytes, key)?;
    if missing {
        write_new(&path, &bytes)?;
    }
    // Never replace an earlier install receipt when its installer becomes the rollback.
    let record = if installed == next {
        directory.join(format!("{next}.json"))
    } else {
        directory.join(format!("{installed}.rollback-for-{next}.json"))
    };
    let receipt = receipt.to_string();
    match cached(&record, receipt.len() as u64)? {
        Some(existing) if existing != receipt.as_bytes() => return Err(STORAGE.into()),
        Some(_) => (),
        None => write_new(&record, receipt.as_bytes())?,
    }
    Ok(bytes)
}
