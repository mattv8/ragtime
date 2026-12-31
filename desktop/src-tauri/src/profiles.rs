use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const POINTER: &str = "selected-profile";
const INVALID: &str = "The selected local profile cannot be verified";

#[cfg(unix)]
const MOUNTED: &str =
    "Another disk is mounted at Ragtime's data folder. Disconnect it, then select Try again.";

#[cfg(unix)]
fn device(_: &Path, metadata: &fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    metadata.dev()
}

#[cfg(unix)]
fn check_directory(
    path: &Path,
    device: &impl Fn(&Path, &fs::Metadata) -> u64,
) -> Result<(), &'static str> {
    let info = match path.symlink_metadata() {
        Ok(info) if info.is_dir() && !linked(&info) => info,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        _ => return Err(INVALID),
    };
    // A linked XDG or Application Support parent is legitimate. Never follow
    // the app directory or profile itself, and never persist a device number.
    let parent = path.parent().ok_or(INVALID)?;
    let parent_info = parent.metadata().map_err(|_| INVALID)?;
    if device(path, &info) != device(parent, &parent_info) {
        return Err(MOUNTED);
    }
    Ok(())
}

#[cfg(unix)]
enum Admission {
    Profile,
    RecoveryOnly,
}

#[cfg(unix)]
fn guard_with(
    base: &Path,
    device: impl Fn(&Path, &fs::Metadata) -> u64,
) -> Result<Admission, String> {
    check_directory(base, &device)?;
    // Listing and traversing a directory require different permissions.
    for directory in [base.parent().ok_or(INVALID)?, base] {
        match directory.read_dir() {
            Ok(_) => {
                directory.join(".").metadata().map_err(|_| INVALID)?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Admission::Profile)
            }
            Err(_) => return Err(INVALID.into()),
        }
    }
    // The WebView needs a verified base, but a broken selection needs the
    // recovery screen. Never mistake a damaged pointer for an absent one.
    let target = match selection_pointer(base) {
        Ok(Some(target)) => target,
        Ok(None) => base.join("stable"),
        Err(_) => return Ok(Admission::RecoveryOnly),
    };
    match check_directory(&target, &device) {
        Ok(()) => Ok(Admission::Profile),
        Err(INVALID) => Ok(Admission::RecoveryOnly),
        Err(error) => Err(error.into()),
    }
}

pub fn window_guard(_base: &Path) -> Result<(), String> {
    #[cfg(unix)]
    guard_with(_base, device)?;
    Ok(())
}

pub fn guard(_base: &Path) -> Result<(), String> {
    #[cfg(unix)]
    if let Admission::RecoveryOnly = guard_with(_base, device)? {
        return Err(INVALID.into());
    }
    Ok(())
}

/// A retained lock is not permission to ignore a changed or damaged selection.
pub fn guard_target(_path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        let base = _path.parent().ok_or(INVALID)?;
        guard(base)?;
        if selected(base)? != _path {
            return Err(INVALID.into());
        }
    }
    Ok(())
}

/// Only an explicitly chosen replacement may bypass a broken old pointer.
pub fn guard_choice(_path: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        window_guard(_path.parent().ok_or(INVALID)?)?;
        check_directory(_path, &device)?;
    }
    Ok(())
}

fn valid_name(name: &str) -> bool {
    name == "stable"
        || name
            .strip_prefix("recovery-")
            .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
}

pub fn private_dir(path: &Path) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|_| INVALID)?;
    let metadata = fs::symlink_metadata(path).map_err(|_| INVALID)?;
    if !metadata.is_dir() || linked(&metadata) {
        return Err(INVALID.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|_| INVALID)?;
    }
    Ok(())
}

pub fn linked(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    metadata.file_type().is_symlink()
}

fn selection_pointer(base: &Path) -> Result<Option<PathBuf>, String> {
    let path = base.join(POINTER);
    let metadata = match path.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Ok(info) if info.is_file() && !linked(&info) => info,
        _ => return Err(INVALID.into()),
    };
    if metadata.len() > 64 {
        return Err(INVALID.into());
    }
    let name = fs::read_to_string(path).map_err(|_| INVALID)?;
    if !valid_name(&name) {
        return Err(INVALID.into());
    }
    Ok(Some(base.join(name)))
}

pub fn selected(base: &Path) -> Result<PathBuf, String> {
    let Some(target) = selection_pointer(base)? else {
        return Ok(base.join("stable"));
    };
    // Missing is safe for mount preflight, but never recreate a named profile.
    let info = target.symlink_metadata().map_err(|_| INVALID)?;
    if !info.is_dir() || linked(&info) {
        return Err(INVALID.into());
    }
    Ok(target)
}

pub fn fresh(base: &Path) -> Result<PathBuf, String> {
    window_guard(base)?;
    let path = base.join(format!("recovery-{:032x}", rand::random::<u128>()));
    fs::create_dir(&path).map_err(|_| INVALID)?;
    private_dir(&path)?;
    Ok(path)
}

pub fn resume(base: &Path, id: &str) -> Result<PathBuf, String> {
    let name = format!("recovery-{id}");
    if !valid_name(&name) {
        return Err(INVALID.into());
    }
    let directory = base.join(name);
    #[cfg(unix)]
    check_directory(&directory, &device)?;
    let metadata = directory.symlink_metadata().map_err(|_| INVALID)?;
    if !metadata.is_dir() || linked(&metadata) {
        return Err(INVALID.into());
    }
    let marker = directory
        .join(".secrets-ready")
        .symlink_metadata()
        .map_err(|_| INVALID)?;
    if linked(&marker) || !marker.is_file() || marker.len() != 0 {
        return Err(INVALID.into());
    }
    Ok(directory)
}

pub fn recoveries(base: &Path, current: &Path) -> Vec<String> {
    let mut ids = Vec::new();
    if let Ok(entries) = base.read_dir() {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(id) = name
                .to_str()
                .and_then(|name| name.strip_prefix("recovery-"))
            {
                if resume(base, id).is_ok_and(|dir| dir != current) {
                    ids.push(id.to_owned());
                }
            }
        }
    }
    ids.sort();
    ids
}

pub fn save_selection(base: &Path, target: &Path) -> Result<(), String> {
    guard_choice(target)?;
    let name = target.file_name().and_then(|v| v.to_str()).ok_or(INVALID)?;
    if !valid_name(name)
        || target != base.join(name)
        || !target.is_dir()
        || linked(&target.symlink_metadata().map_err(|_| INVALID)?)
    {
        return Err(INVALID.into());
    }
    let temporary = base.join(format!(".selection-{:032x}", rand::random::<u128>()));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)
        .map_err(|_| INVALID)?;
    file.write_all(name.as_bytes())
        .and_then(|_| file.sync_all())
        .map_err(|_| INVALID)?;
    drop(file);
    let pointer = base.join(POINTER);
    #[cfg(unix)]
    if pointer.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        // A corrupt pointer directory may contain data. Exchange it with
        // the synced file, leaving the directory intact at the unique name.
        swap_pointer(&temporary, &pointer)?;
    } else {
        fs::rename(temporary, pointer).map_err(|_| INVALID)?;
    }
    #[cfg(windows)]
    fs::rename(temporary, pointer).map_err(|_| INVALID)?;
    #[cfg(unix)]
    fs::File::open(base)
        .and_then(|dir| dir.sync_all())
        .map_err(|_| INVALID)?;
    Ok(())
}

#[cfg(unix)]
fn swap_pointer(file: &Path, directory: &Path) -> Result<(), String> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let file = CString::new(file.as_os_str().as_bytes()).map_err(|_| INVALID)?;
    let dir = CString::new(directory.as_os_str().as_bytes()).map_err(|_| INVALID)?;
    // SAFETY: both NUL-terminated paths live through this synchronous syscall.
    #[cfg(target_os = "linux")]
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            file.as_ptr(),
            libc::AT_FDCWD,
            dir.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    #[cfg(target_os = "macos")]
    let result = unsafe { libc::renamex_np(file.as_ptr(), dir.as_ptr(), libc::RENAME_SWAP) };
    if result != 0 {
        return Err(INVALID.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    mod volumes {
        use super::*;
        use std::os::unix::fs::{symlink, MetadataExt};

        const REFUSAL: &str = "Another disk is mounted at Ragtime's data folder. Disconnect it, then select Try again.";

        fn fixture(run: impl FnOnce(&Path)) {
            let root =
                std::env::temp_dir().join(format!("rt-device-{:032x}", rand::random::<u128>()));
            fs::create_dir(&root).unwrap();
            run(&root);
            fs::remove_dir_all(root).unwrap();
        }

        fn snapshot(root: &Path) -> Vec<(PathBuf, u32, Vec<u8>)> {
            let mut rows = Vec::new();
            let mut dirs = vec![root.to_owned()];
            while let Some(dir) = dirs.pop() {
                rows.push((dir.clone(), dir.metadata().unwrap().mode(), Vec::new()));
                for entry in fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        dirs.push(path);
                    } else {
                        rows.push((
                            path.clone(),
                            path.metadata().unwrap().mode(),
                            fs::read(path).unwrap(),
                        ));
                    }
                }
            }
            rows.sort();
            rows
        }

        #[test]
        fn refuses_each_mounted_boundary_before_access_and_rechecks_on_retry() {
            for target in ["", "stable", "recovery-0123456789abcdef0123456789abcdef"] {
                fixture(|home| {
                    let base = home.join("data");
                    let name = if target.is_empty() { "stable" } else { target };
                    let profile = base.join(name);
                    fs::create_dir_all(profile.join("postgres")).unwrap();
                    fs::write(profile.join("postgres/PG_VERSION"), b"18").unwrap();
                    fs::write(profile.join(".secrets-ready"), []).unwrap();
                    fs::write(base.join("cookies"), b"existing").unwrap();
                    fs::write(base.join("window.json"), b"original").unwrap();
                    if name != "stable" {
                        fs::write(base.join(POINTER), name).unwrap();
                    }
                    let mount = base.join(target);
                    let before = snapshot(home);
                    let mut opened = 0;
                    let refused = guard_with(&base, |path, _| u64::from(path.starts_with(&mount)))
                        .map(|_| opened += 1);
                    assert_eq!(refused.unwrap_err(), REFUSAL);
                    assert_eq!(opened, 0);
                    assert_eq!(snapshot(home), before);
                    guard_with(&base, |_, _| 9).unwrap();
                });
            }
        }

        #[test]
        fn missing_folders_and_home_on_a_different_volume_are_allowed() {
            fixture(|home| {
                let parent = home.join("share");
                let base = parent.join("data");
                guard(&base).unwrap();
                assert!(!parent.exists());
                fs::create_dir_all(&base).unwrap();
                guard(&base).unwrap();
                fs::create_dir(base.join("stable")).unwrap();
                guard_with(&base, |path, _| u64::from(path.starts_with(&parent))).unwrap();
            });
        }

        #[test]
        fn follows_only_the_linked_parent_when_comparing_devices() {
            fixture(|home| {
                let other = home.join("other-volume");
                fs::create_dir_all(other.join("data/stable")).unwrap();
                let parent = home.join("share");
                symlink(&other, &parent).unwrap();
                let base = parent.join("data");
                guard_with(&base, |path, info| {
                    if path == parent {
                        assert_eq!(info.ino(), other.metadata().unwrap().ino());
                    }
                    u64::from(info.is_dir())
                })
                .unwrap();
                let linked = parent.join("other-data");
                symlink(&base, &linked).unwrap();
                assert!(guard(&linked).is_err());
                fs::remove_dir(base.join("stable")).unwrap();
                symlink(&other, base.join("stable")).unwrap();
                assert!(guard(&base).is_err());
                assert!(guard(&base.join("stable")).is_err());
            });
        }

        #[test]
        fn damaged_selections_admit_the_window_but_never_the_profile() {
            for damage in [
                "malformed",
                "oversized",
                "pointer_link",
                "profile_link",
                "file",
            ] {
                for action in ["original", "resume", "empty"] {
                    fixture(|base| {
                        let stable = base.join("stable");
                        fs::create_dir(&stable).unwrap();
                        fs::write(stable.join("chat"), b"keep").unwrap();
                        let original = snapshot(&stable);
                        let resume_id = "0123456789abcdef0123456789abcdef";
                        let retained = base.join(format!("recovery-{resume_id}"));
                        fs::create_dir(&retained).unwrap();
                        fs::write(retained.join(".secrets-ready"), []).unwrap();
                        let bad = "recovery-abcdef0123456789abcdef0123456789";
                        let pointer = base.join(POINTER);
                        match damage {
                            "malformed" => fs::write(&pointer, "../stable").unwrap(),
                            "oversized" => fs::write(&pointer, [b'x'; 65]).unwrap(),
                            "pointer_link" => {
                                fs::write(base.join("untrusted"), "stable").unwrap();
                                symlink(base.join("untrusted"), &pointer).unwrap();
                            }
                            "profile_link" | "file" => {
                                fs::write(&pointer, bad).unwrap();
                                if damage == "file" {
                                    fs::write(base.join(bad), b"unexpected").unwrap();
                                } else {
                                    symlink(&stable, base.join(bad)).unwrap();
                                }
                            }
                            _ => unreachable!(),
                        }
                        let before = snapshot(base);
                        window_guard(base).unwrap();
                        let mut runtime = crate::Runtime::default();
                        assert!(crate::open_profile(base, &mut runtime).is_err());
                        assert!(runtime.profile_lock.is_none() && runtime.root.is_none());
                        assert!(runtime.recovered());
                        assert_eq!(runtime.recoveries, [resume_id]);
                        assert_eq!(snapshot(base), before);
                        let choice = if action == "resume" {
                            format!("resume:{resume_id}")
                        } else {
                            action.to_owned()
                        };
                        let root = crate::recovery::choose_target(base, &choice).unwrap();
                        save_selection(base, &root).unwrap();
                        assert_eq!(selected(base).unwrap(), root);
                        assert_eq!(snapshot(&stable), original);
                        if action == "empty" {
                            assert_ne!(root, stable);
                            save_selection(
                                base,
                                &crate::recovery::choose_target(base, "original").unwrap(),
                            )
                            .unwrap();
                            assert_eq!(selected(base).unwrap(), stable);
                        }
                    });
                }
            }
        }

        #[test]
        fn inaccessible_base_and_parent_do_not_look_like_a_damaged_pointer() {
            use std::os::unix::fs::PermissionsExt;
            if unsafe { libc::geteuid() } == 0 {
                return;
            }
            fixture(|home| {
                let base = home.join("data");
                fs::create_dir(&base).unwrap();
                for (dir, mode) in [(&base, 0o400), (&base, 0o100), (&home.to_path_buf(), 0o100)] {
                    fs::set_permissions(dir, fs::Permissions::from_mode(mode)).unwrap();
                    let denied = window_guard(&base).is_err();
                    fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
                    assert!(denied, "{mode:o}");
                }
                let pointer = base.join(POINTER);
                fs::write(&pointer, "stable").unwrap();
                fs::set_permissions(&pointer, fs::Permissions::from_mode(0)).unwrap();
                window_guard(&base).unwrap();
                assert!(guard(&base).is_err());
            });
        }

        #[test]
        fn retained_root_requires_its_own_valid_selection_and_offers_empty_after_failure() {
            fixture(|base| {
                fs::create_dir(base.join("stable")).unwrap();
                let retained = fresh_after_damage(base);
                save_selection(base, &retained).unwrap();
                let mut runtime = crate::Runtime::default();
                crate::open_profile(base, &mut runtime).unwrap();
                assert!(runtime.recovered());
                assert!(runtime.profile_lock.is_some());
                runtime.begin_profile_switch("original");
                assert!(!runtime.recovered());
                fs::write(base.join(POINTER), "broken").unwrap();
                assert!(guard_target(&retained).is_err());
                fs::write(base.join(POINTER), "stable").unwrap();
                assert!(guard_target(&retained).is_err());
                fs::create_dir(base.join("stable/profile.lock")).unwrap();
                let mut next = crate::Runtime::default();
                assert!(crate::open_profile(base, &mut next).is_err());
                assert!(!next.recovered());
                assert_eq!(next.recoveries.len(), 1);
            });
        }

        #[test]
        fn a_directory_in_place_of_the_pointer_is_preserved_on_confirmed_recovery() {
            fixture(|base| {
                let pointer = base.join(POINTER);
                fs::create_dir(&pointer).unwrap();
                fs::write(pointer.join("intact"), b"saved").unwrap();
                let stable = base.join("stable");
                fs::create_dir(&stable).unwrap();
                window_guard(base).unwrap();
                assert!(selected(base).is_err());
                save_selection(base, &stable).unwrap();
                assert_eq!(selected(base).unwrap(), stable);
                let saved = base
                    .read_dir()
                    .unwrap()
                    .flatten()
                    .find_map(|entry| fs::read(entry.path().join("intact")).ok());
                assert_eq!(saved.unwrap(), b"saved");
            });
        }

        #[test]
        fn unsafe_original_is_not_offered_and_empty_preserves_its_data() {
            fixture(|base| {
                let intact = base.join("intact");
                fs::create_dir(&intact).unwrap();
                fs::write(intact.join("chat"), "saved").unwrap();
                let original = base.join("stable");
                symlink(&intact, &original).unwrap();
                let before = snapshot(&intact);
                let _retained = fresh_after_damage(base);
                let mut runtime = crate::Runtime::default();
                window_guard(base).unwrap();
                assert!(crate::open_profile(base, &mut runtime).is_err());
                assert!(!runtime.recovered());
                assert_eq!(runtime.recoveries.len(), 1);
                assert!(crate::recovery::choose_target(base, "original").is_err());
                let replacement = crate::recovery::choose_target(base, "empty").unwrap();
                save_selection(base, &replacement).unwrap();
                assert!(save_selection(base, &original).is_err());
                assert_eq!(selected(base).unwrap(), replacement);
                assert_eq!(snapshot(&intact), before);
            });
        }

        #[test]
        fn failed_original_pointer_write_keeps_empty_and_resume_available_on_retry() {
            use std::os::unix::fs::PermissionsExt;
            if unsafe { libc::geteuid() } == 0 {
                return;
            }
            fixture(|base| {
                let stable = base.join("stable");
                fs::create_dir(&stable).unwrap();
                fs::write(base.join(POINTER), "broken").unwrap();
                fresh_after_damage(base);
                let mut runtime = crate::Runtime::default();
                assert!(crate::open_profile(base, &mut runtime).is_err());
                assert!(runtime.recovered());
                runtime.begin_profile_switch("original");
                fs::set_permissions(base, fs::Permissions::from_mode(0o500)).unwrap();
                let result = save_selection(base, &stable);
                fs::set_permissions(base, fs::Permissions::from_mode(0o700)).unwrap();
                assert!(result.is_err());
                for _ in 0..2 {
                    assert!(crate::open_profile(base, &mut runtime).is_err());
                    assert!(!runtime.recovered());
                    assert_eq!(runtime.recoveries.len(), 1);
                }
                assert_eq!(fs::read(base.join(POINTER)).unwrap(), b"broken");
            });
        }

        #[test]
        fn failed_original_opens_the_empty_and_resume_recovery_path() {
            fixture(|base| {
                let original = base.join("stable");
                fs::create_dir(&original).unwrap();
                fs::write(original.join("chat"), b"intact").unwrap();
                fs::write(base.join(POINTER), "broken").unwrap();
                let retained = fresh_after_damage(base);
                let mut runtime = crate::Runtime::default();
                assert!(crate::open_profile(base, &mut runtime).is_err());
                assert!(runtime.recovered());
                runtime.begin_profile_switch("original");
                assert!(!runtime.recovered());
                assert_eq!(runtime.recoveries.len(), 1);
                save_selection(base, &original).unwrap();
                let mut reopened = crate::Runtime::default();
                crate::open_profile(base, &mut reopened).unwrap();
                reopened.error = Some("Could not open local storage.".into());
                assert!(!reopened.recovered());
                assert_eq!(reopened.recoveries, runtime.recoveries);
                assert_eq!(fs::read(original.join("chat")).unwrap(), b"intact");
                assert!(retained.is_dir());
            });
        }

        fn fresh_after_damage(base: &Path) -> PathBuf {
            let retained = base.join("recovery-0123456789abcdef0123456789abcdef");
            fs::create_dir(&retained).unwrap();
            fs::write(retained.join(".secrets-ready"), []).unwrap();
            retained
        }

        #[test]
        fn missing_named_profile_allows_recovery_without_recreating_it() {
            fixture(|base| {
                let name = "recovery-0123456789abcdef0123456789abcdef";
                fs::write(base.join(POINTER), name).unwrap();
                let before = snapshot(base);
                guard(base).unwrap();
                assert!(selected(base).is_err());
                assert_eq!(snapshot(base), before);
                let replacement = fresh(base).unwrap();
                save_selection(base, &replacement).unwrap();
                assert_eq!(selected(base).unwrap(), replacement);
                assert!(!base.join(name).exists());
            });
        }

        #[test]
        fn non_directory_and_invalid_pointer_do_not_pass_preflight() {
            fixture(|base| {
                fs::write(base.join("stable"), b"not a directory").unwrap();
                assert!(guard(&base).is_err());
                assert!(guard(&base.join("stable/child")).is_err());
                fs::write(base.join(POINTER), "../outside").unwrap();
                assert!(guard(&base).is_err());
            });
        }
    }

    #[test]
    fn recovery_never_overwrites_an_existing_profile_and_selection_survives_restart() {
        let base = std::env::temp_dir().join(format!("rt-profile-{:032x}", rand::random::<u128>()));
        fs::create_dir(&base).unwrap();
        let original = selected(&base).unwrap();
        fs::create_dir(&original).unwrap();
        fs::write(original.join("existing"), b"first").unwrap();
        let second = fresh(&base).unwrap();
        assert_ne!(original, second);
        assert_eq!(selected(&base).unwrap(), original);
        save_selection(&base, &second).unwrap();
        assert_eq!(selected(&base).unwrap(), second);
        assert!(save_selection(&base, &base.join("outside")).is_err());
        save_selection(&base, &original).unwrap();
        assert_eq!(selected(&base).unwrap(), original);
        fs::write(second.join(".secrets-ready"), b"").unwrap();
        let ids = recoveries(&base, &original);
        assert_eq!(ids.len(), 1);
        assert_eq!(resume(&base, &ids[0]).unwrap(), second);
        assert!(resume(&base, "../stable").is_err());
        assert!(recoveries(&base, &second).is_empty());
        assert_eq!(fs::read(original.join("existing")).unwrap(), b"first");
        assert!(second.is_dir());
        fs::write(base.join(POINTER), "../bad").unwrap();
        assert!(selected(&base).is_err());
        fs::remove_dir_all(base).unwrap();
    }
}
