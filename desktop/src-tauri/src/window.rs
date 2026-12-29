use crate::dialogs;
use std::{
    fs,
    io::{Read, Write},
    path::PathBuf,
};
use tauri::{
    AppHandle, LogicalSize, Manager, PhysicalPosition, PhysicalRect, PhysicalSize, Url,
    WebviewWindowBuilder,
};

pub fn create<R: tauri::Runtime>(app: &AppHandle<R>) -> tauri::Result<()> {
    let config = app
        .config()
        .app
        .windows
        .iter()
        .find(|w| w.label == "main")
        .ok_or(tauri::Error::WindowNotFound)?;
    let window = WebviewWindowBuilder::from_config(app, config)?
        .on_navigation(bundled)
        .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
        .visible(false)
        .build()?;
    if let Some(saved) = load(app).filter(|saved| saved.visible(app)) {
        if window.set_position(saved.position).is_ok() {
            let _ = window.set_size(saved.inner);
        }
    }
    if config.visible {
        window.show()?;
    }
    Ok(())
}

fn bundled(url: &Url) -> bool {
    let root = if cfg!(windows) {
        "http://tauri.localhost/"
    } else {
        "tauri://localhost/"
    };
    let page = url.as_str().split('#').next().unwrap_or_default();
    matches!(page.strip_prefix(root), Some("" | "index.html"))
}

fn external(raw: &str) -> Option<Url> {
    if raw.len() > 2048
        || raw
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        return None;
    }
    let authority = raw
        .strip_prefix("https://")?
        .split(['/', '?', '#'])
        .next()?;
    if authority.is_empty() || authority.contains('@') || authority.ends_with(':') {
        return None;
    }
    for (index, _) in raw.match_indices('%') {
        let byte = u8::from_str_radix(raw.get(index + 1..index + 3)?, 16).ok()?;
        if byte.is_ascii_control() {
            return None;
        }
    }
    let url = Url::parse(raw).ok()?;
    let domain = url.domain()?;
    if domain.len() > 253
        || !domain.contains('.')
        || domain.ends_with(".localhost")
        || domain.split('.').any(|label| {
            label.is_empty()
                || label.len() > 63
                || label.starts_with('-')
                || label.ends_with('-')
                || !label
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || c == b'-')
        })
    {
        return None;
    }
    Some(url)
}

#[tauri::command]
pub async fn desktop_open_link(app: AppHandle, url: String) -> Result<(), String> {
    let target = external(&url).ok_or("Invalid external link")?;
    let host = target.host_str().ok_or("Missing host")?;
    if dialogs::show(
        &app,
        "Open external link?",
        format!("Open {host} in your system browser?\n\n{target}"),
        dialogs::Buttons::YesNo,
    )
    .await
    {
        open::that_detached(target.as_str()).map_err(|_| "Could not open browser")?;
    }
    Ok(())
}

#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
struct Geometry {
    position: PhysicalPosition<i32>,
    inner: PhysicalSize<u32>,
    outer: PhysicalSize<u32>,
}

impl Geometry {
    fn fits(self, area: &PhysicalRect<i32, u32>, minimum: PhysicalSize<u32>) -> bool {
        let x = i64::from(self.position.x) - i64::from(area.position.x);
        let y = i64::from(self.position.y) - i64::from(area.position.y);
        self.inner.width >= minimum.width
            && self.inner.height >= minimum.height
            && self.inner.width <= self.outer.width
            && self.inner.height <= self.outer.height
            && x >= 0
            && y >= 0
            && x + i64::from(self.outer.width) <= i64::from(area.size.width)
            && y + i64::from(self.outer.height) <= i64::from(area.size.height)
    }

    fn visible<R: tauri::Runtime>(self, app: &AppHandle<R>) -> bool {
        let Some(config) = app.config().app.windows.iter().find(|w| w.label == "main") else {
            return false;
        };
        let minimum = LogicalSize::new(
            config.min_width.unwrap_or(1.),
            config.min_height.unwrap_or(1.),
        );
        app.available_monitors().is_ok_and(|monitors| {
            monitors.iter().any(|monitor| {
                self.fits(
                    monitor.work_area(),
                    minimum.to_physical(monitor.scale_factor()),
                )
            })
        })
    }
}

fn geometry_path<R: tauri::Runtime>(app: &AppHandle<R>) -> Option<PathBuf> {
    Some(crate::data_base(app).ok()?.join("window.json"))
}

fn load<R: tauri::Runtime>(app: &AppHandle<R>) -> Option<Geometry> {
    let file = fs::File::open(geometry_path(app)?).ok()?;
    serde_json::from_reader(file.take(1024)).ok()
}

pub fn save(app: &AppHandle) {
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    if window.is_minimized().unwrap_or(true)
        || window.is_fullscreen().unwrap_or(true)
        || window.is_maximized().unwrap_or(true)
    {
        return;
    }
    let (Ok(position), Ok(inner), Ok(outer), Some(path)) = (
        window.outer_position(),
        window.inner_size(),
        window.outer_size(),
        geometry_path(app),
    ) else {
        return;
    };
    let geometry = Geometry {
        position,
        inner,
        outer,
    };
    if !geometry.visible(app) {
        return;
    }
    let Some(parent) = path.parent() else { return };
    if fs::create_dir_all(parent).is_err() {
        return;
    }
    let temp = path.with_extension(format!("{}.tmp", rand::random::<u64>()));
    let mut options = fs::OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let Ok(mut file) = options.create_new(true).write(true).open(&temp) else {
        return;
    };
    let written = serde_json::to_writer(&mut file, &geometry).is_ok() && file.flush().is_ok();
    drop(file);
    if !written || fs::rename(&temp, path).is_err() {
        let _ = fs::remove_file(temp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn navigation_only_loads_bundled_entry_points_and_fragments() {
        let root = if cfg!(windows) {
            "http://tauri.localhost/"
        } else {
            "tauri://localhost/"
        };
        for path in ["", "index.html", "#chat", "index.html#chat"] {
            assert!(bundled(&Url::parse(&format!("{root}{path}")).unwrap()));
        }
        for target in [
            "https://example.org/",
            "file:///index.html",
            "data:text/plain,hello",
            "tauri://localhost.attacker.org/",
            "tauri://user@localhost/",
            "http://tauri.localhost:8000/",
            "https://tauri.localhost/",
            &format!("{root}index.html?redirect=1"),
            &format!("{root}other"),
        ] {
            assert!(!bundled(&Url::parse(target).unwrap()), "{target}");
        }
    }

    #[test]
    fn external_urls_are_canonical_https_without_credentials_or_local_hosts() {
        assert_eq!(
            external("https://EXAMPLE.org:443/docs?a=1#part")
                .unwrap()
                .as_str(),
            "https://example.org/docs?a=1#part"
        );
        for target in [
            "http://example.org",
            "javascript:alert(1)",
            "https:///example.org",
            "https://@example.org",
            "https://user:pass@example.org",
            "https://example.org\\@another.org",
            "https://ex\nample.org",
            "https://localhost.",
            "https://tauri.localhost",
            "https://127.1",
            "https://[::1]/",
            "https://0x7f000001",
            "https://example.org/%0d%0A",
        ] {
            assert!(external(target).is_none(), "{target}");
        }
    }

    #[test]
    fn geometry_requires_visible_frame_and_valid_content_size() {
        let area = PhysicalRect {
            position: PhysicalPosition::new(-1920, 30),
            size: PhysicalSize::new(1920, 1050),
        };
        let minimum = PhysicalSize::new(960, 600);
        let valid = Geometry {
            position: PhysicalPosition::new(-1200, 30),
            inner: PhysicalSize::new(1180, 760),
            outer: PhysicalSize::new(1200, 790),
        };
        assert!(valid.fits(&area, minimum));
        for invalid in [
            Geometry {
                position: PhysicalPosition::new(-1199, 30),
                ..valid
            },
            Geometry {
                position: PhysicalPosition::new(-1200, 0),
                ..valid
            },
            Geometry {
                position: PhysicalPosition::new(i32::MAX, 30),
                ..valid
            },
            Geometry {
                outer: PhysicalSize::new(u32::MAX, 790),
                ..valid
            },
            Geometry {
                inner: PhysicalSize::new(959, 760),
                ..valid
            },
            Geometry {
                inner: PhysicalSize::new(1180, 791),
                ..valid
            },
        ] {
            assert!(!invalid.fits(&area, minimum));
        }
    }
}
