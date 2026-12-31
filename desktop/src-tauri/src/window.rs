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

pub fn create<R: tauri::Runtime>(app: &AppHandle<R>, show: bool) -> tauri::Result<()> {
    let config = app
        .config()
        .app
        .windows
        .iter()
        .find(|w| w.label == "main")
        .ok_or(tauri::Error::WindowNotFound)?;
    let builder = WebviewWindowBuilder::from_config(app, config)?
        .title(window_title(app))
        .on_navigation(bundled)
        .on_new_window(|_, _| tauri::webview::NewWindowResponse::Deny)
        .visible(false);
    #[cfg(target_os = "macos")]
    let builder = builder.traffic_light_position(tauri::LogicalPosition::new(14., 19.));
    #[cfg(windows)]
    let builder = builder.shadow(true);
    let window = builder.build()?;
    if let Some(saved) = load(app).filter(|saved| saved.visible(app)) {
        if window.set_position(saved.position).is_ok() {
            let _ = window.set_size(saved.inner);
        }
    }
    if config.visible && show {
        window.show()?;
    }
    Ok(())
}

fn window_title<R: tauri::Runtime>(app: &AppHandle<R>) -> String {
    app.package_info().name.clone()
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

fn chrome_caller_allowed(label: &str, url: &Url) -> bool {
    label == "main" && bundled(url)
}

fn transition_chrome(
    decorated: bool,
    inner: Option<PhysicalSize<u32>>,
    set_decorations: impl Fn(bool) -> Result<(), ()>,
    is_decorated: impl Fn() -> Result<bool, ()>,
    resize: impl Fn(PhysicalSize<u32>) -> Result<(), ()>,
) -> Result<(), String> {
    if !decorated {
        return Ok(());
    }
    let result = (|| {
        set_decorations(false)?;
        if is_decorated()? {
            return Err(());
        }
        if let Some(size) = inner {
            resize(size)?;
        }
        Ok(())
    })();
    if result.is_err() {
        if set_decorations(true).is_err() || is_decorated() != Ok(true) {
            return Err("Could not restore native window frame".into());
        }
        return Err("Window chrome unavailable".into());
    }
    Ok(())
}

#[tauri::command]
pub async fn desktop_enable_window_chrome(window: tauri::WebviewWindow) -> Result<(), String> {
    const ERROR: &str = "Window chrome unavailable";
    if !cfg!(windows) {
        return Err(ERROR.into());
    }
    let url = window.url().map_err(|_| ERROR)?;
    if !chrome_caller_allowed(window.label(), &url) {
        return Err(ERROR.into());
    }
    let decorated = window.is_decorated().map_err(|_| ERROR)?;
    if !decorated {
        return Ok(());
    }
    let inner = if window.is_minimized().map_err(|_| ERROR)?
        || window.is_maximized().map_err(|_| ERROR)?
        || window.is_fullscreen().map_err(|_| ERROR)?
    {
        None
    } else {
        Some(window.inner_size().map_err(|_| ERROR)?)
    };
    transition_chrome(
        decorated,
        inner,
        |value| window.set_decorations(value).map_err(|_| ()),
        || window.is_decorated().map_err(|_| ()),
        |size| {
            if window.is_minimized().map_err(|_| ())?
                || window.is_maximized().map_err(|_| ())?
                || window.is_fullscreen().map_err(|_| ())?
            {
                return Ok(());
            }
            window.set_size(size).map_err(|_| ())?;
            if window.inner_size().map_err(|_| ())? == size {
                Ok(())
            } else {
                Err(())
            }
        },
    )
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
    fn window_title_uses_the_configured_product_name() {
        let mut context = tauri::test::mock_context(tauri::test::noop_assets());
        context.package_info_mut().name = "Ragtime_dev".into();
        let app = tauri::test::mock_builder().build(context).unwrap();
        assert_eq!(window_title(app.handle()), "Ragtime_dev");
    }

    #[test]
    fn chrome_transition_preserves_normal_size_and_rolls_back_failures() {
        use std::cell::{Cell, RefCell};
        let calls = RefCell::new(Vec::new());
        let decorated = Cell::new(true);
        let result = transition_chrome(
            true,
            Some(PhysicalSize::new(800, 600)),
            |value| {
                calls
                    .borrow_mut()
                    .push(if value { "restore" } else { "remove" });
                decorated.set(value);
                Ok(())
            },
            || {
                calls.borrow_mut().push("readback");
                Ok(decorated.get())
            },
            |_| {
                calls.borrow_mut().push("resize");
                Err(())
            },
        );
        assert_eq!(result.unwrap_err(), "Window chrome unavailable");
        assert!(decorated.get());
        assert_eq!(
            *calls.borrow(),
            ["remove", "readback", "resize", "restore", "readback"]
        );
    }

    #[test]
    fn chrome_transition_skips_repeat_and_special_window_resize() {
        use std::cell::Cell;
        let changes = Cell::new(0);
        let resizes = Cell::new(0);
        let set = |_| {
            changes.set(changes.get() + 1);
            Ok(())
        };
        let resize = |_| {
            resizes.set(resizes.get() + 1);
            Ok(())
        };
        assert!(transition_chrome(
            false,
            Some(PhysicalSize::new(800, 600)),
            set,
            || Ok(false),
            resize
        )
        .is_ok());
        assert_eq!(changes.get(), 0);
        assert!(transition_chrome(true, None, set, || Ok(false), resize).is_ok());
        assert_eq!(changes.get(), 1);
        assert_eq!(resizes.get(), 0);
    }

    #[test]
    fn chrome_transition_restores_the_captured_normal_inner_size() {
        use std::cell::Cell;
        let resized = Cell::new(None);
        let size = PhysicalSize::new(800, 600);
        assert!(transition_chrome(
            true,
            Some(size),
            |_| Ok(()),
            || Ok(false),
            |actual| {
                resized.set(Some(actual));
                Ok(())
            }
        )
        .is_ok());
        assert_eq!(resized.get(), Some(size));
    }

    #[test]
    fn window_chrome_requires_main_bundled_entry_point() {
        let root = if cfg!(windows) {
            "http://tauri.localhost/"
        } else {
            "tauri://localhost/"
        };
        let bundled_url = Url::parse(&format!("{root}index.html#chat")).unwrap();
        let external_url = Url::parse("https://example.org/").unwrap();
        assert!(chrome_caller_allowed("main", &bundled_url));
        assert!(!chrome_caller_allowed("other", &bundled_url));
        assert!(!chrome_caller_allowed("main", &external_url));
    }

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
    fn window_drag_capability_allows_dragging_on_all_desktop_platforms() {
        let capability: serde_json::Value =
            serde_json::from_str(include_str!("../capabilities/window-drag.json")).unwrap();
        let windows: Vec<&str> = capability["windows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        assert_eq!(windows, ["main"]);
        let platforms: Vec<&str> = capability["platforms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        for platform in ["macOS", "windows", "linux"] {
            assert!(platforms.contains(&platform), "missing platform {platform}");
        }
        let permissions: Vec<&str> = capability["permissions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect();
        assert!(permissions.contains(&"core:window:allow-start-dragging"));
    }

    #[test]
    fn compact_minimum_from_shipped_config_validates_compact_geometry() {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let main = config["app"]["windows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|window| window["label"] == "main")
            .unwrap();
        let minimum = PhysicalSize::new(
            u32::try_from(main["minWidth"].as_u64().unwrap()).unwrap(),
            u32::try_from(main["minHeight"].as_u64().unwrap()).unwrap(),
        );
        assert_eq!(minimum, PhysicalSize::new(400, 480));
        let area = PhysicalRect {
            position: PhysicalPosition::new(0, 0),
            size: PhysicalSize::new(1440, 900),
        };
        let compact = Geometry {
            position: PhysicalPosition::new(100, 40),
            inner: minimum,
            outer: PhysicalSize::new(400, 510),
        };
        assert!(compact.fits(&area, minimum));
        assert!(!Geometry {
            inner: PhysicalSize::new(399, 480),
            ..compact
        }
        .fits(&area, minimum));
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
