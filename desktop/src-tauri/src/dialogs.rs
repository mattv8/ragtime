use std::path::PathBuf;
use tauri::AppHandle;

#[cfg(any(target_os = "linux", all(test, unix)))]
enum FileChoice {
    Selected(PathBuf),
    Cancelled,
    Failed,
}

#[cfg(any(target_os = "linux", all(test, unix)))]
fn file_result(choice: Option<FileChoice>) -> Result<Option<PathBuf>, String> {
    match choice {
        Some(FileChoice::Selected(path)) if path.is_absolute() && path.to_str().is_some() => {
            Ok(Some(path))
        }
        Some(FileChoice::Cancelled) => Ok(None),
        _ => Err("Could not open the file picker".into()),
    }
}

pub enum Picker {
    Folder,
    Save(&'static str),
    Open {
        filter: &'static str,
        extension: &'static str,
    },
}

#[cfg(not(target_os = "linux"))]
pub async fn pick(_: &AppHandle, picker: Picker) -> Result<Option<PathBuf>, String> {
    let dialog = rfd::AsyncFileDialog::new();
    let file = match picker {
        Picker::Folder => dialog.pick_folder().await,
        Picker::Save(name) => dialog.set_file_name(name).save_file().await,
        Picker::Open { filter, extension } => {
            dialog.add_filter(filter, &[extension]).pick_file().await
        }
    };
    Ok(file.map(|file| file.path().to_owned()))
}

#[cfg(target_os = "linux")]
pub async fn pick(app: &AppHandle, picker: Picker) -> Result<Option<PathBuf>, String> {
    let choice = on_main_thread(app, move |parent, send| {
        use gtk::{prelude::*, FileChooserAction, ResponseType};
        use std::{cell::Cell, rc::Rc};
        let (title, action, accept) = match picker {
            Picker::Folder => ("Select Folder", FileChooserAction::SelectFolder, "_Select"),
            Picker::Open { .. } => ("Open File", FileChooserAction::Open, "_Open"),
            Picker::Save(_) => ("Save File", FileChooserAction::Save, "_Save"),
        };
        let dialog = gtk::FileChooserDialog::with_buttons(
            Some(title),
            Some(parent),
            action,
            &[
                ("_Cancel", ResponseType::Cancel),
                (accept, ResponseType::Accept),
            ],
        );
        dialog.set_modal(true);
        dialog.set_destroy_with_parent(true);
        dialog.set_local_only(true);
        dialog.set_default_response(ResponseType::Accept);
        match picker {
            Picker::Save(name) => {
                dialog.set_current_name(name);
                dialog.set_do_overwrite_confirmation(true);
            }
            Picker::Open { filter, extension } => {
                let files = gtk::FileFilter::new();
                files.set_name(Some(filter));
                files.add_pattern(&format!("*.{extension}"));
                dialog.add_filter(files);
            }
            Picker::Folder => (),
        }
        let pending = Rc::new(Cell::new(Some(send)));
        let destroyed = pending.clone();
        dialog.connect_destroy(move |_| {
            drop(destroyed.take());
        });
        dialog.connect_response(move |dialog, response| {
            if let Some(send) = pending.take() {
                let choice = match response {
                    ResponseType::Cancel | ResponseType::DeleteEvent => FileChoice::Cancelled,
                    ResponseType::Accept
                        if dialog.file().is_some_and(|file| {
                            file.is_native() && file.has_uri_scheme("file")
                        }) =>
                    {
                        dialog
                            .filename()
                            .map_or(FileChoice::Failed, FileChoice::Selected)
                    }
                    _ => FileChoice::Failed,
                };
                // SAFETY: the selected path is owned and the dialog is not queried again.
                unsafe { dialog.destroy() };
                let _ = send.send(choice);
            }
        });
        dialog.show_all();
        dialog.present();
        if !dialog.is_mapped() {
            dialog.response(ResponseType::None);
        }
    })
    .await;
    file_result(choice)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn only_explicit_cancellation_returns_no_selection() {
        let expected = "Could not open the file picker";
        assert_eq!(file_result(Some(FileChoice::Cancelled)).unwrap(), None);
        assert_eq!(file_result(None).unwrap_err(), expected);
        assert_eq!(file_result(Some(FileChoice::Failed)).unwrap_err(), expected);
        for path in [
            std::path::PathBuf::from("smb://example.invalid/share"),
            std::path::PathBuf::from(std::ffi::OsString::from_vec(b"/invalid-\xff".to_vec())),
        ] {
            assert_eq!(
                file_result(Some(FileChoice::Selected(path))).unwrap_err(),
                expected
            );
        }
    }

    #[test]
    fn selection_is_not_resolved_or_rewritten() {
        let path = std::path::PathBuf::from("/home/User/Link to folder/../Résumé #1.ragtime");
        let chosen = file_result(Some(FileChoice::Selected(path.clone())))
            .unwrap()
            .unwrap();
        assert_eq!(chosen.as_os_str(), path.as_os_str());
    }
}

#[derive(Clone, Copy)]
pub enum Buttons {
    Notice,
    YesNo,
    Stop,
}

pub async fn show(
    app: &AppHandle,
    title: &'static str,
    text: impl Into<String>,
    buttons: Buttons,
) -> bool {
    show_message(app, title, text.into(), buttons).await
}

#[cfg(not(target_os = "linux"))]
async fn show_message(_: &AppHandle, title: &str, text: String, buttons: Buttons) -> bool {
    use rfd::{AsyncMessageDialog, MessageButtons, MessageDialogResult};
    let choices = match buttons {
        Buttons::Notice => MessageButtons::Ok,
        Buttons::YesNo => MessageButtons::YesNo,
        Buttons::Stop => {
            MessageButtons::OkCancelCustom("Keep working".into(), "Stop and quit".into())
        }
    };
    let answer = AsyncMessageDialog::new()
        .set_title(title)
        .set_description(text)
        .set_buttons(choices)
        .show()
        .await;
    match buttons {
        Buttons::YesNo => answer == MessageDialogResult::Yes,
        Buttons::Stop => answer == MessageDialogResult::Custom("Stop and quit".into()),
        Buttons::Notice => false,
    }
}

#[cfg(target_os = "linux")]
async fn show_message(
    app: &AppHandle,
    title: &'static str,
    text: String,
    buttons: Buttons,
) -> bool {
    let answer = on_main_thread(app, move |parent, send| {
        present(parent, title, &text, buttons, send)
    })
    .await;
    answer.unwrap_or_else(|| {
        eprintln!("Ragtime could not display the dialog: {title}");
        false
    })
}

#[cfg(target_os = "linux")]
async fn on_main_thread<T: Send + 'static>(
    app: &AppHandle,
    open: impl FnOnce(&gtk::ApplicationWindow, tokio::sync::oneshot::Sender<T>) + Send + 'static,
) -> Option<T> {
    use gtk::prelude::*;
    use tauri::Manager;
    static DIALOG: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _slot = DIALOG.lock().await;
    let (send, receive) = tokio::sync::oneshot::channel();
    let handle = app.clone();
    let dispatched = app.run_on_main_thread(move || {
        let Some(window) = handle.get_webview_window("main") else {
            return;
        };
        let Ok(parent) = window.gtk_window() else {
            return;
        };
        if !parent.is_visible() {
            parent.present();
        }
        open(&parent, send);
    });
    dispatched.ok()?;
    receive.await.ok()
}

#[cfg(target_os = "linux")]
fn present(
    parent: &gtk::ApplicationWindow,
    title: &str,
    text: &str,
    buttons: Buttons,
    send: tokio::sync::oneshot::Sender<bool>,
) {
    use gtk::{prelude::*, ResponseType};
    use std::{cell::Cell, rc::Rc};
    let dialog = gtk::MessageDialog::new(
        Some(parent),
        gtk::DialogFlags::MODAL | gtk::DialogFlags::DESTROY_WITH_PARENT,
        gtk::MessageType::Info,
        gtk::ButtonsType::None,
        title,
    );
    dialog.set_title(title);
    dialog.set_secondary_text(Some(text));
    let (safe, confirm) = match buttons {
        Buttons::Notice => ("OK", None),
        Buttons::YesNo => ("No", Some("Yes")),
        Buttons::Stop => ("Keep working", Some("Stop and quit")),
    };
    let default = dialog.add_button(safe, ResponseType::Cancel);
    if let Some(label) = confirm {
        dialog.add_button(label, ResponseType::Accept);
    }
    dialog.set_default_response(ResponseType::Cancel);
    let pending = Rc::new(Cell::new(Some(send)));
    let destroyed = pending.clone();
    dialog.connect_destroy(move |_| {
        if let Some(send) = destroyed.take() {
            let _ = send.send(false);
        }
    });
    dialog.connect_response(move |dialog, response| {
        if let Some(send) = pending.take() {
            // SAFETY: this callback never queries the widget after destruction.
            unsafe { dialog.destroy() };
            let _ = send.send(confirm.is_some() && response == ResponseType::Accept);
        }
    });
    dialog.show_all();
    default.grab_focus();
    dialog.present();
    if !dialog.is_mapped() {
        eprintln!("Ragtime could not show the dialog: {title}");
        dialog.response(ResponseType::Cancel);
    }
}
