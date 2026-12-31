# If no Ragtime window opens

Start Ragtime from a graphical desktop. If the display, desktop application or main window cannot initialize, look for `last-shell-failure.txt` in the following folder:

- Linux: `$XDG_DATA_HOME/com.ragtime.desktop/logs/`, normally `~/.local/share/com.ragtime.desktop/logs/`
- macOS: `~/Library/Application Support/com.ragtime.desktop/logs/`
- Windows: `%LOCALAPPDATA%\com.ragtime.desktop\logs\`

The file records only the latest shell startup failure, up to 8 KiB. It can contain local paths. It stays on your machine and is separate from the support details copied by the app. If the file cannot be written, a terminal launch shows the original error on standard error.
