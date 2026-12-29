// AJ Desktop — Tauri Main Entry
// Floating overlay with Cmd+/ global hotkey

use tauri::{
    Manager, WebviewUrl, WebviewWindowBuilder,
    tray::{TrayIconBuilder, TrayIconEvent, MouseButton, MouseButtonState},
    menu::{Menu, MenuItem},
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(|app| {
            // ── Create the floating overlay window ───────────────────────────
            let window = WebviewWindowBuilder::new(
                app,
                "main",
                // devUrl under `tauri dev`, the bundled frontend in packaged builds
                WebviewUrl::App("index.html".into()),
            )
            .title("AJ Assistant")
            .inner_size(700.0, 560.0)
            .decorations(false)          // No titlebar — pure floating HUD
            .transparent(true)           // Required for glassmorphism
            .always_on_top(true)         // Stays above all apps
            .skip_taskbar(true)          // Hidden from Dock
            .center()
            .visible(true)              // Show immediately on launch
            .build()?;

            // macOS vibrancy (native frosted glass blur effect)
            #[cfg(target_os = "macos")]
            {
                use tauri::TitleBarStyle;
                let _ = window.set_title_bar_style(TitleBarStyle::Overlay);
            }

            // ── Global Shortcut: Cmd+/ toggles the overlay ───────────────────
            let app_handle = app.handle().clone();
            let shortcut = Shortcut::new(Some(Modifiers::SUPER), Code::Slash);

            app.global_shortcut().on_shortcut(shortcut, move |_app, _sc, event| {
                if event.state == ShortcutState::Pressed {
                    let Some(win) = app_handle.get_webview_window("main") else { return };
                    if win.is_visible().unwrap_or(false) {
                        let _ = win.hide();
                    } else {
                        let _ = win.show();
                        let _ = win.set_focus();
                    }
                }
            })?;

            // ── System Tray icon ──────────────────────────────────────────────
            let quit_item  = MenuItem::with_id(app, "quit",  "Quit AJ",        true, None::<&str>)?;
            let show_item  = MenuItem::with_id(app, "show",  "Open AJ (⌘/)",  true, None::<&str>)?;
            let tray_menu  = Menu::with_items(app, &[&show_item, &quit_item])?;

            TrayIconBuilder::new()
                .icon(app.default_window_icon().unwrap().clone())
                .menu(&tray_menu)
                .tooltip("AJ Assistant")
                .on_tray_icon_event(|tray, event| {
                    // Left-click on tray icon also toggles the window
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            if win.is_visible().unwrap_or(false) {
                                let _ = win.hide();
                            } else {
                                let _ = win.show();
                                let _ = win.set_focus();
                            }
                        }
                    }
                })
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "quit" => app.exit(0),
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                    _ => {}
                })
                .build(app)?;

            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running AJ Desktop");
}
