//! Self-contained per-user installer & Windows autostart management (`HKCU\...\Run`).
//!
//! - Copies the standalone `.exe` into `%LOCALAPPDATA%\smart-t9\smart-t9.exe` (no admin needed).
//! - Gracefully closes any previously running copy via `WM_CLOSE` before replacing it (seamless upgrades).
//! - Registers/unregisters `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\SmartT9`.
//! - Supports `--install-silent`, `--no-install`, and `--uninstall`.

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr::{null, null_mut};
use std::thread;
use std::time::Duration;
use windows_sys::Win32::Foundation::{ERROR_SUCCESS, HWND};
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegDeleteValueW, RegOpenKeyExW, RegQueryValueExW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
    KEY_QUERY_VALUE, KEY_SET_VALUE, REG_SZ,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    DestroyWindow, FindWindowW, MessageBoxW, PostMessageW, IDYES, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION,
    MB_OK, MB_YESNO, WM_CLOSE,
};

const RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
const VALUE_NAME: &str = "SmartT9";
pub(crate) const CREATE_NO_WINDOW: u32 = 0x0800_0000;
pub(crate) const DETACHED_PROCESS: u32 = 0x0000_0008;

pub(crate) fn wide(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub fn install_dir() -> PathBuf {
    if let Some(local) = env::var_os("LOCALAPPDATA") {
        PathBuf::from(local).join("smart-t9")
    } else {
        env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    }
}

pub fn installed_exe_path() -> PathBuf {
    install_dir().join("smart-t9.exe")
}

pub fn is_running_from_install_dir() -> bool {
    let Ok(cur) = env::current_exe() else {
        return false;
    };
    let target = installed_exe_path();
    paths_equal_ci(&cur, &target)
}

fn paths_equal_ci(a: &Path, b: &Path) -> bool {
    let ca = fs::canonicalize(a).unwrap_or_else(|_| a.to_path_buf());
    let cb = fs::canonicalize(b).unwrap_or_else(|_| b.to_path_buf());
    ca.to_string_lossy().eq_ignore_ascii_case(&cb.to_string_lossy())
}

pub fn autostart_enabled() -> bool {
    unsafe {
        let mut hkey: HKEY = null_mut();
        let sub = wide(RUN_SUBKEY);
        if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_QUERY_VALUE, &mut hkey) != ERROR_SUCCESS {
            return false;
        }
        let val = wide(VALUE_NAME);
        let mut ty: u32 = 0;
        let mut len: u32 = 0;
        let rc = RegQueryValueExW(hkey, val.as_ptr(), null(), &mut ty, null_mut(), &mut len);
        RegCloseKey(hkey);
        rc == ERROR_SUCCESS && ty == REG_SZ && len > 2
    }
}

pub fn set_autostart(enabled: bool, target_exe: &Path) -> Result<(), String> {
    unsafe {
        let mut hkey: HKEY = null_mut();
        let sub = wide(RUN_SUBKEY);
        let rc = RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_SET_VALUE | KEY_QUERY_VALUE, &mut hkey);
        if rc != ERROR_SUCCESS {
            return Err(format!("RegOpenKeyExW failed: {rc}"));
        }
        let val = wide(VALUE_NAME);
        let result = if enabled {
            let quoted = format!("\"{}\"", target_exe.to_string_lossy());
            let wdata = wide(&quoted);
            let bytes_len = (wdata.len() * 2) as u32;
            let rc2 = RegSetValueExW(hkey, val.as_ptr(), 0, REG_SZ, wdata.as_ptr() as *const u8, bytes_len);
            if rc2 == ERROR_SUCCESS { Ok(()) } else { Err(format!("RegSetValueExW failed: {rc2}")) }
        } else {
            let rc2 = RegDeleteValueW(hkey, val.as_ptr());
            if rc2 == ERROR_SUCCESS || rc2 == 2 { Ok(()) } else { Err(format!("RegDeleteValueW failed: {rc2}")) }
        };
        RegCloseKey(hkey);
        result
    }
}

/// Ask any running `smart-t9` tray instance to flush state and exit gracefully.
pub fn request_running_exit() {
    unsafe {
        let cls = wide("SmartT9TrayClass");
        let hwnd = FindWindowW(cls.as_ptr(), null());
        if !hwnd.is_null() {
            PostMessageW(hwnd, WM_CLOSE, 0, 0);
        }
    }
}

fn copy_with_retry(src: &Path, dst: &Path) -> Result<(), String> {
    let mut last_err = String::new();
    for _ in 0..20 {
        match fs::copy(src, dst) {
            Ok(_) => return Ok(()),
            Err(e) => {
                last_err = e.to_string();
                thread::sleep(Duration::from_millis(150));
            }
        }
    }
    Err(last_err)
}

fn msgbox(title: &str, text: &str, flags: u32) {
    let wt = wide(title);
    let wm = wide(text);
    unsafe {
        MessageBoxW(null_mut(), wm.as_ptr(), wt.as_ptr(), flags);
    }
}

/// Handles `--uninstall`, `--no-install`, `--install-silent`, and normal first-run self-install.
/// Returns `true` if the caller should exit immediately, `false` to start the tray daemon.
pub fn handle_cli_or_install() -> bool {
    let args: Vec<String> = env::args().skip(1).collect();
    let flag_uninstall = args.iter().any(|a| a == "--uninstall");
    let flag_no_install = args.iter().any(|a| a == "--no-install");
    let flag_silent = args.iter().any(|a| a == "--install-silent");

    if flag_uninstall {
        let _ = set_autostart(false, &installed_exe_path());
        request_running_exit();
        thread::sleep(Duration::from_millis(300));
        let dir = install_dir();
        if dir.exists() {
            schedule_folder_delete(&dir);
        }
        msgbox("smart-t9", "smart-t9 отключён, автозапуск удалён.", MB_OK | MB_ICONINFORMATION);
        return true;
    }

    if flag_no_install || is_running_from_install_dir() {
        return false;
    }

    // Running from Downloads / Desktop / dist: self-install into %LOCALAPPDATA%\smart-t9\.
    let Ok(cur_exe) = env::current_exe() else {
        return false;
    };
    let dir = install_dir();
    let dst = installed_exe_path();

    request_running_exit();
    thread::sleep(Duration::from_millis(350));

    if let Err(e) = fs::create_dir_all(&dir) {
        if !flag_silent {
            msgbox("smart-t9 — ошибка", &format!("Не удалось создать папку установки:\n{e}"), MB_OK | MB_ICONERROR);
        }
        return false;
    }
    if let Err(e) = copy_with_retry(&cur_exe, &dst) {
        if !flag_silent {
            msgbox("smart-t9 — ошибка", &format!("Не удалось скопировать smart-t9.exe:\n{e}"), MB_OK | MB_ICONERROR);
        }
        return false;
    }
    let _ = set_autostart(true, &dst);

    let _ = Command::new(&dst)
        .current_dir(&dir)
        .creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW)
        .spawn();

    if !flag_silent {
        msgbox(
            "smart-t9 установлен",
            "smart-t9 установлен и уже запущен в трее (иконка у часов).\n\n\
             • Автозапуск с Windows включён\n\
             • Пауза / вкл: Ctrl+Alt+P\n\
             • Откатить любую автоправку: Backspace\n\
             • Удалить полностью: ПКМ по иконке в трее → «Удалить с ПК...»\n\n\
             Этот файл можно спокойно удалить.",
            MB_OK | MB_ICONINFORMATION,
        );
    }
    true
}

fn schedule_folder_delete(dir: &Path) {
    let path_str = dir.to_string_lossy();
    if path_str.contains('"') {
        return;
    }
    // Use /S with raw_arg so cmd.exe strips the outer quote pair cleanly on paths with spaces.
    let raw = format!("/D /S /C \"ping -n 3 127.0.0.1 >nul & rmdir /s /q \"{path_str}\"\"");
    let _ = Command::new("cmd")
        .raw_arg(&raw)
        .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS)
        .spawn();
}

/// Prompts the user to confirm removal, disables autostart, schedules cleanup, and destroys `hwnd`.
///
/// # Safety
/// `hwnd` must be a valid window handle owned by the calling thread (or null).
pub unsafe fn uninstall_from_tray(hwnd: HWND) -> bool {
    let wt = wide("smart-t9 — удаление");
    let wm = wide("Удалить smart-t9 с компьютера и убрать из автозагрузки?");
    let ans = MessageBoxW(null_mut(), wm.as_ptr(), wt.as_ptr(), MB_YESNO | MB_ICONQUESTION);
    if ans != IDYES {
        return false;
    }
    let _ = set_autostart(false, &installed_exe_path());
    if is_running_from_install_dir() {
        schedule_folder_delete(&install_dir());
    }
    DestroyWindow(hwnd);
    true
}
