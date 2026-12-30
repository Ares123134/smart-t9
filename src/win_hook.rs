//! Windows low-level keyboard hook and tray daemon.
//!
//! - Uses kernel event timestamps (`kb.time`, immune to hook thread stalls).
//! - Marks synthetic `SendInput` events with `OUR_EXTRA_INFO` and sends replacements
//!   synchronously inside the suppressed delimiter hook so following keystrokes stay ordered.
//! - Disk `sync_all()` runs only on the background saver thread off hook locks.
//! - Skips `UndoRecord` on `Enter` so chat apps do not resend messages on Backspace.
//! - Auto-bypasses true fullscreen foreground windows (`WH_MOUSE_LL` is off by default).
//! - Optional anonymous GitHub Releases update check (`check_updates = false` disables).
//! - Persists `user_state.bin` (`ST9U` v2), `keys_state.bin` (`ST9K` v2), and `config.ini` atomically.

use crate::adaptive::{write_bytes_atomic, KeyTimingTracker, UserProfile};
use crate::config::Config;
use crate::engine::{map_preceding_short_for_layout, EditKind};
use crate::smart_ctx::{analyze_lookback_ctx, analyze_word_ctx, NormContext};
use crate::hash::mix64;
use crate::install::{self, wide};
use crate::layout::{
    classify_char, detect_alpha_script, detect_script, is_en_layout_punct, is_trailing_sentence_punct,
    normalize_char, Script,
};
use crate::model::LanguageModel;
use crate::updater::{self, UpdateInfo, CURRENT_VERSION};
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;
use windows_sys::Win32::Foundation::{
    CloseHandle, FreeLibrary, GetLastError, ERROR_ALREADY_EXISTS, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, BitBlt, CreateBitmap, CreateCompatibleBitmap, CreateCompatibleDC, CreateFontW, CreateSolidBrush,
    DeleteDC, DeleteObject, DrawTextW, EndPaint, FillRect, FrameRect, GetMonitorInfoW, InvalidateRect,
    MonitorFromWindow, SelectObject, SetBkMode, SetTextColor, CLEARTYPE_QUALITY, CLIP_DEFAULT_PRECIS,
    DEFAULT_CHARSET, DEFAULT_PITCH, DT_CENTER, DT_LEFT, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, FF_SWISS,
    FW_NORMAL, FW_SEMIBOLD, MONITORINFO, MONITOR_DEFAULTTONEAREST, OUT_DEFAULT_PRECIS, PAINTSTRUCT, SRCCOPY,
    TRANSPARENT,
};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{
    CreateMutexW, GetCurrentProcess, OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetKeyState, GetKeyboardLayout, GetKeyboardLayoutList, SendInput, ToUnicodeEx, TrackMouseEvent,
    INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, TME_LEAVE, TRACKMOUSEEVENT,
    VK_BACK, VK_CAPITAL, VK_CONTROL, VK_DELETE, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_INSERT, VK_LBUTTON,
    VK_LCONTROL, VK_LEFT, VK_LMENU, VK_LWIN, VK_MENU, VK_NEXT, VK_PRIOR, VK_RBUTTON, VK_RCONTROL, VK_RETURN,
    VK_RIGHT, VK_RMENU, VK_RWIN, VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};
use windows_sys::Win32::UI::Shell::{
    SHQueryUserNotificationState, ShellExecuteW, Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP,
    NIIF_INFO, NIM_ADD, NIM_DELETE, NIM_MODIFY, NIN_BALLOONUSERCLICK, NOTIFYICONDATAW, QUNS_RUNNING_D3D_FULL_SCREEN,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CallNextHookEx, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, DrawIconEx, GetClassNameW, GetClipCursor, GetCursorInfo,
    GetCursorPos, GetForegroundWindow, GetGUIThreadInfo, GetMessageW, GetWindowLongW, GetWindowRect,
    GetWindowThreadProcessId, IsWindowVisible, IsZoomed, KillTimer, LoadCursorW, LoadImageW, MessageBoxW,
    PostMessageW, PostQuitMessage, RegisterClassW, SetForegroundWindow, SetTimer, SetWindowPos, SetWindowsHookExW,
    ShowWindow, SystemParametersInfoW, TrackPopupMenu, TranslateMessage, UnhookWindowsHookEx, CURSORINFO,
    CURSOR_SHOWING, DI_NORMAL, GUITHREADINFO, GWL_EXSTYLE, GWL_STYLE, HHOOK, HICON, HWND_TOPMOST, ICONINFO,
    IDC_ARROW, IDC_IBEAM, IMAGE_ICON, KBDLLHOOKSTRUCT, LLKHF_INJECTED, LR_DEFAULTCOLOR, MB_ICONINFORMATION, MB_OK,
    MF_CHECKED, MF_POPUP, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, SPI_GETWORKAREA, SWP_NOACTIVATE,
    SWP_SHOWWINDOW, SW_HIDE, SW_SHOW, SW_SHOWNOACTIVATE, SW_SHOWNORMAL, TPM_BOTTOMALIGN, TPM_LEFTALIGN,
    TPM_RETURNCMD, TPM_RIGHTBUTTON, WH_KEYBOARD_LL, WH_MOUSE_LL, WM_APP, WM_CLOSE, WM_DESTROY,
    WM_INPUTLANGCHANGEREQUEST, WM_KEYDOWN, WM_KEYUP, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MBUTTONDOWN, WM_MOUSEMOVE,
    WM_PAINT, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SYSKEYDOWN, WM_SYSKEYUP, WM_TIMER, WNDCLASSW, WS_CAPTION,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

const WM_TRAY: u32 = WM_APP + 1;
const WM_UPDATE_POPUP: u32 = WM_APP + 2;
const WM_MOUSELEAVE: u32 = 0x02A3;
const POPUP_W: i32 = 408;
const POPUP_H: i32 = 158;
const POPUP_DISMISS_TIMER: usize = 1;
const POPUP_ANIM_TIMER: usize = 2;
// Interactive button rects (client coordinates)
const BTN_PRI_X1: i32 = 22;
const BTN_PRI_Y1: i32 = 108;
const BTN_PRI_X2: i32 = 166;
const BTN_PRI_Y2: i32 = 140;
const BTN_SEC_X1: i32 = 178;
const BTN_SEC_Y1: i32 = 108;
const BTN_SEC_X2: i32 = 278;
const BTN_SEC_Y2: i32 = 140;
const BTN_CLS_X1: i32 = POPUP_W - 38;
const BTN_CLS_Y1: i32 = 10;
const BTN_CLS_X2: i32 = POPUP_W - 10;
const BTN_CLS_Y2: i32 = 38;

// Palette matched directly to `assets/banner.png` (matte graphite desk + muted sage switch + warm amber lights).
const COL_BG: u32 = 0x001A_1816;       // #16181A (BGR)
const COL_BORDER: u32 = 0x003F_3935;   // #35393F
const COL_SURFACE: u32 = 0x002A_2623;  // #23262A (keycap button)
const COL_SURFACE_H: u32 = 0x0036_302C;// #2C3036 (hover)
const COL_SAGE: u32 = 0x008A_A36F;     // #6FA38A (banner sage divider & legend)
const COL_SAGE_BTN: u32 = 0x0065_7F4B; // #4B7F65 (crisp readable primary button)
const COL_SAGE_H: u32 = 0x0079_955E;   // #5E9579 (hover)
const COL_TEXT: u32 = 0x00F1_EFEC;     // #ECEFF1
const COL_MUTED: u32 = 0x00A6_A09A;    // #9AA0A6
const COL_ERR: u32 = 0x006B_6BB8;      // #B86B6B (muted terracotta)

#[derive(Clone)]
enum PopupMode {
    Hidden,
    Checking,
    Available { ver: String, centered: bool },
    Downloading { ver: String, done: u64, total: u64, phase: &'static str },
    UpToDate,
    Error(String),
}
const ID_STATUS: usize = 1001;
const ID_TOGGLE_ENABLED: usize = 1002;
const ID_TOGGLE_TYPOS: usize = 1003;
const ID_TOGGLE_HARD_BLOCK: usize = 1004;
const ID_SHOW_STATS: usize = 1005;
const ID_OPEN_CONFIG: usize = 1006;
const ID_RELOAD_CONFIG: usize = 1007;
const ID_OPEN_DIR: usize = 1008;
const ID_EXIT: usize = 1009;
const ID_TOGGLE_AUTOSTART: usize = 1010;
const ID_UNINSTALL: usize = 1011;
const ID_CHECK_UPDATES: usize = 1012;
const ID_APPLY_UPDATE: usize = 1013;
const ID_TOGGLE_GAME_CHAT: usize = 1014;
const ID_TOGGLE_LAYOUT: usize = 1015;

const OUR_EXTRA_INFO: usize = 0x5354_3956_324D_4147; // "ST9V2MAG"

#[derive(Clone)]
enum Delim {
    Space,
    Return,
    Char(char),
}

enum SaverMsg {
    FlushNow,
    SaveConfig(String),
    Stop,
}

struct LiveWord {
    chars: Vec<char>,
    vks: Vec<u8>,
    gaps_ms: Vec<u32>,
    dirty: bool,
    had_overlap: bool,
    max_hold_ms: u32,
    last_hwnd: isize,
    last_fix: Option<UndoRecord>,
    /// Up to 2 preceding 1-2 char tokens separated by `Space` in the same window,
    /// used for retroactive layout swap (`z t,fk` -> `я ебал`, `z yt pyf.` -> `я не знаю`).
    prev_shorts: Vec<String>,
    /// Up to 5 recent clean/fixed words (normalized) in the same window for contextual S3 + look-back.
    prev_ctx_norm: Vec<Vec<char>>,
    /// Immediate preceding word raw text when separated by a single Space and NOT yet corrected.
    prev_for_lb: Option<String>,
}

struct UndoRecord {
    original: String,
    protect_word: String,
    fixed: String,
    delim: Delim,
    hwnd: isize,
    removed_vks_gaps: Vec<(u8, u32)>,
    revert_hkl: Option<isize>,
}

impl LiveWord {
    fn new() -> Self {
        Self {
            chars: Vec::with_capacity(40),
            vks: Vec::with_capacity(40),
            gaps_ms: Vec::with_capacity(40),
            dirty: false,
            had_overlap: false,
            max_hold_ms: 0,
            last_hwnd: 0,
            last_fix: None,
            prev_shorts: Vec::with_capacity(2),
            prev_ctx_norm: Vec::with_capacity(14),
            prev_for_lb: None,
        }
    }

    fn clear_word(&mut self) {
        self.chars.clear();
        self.vks.clear();
        self.gaps_ms.clear();
        self.dirty = false;
        self.had_overlap = false;
        self.max_hold_ms = 0;
    }

    fn clear_all(&mut self) {
        self.clear_word();
        self.last_fix = None;
        self.prev_shorts.clear();
        self.prev_ctx_norm.clear();
        self.prev_for_lb = None;
    }

    fn push_ctx_word(&mut self, word: &str) {
        let norm: Vec<char> = word.chars().map(normalize_char).collect();
        if norm.is_empty() || norm.len() > 28 {
            return;
        }
        if self.prev_ctx_norm.len() >= 13 {
            self.prev_ctx_norm.remove(0);
        }
        self.prev_ctx_norm.push(norm);
    }
}

struct HwndCache {
    hwnd: isize,
    excluded: bool,
}

struct AppState {
    base_dir: PathBuf,
    config_path: PathBuf,
    user_path: PathBuf,
    keys_path: PathBuf,
    model: Arc<LanguageModel>,
    config: Mutex<Config>,
    timing: KeyTimingTracker,
    user: Mutex<UserProfile>,
    word: Mutex<LiveWord>,
    hwnd_cache: Mutex<HwndCache>,
    saver_tx: mpsc::Sender<SaverMsg>,

    enabled: AtomicBool,
    autocorrect: AtomicBool,
    autofix_layout: AtomicBool,
    hard_block: AtomicBool,
    chatter_block_space: AtomicBool,
    fullscreen_bypass: AtomicBool,
    smart_game_chat: AtomicBool,
    check_updates: AtomicBool,
    debug_log: AtomicBool,
    running: AtomicBool,

    /// Cached fullscreen state refreshed every ~2s on the saver thread.
    is_fullscreen: AtomicBool,
    last_tip_hash: AtomicU64,

    /// Lightweight GitHub Releases update state (never blocks keyboard hook).
    available_update: Mutex<Option<UpdateInfo>>,
    last_notified_tag: Mutex<String>,
    update_checking: AtomicBool,
    updating: AtomicBool,
    popup_hwnd: AtomicIsize,
    popup_mode: Mutex<PopupMode>,
    popup_hover: std::sync::atomic::AtomicU8,
    popup_anim_step: AtomicU32,

    total_typos_fixed: AtomicU64,
    total_chatter_collapses: AtomicU64,
    total_undos_live: AtomicU64,
    tray_hwnd: AtomicIsize,
    hotkey_down: AtomicBool,
}

static APP: OnceLock<Arc<AppState>> = OnceLock::new();
static KB_HOOK: AtomicIsize = AtomicIsize::new(0);
static MOUSE_HOOK: AtomicIsize = AtomicIsize::new(0);

pub fn current_working_set_mb() -> f64 {
    unsafe {
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            return pmc.WorkingSetSize as f64 / (1024.0 * 1024.0);
        }
    }
    0.0
}

/// Checks whether the ACTIVE foreground window is genuinely a fullscreen app/game.
/// Intentionally ignores global `QUNS_BUSY` so transparent HUD overlays (e.g. click-through
/// helpers) and fullscreen windows on a secondary monitor never kill typing on the active screen.
fn is_foreground_fullscreen(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }
    unsafe {
        // Ignore transparent / tool / no-activate overlays.
        let exstyle = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if (exstyle & (WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)) != 0 {
            return false;
        }
        // Ignore normal maximized windows or windows with a title bar.
        let style = GetWindowLongW(hwnd, GWL_STYLE) as u32;
        if IsZoomed(hwnd) != 0 || (style & WS_CAPTION) != 0 {
            return false;
        }
        // Ignore Windows desktop/shell surfaces and Chromium/Electron apps (F11 browser/IDE/Discord).
        let mut cls = [0u16; 64];
        let clen = GetClassNameW(hwnd, cls.as_mut_ptr(), cls.len() as i32);
        if clen > 0 {
            let name = String::from_utf16_lossy(&cls[..clen as usize]);
            if matches!(
                name.as_str(),
                "Progman"
                    | "WorkerW"
                    | "Shell_TrayWnd"
                    | "Shell_SecondaryTrayWnd"
                    | "Windows.UI.Core.CoreWindow"
                    | "Chrome_WidgetWin_1"
            ) {
                return false;
            }
        }
        // Confirm the active window actually covers its entire monitor (handles both
        // exclusive D3D fullscreen and borderless fullscreen games).
        let mut wr: RECT = std::mem::zeroed();
        if GetWindowRect(hwnd, &mut wr) == 0 {
            return false;
        }
        let mon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        if mon.is_null() {
            return false;
        }
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(mon, &mut mi) == 0 {
            return false;
        }
        let mr = mi.rcMonitor;
        let covers_monitor = wr.left <= mr.left && wr.top <= mr.top && wr.right >= mr.right && wr.bottom >= mr.bottom;
        if covers_monitor {
            return true;
        }
        let mut state: i32 = 0;
        if SHQueryUserNotificationState(&mut state) == 0 && state == QUNS_RUNNING_D3D_FULL_SCREEN {
            return true;
        }
    }
    false
}

fn query_is_fullscreen() -> bool {
    let hwnd = unsafe { GetForegroundWindow() };
    is_foreground_fullscreen(hwnd)
}

fn query_exe_name_lower(hwnd: HWND) -> Option<String> {
    if hwnd.is_null() {
        return None;
    }
    unsafe {
        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, &mut pid);
        if pid == 0 {
            return None;
        }
        let proc_handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if proc_handle.is_null() {
            return None;
        }
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(proc_handle, 0, buf.as_mut_ptr(), &mut len);
        CloseHandle(proc_handle);
        if ok == 0 || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..len as usize]);
        let name = full.rsplit(['\\', '/']).next()?.to_ascii_lowercase();
        Some(name)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindowMode {
    Normal,
    GameChatGate,
    Excluded,
}

#[derive(Clone, Copy)]
struct GameChatProbe {
    cursor_showing: bool,
    is_ibeam: bool,
    cursor_locked_tiny: bool,
}

fn probe_game_chat_state() -> GameChatProbe {
    unsafe {
        let mut ci: CURSORINFO = std::mem::zeroed();
        ci.cbSize = std::mem::size_of::<CURSORINFO>() as u32;
        let ok = GetCursorInfo(&mut ci) != 0;
        let cursor_showing = ok && (ci.flags & CURSOR_SHOWING) != 0;
        let ibeam = LoadCursorW(null_mut(), IDC_IBEAM);
        let is_ibeam = cursor_showing && !ibeam.is_null() && ci.hCursor == ibeam;
        let mut cr: RECT = std::mem::zeroed();
        let cursor_locked_tiny = GetClipCursor(&mut cr) != 0
            && (cr.right - cr.left) <= 16
            && (cr.bottom - cr.top) <= 16;
        GameChatProbe {
            cursor_showing,
            is_ibeam,
            cursor_locked_tiny,
        }
    }
}

/// Pure gate decision for experimental zero-injection game-chat mode (unit-tested in CLI).
pub fn game_chat_allows(
    cursor_showing: bool,
    cursor_locked_tiny: bool,
    is_ibeam: bool,
    had_overlap: bool,
    max_hold_ms: u32,
    posterior_gain: f32,
) -> bool {
    if !cursor_showing || cursor_locked_tiny || had_overlap {
        return false;
    }
    let max_allowed_hold = if is_ibeam { 350 } else { 220 };
    if max_hold_ms >= max_allowed_hold {
        return false;
    }
    let min_gain = if is_ibeam { 4.0 } else { 6.0 };
    posterior_gain >= min_gain
}

fn window_mode(app: &AppState, hwnd: HWND) -> WindowMode {
    let hval = hwnd as isize;
    if hval == 0 {
        return WindowMode::Excluded;
    }
    let fs_bypass = app.fullscreen_bypass.load(Ordering::Relaxed);
    let game_chat = app.smart_game_chat.load(Ordering::Relaxed);
    let mut cache_hit = false;
    let mut cached_excluded = false;
    if let Ok(cache) = app.hwnd_cache.lock() {
        if cache.hwnd == hval {
            cache_hit = true;
            cached_excluded = cache.excluded;
        }
    }
    let (excluded, fullscreen) = if cache_hit {
        (cached_excluded, fs_bypass && app.is_fullscreen.load(Ordering::Relaxed))
    } else {
        let exe = query_exe_name_lower(hwnd);
        let exc = match (&exe, app.config.lock()) {
            (Some(name), Ok(cfg)) => cfg.is_excluded_exe(name),
            _ => false,
        };
        let fs = fs_bypass && is_foreground_fullscreen(hwnd);
        app.is_fullscreen.store(fs, Ordering::Relaxed);
        if let Ok(mut cache) = app.hwnd_cache.lock() {
            cache.hwnd = hval;
            cache.excluded = exc;
        }
        (exc, fs)
    };
    if excluded {
        WindowMode::Excluded
    } else if fullscreen {
        if game_chat {
            WindowMode::GameChatGate
        } else {
            WindowMode::Excluded
        }
    } else {
        WindowMode::Normal
    }
}

#[inline]
fn key_down(vk: u16) -> bool {
    unsafe { (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 }
}

#[inline]
fn mouse_clicked_since_last() -> bool {
    unsafe {
        let l = GetAsyncKeyState(VK_LBUTTON as i32) as u16;
        let r = GetAsyncKeyState(VK_RBUTTON as i32) as u16;
        (l & 1) != 0 || (r & 1) != 0
    }
}

/// Return the actual focused child window (falling back to foreground `hwnd`) and its thread ID.
unsafe fn focused_window_and_tid(fg_hwnd: HWND) -> (HWND, u32) {
    let mut gui: GUITHREADINFO = std::mem::zeroed();
    gui.cbSize = std::mem::size_of::<GUITHREADINFO>() as u32;
    let fg_tid = GetWindowThreadProcessId(fg_hwnd, null_mut());
    if GetGUIThreadInfo(fg_tid, &mut gui) != 0 && !gui.hwndFocus.is_null() {
        let focus_tid = GetWindowThreadProcessId(gui.hwndFocus, null_mut());
        return (gui.hwndFocus, if focus_tid != 0 { focus_tid } else { fg_tid });
    }
    (fg_hwnd, fg_tid)
}

fn translate_vk(vk: u32, scan: u32, hwnd: HWND) -> Option<char> {
    unsafe {
        let mut state = [0u8; 256];
        if key_down(VK_SHIFT) {
            state[VK_SHIFT as usize] = 0x80;
        }
        if key_down(VK_CONTROL) || key_down(VK_LCONTROL) || key_down(VK_RCONTROL) {
            state[VK_CONTROL as usize] = 0x80;
        }
        if key_down(VK_MENU) || key_down(VK_LMENU) || key_down(VK_RMENU) {
            state[VK_MENU as usize] = 0x80;
        }
        if (GetKeyState(VK_CAPITAL as i32) & 1) != 0 {
            state[VK_CAPITAL as usize] = 0x01;
        }
        let (_, tid) = focused_window_and_tid(hwnd);
        let hkl = GetKeyboardLayout(tid);
        let mut out = [0u16; 4];
        let n = ToUnicodeEx(vk, scan, state.as_ptr(), out.as_mut_ptr(), out.len() as i32, 4, hkl);
        if n == 1 {
            return char::from_u32(out[0] as u32);
        }
        None
    }
}

#[inline]
fn is_en_layout_punct_vk(vk: u8) -> bool {
    // Physical OEM keys that produce Cyrillic letters on ЙЦУКЕН:
    // `;:` (0xBA), `,<` (0xBC), `.>` (0xBE), `` `~ `` (0xC0), `[{` (0xDB), `]}` (0xDD), `'"` (0xDE).
    // Excludes Russian-layout punctuation on number/slash keys (`"` = Shift+2, `;` = Shift+4, `:` = Shift+6, `,`/`.` = OEM_2).
    matches!(vk, 0xBA | 0xBC | 0xBE | 0xC0 | 0xDB | 0xDD | 0xDE)
}

#[inline]
fn is_never_block_vk(vk: u8) -> bool {
    matches!(
        vk as u16,
        VK_BACK
            | VK_DELETE
            | VK_RETURN
            | VK_TAB
            | VK_ESCAPE
            | VK_INSERT
            | VK_LEFT
            | VK_RIGHT
            | VK_UP
            | VK_DOWN
            | VK_HOME
            | VK_END
            | VK_PRIOR
            | VK_NEXT
            | VK_SHIFT
            | VK_CONTROL
            | VK_LCONTROL
            | VK_RCONTROL
            | VK_MENU
            | VK_LMENU
            | VK_RMENU
            | VK_LWIN
            | VK_RWIN
            | VK_CAPITAL
            | 0xA0..=0xA5
            | 0x70..=0x87
    )
}

#[inline]
fn make_vk_input(vk: u16, key_up: bool) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: if key_up { KEYEVENTF_KEYUP } else { 0 },
                time: 0,
                dwExtraInfo: OUR_EXTRA_INFO,
            },
        },
    }
}

#[inline]
fn make_unicode_input(code_unit: u16, key_up: bool) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: 0,
                wScan: code_unit,
                dwFlags: KEYEVENTF_UNICODE | if key_up { KEYEVENTF_KEYUP } else { 0 },
                time: 0,
                dwExtraInfo: OUR_EXTRA_INFO,
            },
        },
    }
}

/// Synchronous atomic `SendInput` batch tagged with `OUR_EXTRA_INFO` so injected keys
/// are ordered strictly ahead of the next physical keystroke (returns `true` only if all events were accepted).
fn send_replace_sync(backspaces: usize, text: &str, delim: &Delim) -> bool {
    let mut inputs: Vec<INPUT> = Vec::with_capacity((backspaces + text.len() + 2) * 2);
    for _ in 0..backspaces {
        inputs.push(make_vk_input(VK_BACK, false));
        inputs.push(make_vk_input(VK_BACK, true));
    }
    for u in text.encode_utf16() {
        inputs.push(make_unicode_input(u, false));
        inputs.push(make_unicode_input(u, true));
    }
    match delim {
        Delim::Space => {
            inputs.push(make_vk_input(VK_SPACE, false));
            inputs.push(make_vk_input(VK_SPACE, true));
        }
        Delim::Return => {
            inputs.push(make_vk_input(VK_RETURN, false));
            inputs.push(make_vk_input(VK_RETURN, true));
        }
        Delim::Char(ch) => {
            let mut buf = [0u16; 2];
            for u in ch.encode_utf16(&mut buf).iter().copied() {
                inputs.push(make_unicode_input(u, false));
                inputs.push(make_unicode_input(u, true));
            }
        }
    }
    if inputs.is_empty() {
        return true;
    }
    let expected = inputs.len() as u32;
    let sent = unsafe { SendInput(expected, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32) };
    sent == expected
}

/// Switch the focused window's input layout to `target` and return the previous `HKL`
/// if a layout change request was actually posted (so undo restores the exact original HKL).
unsafe fn switch_window_layout(fg_hwnd: HWND, target: Script) -> Option<isize> {
    let target_lang: u16 = match target {
        Script::Cyrillic => 0x19, // LANG_RUSSIAN
        Script::Latin => 0x09,    // LANG_ENGLISH
        Script::Other => return None,
    };
    let (target_hwnd, tid) = focused_window_and_tid(fg_hwnd);
    let cur_hkl = GetKeyboardLayout(tid);
    let cur_primary = ((cur_hkl as usize & 0xFFFF) as u16) & 0x03FF;
    if cur_primary == target_lang {
        return None;
    }
    let count = GetKeyboardLayoutList(0, null_mut());
    if count <= 0 || count > 32 {
        return None;
    }
    let mut list = vec![null_mut(); count as usize];
    let got = GetKeyboardLayoutList(count, list.as_mut_ptr());
    for hkl in list.into_iter().take(got.max(0) as usize) {
        let lang_id = (hkl as usize & 0xFFFF) as u16;
        if (lang_id & 0x03FF) == target_lang {
            let posted = PostMessageW(target_hwnd, WM_INPUTLANGCHANGEREQUEST, 0, hkl as isize);
            return if posted != 0 { Some(cur_hkl as isize) } else { None };
        }
    }
    None
}

fn handle_word_boundary(app: &AppState, hwnd: HWND, delim: Delim, game_chat_mode: bool, ev_time_ms: u32) -> bool {
    let hval = hwnd as isize;
    let (original, vks, gaps, dirty, had_overlap, mut max_hold_ms, prev_ctx_snap, prev_for_lb) = {
        let Ok(mut w) = app.word.lock() else { return false };
        if w.last_hwnd != hval || w.chars.is_empty() {
            // Clear `last_fix` too so a second Space/Enter followed by Backspace
            // never reverts the already-accepted correction!
            w.clear_all();
            w.last_hwnd = hval;
            return false;
        }
        let orig: String = w.chars.iter().collect();
        let vks = w.vks.clone();
        let gaps = w.gaps_ms.clone();
        let dirty = w.dirty;
        let overlap = w.had_overlap;
        let max_h = w.max_hold_ms;
        let ctx_s = w.prev_ctx_norm.clone();
        let lb_s = w.prev_for_lb.take();
        w.clear_word();
        (orig, vks, gaps, dirty, overlap, max_h, ctx_s, lb_s)
    };

    if dirty {
        if let Ok(mut w) = app.word.lock() {
            w.last_fix = None;
            w.prev_shorts.clear();
            w.prev_for_lb = None;
            w.prev_ctx_norm.clear();
        }
        return false;
    }

    let chat_probe = if game_chat_mode {
        for &k in &vks {
            if app.timing.is_key_down(k) {
                max_hold_ms = max_hold_ms.max(app.timing.key_hold_ms(k, ev_time_ms));
            }
        }
        let p = probe_game_chat_state();
        if !p.cursor_showing || p.cursor_locked_tiny {
            return false;
        }
        Some(p)
    } else {
        None
    };

    // For `.` after Latin words, skip so filenames/domains (`config.ini`, `example.com`) stay intact.
    if matches!(delim, Delim::Char('.')) && original.chars().all(|c| c.is_ascii_alphabetic()) {
        if let Ok(mut w) = app.word.lock() {
            w.prev_shorts.clear();
            w.prev_for_lb = None;
        }
        return false;
    }

    let cfg_snapshot = match app.config.lock() {
        Ok(c) => c.clone(),
        Err(_) => return false,
    };

    let (result, _used_nn) = {
        let Ok(user) = app.user.lock() else { return false };
        let slices: Vec<&[char]> = prev_ctx_snap.iter().map(|v| v.as_slice()).collect();
        let ctx = NormContext::from_left_slices(&slices, slices.len() < 12, None, false);
        analyze_word_ctx(&original, &gaps, ctx, &cfg_snapshot, &app.model, &user, &app.timing)
    };

    if let Some(corr) = result.correction {
        if let Some(p) = chat_probe {
            if !game_chat_allows(p.cursor_showing, p.cursor_locked_tiny, p.is_ibeam, had_overlap, max_hold_ms, corr.posterior_gain) {
                if let Ok(mut w) = app.word.lock() {
                    w.prev_shorts.clear();
                }
                return false;
            }
        }

        let target_layout_script = if corr.kind == EditKind::LayoutSwap {
            let fixed_chars: Vec<char> = corr.fixed.chars().collect();
            Some(detect_alpha_script(&fixed_chars))
        } else {
            None
        };

        // Retroactively include up to 2 preceding 1-2 char tokens (`z t,fk` -> `я ебал`).
        let mut combined_orig = corr.original.clone();
        let mut combined_fixed = corr.fixed.clone();
        let prev_tokens = app
            .word
            .lock()
            .map(|mut w| std::mem::take(&mut w.prev_shorts))
            .unwrap_or_default();
        if let Some(t_script) = target_layout_script {
            if !game_chat_mode && t_script != Script::Other && !prev_tokens.is_empty() {
                if let Ok(user) = app.user.lock() {
                    let mut matched: Vec<(&str, String)> = Vec::new();
                    for raw_prev in prev_tokens.iter().rev() {
                        if let Some(mapped) = map_preceding_short_for_layout(raw_prev, t_script, &app.model, &user) {
                            matched.push((raw_prev.as_str(), mapped));
                        } else {
                            break;
                        }
                    }
                    if !matched.is_empty() {
                        matched.reverse();
                        let mut o = String::new();
                        let mut f = String::new();
                        for (ro, rf) in matched {
                            o.push_str(ro);
                            o.push(' ');
                            f.push_str(&rf);
                            f.push(' ');
                        }
                        o.push_str(&corr.original);
                        f.push_str(&corr.fixed);
                        combined_orig = o;
                        combined_fixed = f;
                    }
                }
            }
        }

        let bs = combined_orig.chars().count();
        let ok = send_replace_sync(bs, &combined_fixed, &delim);
        if !ok {
            if let Ok(mut w) = app.word.lock() {
                w.last_fix = None;
            }
            if app.debug_log.load(Ordering::Relaxed) {
                eprintln!("[smart-t9] SendInput incomplete/blocked (UIPI or game filter) for '{}' -> '{}'", combined_orig, combined_fixed);
            }
            return false;
        }

        let is_collapse = matches!(corr.kind, EditKind::DoubleCollapse | EditKind::MultiCollapse);
        if is_collapse {
            app.total_chatter_collapses.fetch_add(1, Ordering::Relaxed);
        } else {
            app.total_typos_fixed.fetch_add(1, Ordering::Relaxed);
        }

        let mut removed_vks_gaps = Vec::new();
        for &idx in &corr.removed_indices {
            if let (Some(&vk), Some(&g)) = (vks.get(idx), gaps.get(idx)) {
                app.timing.report_confirmed_double_typo(vk, g);
                removed_vks_gaps.push((vk, g));
            }
        }

        if app.debug_log.load(Ordering::Relaxed) {
            eprintln!(
                "[smart-t9] FIX '{}' -> '{}' ({:?}, post={:.2}, timing={:.2}, game_chat={})",
                combined_orig, combined_fixed, corr.kind, corr.posterior_gain, corr.timing_bonus, game_chat_mode
            );
        }

        let revert_hkl = if let Some(target_script) = target_layout_script {
            unsafe { switch_window_layout(hwnd, target_script) }
        } else {
            None
        };

        // Track corrected word(s) in live context (supports multi-word Split!); reset look-back chain after immediate fix.
        if let Ok(mut w) = app.word.lock() {
            if matches!(delim, Delim::Return | Delim::Char('.' | '!' | '?')) {
                w.prev_ctx_norm.clear();
            } else {
                for part in combined_fixed.split_whitespace() {
                    w.push_ctx_word(part);
                }
            }
            w.prev_for_lb = None;
        }

        // Skip recording Undo on Enter because chat apps have already sent the message.
        if cfg_snapshot.undo_enabled && !matches!(delim, Delim::Return) {
            let protect_word = corr
                .original
                .trim_end_matches(is_trailing_sentence_punct)
                .to_string();
            let protect_word = if protect_word.is_empty() { corr.original } else { protect_word };
            if let Ok(mut w) = app.word.lock() {
                w.last_fix = Some(UndoRecord {
                    original: combined_orig,
                    protect_word,
                    fixed: combined_fixed,
                    delim: delim.clone(),
                    hwnd: hval,
                    removed_vks_gaps,
                    revert_hkl,
                });
            }
        } else if let Ok(mut w) = app.word.lock() {
            w.last_fix = None;
        }

        return true;
    }

    // Retroactive look-back check on the immediately preceding word using `original` as right context
    // (`я е знаю` -> `я не знаю`, `мне нравиться очень` -> `мне нравится очень`, `в течении года` -> `в течение года`).
    if !game_chat_mode && !matches!(delim, Delim::Return) && app.model.lookback_view().is_some() {
        if let Some(ref prev_orig) = prev_for_lb {
            let right_norm: Vec<char> = original.chars().map(normalize_char).collect();
            // `prev_ctx_snap` ends with `prev_orig`; tokens before it are `left`.
            let before_len = prev_ctx_snap.len().saturating_sub(1);
            let before: Vec<&[char]> = prev_ctx_snap[..before_len].iter().map(|v| v.as_slice()).collect();
            let lb_ctx = NormContext::from_left_slices(&before, before.len() < 12, Some(right_norm.as_slice()), false);
            let lb_corr = {
                let Ok(user) = app.user.lock() else { return false };
                analyze_lookback_ctx(prev_orig, lb_ctx, &cfg_snapshot, &app.model, &user, &app.timing)
            };
            if let Some(corr) = lb_corr {
                let bs = prev_orig.chars().count() + 1 + original.chars().count();
                let combined_orig = format!("{prev_orig} {original}");
                let is_merge = corr.kind == EditKind::Merge;
                let combined_fixed = if is_merge {
                    corr.fixed.clone()
                } else {
                    format!("{} {original}", corr.fixed)
                };
                if send_replace_sync(bs, &combined_fixed, &delim) {
                    app.total_typos_fixed.fetch_add(1, Ordering::Relaxed);
                    if app.debug_log.load(Ordering::Relaxed) {
                        eprintln!(
                            "[smart-t9] LOOKBACK '{}' -> '{}' ({:?}, logit={:.2})",
                            combined_orig, combined_fixed, corr.kind, corr.posterior_gain
                        );
                    }
                    if let Ok(mut w) = app.word.lock() {
                        if matches!(delim, Delim::Char('.' | '!' | '?')) {
                            w.prev_ctx_norm.clear();
                            w.prev_for_lb = None;
                        } else if is_merge {
                            if let Some(last) = w.prev_ctx_norm.last_mut() {
                                *last = corr.fixed.chars().map(normalize_char).collect();
                            }
                            w.prev_for_lb = None;
                        } else {
                            if let Some(last) = w.prev_ctx_norm.last_mut() {
                                *last = corr.fixed.chars().map(normalize_char).collect();
                            }
                            w.push_ctx_word(&original);
                            w.prev_for_lb = if matches!(delim, Delim::Space) { Some(original.clone()) } else { None };
                        }
                        if cfg_snapshot.undo_enabled {
                            w.last_fix = Some(UndoRecord {
                                original: combined_orig,
                                protect_word: prev_orig.clone(),
                                fixed: combined_fixed,
                                delim: delim.clone(),
                                hwnd: hval,
                                removed_vks_gaps: Vec::new(),
                                revert_hkl: None,
                            });
                        }
                    }
                    return true;
                }
            }
        }
    }

    // Update rolling sentence context (cleared on Return/sentence end).
    if let Ok(mut w) = app.word.lock() {
        if matches!(delim, Delim::Return | Delim::Char('.' | '!' | '?')) {
            w.prev_ctx_norm.clear();
            w.prev_for_lb = None;
        } else if matches!(delim, Delim::Space) {
            w.push_ctx_word(&original);
            w.prev_for_lb = Some(original.clone());
        } else {
            w.push_ctx_word(&original);
            w.prev_for_lb = None;
        }
    }

    // Buffer 1-2 char alphabetic tokens before `Space` for retroactive layout swap (`z t,fk` -> `я ебал`).
    let orig_len = original.chars().count();
    if let Ok(mut w) = app.word.lock() {
        let can_keep_short = !game_chat_mode
            && cfg_snapshot.autofix_layout
            && matches!(delim, Delim::Space)
            && (1..=2).contains(&orig_len)
            && original.chars().any(|c| c.is_alphabetic());
        if can_keep_short {
            if w.prev_shorts.len() >= 2 {
                w.prev_shorts.remove(0);
            }
            w.prev_shorts.push(original.clone());
        } else {
            w.prev_shorts.clear();
        }
    }

    // Only learn UNKNOWN words into `accept_slots` outside game-chat gate (never pollute with WASD!),
    // and only when autocorrect is actually ON.
    if !game_chat_mode && cfg_snapshot.autocorrect_typos && !result.typed_known && orig_len >= 2 {
        let mut norm = [0 as char; 40];
        let mut n = 0usize;
        for c in original.chars() {
            if n < 40 {
                norm[n] = normalize_char(c);
                n += 1;
            }
        }
        if detect_script(&norm[..n]) != Script::Other {
            if let Ok(mut user) = app.user.lock() {
                user.record_unknown_accept(&norm[..n]);
            }
        }
    }

    if app.debug_log.load(Ordering::Relaxed) {
        if let Some(reason) = result.skipped_reason {
            eprintln!("[smart-t9] SKIP '{}' ({})", original, reason);
        }
    }
    false
}

unsafe extern "system" fn keyboard_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code < 0 {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }
    let kb = &*(lparam as *const KBDLLHOOKSTRUCT);
    if kb.dwExtraInfo == OUR_EXTRA_INFO || (kb.flags & LLKHF_INJECTED) != 0 {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }
    let Some(app) = APP.get() else {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    };

    let msg = wparam as u32;
    let vk_u32 = kb.vkCode;
    let vk = (vk_u32 & 0xFF) as u8;
    let ev_time_ms = kb.time; // kernel event timestamp (immune to hook thread stalls!)

    let is_down_msg = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
    let is_up_msg = msg == WM_KEYUP || msg == WM_SYSKEYUP;

    // Global pause hotkey: Ctrl+Alt+P
    if is_down_msg && vk == b'P' && key_down(VK_CONTROL) && key_down(VK_MENU) {
        if !app.hotkey_down.swap(true, Ordering::Relaxed) {
            toggle_enabled(app);
        }
        return 1;
    }
    if is_up_msg && vk == b'P' {
        app.hotkey_down.store(false, Ordering::Relaxed);
    }

    if is_up_msg {
        if app.is_fullscreen.load(Ordering::Relaxed) && app.smart_game_chat.load(Ordering::Relaxed) {
            let hold = app.timing.key_hold_ms(vk, ev_time_ms);
            if hold > 0 {
                if let Ok(mut w) = app.word.lock() {
                    if w.vks.contains(&vk) {
                        w.max_hold_ms = w.max_hold_ms.max(hold);
                    }
                }
            }
        }
        app.timing.on_keyup(vk, ev_time_ms);
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }
    if !is_down_msg {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    if !app.enabled.load(Ordering::Relaxed) {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    let hwnd = GetForegroundWindow();
    let wmode = window_mode(app, hwnd);
    if wmode == WindowMode::Excluded {
        if let Ok(mut w) = app.word.lock() {
            w.clear_all();
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }
    let game_chat_mode = wmode == WindowMode::GameChatGate;

    // Track focus change & clear stuck `is_down` flags across app switches.
    let hval = hwnd as isize;
    let clicked = MOUSE_HOOK.load(Ordering::Relaxed) == 0 && mouse_clicked_since_last();
    let mut focus_changed = false;
    if let Ok(mut w) = app.word.lock() {
        if w.last_hwnd != hval {
            w.clear_all();
            w.last_hwnd = hval;
            focus_changed = true;
        } else if clicked {
            w.clear_all();
        }
    }
    if focus_changed {
        app.timing.clear_down_states();
    } else if clicked {
        app.timing.reset_last_pressed();
    }

    let ctrl = key_down(VK_CONTROL) || key_down(VK_LCONTROL) || key_down(VK_RCONTROL);
    let alt = key_down(VK_MENU) || key_down(VK_LMENU) || key_down(VK_RMENU);
    let win = key_down(VK_LWIN) || key_down(VK_RWIN);
    if ctrl || alt || win || (vk as u16 == VK_INSERT && key_down(VK_SHIFT)) {
        app.timing.reset_last_pressed();
        if let Ok(mut w) = app.word.lock() {
            w.clear_all();
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    if matches!(
        vk as u16,
        VK_LEFT | VK_RIGHT | VK_UP | VK_DOWN | VK_HOME | VK_END | VK_PRIOR | VK_NEXT | VK_TAB | VK_ESCAPE | VK_DELETE
    ) {
        app.timing.reset_last_pressed();
        if let Ok(mut w) = app.word.lock() {
            w.clear_all();
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    if vk as u16 == VK_BACK {
        app.timing.on_backspace(ev_time_ms);
        app.timing.reset_last_pressed();
        let undo_opt = {
            let Ok(mut w) = app.word.lock() else {
                return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
            };
            if w.chars.is_empty() && w.last_fix.is_some() {
                let u = w.last_fix.take();
                w.prev_shorts.clear();
                w.prev_for_lb = None;
                if u.as_ref().is_some_and(|rec| rec.hwnd == hval) { u } else { None }
            } else {
                w.last_fix = None;
                if w.chars.is_empty() {
                    w.prev_shorts.clear();
                    w.prev_for_lb = None;
                    w.prev_ctx_norm.clear();
                }
                w.chars.pop();
                w.vks.pop();
                w.gaps_ms.pop();
                None
            }
        };
        if let Some(u) = undo_opt {
            app.total_undos_live.fetch_add(1, Ordering::Relaxed);
            for (rvk, rgap) in &u.removed_vks_gaps {
                app.timing.report_undo_on_key(*rvk, *rgap);
            }
            let norm: Vec<char> = u.protect_word.chars().map(normalize_char).collect();
            if let Ok(mut user) = app.user.lock() {
                user.record_undo_protect(&norm);
            }
            if app.debug_log.load(Ordering::Relaxed) {
                eprintln!("[smart-t9] UNDO '{}' -> '{}' (protected)", u.fixed, u.original);
            }
            let bs = u.fixed.chars().count() + 1;
            if !send_replace_sync(bs, &u.original, &u.delim) {
                return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
            }
            if let Some(orig_hkl) = u.revert_hkl {
                let (target_hwnd, _) = focused_window_and_tid(hwnd);
                PostMessageW(target_hwnd, WM_INPUTLANGCHANGEREQUEST, 0, orig_hkl);
            }
            return 1;
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    let space_allowed = app.chatter_block_space.load(Ordering::Relaxed);
    // Never hard-block movement/gameplay keys while inside fullscreen game-chat gate.
    let allow_block = !game_chat_mode
        && app.hard_block.load(Ordering::Relaxed)
        && !is_never_block_vk(vk)
        && (vk as u16 != VK_SPACE || space_allowed);

    let dec = app.timing.on_keydown(vk, ev_time_ms, allow_block);
    if dec.block {
        if app.debug_log.load(Ordering::Relaxed) {
            eprintln!("[smart-t9] CHATTER BLOCK vk=0x{:02X} gap={:?}ms", vk, dec.gap_ms);
        }
        return 1;
    }

    if vk as u16 == VK_SPACE {
        if handle_word_boundary(app, hwnd, Delim::Space, game_chat_mode, ev_time_ms) {
            return 1;
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }
    if vk as u16 == VK_RETURN {
        if handle_word_boundary(app, hwnd, Delim::Return, game_chat_mode, ev_time_ms) {
            return 1;
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    if is_never_block_vk(vk) {
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    }

    let Some(ch) = translate_vk(vk_u32, kb.scanCode, hwnd) else {
        if let Ok(mut w) = app.word.lock() {
            w.last_fix = None;
            w.prev_shorts.clear();
            w.prev_for_lb = None;
            if !w.chars.is_empty() {
                w.dirty = true;
            }
        }
        return CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam);
    };

    if ch.is_alphabetic() {
        if let Ok(mut w) = app.word.lock() {
            w.last_fix = None;
            if w.chars.len() < 40 {
                if game_chat_mode && !dec.is_repeat && w.vks.iter().any(|&p| p != vk && app.timing.is_key_down(p)) {
                    w.had_overlap = true;
                }
                w.chars.push(ch);
                w.vks.push(vk);
                w.gaps_ms.push(dec.gap_ms.unwrap_or(999));
            } else {
                w.dirty = true;
            }
        }
    } else {
        // When `autofix_layout` is on, buffer QWERTY keys that map to Russian letters (`,`, `.`, `;`, `:`, `[`, `'`, `"`)
        // only while the current word contains no Cyrillic — Russian sentence punctuation still triggers immediately.
        let can_buffer_layout_punct = app.autofix_layout.load(Ordering::Relaxed)
            && is_en_layout_punct(ch)
            && is_en_layout_punct_vk(vk)
            && app
                .word
                .lock()
                .map(|w| w.chars.iter().all(|&c| classify_char(c) != Script::Cyrillic))
                .unwrap_or(false);
        if can_buffer_layout_punct {
            if let Ok(mut w) = app.word.lock() {
                w.last_fix = None;
                if w.chars.len() < 40 {
                    w.chars.push(ch);
                    w.vks.push(vk);
                    w.gaps_ms.push(dec.gap_ms.unwrap_or(999));
                } else {
                    w.dirty = true;
                }
            }
        } else if matches!(ch, ',' | '!' | '?' | ';' | ':' | ')' | ']' | '"' | '.') {
            if handle_word_boundary(app, hwnd, Delim::Char(ch), game_chat_mode, ev_time_ms) {
                return 1;
            }
        } else if let Ok(mut w) = app.word.lock() {
            w.last_fix = None;
            w.prev_shorts.clear();
            w.prev_for_lb = None;
            w.dirty = true;
        }
    }

    CallNextHookEx(KB_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam)
}

unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let msg = wparam as u32;
        if msg == WM_LBUTTONDOWN || msg == WM_RBUTTONDOWN || msg == WM_MBUTTONDOWN {
            if let Some(app) = APP.get() {
                if let Ok(mut w) = app.word.lock() {
                    w.clear_all();
                }
            }
        }
    }
    CallNextHookEx(MOUSE_HOOK.load(Ordering::Relaxed) as HHOOK, code, wparam, lparam)
}

fn persist_config_async(app: &AppState) {
    if let Ok(cfg) = app.config.lock() {
        let _ = app.saver_tx.send(SaverMsg::SaveConfig(cfg.render_ini()));
    }
}

fn toggle_enabled(app: &AppState) {
    let next = !app.enabled.load(Ordering::Relaxed);
    app.enabled.store(next, Ordering::Relaxed);
    if let Ok(mut c) = app.config.lock() {
        c.enabled = next;
    }
    if !next {
        app.timing.clear_down_states();
        if let Ok(mut w) = app.word.lock() {
            w.clear_all();
        }
    }
    persist_config_async(app);
    update_tray_icon(app, true);
}

unsafe fn create_tray_icon(active: bool, has_update: bool) -> HICON {
    if active && !has_update {
        // Use the embedded custom PE icon when active (falls back to green dot in CLI mode).
        let hinst = GetModuleHandleW(null());
        let loaded = LoadImageW(hinst, std::ptr::dangling::<u16>(), IMAGE_ICON, 16, 16, LR_DEFAULTCOLOR);
        if !loaded.is_null() {
            return loaded as HICON;
        }
    }
    let size = 16usize;
    let mut pixels = vec![0u32; size * size];
    let color: u32 = if active { 0xFF2ECC71 } else { 0xFFF39C12 };
    let border: u32 = 0xFF14181E;
    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let d = (dx * dx + dy * dy).sqrt();
            if d <= 5.2 {
                pixels[y * size + x] = color;
            } else if d <= 6.8 {
                pixels[y * size + x] = border;
            }
            // Warm amber fairy-light badge dot in top-right (matches banner lights, works even with ToastEnabled=0).
            if has_update {
                let ux = x as f32 - 12.2;
                let uy = y as f32 - 3.6;
                let ud = (ux * ux + uy * uy).sqrt();
                if ud <= 2.6 {
                    pixels[y * size + x] = 0xFFE0_B063;
                } else if ud <= 3.7 {
                    pixels[y * size + x] = border;
                }
            }
        }
    }
    let hbm_color = CreateBitmap(size as i32, size as i32, 1, 32, pixels.as_ptr() as *const _);
    let mask = vec![0u8; size * size / 8];
    let hbm_mask = CreateBitmap(size as i32, size as i32, 1, 1, mask.as_ptr() as *const _);
    let ii = ICONINFO {
        fIcon: 1,
        xHotspot: 0,
        yHotspot: 0,
        hbmMask: hbm_mask,
        hbmColor: hbm_color,
    };
    let hicon = CreateIconIndirect(&ii);
    if !hbm_color.is_null() {
        DeleteObject(hbm_color);
    }
    if !hbm_mask.is_null() {
        DeleteObject(hbm_mask);
    }
    hicon
}

fn fill_wbuf(dst: &mut [u16], text: &str) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    for (i, u) in text.encode_utf16().take(dst.len() - 1).enumerate() {
        dst[i] = u;
    }
}

fn show_balloon(app: &AppState, title: &str, text: &str) {
    let hwnd = app.tray_hwnd.load(Ordering::Relaxed) as HWND;
    if hwnd.is_null() {
        return;
    }
    unsafe {
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_INFO;
        nid.dwInfoFlags = NIIF_INFO;
        fill_wbuf(&mut nid.szInfoTitle, title);
        fill_wbuf(&mut nid.szInfo, text);
        Shell_NotifyIconW(NIM_MODIFY, &nid);
    }
}

fn set_popup_mode(app: &AppState, mode: PopupMode) {
    if let Ok(mut slot) = app.popup_mode.lock() {
        *slot = mode;
    }
    let hwnd = app.tray_hwnd.load(Ordering::Relaxed) as HWND;
    if !hwnd.is_null() {
        unsafe {
            PostMessageW(hwnd, WM_UPDATE_POPUP, 0, 0);
        }
    }
}

fn fill_rgb(hdc: windows_sys::Win32::Graphics::Gdi::HDC, x1: i32, y1: i32, x2: i32, y2: i32, colorref: u32) {
    unsafe {
        let rc = RECT { left: x1, top: y1, right: x2, bottom: y2 };
        let brush = CreateSolidBrush(colorref);
        FillRect(hdc, &rc, brush);
        DeleteObject(brush);
    }
}

unsafe fn apply_win11_rounded_corners(hwnd: HWND) {
    let lib_name = wide("dwmapi.dll");
    let hmod = LoadLibraryW(lib_name.as_ptr());
    if hmod.is_null() {
        return;
    }
    let fn_name = b"DwmSetWindowAttribute\0";
    if let Some(proc_addr) = GetProcAddress(hmod, fn_name.as_ptr()) {
        type DwmSetFn = unsafe extern "system" fn(HWND, u32, *const std::ffi::c_void, u32) -> i32;
        let dwm_set: DwmSetFn = std::mem::transmute(proc_addr);
        let corner_pref: u32 = 2; // DWMWCP_ROUND
        let _ = dwm_set(hwnd, 33, &corner_pref as *const u32 as *const _, 4);
        let border_col: u32 = COL_BORDER; // DWMWA_BORDER_COLOR
        let _ = dwm_set(hwnd, 34, &border_col as *const u32 as *const _, 4);
    }
    FreeLibrary(hmod);
}

#[inline]
fn hit_rect(x: i32, y: i32, x1: i32, y1: i32, x2: i32, y2: i32) -> bool {
    x >= x1 && x <= x2 && y >= y1 && y <= y2
}

unsafe extern "system" fn popup_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let hdc_screen = BeginPaint(hwnd, &mut ps);
            // Offscreen double-buffer for zero-flicker hover & progress updates.
            let hdc = CreateCompatibleDC(hdc_screen);
            let hbm = CreateCompatibleBitmap(hdc_screen, POPUP_W, POPUP_H);
            let old_bm = SelectObject(hdc, hbm);

            if let Some(app) = APP.get() {
                let mode = app.popup_mode.lock().map(|m| m.clone()).unwrap_or(PopupMode::Hidden);
                let hover = app.popup_hover.load(Ordering::Relaxed);
                let anim = app.popup_anim_step.load(Ordering::Relaxed);

                // Matte graphite desk background + hairline keycap border + subtle top accent strip.
                fill_rgb(hdc, 0, 0, POPUP_W, POPUP_H, COL_BG);
                let b_border = CreateSolidBrush(COL_BORDER);
                let rc_all = RECT { left: 0, top: 0, right: POPUP_W, bottom: POPUP_H };
                FrameRect(hdc, &rc_all, b_border);
                DeleteObject(b_border);

                let accent = match mode {
                    PopupMode::Error(_) => COL_ERR,
                    _ => COL_SAGE,
                };
                fill_rgb(hdc, 0, 0, POPUP_W, 2, accent);

                // Small embedded keycap icon on top-left.
                let hinst = GetModuleHandleW(null());
                let icon = LoadImageW(hinst, std::ptr::dangling::<u16>(), IMAGE_ICON, 24, 24, LR_DEFAULTCOLOR) as HICON;
                if !icon.is_null() {
                    DrawIconEx(hdc, 22, 18, icon, 24, 24, 0, null_mut(), DI_NORMAL);
                    DestroyIcon(icon);
                }

                let font_name = wide("Segoe UI");
                let f_brand = CreateFontW(
                    -16, 0, 0, 0, FW_SEMIBOLD as i32, 0, 0, 0, DEFAULT_CHARSET as u32,
                    OUT_DEFAULT_PRECIS as u32, CLIP_DEFAULT_PRECIS as u32, CLEARTYPE_QUALITY as u32,
                    (DEFAULT_PITCH | FF_SWISS) as u32, font_name.as_ptr(),
                );
                let f_btn = CreateFontW(
                    -13, 0, 0, 0, FW_SEMIBOLD as i32, 0, 0, 0, DEFAULT_CHARSET as u32,
                    OUT_DEFAULT_PRECIS as u32, CLIP_DEFAULT_PRECIS as u32, CLEARTYPE_QUALITY as u32,
                    (DEFAULT_PITCH | FF_SWISS) as u32, font_name.as_ptr(),
                );
                let f_sub = CreateFontW(
                    -12, 0, 0, 0, FW_NORMAL as i32, 0, 0, 0, DEFAULT_CHARSET as u32,
                    OUT_DEFAULT_PRECIS as u32, CLIP_DEFAULT_PRECIS as u32, CLEARTYPE_QUALITY as u32,
                    (DEFAULT_PITCH | FF_SWISS) as u32, font_name.as_ptr(),
                );

                SetBkMode(hdc, TRANSPARENT as i32);

                let (title, pill, sub, pri_label, sec_label, bar_state) = match &mode {
                    PopupMode::Checking => (
                        "Проверяю обновления".to_string(),
                        format!("v{CURRENT_VERSION}"),
                        "Запрашиваю последний релиз на GitHub...".to_string(),
                        None,
                        None,
                        Some((-1i32, anim)),
                    ),
                    PopupMode::Available { ver, .. } => (
                        format!("Доступен smart-t9 v{ver}"),
                        format!("v{CURRENT_VERSION} → v{ver}"),
                        "Скачается с GitHub, сверится SHA-256 и перезапустится без прав админа.".to_string(),
                        Some("Обновиться"),
                        Some("Позже"),
                        None,
                    ),
                    PopupMode::Downloading { ver, done, total, phase } => {
                        let (pct, text) = match *phase {
                            "verify" => (100i32, "Проверяю SHA-256...".to_string()),
                            "restart" => (100i32, "Перезапускаю smart-t9...".to_string()),
                            _ if *total > 0 => {
                                let p = ((*done as f64 * 100.0) / (*total as f64)).clamp(0.0, 100.0) as i32;
                                (
                                    p,
                                    format!(
                                        "Скачиваю smart-t9.exe · {:.1} / {:.1} МБ ({p}%)",
                                        *done as f64 / (1024.0 * 1024.0),
                                        *total as f64 / (1024.0 * 1024.0),
                                    ),
                                )
                            }
                            _ => (-1i32, format!("Скачиваю smart-t9.exe · {:.1} МБ", *done as f64 / (1024.0 * 1024.0))),
                        };
                        (format!("Обновляю до v{ver}"), format!("v{ver}"), text, None, None, Some((pct, anim)))
                    }
                    PopupMode::UpToDate => (
                        "У тебя последняя версия".to_string(),
                        format!("v{CURRENT_VERSION}"),
                        "Обновлений на GitHub пока нет — всё свежее.".to_string(),
                        Some("Ок"),
                        None,
                        None,
                    ),
                    PopupMode::Error(err) => (
                        "Не удалось обновить".to_string(),
                        format!("v{CURRENT_VERSION}"),
                        err.clone(),
                        Some("Ок"),
                        None,
                        None,
                    ),
                    PopupMode::Hidden => (String::new(), String::new(), String::new(), None, None, None),
                };

                // Title
                let old_f = SelectObject(hdc, f_brand);
                SetTextColor(hdc, COL_TEXT);
                let mut rc_t = RECT { left: 54, top: 15, right: POPUP_W - 48, bottom: 39 };
                let wt = wide(&title);
                DrawTextW(hdc, wt.as_ptr(), -1, &mut rc_t, DT_LEFT | DT_SINGLELINE | DT_VCENTER);

                // Minimal sage divider (matching `assets/banner.png`)
                fill_rgb(hdc, 54, 43, 92, 45, accent);

                // Version pill beside divider
                SelectObject(hdc, f_sub);
                SetTextColor(hdc, COL_MUTED);
                let mut rc_p = RECT { left: 102, top: 36, right: POPUP_W - 22, bottom: 52 };
                let wp = wide(&pill);
                DrawTextW(hdc, wp.as_ptr(), -1, &mut rc_p, DT_LEFT | DT_SINGLELINE | DT_VCENTER);

                // Subtitle / error body
                SetTextColor(hdc, 0x00C6_C0BA);
                let mut rc_s = RECT { left: 22, top: 59, right: POPUP_W - 22, bottom: 98 };
                let ws = wide(&sub);
                DrawTextW(hdc, ws.as_ptr(), -1, &mut rc_s, DT_LEFT | DT_WORDBREAK);

                // Close "×"
                if hover == 3 {
                    fill_rgb(hdc, BTN_CLS_X1, BTN_CLS_Y1, BTN_CLS_X2, BTN_CLS_Y2, COL_SURFACE_H);
                }
                SetTextColor(hdc, if hover == 3 { COL_TEXT } else { COL_MUTED });
                SelectObject(hdc, f_brand);
                let mut rc_x = RECT { left: BTN_CLS_X1, top: BTN_CLS_Y1, right: BTN_CLS_X2, bottom: BTN_CLS_Y2 };
                let wx = wide("×");
                DrawTextW(hdc, wx.as_ptr(), -1, &mut rc_x, DT_CENTER | DT_SINGLELINE | DT_VCENTER);

                // Progress bar (for Checking / Downloading)
                if let Some((pct, step)) = bar_state {
                    let bx1 = 22;
                    let by1 = 114;
                    let bx2 = POPUP_W - 22;
                    let by2 = 124;
                    fill_rgb(hdc, bx1, by1, bx2, by2, COL_SURFACE);
                    let bw = bx2 - bx1;
                    if pct >= 0 {
                        let fw = (bw * pct.clamp(0, 100)) / 100;
                        if fw > 0 {
                            fill_rgb(hdc, bx1, by1, bx1 + fw, by2, accent);
                        }
                    } else {
                        let seg = bw / 3;
                        let travel = (bw - seg).max(1);
                        let off = ((step as i32 * 14) % (travel * 2)) - travel;
                        let sx = bx1 + (travel - off.abs());
                        fill_rgb(hdc, sx, by1, (sx + seg).min(bx2), by2, accent);
                    }
                }

                // Primary button
                SelectObject(hdc, f_btn);
                if let Some(lbl) = pri_label {
                    let bg = if matches!(mode, PopupMode::Error(_)) {
                        if hover == 1 { 0x007A_7AC8 } else { COL_ERR }
                    } else if hover == 1 {
                        COL_SAGE_H
                    } else {
                        COL_SAGE_BTN
                    };
                    fill_rgb(hdc, BTN_PRI_X1, BTN_PRI_Y1, BTN_PRI_X2, BTN_PRI_Y2, bg);
                    SetTextColor(hdc, 0x00F8_FBF9);
                    let mut rc_b = RECT { left: BTN_PRI_X1, top: BTN_PRI_Y1, right: BTN_PRI_X2, bottom: BTN_PRI_Y2 };
                    let wb = wide(lbl);
                    DrawTextW(hdc, wb.as_ptr(), -1, &mut rc_b, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
                }

                // Secondary button ("Позже")
                if let Some(lbl) = sec_label {
                    fill_rgb(hdc, BTN_SEC_X1, BTN_SEC_Y1, BTN_SEC_X2, BTN_SEC_Y2, if hover == 2 { COL_SURFACE_H } else { COL_SURFACE });
                    let b_sec = CreateSolidBrush(COL_BORDER);
                    let rc_sb = RECT { left: BTN_SEC_X1, top: BTN_SEC_Y1, right: BTN_SEC_X2, bottom: BTN_SEC_Y2 };
                    FrameRect(hdc, &rc_sb, b_sec);
                    DeleteObject(b_sec);
                    SetTextColor(hdc, 0x00D8_D3CE);
                    let mut rc_s2 = rc_sb;
                    let ws2 = wide(lbl);
                    DrawTextW(hdc, ws2.as_ptr(), -1, &mut rc_s2, DT_CENTER | DT_SINGLELINE | DT_VCENTER);
                }

                SelectObject(hdc, old_f);
                DeleteObject(f_brand);
                DeleteObject(f_btn);
                DeleteObject(f_sub);
            }

            BitBlt(hdc_screen, 0, 0, POPUP_W, POPUP_H, hdc, 0, 0, SRCCOPY);
            SelectObject(hdc, old_bm);
            DeleteObject(hbm);
            DeleteDC(hdc);
            EndPaint(hwnd, &ps);
            0
        }
        WM_MOUSEMOVE => {
            if let Some(app) = APP.get() {
                let mut tme = TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                TrackMouseEvent(&mut tme);
                let x = (lparam & 0xFFFF) as i16 as i32;
                let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
                let mode = app.popup_mode.lock().map(|m| m.clone()).unwrap_or(PopupMode::Hidden);
                let has_pri = matches!(mode, PopupMode::Available { .. } | PopupMode::UpToDate | PopupMode::Error(_));
                let has_sec = matches!(mode, PopupMode::Available { .. });
                let next = if hit_rect(x, y, BTN_CLS_X1, BTN_CLS_Y1, BTN_CLS_X2, BTN_CLS_Y2) {
                    3
                } else if has_pri && hit_rect(x, y, BTN_PRI_X1, BTN_PRI_Y1, BTN_PRI_X2, BTN_PRI_Y2) {
                    1
                } else if has_sec && hit_rect(x, y, BTN_SEC_X1, BTN_SEC_Y1, BTN_SEC_X2, BTN_SEC_Y2) {
                    2
                } else {
                    0
                };
                if app.popup_hover.swap(next, Ordering::Relaxed) != next {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_MOUSELEAVE => {
            if let Some(app) = APP.get() {
                if app.popup_hover.swap(0, Ordering::Relaxed) != 0 {
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        WM_LBUTTONUP => {
            let x = (lparam & 0xFFFF) as i16 as i32;
            let y = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            if let Some(app) = APP.get() {
                let mode = app.popup_mode.lock().map(|m| m.clone()).unwrap_or(PopupMode::Hidden);
                let close_hit = hit_rect(x, y, BTN_CLS_X1, BTN_CLS_Y1, BTN_CLS_X2, BTN_CLS_Y2);
                let pri_hit = hit_rect(x, y, BTN_PRI_X1, BTN_PRI_Y1, BTN_PRI_X2, BTN_PRI_Y2);
                let sec_hit = hit_rect(x, y, BTN_SEC_X1, BTN_SEC_Y1, BTN_SEC_X2, BTN_SEC_Y2);
                if close_hit {
                    set_popup_mode(app, PopupMode::Hidden);
                } else if pri_hit {
                    match mode {
                        PopupMode::Available { .. } => start_update_install(app),
                        PopupMode::UpToDate | PopupMode::Error(_) => set_popup_mode(app, PopupMode::Hidden),
                        _ => {}
                    }
                } else if sec_hit && matches!(mode, PopupMode::Available { .. }) {
                    set_popup_mode(app, PopupMode::Hidden);
                }
            }
            0
        }
        WM_TIMER => {
            if wparam == POPUP_DISMISS_TIMER {
                KillTimer(hwnd, POPUP_DISMISS_TIMER);
                KillTimer(hwnd, POPUP_ANIM_TIMER);
                if let Some(app) = APP.get() {
                    if let Ok(mut slot) = app.popup_mode.lock() {
                        *slot = PopupMode::Hidden;
                    }
                }
                ShowWindow(hwnd, SW_HIDE);
            } else if wparam == POPUP_ANIM_TIMER {
                if let Some(app) = APP.get() {
                    app.popup_anim_step.fetch_add(1, Ordering::Relaxed);
                    InvalidateRect(hwnd, null(), 0);
                }
            }
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

unsafe fn apply_popup_on_ui_thread(app: &AppState) {
    let p_hwnd = app.popup_hwnd.load(Ordering::Relaxed) as HWND;
    if p_hwnd.is_null() {
        return;
    }
    let mode = app.popup_mode.lock().map(|m| m.clone()).unwrap_or(PopupMode::Hidden);
    let was_visible = IsWindowVisible(p_hwnd) != 0;
    if !matches!(mode, PopupMode::Downloading { .. }) {
        app.popup_hover.store(0, Ordering::Relaxed);
    }
    match mode {
        PopupMode::Hidden => {
            KillTimer(p_hwnd, POPUP_DISMISS_TIMER);
            KillTimer(p_hwnd, POPUP_ANIM_TIMER);
            ShowWindow(p_hwnd, SW_HIDE);
        }
        _ => {
            // Avoid stealing focus or flickering on every 1% download progress update.
            let skip_reposition = was_visible && matches!(mode, PopupMode::Downloading { .. });
            if !skip_reposition {
                let centered = matches!(
                    mode,
                    PopupMode::Checking
                        | PopupMode::Available { centered: true, .. }
                        | PopupMode::Downloading { .. }
                        | PopupMode::UpToDate
                        | PopupMode::Error(_)
                );
                let mut work = RECT { left: 0, top: 0, right: 1920, bottom: 1040 };
                SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut work as *mut RECT as *mut _, 0);
                let (x, y) = if centered {
                    (
                        work.left + (work.right - work.left - POPUP_W) / 2,
                        work.top + (work.bottom - work.top - POPUP_H) / 2,
                    )
                } else {
                    (work.right - POPUP_W - 18, work.bottom - POPUP_H - 18)
                };
                let swp_flags = if centered { SWP_SHOWWINDOW } else { SWP_NOACTIVATE | SWP_SHOWWINDOW };
                SetWindowPos(p_hwnd, HWND_TOPMOST, x, y, POPUP_W, POPUP_H, swp_flags);
                if centered {
                    ShowWindow(p_hwnd, SW_SHOW);
                    SetForegroundWindow(p_hwnd);
                } else {
                    ShowWindow(p_hwnd, SW_SHOWNOACTIVATE);
                }
            }
            InvalidateRect(p_hwnd, null(), 0);

            // Auto-dismiss only for non-centered background notices.
            if matches!(mode, PopupMode::Available { centered: false, .. }) {
                SetTimer(p_hwnd, POPUP_DISMISS_TIMER, 25_000, None);
            } else {
                KillTimer(p_hwnd, POPUP_DISMISS_TIMER);
            }
            // Animate indeterminate bar while checking or downloading with unknown total.
            let need_anim = matches!(mode, PopupMode::Checking | PopupMode::Downloading { total: 0, .. });
            if need_anim {
                SetTimer(p_hwnd, POPUP_ANIM_TIMER, 55, None);
            } else {
                KillTimer(p_hwnd, POPUP_ANIM_TIMER);
            }
        }
    }
}

fn trigger_update_check(app: &Arc<AppState>, manual: bool) {
    if app.updating.load(Ordering::SeqCst) || app.update_checking.swap(true, Ordering::SeqCst) {
        return;
    }
    if manual {
        set_popup_mode(app, PopupMode::Checking);
    }
    let app = app.clone();
    let _ = thread::Builder::new()
        .name("smart-t9-update-check".into())
        .spawn(move || {
            let res = updater::check_latest_release();
            app.update_checking.store(false, Ordering::SeqCst);
            match res {
                Ok(Some(info)) => {
                    let should_notify = {
                        let mut last = app.last_notified_tag.lock().unwrap_or_else(|e| e.into_inner());
                        let is_new = manual || *last != info.tag;
                        if is_new {
                            *last = info.tag.clone();
                        }
                        is_new
                    };
                    let ver = info.version.clone();
                    if let Ok(mut slot) = app.available_update.lock() {
                        *slot = Some(info);
                    }
                    update_tray_icon(&app, true);
                    if should_notify {
                        set_popup_mode(&app, PopupMode::Available { ver: ver.clone(), centered: manual });
                        if !manual {
                            show_balloon(
                                &app,
                                &format!("Доступен smart-t9 v{ver}"),
                                "Кликни сюда или выбери «Обновиться» в меню трея.",
                            );
                        }
                    }
                }
                Ok(None) => {
                    if let Ok(mut slot) = app.available_update.lock() {
                        *slot = None;
                    }
                    update_tray_icon(&app, true);
                    if manual {
                        set_popup_mode(&app, PopupMode::UpToDate);
                    }
                }
                Err(e) => {
                    if manual {
                        set_popup_mode(&app, PopupMode::Error(e));
                    }
                }
            }
        });
}

fn start_update_install(app: &Arc<AppState>) {
    let info = match app.available_update.lock() {
        Ok(slot) => slot.clone(),
        Err(_) => None,
    };
    let Some(info) = info else {
        return;
    };
    if app.updating.swap(true, Ordering::SeqCst) {
        return;
    }
    let ver = info.version.clone();
    set_popup_mode(
        app,
        PopupMode::Downloading { ver: ver.clone(), done: 0, total: 0, phase: "download" },
    );
    let app = app.clone();
    let _ = thread::Builder::new()
        .name("smart-t9-update-apply".into())
        .spawn(move || {
            let last_pct = std::cell::Cell::new(999i32);
            let res = updater::download_and_launch_update_with_progress(&info, |phase, done, total| {
                let pct = done
                    .saturating_mul(100)
                    .checked_div(total)
                    .map(|p| p as i32)
                    .unwrap_or_else(|| (done / (256 * 1024)) as i32);
                if phase != "download" || pct != last_pct.get() {
                    last_pct.set(pct);
                    set_popup_mode(
                        &app,
                        PopupMode::Downloading { ver: ver.clone(), done, total, phase },
                    );
                }
            });
            match res {
                Ok(_) => {
                    let hwnd = app.tray_hwnd.load(Ordering::Relaxed) as HWND;
                    if !hwnd.is_null() {
                        unsafe {
                            PostMessageW(hwnd, WM_CLOSE, 0, 0);
                        }
                    }
                }
                Err(e) => {
                    app.updating.store(false, Ordering::SeqCst);
                    set_popup_mode(&app, PopupMode::Error(e));
                }
            }
        });
}

fn update_tray_icon(app: &AppState, force: bool) {
    let hwnd = app.tray_hwnd.load(Ordering::Relaxed) as HWND;
    if hwnd.is_null() {
        return;
    }
    let active = app.enabled.load(Ordering::Relaxed);
    let blocked = app.timing.total_blocked.load(Ordering::Relaxed);
    let fixed = app.total_typos_fixed.load(Ordering::Relaxed) + app.total_chatter_collapses.load(Ordering::Relaxed);
    let avail_ver = app
        .available_update
        .lock()
        .ok()
        .and_then(|u| u.as_ref().map(|x| x.version.clone()));
    let has_upd = avail_ver.is_some();
    let mut sig = mix64((active as u64) | ((has_upd as u64) << 1));
    sig = mix64(sig ^ blocked);
    sig = mix64(sig ^ fixed.rotate_left(17));
    if let Some(v) = &avail_ver {
        for b in v.bytes() {
            sig = mix64(sig ^ b as u64);
        }
    }
    if !force && app.last_tip_hash.swap(sig, Ordering::Relaxed) == sig {
        return;
    }
    if force {
        app.last_tip_hash.store(sig, Ordering::Relaxed);
    }

    unsafe {
        let icon = create_tray_icon(active, has_upd);
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_TIP;
        nid.hIcon = icon;
        let state = if active { "вкл" } else { "пауза" };
        let upd_suffix = match &avail_ver {
            Some(v) => format!(" · обнова v{v}"),
            None => String::new(),
        };
        let tip = if app.model.word_entries == 0 {
            format!(
                "smart-t9 v{CURRENT_VERSION} ({state}, нет модели) · {:.1} МБ{upd_suffix}",
                current_working_set_mb()
            )
        } else {
            format!(
                "smart-t9 v{CURRENT_VERSION} ({state}) · {:.1} МБ · поправлено {}{upd_suffix}",
                current_working_set_mb(),
                blocked + fixed
            )
        };
        fill_wbuf(&mut nid.szTip, &tip);
        Shell_NotifyIconW(NIM_MODIFY, &nid);
        if !icon.is_null() {
            DestroyIcon(icon);
        }
    }
}

fn show_stats_dialog(app: &AppState) {
    let mem = current_working_set_mb();
    let blocked = app.timing.total_blocked.load(Ordering::Relaxed);
    let backoffs = app.timing.total_false_block_backoffs.load(Ordering::Relaxed);
    let collapses = app.total_chatter_collapses.load(Ordering::Relaxed);
    let typos = app.total_typos_fixed.load(Ordering::Relaxed);
    let undos = app.total_undos_live.load(Ordering::Relaxed);
    let model_stats = app.model.stats();

    let mut keys_line = String::new();
    for k in app.timing.key_snapshot_sorted().into_iter().take(6) {
        keys_line.push_str(&format!(
            "\n  VK 0x{:02X}: порог {} мс · блок {} · повторы {} · норм {}",
            k.vk, k.block_ms, k.blocked_count, k.short_bounces, k.normal_taps
        ));
    }
    if keys_line.is_empty() {
        keys_line = "\n  (пока нет данных)".to_string();
    }

    let msg = format!(
        "smart-t9 v{CURRENT_VERSION} — статистика\n\n\
         RAM (Working Set): {:.2} МБ\n\
         Модель: {:.2} МБ ({} char n-gram, {} слов, {:.2} МБ morph)\n\
         Полноэкранная игра сейчас: {} (чат-гейт: {})\n\n\
         Срезано двойных нажатий: {}\n\
         Самооткатов порога: {}\n\
         Убрано лишних повторов букв: {}\n\
         Исправлено опечаток: {}\n\
         Отменено по Backspace (запомнено): {}\n\n\
         Пороги по клавишам:{}",
        mem,
        model_stats.file_bytes as f64 / (1024.0 * 1024.0),
        model_stats.char_entries,
        model_stats.word_entries,
        model_stats.bloom_bytes as f64 / (1024.0 * 1024.0),
        if app.is_fullscreen.load(Ordering::Relaxed) { "да" } else { "нет" },
        if app.smart_game_chat.load(Ordering::Relaxed) { "вкл" } else { "выкл" },
        blocked,
        backoffs,
        collapses,
        typos,
        undos,
        keys_line
    );
    let title = wide(&format!("smart-t9 v{CURRENT_VERSION}"));
    let text = wide(&msg);
    unsafe {
        MessageBoxW(null_mut(), text.as_ptr(), title.as_ptr(), MB_OK | MB_ICONINFORMATION);
    }
}

unsafe fn show_tray_menu(hwnd: HWND, app: &Arc<AppState>) {
    let menu = CreatePopupMenu();
    if menu.is_null() {
        return;
    }
    let active = app.enabled.load(Ordering::Relaxed);
    let typos = app.autocorrect.load(Ordering::Relaxed);
    let layout_fix = app.autofix_layout.load(Ordering::Relaxed);
    let hard = app.hard_block.load(Ordering::Relaxed);
    let game_chat = app.smart_game_chat.load(Ordering::Relaxed);
    let autostart = install::autostart_enabled();
    let avail_ver = app
        .available_update
        .lock()
        .ok()
        .and_then(|u| u.as_ref().map(|x| x.version.clone()));

    let status = wide(&format!(
        "smart-t9 v{CURRENT_VERSION} · {:.1} МБ",
        current_working_set_mb(),
    ));
    AppendMenuW(menu, MF_STRING, ID_STATUS, status.as_ptr());

    if let Some(ver) = &avail_ver {
        let l_up = wide(&format!("Обновиться до v{ver}"));
        AppendMenuW(menu, MF_STRING, ID_APPLY_UPDATE, l_up.as_ptr());
    }

    AppendMenuW(menu, MF_SEPARATOR, 0, null());

    let l_on = wide("Работает (Ctrl+Alt+P)");
    AppendMenuW(menu, MF_STRING | if active { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_ENABLED, l_on.as_ptr());
    let l_as = wide("Автозапуск с Windows");
    AppendMenuW(menu, MF_STRING | if autostart { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_AUTOSTART, l_as.as_ptr());

    let sub = CreatePopupMenu();
    if !sub.is_null() {
        let l_ty = wide("Исправлять опечатки");
        AppendMenuW(sub, MF_STRING | if typos { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_TYPOS, l_ty.as_ptr());
        let l_lf = wide("Исправлять раскладку (бета)");
        AppendMenuW(sub, MF_STRING | if layout_fix { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_LAYOUT, l_lf.as_ptr());
        let l_hb = wide("Убирать двойные нажатия");
        AppendMenuW(sub, MF_STRING | if hard { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_HARD_BLOCK, l_hb.as_ptr());
        let l_gc = wide("Чат в играх (эксперимент)");
        AppendMenuW(sub, MF_STRING | if game_chat { MF_CHECKED } else { MF_UNCHECKED }, ID_TOGGLE_GAME_CHAT, l_gc.as_ptr());
        AppendMenuW(sub, MF_SEPARATOR, 0, null());
        let l_st = wide("Статистика...");
        AppendMenuW(sub, MF_STRING, ID_SHOW_STATS, l_st.as_ptr());
        let l_cf = wide("Настройки (config.ini)");
        AppendMenuW(sub, MF_STRING, ID_OPEN_CONFIG, l_cf.as_ptr());
        let l_rl = wide("Перечитать настройки");
        AppendMenuW(sub, MF_STRING, ID_RELOAD_CONFIG, l_rl.as_ptr());
        let l_od = wide("Открыть папку");
        AppendMenuW(sub, MF_STRING, ID_OPEN_DIR, l_od.as_ptr());
        let l_cu = wide("Проверить обновления");
        AppendMenuW(sub, MF_STRING, ID_CHECK_UPDATES, l_cu.as_ptr());
        AppendMenuW(sub, MF_SEPARATOR, 0, null());
        let l_un = wide("Удалить с ПК...");
        AppendMenuW(sub, MF_STRING, ID_UNINSTALL, l_un.as_ptr());

        let l_more = wide("Ещё");
        AppendMenuW(menu, MF_POPUP, sub as usize, l_more.as_ptr());
    }

    let l_ex = wide("Выход");
    AppendMenuW(menu, MF_STRING, ID_EXIT, l_ex.as_ptr());

    let mut pt = POINT { x: 0, y: 0 };
    GetCursorPos(&mut pt);
    SetForegroundWindow(hwnd);
    let cmd = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_BOTTOMALIGN | TPM_LEFTALIGN, pt.x, pt.y, 0, hwnd, null()) as usize;
    DestroyMenu(menu);

    match cmd {
        ID_TOGGLE_ENABLED => toggle_enabled(app),
        ID_APPLY_UPDATE => start_update_install(app),
        ID_CHECK_UPDATES => trigger_update_check(app, true),
        ID_TOGGLE_TYPOS => {
            let next = !app.autocorrect.load(Ordering::Relaxed);
            app.autocorrect.store(next, Ordering::Relaxed);
            if let Ok(mut c) = app.config.lock() {
                c.autocorrect_typos = next;
            }
            persist_config_async(app);
        }
        ID_TOGGLE_LAYOUT => {
            let next = !app.autofix_layout.load(Ordering::Relaxed);
            app.autofix_layout.store(next, Ordering::Relaxed);
            if let Ok(mut c) = app.config.lock() {
                c.autofix_layout = next;
            }
            persist_config_async(app);
        }
        ID_TOGGLE_HARD_BLOCK => {
            let next = !app.hard_block.load(Ordering::Relaxed);
            app.hard_block.store(next, Ordering::Relaxed);
            if let Ok(mut c) = app.config.lock() {
                c.chatter_hard_block = next;
            }
            persist_config_async(app);
        }
        ID_TOGGLE_GAME_CHAT => {
            let next = !app.smart_game_chat.load(Ordering::Relaxed);
            app.smart_game_chat.store(next, Ordering::Relaxed);
            if let Ok(mut c) = app.config.lock() {
                c.smart_game_chat = next;
            }
            persist_config_async(app);
        }
        ID_SHOW_STATS | ID_STATUS => show_stats_dialog(app),
        ID_OPEN_CONFIG => {
            let op = wide("open");
            let file = wide(&app.config_path.to_string_lossy());
            ShellExecuteW(null_mut(), op.as_ptr(), file.as_ptr(), null(), null(), SW_SHOWNORMAL);
        }
        ID_RELOAD_CONFIG => {
            let new_cfg = Config::load_or_create(&app.config_path);
            app.enabled.store(new_cfg.enabled, Ordering::Relaxed);
            app.autocorrect.store(new_cfg.autocorrect_typos, Ordering::Relaxed);
            app.autofix_layout.store(new_cfg.autofix_layout, Ordering::Relaxed);
            app.hard_block.store(new_cfg.chatter_hard_block, Ordering::Relaxed);
            app.chatter_block_space.store(new_cfg.chatter_block_space, Ordering::Relaxed);
            app.fullscreen_bypass.store(new_cfg.fullscreen_bypass, Ordering::Relaxed);
            app.smart_game_chat.store(new_cfg.smart_game_chat, Ordering::Relaxed);
            app.check_updates.store(new_cfg.check_updates, Ordering::Relaxed);
            app.debug_log.store(new_cfg.debug_log, Ordering::Relaxed);
            if !new_cfg.fullscreen_bypass {
                app.is_fullscreen.store(false, Ordering::Relaxed);
            }
            // Note: mouse_hook changes take effect on next restart.
            app.timing.update_bounds(new_cfg.chatter_initial_ms, new_cfg.chatter_max_block_ms);
            if let Ok(mut c) = app.config.lock() {
                *c = new_cfg;
            }
            if let Ok(mut cache) = app.hwnd_cache.lock() {
                cache.hwnd = 0;
            }
            update_tray_icon(app, true);
        }
        ID_OPEN_DIR => {
            let op = wide("open");
            let dir = wide(&app.base_dir.to_string_lossy());
            ShellExecuteW(null_mut(), op.as_ptr(), dir.as_ptr(), null(), null(), SW_SHOWNORMAL);
        }
        ID_TOGGLE_AUTOSTART => {
            let next = !install::autostart_enabled();
            let target = std::env::current_exe().unwrap_or_else(|_| install::installed_exe_path());
            let _ = install::set_autostart(next, &target);
        }
        ID_UNINSTALL => {
            if install::uninstall_from_tray(hwnd) {
                app.running.store(false, Ordering::Relaxed);
            }
        }
        ID_EXIT => {
            let _ = app.saver_tx.send(SaverMsg::FlushNow);
            app.running.store(false, Ordering::Relaxed);
            DestroyWindow(hwnd);
        }
        _ => {}
    }
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_TRAY => {
            let ev = lparam as u32;
            if ev == WM_RBUTTONUP || ev == WM_LBUTTONDOWN {
                if let Some(app) = APP.get() {
                    show_tray_menu(hwnd, app);
                }
            } else if ev == NIN_BALLOONUSERCLICK {
                if let Some(app) = APP.get() {
                    start_update_install(app);
                }
            }
            0
        }
        WM_UPDATE_POPUP => {
            if let Some(app) = APP.get() {
                apply_popup_on_ui_thread(app);
            }
            0
        }
        WM_CLOSE => {
            if let Some(app) = APP.get() {
                app.running.store(false, Ordering::Relaxed);
                let _ = app.saver_tx.send(SaverMsg::FlushNow);
            }
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn flush_snapshots_off_lock(app: &AppState) {
    // Take tiny memory snapshots inside quick locks (< 5 µs), then do ALL disk I/O + fsync outside locks!
    let user_snap = app.user.lock().ok().and_then(|mut u| u.snapshot_bytes());
    if let Some(bytes) = user_snap {
        let _ = write_bytes_atomic(&app.user_path, &bytes);
    }
    if let Some(bytes) = app.timing.snapshot_bytes() {
        let _ = write_bytes_atomic(&app.keys_path, &bytes);
    }
}

pub fn run_daemon(base_dir: PathBuf, model_path: PathBuf, debug_log: bool) -> Result<(), String> {
    let model = if model_path.exists() {
        Arc::new(LanguageModel::load(&model_path).map_err(|e| format!("failed to load model: {e}"))?)
    } else {
        Arc::new(LanguageModel::empty())
    };
    run_daemon_with_model(base_dir, model, debug_log)
}

pub fn run_daemon_with_model(base_dir: PathBuf, model: Arc<LanguageModel>, debug_log: bool) -> Result<(), String> {
    let mutex_name = wide("Local\\SmartT9SingleInstance");
    let mutex = unsafe { CreateMutexW(null(), 1, mutex_name.as_ptr()) };
    if mutex.is_null() {
        return Err("failed to create single-instance mutex".into());
    }
    if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
        unsafe { CloseHandle(mutex) };
        return Err("smart-t9 is already running".into());
    }

    let config_path = base_dir.join("config.ini");
    let user_path = base_dir.join("user_state.bin");
    let keys_path = base_dir.join("keys_state.bin");
    let mut cfg = Config::load_or_create(&config_path);
    if debug_log {
        cfg.debug_log = true;
    }

    let user = UserProfile::load_or_new(&user_path);
    let timing = KeyTimingTracker::new(cfg.chatter_initial_ms, cfg.chatter_max_block_ms);
    timing.load_state(&keys_path);

    let use_mouse_hook = cfg.mouse_hook;
    let (saver_tx, saver_rx) = mpsc::channel::<SaverMsg>();

    let app = Arc::new(AppState {
        base_dir,
        config_path,
        user_path,
        keys_path,
        model,
        timing,
        enabled: AtomicBool::new(cfg.enabled),
        autocorrect: AtomicBool::new(cfg.autocorrect_typos),
        autofix_layout: AtomicBool::new(cfg.autofix_layout),
        hard_block: AtomicBool::new(cfg.chatter_hard_block),
        chatter_block_space: AtomicBool::new(cfg.chatter_block_space),
        fullscreen_bypass: AtomicBool::new(cfg.fullscreen_bypass),
        smart_game_chat: AtomicBool::new(cfg.smart_game_chat),
        check_updates: AtomicBool::new(cfg.check_updates),
        debug_log: AtomicBool::new(cfg.debug_log),
        running: AtomicBool::new(true),
        is_fullscreen: AtomicBool::new(false),
        last_tip_hash: AtomicU64::new(u64::MAX),
        available_update: Mutex::new(None),
        last_notified_tag: Mutex::new(String::new()),
        update_checking: AtomicBool::new(false),
        updating: AtomicBool::new(false),
        popup_hwnd: AtomicIsize::new(0),
        popup_mode: Mutex::new(PopupMode::Hidden),
        popup_hover: std::sync::atomic::AtomicU8::new(0),
        popup_anim_step: AtomicU32::new(0),
        config: Mutex::new(cfg),
        user: Mutex::new(user),
        word: Mutex::new(LiveWord::new()),
        hwnd_cache: Mutex::new(HwndCache { hwnd: 0, excluded: false }),
        saver_tx,
        total_typos_fixed: AtomicU64::new(0),
        total_chatter_collapses: AtomicU64::new(0),
        total_undos_live: AtomicU64::new(0),
        tray_hwnd: AtomicIsize::new(0),
        hotkey_down: AtomicBool::new(false),
    });

    let _ = APP.set(app.clone());

    // Background thread handles fullscreen polling (2s), off-lock snapshot saving (30s),
    // periodic anonymous update checks (~16s after launch, then every ~1h), and config writes.
    let saver_app = app.clone();
    let saver_handle = thread::Builder::new()
        .name("smart-t9-saver".into())
        .spawn(move || {
            let mut ticks = 0u32;
            let mut update_ticks = 0u32;
            let mut initial_update_checked = false;
            loop {
                match saver_rx.recv_timeout(Duration::from_secs(2)) {
                    Ok(SaverMsg::SaveConfig(body)) => {
                        let _ = write_bytes_atomic(&saver_app.config_path, body.as_bytes());
                    }
                    Ok(SaverMsg::FlushNow) => {
                        flush_snapshots_off_lock(&saver_app);
                    }
                    Ok(SaverMsg::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        flush_snapshots_off_lock(&saver_app);
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if saver_app.fullscreen_bypass.load(Ordering::Relaxed) {
                            saver_app.is_fullscreen.store(query_is_fullscreen(), Ordering::Relaxed);
                        } else {
                            saver_app.is_fullscreen.store(false, Ordering::Relaxed);
                        }
                        ticks += 1;
                        if ticks >= 15 {
                            ticks = 0;
                            flush_snapshots_off_lock(&saver_app);
                            update_tray_icon(&saver_app, false);
                        }
                        if saver_app.check_updates.load(Ordering::Relaxed) {
                            update_ticks += 1;
                            let due = if !initial_update_checked {
                                update_ticks >= 8 // ~16s after startup
                            } else {
                                update_ticks >= 1_800 // ~1h
                            };
                            if due {
                                initial_update_checked = true;
                                update_ticks = 0;
                                trigger_update_check(&saver_app, false);
                            }
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("failed to spawn saver thread: {e}"))?;

    unsafe {
        let hinst = GetModuleHandleW(null());
        let cls_name = wide("SmartT9TrayClass");
        let wc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: null_mut(),
            hCursor: null_mut(),
            hbrBackground: null_mut(),
            lpszMenuName: null(),
            lpszClassName: cls_name.as_ptr(),
        };
        RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            0,
            cls_name.as_ptr(),
            wide(&format!("smart-t9 v{CURRENT_VERSION}")).as_ptr(),
            0,
            0,
            0,
            0,
            0,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        );
        if hwnd.is_null() {
            let _ = app.saver_tx.send(SaverMsg::Stop);
            let _ = saver_handle.join();
            CloseHandle(mutex);
            return Err("failed to create tray window".into());
        }
        app.tray_hwnd.store(hwnd as isize, Ordering::Relaxed);

        let popup_cls = wide("SmartT9UpdatePopup");
        let pwc = WNDCLASSW {
            style: 0,
            lpfnWndProc: Some(popup_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: null_mut(),
            hCursor: LoadCursorW(null_mut(), IDC_ARROW),
            hbrBackground: null_mut(),
            lpszMenuName: null(),
            lpszClassName: popup_cls.as_ptr(),
        };
        RegisterClassW(&pwc);
        let p_hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            popup_cls.as_ptr(),
            wide("smart-t9 update").as_ptr(),
            WS_POPUP,
            0,
            0,
            POPUP_W,
            POPUP_H,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        );
        if !p_hwnd.is_null() {
            apply_win11_rounded_corners(p_hwnd);
            app.popup_hwnd.store(p_hwnd as isize, Ordering::Relaxed);
        }

        let icon = create_tray_icon(app.enabled.load(Ordering::Relaxed), false);
        let mut nid: NOTIFYICONDATAW = std::mem::zeroed();
        nid.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
        nid.hWnd = hwnd;
        nid.uID = 1;
        nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP;
        nid.uCallbackMessage = WM_TRAY;
        nid.hIcon = icon;
        let init_tip = if app.model.word_entries == 0 {
            format!("smart-t9 v{CURRENT_VERSION} (вкл, нет модели)")
        } else {
            format!("smart-t9 v{CURRENT_VERSION} (вкл)")
        };
        fill_wbuf(&mut nid.szTip, &init_tip);
        Shell_NotifyIconW(NIM_ADD, &nid);
        if !icon.is_null() {
            DestroyIcon(icon);
        }

        let kb = SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_proc), hinst, 0);
        let ms = if use_mouse_hook {
            SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hinst, 0)
        } else {
            null_mut()
        };
        if kb.is_null() {
            let p_hwnd = app.popup_hwnd.load(Ordering::Relaxed) as HWND;
            if !p_hwnd.is_null() {
                DestroyWindow(p_hwnd);
            }
            Shell_NotifyIconW(NIM_DELETE, &nid);
            DestroyWindow(hwnd);
            let _ = app.saver_tx.send(SaverMsg::Stop);
            let _ = saver_handle.join();
            CloseHandle(mutex);
            return Err("SetWindowsHookExW(WH_KEYBOARD_LL) failed".into());
        }
        KB_HOOK.store(kb as isize, Ordering::Relaxed);
        MOUSE_HOOK.store(ms as isize, Ordering::Relaxed);

        if debug_log {
            let st = app.model.stats();
            eprintln!(
                "[smart-t9 v{CURRENT_VERSION}] Running | RAM={:.2} MB | model={} chars / {} words / {:.2} MB bloom | mouse_hook={} | Ctrl+Alt+P to pause",
                current_working_set_mb(),
                st.char_entries,
                st.word_entries,
                st.bloom_bytes as f64 / (1024.0 * 1024.0),
                use_mouse_hook
            );
        }

        let mut msg: MSG = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        app.running.store(false, Ordering::Relaxed);
        UnhookWindowsHookEx(kb);
        if !ms.is_null() {
            UnhookWindowsHookEx(ms);
        }
        let p_hwnd = app.popup_hwnd.load(Ordering::Relaxed) as HWND;
        if !p_hwnd.is_null() {
            DestroyWindow(p_hwnd);
        }
        Shell_NotifyIconW(NIM_DELETE, &nid);
        CloseHandle(mutex);
    }

    let _ = app.saver_tx.send(SaverMsg::Stop);
    let _ = saver_handle.join();
    Ok(())
}
