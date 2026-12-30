//! Zero-dependency config loader & atomic writer (`config.ini`).

use std::fs;
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub enabled: bool,
    pub autocorrect_typos: bool,
    pub chatter_hard_block: bool,
    /// Initial conservative per-key hard debounce threshold (ms).
    pub chatter_initial_ms: u32,
    /// Upper cap on hard real-time keydown blocking (ms).
    pub chatter_max_block_ms: u32,
    /// Above hard block and up to this value, duplicate char is tagged with exact `gap_ms`
    /// so the Bayesian LM decides whether it was chatter or intentional.
    pub chatter_suspect_ms: u32,
    pub chatter_block_space: bool,
    pub undo_enabled: bool,
    /// Auto-bypass hooks during fullscreen games/apps (`SHQueryUserNotificationState`).
    pub fullscreen_bypass: bool,
    /// Off by default: detects mistyped keyboard layout (`ghbdtn -> привет`, `руддщ -> hello`).
    pub autofix_layout: bool,
    /// Off by default to avoid `WH_MOUSE_LL` overhead on 1000-8000 Hz gaming mice.
    pub mouse_hook: bool,
    /// Experimental zero-injection game-chat gate inside non-excluded fullscreen games
    /// (`GetCursorInfo` + `GetClipCursor` + key hold/overlap rhythm; AC games stay excluded).
    pub smart_game_chat: bool,
    /// Check GitHub Releases for newer versions (zero user data sent).
    pub check_updates: bool,
    pub debug_log: bool,

    /// Posterior gain thresholds (nats) AFTER applying `channel_prior` and `timing_bonus`.
    pub min_gain_collapse: f32,
    pub min_gain_collapse_timed: f32,
    pub min_gain_transpose: f32,
    pub min_gain_delete: f32,
    pub min_gain_substitute: f32,
    pub min_gain_phonetic: f32,
    pub min_gain_insert: f32,
    pub min_gain_vowel2: f32,

    /// Weight λ of corpus word-unigram probability vs (1-λ) char 6-gram LM.
    pub unigram_weight: f32,

    /// Minimum word length for non-collapse speculative edits (protects short slang like `вайб`, `кста`, `прод`).
    pub short_word_guard_len: usize,

    pub excluded_processes: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            enabled: true,
            autocorrect_typos: true,
            chatter_hard_block: true,
            chatter_initial_ms: 26,
            chatter_max_block_ms: 52,
            chatter_suspect_ms: 130,
            chatter_block_space: false,
            undo_enabled: true,
            fullscreen_bypass: true,
            autofix_layout: false,
            mouse_hook: false,
            smart_game_chat: false,
            check_updates: true,
            debug_log: false,

            min_gain_collapse: 2.2,
            min_gain_collapse_timed: 0.8,
            min_gain_transpose: 3.6,
            min_gain_delete: 4.0,
            min_gain_substitute: 3.6,
            min_gain_phonetic: 4.0,
            min_gain_insert: 3.6,
            min_gain_vowel2: 5.0,

            unigram_weight: 0.88,
            short_word_guard_len: 4,

            excluded_processes: vec![
                "javaw.exe",
                "java.exe",
                "cs2.exe",
                "csgo.exe",
                "valorant-win64-shipping.exe",
                "dota2.exe",
                "r5apex.exe",
                "fortniteclient-win64-shipping.exe",
                "overwatch.exe",
                "rustclient.exe",
                "pubg.exe",
                "tslgame.exe",
                "robloxplayerbeta.exe",
                "keepass.exe",
                "keepassxc.exe",
                "1password.exe",
                "bitwarden.exe",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        }
    }
}

impl Config {
    pub fn load_if_exists(path: &Path) -> Self {
        let mut cfg = Self::default();
        if let Ok(content) = fs::read_to_string(path) {
            cfg.apply_ini(&content);
        }
        cfg
    }

    pub fn load_or_create(path: &Path) -> Self {
        let mut cfg = Self::default();
        if let Ok(content) = fs::read_to_string(path) {
            cfg.apply_ini(&content);
        } else {
            let _ = cfg.save_atomic(path);
        }
        cfg
    }

    pub fn apply_ini(&mut self, content: &str) {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') || line.starts_with('[') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            match key {
                "enabled" => if let Some(b) = parse_bool(val) { self.enabled = b; },
                "autocorrect_typos" => if let Some(b) = parse_bool(val) { self.autocorrect_typos = b; },
                "chatter_hard_block" => if let Some(b) = parse_bool(val) { self.chatter_hard_block = b; },
                "chatter_initial_ms" => if let Ok(n) = val.parse::<u32>() { self.chatter_initial_ms = n.clamp(5, 80); },
                "chatter_max_block_ms" => if let Ok(n) = val.parse::<u32>() { self.chatter_max_block_ms = n.clamp(10, 90); },
                "chatter_suspect_ms" => if let Ok(n) = val.parse::<u32>() { self.chatter_suspect_ms = n.clamp(40, 250); },
                "chatter_block_space" => if let Some(b) = parse_bool(val) { self.chatter_block_space = b; },
                "undo_enabled" => if let Some(b) = parse_bool(val) { self.undo_enabled = b; },
                "fullscreen_bypass" => if let Some(b) = parse_bool(val) { self.fullscreen_bypass = b; },
                "autofix_layout" => if let Some(b) = parse_bool(val) { self.autofix_layout = b; },
                "mouse_hook" => if let Some(b) = parse_bool(val) { self.mouse_hook = b; },
                "smart_game_chat" => if let Some(b) = parse_bool(val) { self.smart_game_chat = b; },
                "check_updates" => if let Some(b) = parse_bool(val) { self.check_updates = b; },
                "debug_log" => if let Some(b) = parse_bool(val) { self.debug_log = b; },
                "min_gain_collapse" => if let Some(n) = parse_finite_f32(val, 0.1, 15.0) { self.min_gain_collapse = n; },
                "min_gain_collapse_timed" => if let Some(n) = parse_finite_f32(val, -2.0, 10.0) { self.min_gain_collapse_timed = n; },
                "min_gain_transpose" => if let Some(n) = parse_finite_f32(val, 0.5, 15.0) { self.min_gain_transpose = n; },
                "min_gain_delete" => if let Some(n) = parse_finite_f32(val, 0.5, 15.0) { self.min_gain_delete = n; },
                "min_gain_substitute" => if let Some(n) = parse_finite_f32(val, 0.5, 15.0) { self.min_gain_substitute = n; },
                "min_gain_phonetic" => if let Some(n) = parse_finite_f32(val, 0.5, 15.0) { self.min_gain_phonetic = n; },
                "min_gain_insert" => if let Some(n) = parse_finite_f32(val, 0.5, 15.0) { self.min_gain_insert = n; },
                "min_gain_vowel2" => if let Some(n) = parse_finite_f32(val, 1.0, 20.0) { self.min_gain_vowel2 = n; },
                "unigram_weight" => if let Some(n) = parse_finite_f32(val, 0.0, 0.99) { self.unigram_weight = n; },
                "short_word_guard_len" => if let Ok(n) = val.parse::<usize>() { self.short_word_guard_len = n.clamp(2, 6); },
                "excluded_processes" => {
                    self.excluded_processes = val
                        .split(',')
                        .map(|s| s.trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
                _ => {}
            }
        }
        if self.chatter_max_block_ms < self.chatter_initial_ms {
            self.chatter_max_block_ms = self.chatter_initial_ms;
        }
    }

    pub fn render_ini(&self) -> String {
        format!(
"# smart-t9 v0.4.7 configuration
# Hotkey pause/resume: Ctrl+Alt+P

enabled = {}
autocorrect_typos = {}
autofix_layout = {}
chatter_hard_block = {}

# Adaptive per-key debounce (milliseconds, hardware kb.time)
chatter_initial_ms = {}
chatter_max_block_ms = {}
chatter_suspect_ms = {}
chatter_block_space = {}

undo_enabled = {}
fullscreen_bypass = {}
smart_game_chat = {}
mouse_hook = {}
check_updates = {}
debug_log = {}

# Noisy-channel posterior gain thresholds (nats, after channel_prior + timing_bonus)
min_gain_collapse = {:.2}
min_gain_collapse_timed = {:.2}
min_gain_transpose = {:.2}
min_gain_delete = {:.2}
min_gain_substitute = {:.2}
min_gain_phonetic = {:.2}
min_gain_insert = {:.2}
min_gain_vowel2 = {:.2}
unigram_weight = {:.2}
short_word_guard_len = {}

# Processes bypassed completely (comma-separated executable names)
excluded_processes = {}
",
            self.enabled,
            self.autocorrect_typos,
            self.autofix_layout,
            self.chatter_hard_block,
            self.chatter_initial_ms,
            self.chatter_max_block_ms,
            self.chatter_suspect_ms,
            self.chatter_block_space,
            self.undo_enabled,
            self.fullscreen_bypass,
            self.smart_game_chat,
            self.mouse_hook,
            self.check_updates,
            self.debug_log,
            self.min_gain_collapse,
            self.min_gain_collapse_timed,
            self.min_gain_transpose,
            self.min_gain_delete,
            self.min_gain_substitute,
            self.min_gain_phonetic,
            self.min_gain_insert,
            self.min_gain_vowel2,
            self.unigram_weight,
            self.short_word_guard_len,
            self.excluded_processes.join(", "),
        )
    }

    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("ini.tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(self.render_ini().as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)
    }

    pub fn is_excluded_exe(&self, exe_name_lower: &str) -> bool {
        self.excluded_processes.iter().any(|p| p == exe_name_lower)
    }
}

fn parse_finite_f32(s: &str, min: f32, max: f32) -> Option<f32> {
    let n = s.parse::<f32>().ok()?;
    n.is_finite().then(|| n.clamp(min, max))
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}
