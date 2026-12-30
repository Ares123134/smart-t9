//! Adaptive per-key hardware chatter detector (`ST9K` v1, persisted) and
//! split privacy-preserving user profile (`ST9U` v2, zero plaintext stored).
//!
//! Improvements over v1:
//! - Uses kernel event timestamp `kb.time` (u32 ms, wraparound-safe) instead of
//!   hook-thread wall clock (immune to scheduling stalls).
//! - Exponential sliding-window decay every 256 taps + bounce-rate ratio (>= 1.5%)
//!   so rare accidental fast taps over a month never poison a healthy switch.
//! - True separation check in `recompute_key_threshold`.
//! - Persists per-key learned chatter thresholds across reboots (`keys_state.bin`).
//! - Splits `UserProfile` into dedicated `undo_slots` (16 KB, never evicted by normal words)
//!   and `accept_slots` (64 KB, stores ONLY unknown-to-model words!).
//! - Snapshot serialization lets disk `sync_all()` happen completely outside any hook mutex.

use crate::hash::{fp48, hash_undo_word, hash_user_word, slot_index, MASK48};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

const NUM_VKS: usize = 256;
const HIST_BINS: usize = 24; // 5ms per bin => covers 0..120ms
const DECAY_EVERY_TAPS: u32 = 256;

const KEYS_MAGIC: &[u8; 4] = b"ST9K";
// v2: resets thresholds previously poisoned by alternating laughter/unblocked keys.
const KEYS_VERSION: u32 = 2;

const USER_MAGIC: &[u8; 4] = b"ST9U";
const USER_VERSION: u32 = 2;
const UNDO_SLOTS: usize = 2_048;   // 16 KB dedicated undo protection table
const ACCEPT_SLOTS: usize = 8_192; // 64 KB unknown-word acceptance table

#[derive(Debug, Clone, Copy)]
pub struct KeyDownDecision {
    pub block: bool,
    pub gap_ms: Option<u32>,
    pub is_repeat: bool,
}

#[derive(Default, Clone, Copy)]
pub struct KeyHistSnapshot {
    pub vk: u8,
    pub block_ms: u32,
    pub blocked_count: u32,
    pub short_bounces: u32,
    pub normal_taps: u32,
}

pub struct KeyTimingTracker {
    /// Last `kb.time` (ms) for keyup / keydown (`0` = unseen; paired with `has_keyup`).
    last_keyup_ms: [AtomicU32; NUM_VKS],
    has_keyup: [AtomicBool; NUM_VKS],
    last_keydown_ms: [AtomicU32; NUM_VKS],
    last_blocked_ms: [AtomicU32; NUM_VKS],
    last_blocked_gap_ms: [AtomicU32; NUM_VKS],
    is_down: [AtomicBool; NUM_VKS],

    block_gap_ms: [AtomicU32; NUM_VKS],
    blocked_count: [AtomicU32; NUM_VKS],
    short_bounces: [AtomicU32; NUM_VKS],
    normal_taps: [AtomicU32; NUM_VKS],
    window_taps: [AtomicU32; NUM_VKS],
    bins: [[AtomicU32; HIST_BINS]; NUM_VKS],

    initial_block_ms: AtomicU32,
    max_block_ms: AtomicU32,
    last_any_block_vk: AtomicU32,
    last_any_block_ms: AtomicU32,
    last_any_block_gap_ms: AtomicU32,
    last_pressed_vk: AtomicU32,
    /// Ring buffer of recent physical keydowns to ignore alternating spam/laughter (`ахахаха`, `а-ха-ха`).
    recent_vks: [AtomicU32; 4],
    recent_times_ms: [AtomicU32; 4],
    recent_pos: AtomicU32,
    /// Tracks rare-key healing across active global typing (prevents permanently stuck `ё`/`ф`).
    recent_bounce_seen: [AtomicBool; NUM_VKS],
    global_heal_taps: AtomicU32,
    dirty: AtomicBool,

    pub total_blocked: AtomicU64,
    pub total_false_block_backoffs: AtomicU64,
}

impl KeyTimingTracker {
    pub fn new(initial_block_ms: u32, max_block_ms: u32) -> Self {
        let init = initial_block_ms.clamp(5, 80);
        let max_b = max_block_ms.clamp(init, 90);
        Self {
            last_keyup_ms: std::array::from_fn(|_| AtomicU32::new(0)),
            has_keyup: std::array::from_fn(|_| AtomicBool::new(false)),
            last_keydown_ms: std::array::from_fn(|_| AtomicU32::new(0)),
            last_blocked_ms: std::array::from_fn(|_| AtomicU32::new(0)),
            last_blocked_gap_ms: std::array::from_fn(|_| AtomicU32::new(0)),
            is_down: std::array::from_fn(|_| AtomicBool::new(false)),
            block_gap_ms: std::array::from_fn(|_| AtomicU32::new(init)),
            blocked_count: std::array::from_fn(|_| AtomicU32::new(0)),
            short_bounces: std::array::from_fn(|_| AtomicU32::new(0)),
            normal_taps: std::array::from_fn(|_| AtomicU32::new(0)),
            window_taps: std::array::from_fn(|_| AtomicU32::new(0)),
            bins: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            initial_block_ms: AtomicU32::new(init),
            max_block_ms: AtomicU32::new(max_b),
            last_any_block_vk: AtomicU32::new(0),
            last_any_block_ms: AtomicU32::new(0),
            last_any_block_gap_ms: AtomicU32::new(0),
            last_pressed_vk: AtomicU32::new(0),
            recent_vks: std::array::from_fn(|_| AtomicU32::new(0)),
            recent_times_ms: std::array::from_fn(|_| AtomicU32::new(0)),
            recent_pos: AtomicU32::new(0),
            recent_bounce_seen: std::array::from_fn(|_| AtomicBool::new(false)),
            global_heal_taps: AtomicU32::new(0),
            dirty: AtomicBool::new(false),
            total_blocked: AtomicU64::new(0),
            total_false_block_backoffs: AtomicU64::new(0),
        }
    }

    pub fn update_bounds(&self, initial_block_ms: u32, max_block_ms: u32) {
        let init = initial_block_ms.clamp(5, 80);
        let max_b = max_block_ms.clamp(init, 90);
        self.initial_block_ms.store(init, Ordering::Relaxed);
        self.max_block_ms.store(max_b, Ordering::Relaxed);
        for vk in 0..NUM_VKS {
            let cur = self.block_gap_ms[vk].load(Ordering::Relaxed);
            self.block_gap_ms[vk].store(cur.clamp(10.min(init), max_b), Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn on_keyup(&self, vk: u8, ev_time_ms: u32) {
        let i = vk as usize;
        self.is_down[i].store(false, Ordering::Relaxed);
        self.last_keyup_ms[i].store(ev_time_ms, Ordering::Relaxed);
        self.has_keyup[i].store(true, Ordering::Relaxed);
    }

    /// Inspect a physical `KEYDOWN` event using hardware/kernel `ev_time_ms` (`kb.time`).
    #[inline]
    pub fn on_keydown(&self, vk: u8, ev_time_ms: u32, allow_block: bool) -> KeyDownDecision {
        let i = vk as usize;
        if self.is_down[i].swap(true, Ordering::Relaxed) {
            return KeyDownDecision {
                block: false,
                gap_ms: None,
                is_repeat: true,
            };
        }

        let prev_any_vk = self.last_pressed_vk.swap(i as u32, Ordering::Relaxed);
        let prev_down = self.last_keydown_ms[i].swap(ev_time_ms, Ordering::Relaxed);
        let is_consecutive = prev_any_vk == i as u32;

        // Detect rapid alternating/laughter/mash burst (`ахахаха`, `а-ха-ха-ха`, `ываыва`):
        // if this VK was pressed 2..=4 keystrokes ago (with other keys in between) within 600ms,
        // it's intentional alternating typing, NOT a mechanical switch bounce.
        let pos = self.recent_pos.fetch_add(1, Ordering::Relaxed) as usize;
        let mut is_alternating_burst = false;
        if !is_consecutive {
            for back in 2..=4usize {
                let slot = pos.wrapping_sub(back) & 3;
                let rvk = self.recent_vks[slot].load(Ordering::Relaxed);
                let rt = self.recent_times_ms[slot].load(Ordering::Relaxed);
                if rvk == (i as u32) && rt != 0 && ev_time_ms.wrapping_sub(rt) < 600 {
                    is_alternating_burst = true;
                    break;
                }
            }
        }
        self.recent_vks[pos & 3].store(i as u32, Ordering::Relaxed);
        self.recent_times_ms[pos & 3].store(ev_time_ms, Ordering::Relaxed);

        if !self.has_keyup[i].load(Ordering::Relaxed) {
            return KeyDownDecision {
                block: false,
                gap_ms: None,
                is_repeat: false,
            };
        }

        let prev_up = self.last_keyup_ms[i].load(Ordering::Relaxed);
        // Wraparound-safe unsigned delta (kb.time wraps every 49.7 days).
        let raw_delta = ev_time_ms.wrapping_sub(prev_up);
        // Treat inverted out-of-order timestamps (> 2^31 ms) as unmeasurable instead of huge gap.
        if raw_delta > (1u32 << 31) {
            return KeyDownDecision {
                block: false,
                gap_ms: None,
                is_repeat: false,
            };
        }
        let gap_ms = raw_delta.min(10_000);

        // False-block backoff: only when the blocked bounce was borderline (>= 28 ms)
        // AND the very next key pressed 110..650 ms later was the exact same key again.
        let prev_blocked = self.last_blocked_ms[i].load(Ordering::Relaxed);
        if prev_blocked != 0 {
            let since_block = ev_time_ms.wrapping_sub(prev_blocked);
            let blocked_gap = self.last_blocked_gap_ms[i].load(Ordering::Relaxed);
            if is_consecutive && blocked_gap >= 28 && (110..=650).contains(&since_block) {
                self.last_blocked_ms[i].store(0, Ordering::Relaxed);
                self.relax_key(i, 4, blocked_gap);
            } else if since_block > 650 || !is_consecutive {
                self.last_blocked_ms[i].store(0, Ordering::Relaxed);
            }
        }

        // Update sliding-window histogram ONLY for blockable consecutive same-key re-presses!
        // Prevents Space/Enter/Win and alternating bursts (`ахахаха`) from poisoning thresholds.
        if allow_block && is_consecutive && !is_alternating_burst && gap_ms < 500 {
            let wt = self.window_taps[i].fetch_add(1, Ordering::Relaxed) + 1;
            if wt >= DECAY_EVERY_TAPS {
                self.window_taps[i].store(0, Ordering::Relaxed);
                self.decay_key(i);
            }
            let bin = (gap_ms / 5) as usize;
            if bin < HIST_BINS {
                self.bins[i][bin].fetch_add(1, Ordering::Relaxed);
            }
            if gap_ms < 60 {
                self.short_bounces[i].fetch_add(1, Ordering::Relaxed);
                self.recent_bounce_seen[i].store(true, Ordering::Relaxed);
                self.recompute_key_threshold(i);
            } else if gap_ms >= 95 {
                self.normal_taps[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        if allow_block {
            let gt = self.global_heal_taps.fetch_add(1, Ordering::Relaxed) + 1;
            if gt >= 2_048 {
                self.global_heal_taps.store(0, Ordering::Relaxed);
                self.periodic_heal_rare_keys();
            }
        }

        let thresh_ms = self.block_gap_ms[i].load(Ordering::Relaxed);
        let max_b = self.max_block_ms.load(Ordering::Relaxed);
        let hold_ms = prev_up.wrapping_sub(prev_down);
        let quick_spike = prev_down != 0 && hold_ms <= 6 && gap_ms < max_b;

        // Only hard-block TRUE consecutive same-key bounces outside alternating spam bursts.
        if allow_block && is_consecutive && !is_alternating_burst && (gap_ms < thresh_ms || quick_spike) {
            self.blocked_count[i].fetch_add(1, Ordering::Relaxed);
            self.recent_bounce_seen[i].store(true, Ordering::Relaxed);
            self.total_blocked.fetch_add(1, Ordering::Relaxed);
            self.last_blocked_ms[i].store(ev_time_ms, Ordering::Relaxed);
            self.last_blocked_gap_ms[i].store(gap_ms, Ordering::Relaxed);
            self.last_any_block_vk.store(i as u32, Ordering::Relaxed);
            self.last_any_block_ms.store(ev_time_ms, Ordering::Relaxed);
            self.last_any_block_gap_ms.store(gap_ms, Ordering::Relaxed);
            self.dirty.store(true, Ordering::Relaxed);
            return KeyDownDecision {
                block: true,
                gap_ms: Some(gap_ms),
                is_repeat: false,
            };
        }

        // If this was part of an alternating laughter/mash burst, report a large gap to the LM
        // so `engine.rs` doesn't penalize fast alternating taps either.
        let reported_gap = if is_alternating_burst { 999 } else { gap_ms };
        KeyDownDecision {
            block: false,
            gap_ms: Some(reported_gap),
            is_repeat: false,
        }
    }

    pub fn on_backspace(&self, ev_time_ms: u32) {
        let last_b = self.last_any_block_ms.load(Ordering::Relaxed);
        let blocked_gap = self.last_any_block_gap_ms.load(Ordering::Relaxed);
        if last_b != 0 && blocked_gap >= 28 {
            let delta = ev_time_ms.wrapping_sub(last_b);
            if delta < 1_200 {
                let vk = self.last_any_block_vk.load(Ordering::Relaxed) as usize;
                if vk < NUM_VKS {
                    self.relax_key(vk, 2, blocked_gap);
                    self.last_any_block_ms.store(0, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn report_confirmed_double_typo(&self, vk: u8, gap_ms: u32) {
        let max_b = self.max_block_ms.load(Ordering::Relaxed);
        if !(20..=max_b).contains(&gap_ms) {
            return;
        }
        let i = vk as usize;
        let cur = self.block_gap_ms[i].load(Ordering::Relaxed);
        let target = (gap_ms + 5).min(max_b);
        if target > cur {
            self.block_gap_ms[i].store((cur + 2).min(target), Ordering::Relaxed);
            self.dirty.store(true, Ordering::Relaxed);
        }
    }

    pub fn report_undo_on_key(&self, vk: u8, gap_ms: u32) {
        let max_b = self.max_block_ms.load(Ordering::Relaxed);
        if gap_ms <= max_b + 15 {
            self.relax_key(vk as usize, 3, gap_ms);
        }
    }

    pub fn clear_down_states(&self) {
        for flag in &self.is_down {
            flag.store(false, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn is_key_down(&self, vk: u8) -> bool {
        self.is_down[vk as usize].load(Ordering::Relaxed)
    }

    #[inline]
    pub fn key_hold_ms(&self, vk: u8, up_time_ms: u32) -> u32 {
        let down = self.last_keydown_ms[vk as usize].load(Ordering::Relaxed);
        if down == 0 {
            return 0;
        }
        let d = up_time_ms.wrapping_sub(down);
        if d > (1u32 << 31) { 0 } else { d.min(10_000) }
    }

    fn decay_key(&self, i: usize) {
        let s = self.short_bounces[i].load(Ordering::Relaxed);
        let n = self.normal_taps[i].load(Ordering::Relaxed);
        self.short_bounces[i].store(s >> 1, Ordering::Relaxed);
        self.normal_taps[i].store(n >> 1, Ordering::Relaxed);
        for b in 0..HIST_BINS {
            let v = self.bins[i][b].load(Ordering::Relaxed);
            self.bins[i][b].store(v >> 1, Ordering::Relaxed);
        }
        // Slowly heal a key whose recent bounce rate dropped to ~0.
        let init = self.initial_block_ms.load(Ordering::Relaxed);
        let cur = self.block_gap_ms[i].load(Ordering::Relaxed);
        if (s >> 1) == 0 && cur > init {
            self.block_gap_ms[i].store((cur - 1).max(init), Ordering::Relaxed);
            self.dirty.store(true, Ordering::Relaxed);
        }
    }

    /// Gently lowers stale raised thresholds on rare keys (like `ё` or `ф`) during active
    /// global typing when no recent bounces were seen — prevents permanently stuck thresholds.
    pub fn periodic_heal_rare_keys(&self) {
        let init = self.initial_block_ms.load(Ordering::Relaxed);
        for i in 0..NUM_VKS {
            let cur = self.block_gap_ms[i].load(Ordering::Relaxed);
            if cur <= init {
                self.recent_bounce_seen[i].store(false, Ordering::Relaxed);
                continue;
            }
            if self.recent_bounce_seen[i].swap(false, Ordering::Relaxed) {
                continue;
            }
            let s = self.short_bounces[i].load(Ordering::Relaxed) >> 1;
            let n = self.normal_taps[i].load(Ordering::Relaxed) >> 1;
            self.short_bounces[i].store(s, Ordering::Relaxed);
            self.normal_taps[i].store(n, Ordering::Relaxed);
            for b in 0..HIST_BINS {
                let v = self.bins[i][b].load(Ordering::Relaxed);
                self.bins[i][b].store(v >> 1, Ordering::Relaxed);
            }
            if s == 0 {
                self.block_gap_ms[i].store((cur - 1).max(init), Ordering::Relaxed);
                self.dirty.store(true, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn relax_key(&self, i: usize, delta_ms: u32, blocked_gap_ms: u32) {
        let init = self.initial_block_ms.load(Ordering::Relaxed);
        let cur = self.block_gap_ms[i].load(Ordering::Relaxed);
        let floor = 12u32.min(init);
        let next = cur.saturating_sub(delta_ms).max(floor);
        self.block_gap_ms[i].store(next, Ordering::Relaxed);
        let bin = (blocked_gap_ms / 5) as usize;
        if bin < HIST_BINS {
            let prev = self.bins[i][bin].load(Ordering::Relaxed);
            if prev > 0 {
                self.bins[i][bin].store(prev - 1, Ordering::Relaxed);
            }
        }
        self.total_false_block_backoffs.fetch_add(1, Ordering::Relaxed);
        self.dirty.store(true, Ordering::Relaxed);
    }

    /// True bimodal sliding-window adaptation:
    /// requires >= 4 short bounces AND >= 1.5% recent bounce rate over `(short + normal)`,
    /// preventing 2 stray fast taps over a month from permanently raising a healthy key!
    fn recompute_key_threshold(&self, i: usize) {
        let shorts = self.short_bounces[i].load(Ordering::Relaxed);
        let normals = self.normal_taps[i].load(Ordering::Relaxed);
        if shorts < 4 {
            return;
        }
        let denom = (shorts + normals).max(1) as f32;
        if (shorts as f32 / denom) < 0.015 {
            return;
        }
        let init = self.initial_block_ms.load(Ordering::Relaxed);
        let max_b = self.max_block_ms.load(Ordering::Relaxed);
        // Find highest active bounce bin in 0..55ms (min count 2, or 3 when sample is large).
        let min_bin_hits = if normals > 120 { 3 } else { 2 };
        let mut peak_bin: Option<usize> = None;
        for b in 0..11 {
            if self.bins[i][b].load(Ordering::Relaxed) >= min_bin_hits {
                peak_bin = Some(b);
            }
        }
        if let Some(b) = peak_bin {
            // Confirm separation: bin immediately above bounce cluster shouldn't be denser than peak.
            let next_density = if b + 2 < HIST_BINS {
                self.bins[i][b + 2].load(Ordering::Relaxed)
            } else {
                0
            };
            let peak_density = self.bins[i][b].load(Ordering::Relaxed);
            if next_density <= peak_density {
                let cand = ((b as u32 + 1) * 5 + 4).clamp(init, max_b);
                let cur = self.block_gap_ms[i].load(Ordering::Relaxed);
                if cand > cur {
                    self.block_gap_ms[i].store(cand, Ordering::Relaxed);
                    self.dirty.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn key_snapshot_sorted(&self) -> Vec<KeyHistSnapshot> {
        let mut out = Vec::new();
        for vk in 0..NUM_VKS {
            let blocked = self.blocked_count[vk].load(Ordering::Relaxed);
            let shorts = self.short_bounces[vk].load(Ordering::Relaxed);
            let normals = self.normal_taps[vk].load(Ordering::Relaxed);
            let init = self.initial_block_ms.load(Ordering::Relaxed);
            let thr = self.block_gap_ms[vk].load(Ordering::Relaxed);
            if blocked > 0 || shorts > 0 || thr != init {
                out.push(KeyHistSnapshot {
                    vk: vk as u8,
                    block_ms: thr,
                    blocked_count: blocked,
                    short_bounces: shorts,
                    normal_taps: normals,
                });
            }
        }
        out.sort_by(|a, b| b.blocked_count.cmp(&a.blocked_count).then(b.short_bounces.cmp(&a.short_bounces)));
        out
    }

    #[inline]
    pub fn timing_bonus_nats(&self, gap_ms: u32, suspect_ms: u32) -> f32 {
        if gap_ms >= suspect_ms {
            return 0.0;
        }
        let t = 1.0 - (gap_ms as f32 / suspect_ms.max(1) as f32);
        5.2 * t * t.sqrt()
    }

    /// Snapshot learned per-key thresholds (`ST9K` v1) — lock-free, ~1.5 KB!
    pub fn snapshot_bytes(&self) -> Option<Vec<u8>> {
        if !self.dirty.swap(false, Ordering::Relaxed) {
            return None;
        }
        let mut buf = Vec::with_capacity(4 + 4 + NUM_VKS * 8);
        buf.extend_from_slice(KEYS_MAGIC);
        buf.extend_from_slice(&KEYS_VERSION.to_le_bytes());
        for vk in 0..NUM_VKS {
            buf.extend_from_slice(&self.block_gap_ms[vk].load(Ordering::Relaxed).to_le_bytes());
            buf.extend_from_slice(&self.blocked_count[vk].load(Ordering::Relaxed).to_le_bytes());
        }
        Some(buf)
    }

    pub fn load_state(&self, path: &Path) {
        let Ok(raw) = fs::read(path) else { return };
        if raw.len() != 8 + NUM_VKS * 8 || &raw[0..4] != KEYS_MAGIC {
            return;
        }
        let ver = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        if ver != KEYS_VERSION {
            return;
        }
        let max_b = self.max_block_ms.load(Ordering::Relaxed);
        let init = self.initial_block_ms.load(Ordering::Relaxed);
        let floor = 12u32.min(init);
        for vk in 0..NUM_VKS {
            let off = 8 + vk * 8;
            let thr = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let blk = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
            if thr > 0 {
                self.block_gap_ms[vk].store(thr.clamp(floor, max_b), Ordering::Relaxed);
            }
            self.blocked_count[vk].store(blk, Ordering::Relaxed);
        }
    }
}

/// Write bytes atomically outside any lock (`tmp -> sync_all -> rename`).
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

// =========================================================================
// Split Privacy-Preserving User Profile (`ST9U` v2)
// =========================================================================

pub struct UserProfile {
    /// Dedicated undo-protection table (16 KB) — normal words can NEVER evict undos!
    undo_slots: Vec<u64>,
    undo_mask: usize,
    /// Separate table ONLY for unknown-to-model words (64 KB).
    accept_slots: Vec<u64>,
    accept_mask: usize,
    dirty: bool,
    pub total_undos: u64,
}

impl UserProfile {
    pub fn new() -> Self {
        Self {
            undo_slots: vec![0; UNDO_SLOTS],
            undo_mask: UNDO_SLOTS - 1,
            accept_slots: vec![0; ACCEPT_SLOTS],
            accept_mask: ACCEPT_SLOTS - 1,
            dirty: false,
            total_undos: 0,
        }
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    #[inline]
    pub fn is_undo_protected(&self, word_norm: &[char]) -> bool {
        let h = hash_undo_word(word_norm);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.undo_mask);
        for _ in 0..32 {
            let s = self.undo_slots[idx];
            if s == 0 {
                return false;
            }
            if (s & MASK48) == fp {
                return true;
            }
            idx = (idx + 1) & self.undo_mask;
        }
        false
    }

    #[inline]
    pub fn accept_count(&self, word_norm: &[char]) -> u8 {
        let h = hash_user_word(word_norm);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.accept_mask);
        for _ in 0..24 {
            let s = self.accept_slots[idx];
            if s == 0 {
                return 0;
            }
            if (s & MASK48) == fp {
                return ((s >> 48) & 0xFF) as u8;
            }
            idx = (idx + 1) & self.accept_mask;
        }
        0
    }

    pub fn record_undo_protect(&mut self, word_norm: &[char]) {
        if word_norm.is_empty() {
            return;
        }
        let h = hash_undo_word(word_norm);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.undo_mask);
        let mut replace_idx = idx;
        let mut oldest_hits = u16::MAX;
        for _ in 0..32 {
            let s = self.undo_slots[idx];
            if s == 0 {
                self.undo_slots[idx] = fp | (1u64 << 48);
                self.dirty = true;
                self.total_undos += 1;
                return;
            }
            if (s & MASK48) == fp {
                let hits = (((s >> 48) & 0xFFFF) as u16).saturating_add(1);
                self.undo_slots[idx] = fp | ((hits as u64) << 48);
                self.dirty = true;
                self.total_undos += 1;
                return;
            }
            let hits = ((s >> 48) & 0xFFFF) as u16;
            if hits < oldest_hits {
                oldest_hits = hits;
                replace_idx = idx;
            }
            idx = (idx + 1) & self.undo_mask;
        }
        self.undo_slots[replace_idx] = fp | (1u64 << 48);
        self.dirty = true;
        self.total_undos += 1;
    }

    /// Record acceptance of an UNKNOWN-TO-MODEL word only (callers skip known corpus/morph words).
    pub fn record_unknown_accept(&mut self, word_norm: &[char]) {
        if word_norm.len() < 2 {
            return;
        }
        let h = hash_user_word(word_norm);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.accept_mask);
        let mut replace_idx = idx;
        let mut min_cnt = u8::MAX;
        for _ in 0..24 {
            let s = self.accept_slots[idx];
            if s == 0 {
                self.accept_slots[idx] = fp | (1u64 << 48);
                self.dirty = true;
                return;
            }
            if (s & MASK48) == fp {
                let cnt = (((s >> 48) & 0xFF) as u8).saturating_add(1);
                self.accept_slots[idx] = fp | ((cnt as u64) << 48);
                self.dirty = true;
                return;
            }
            let cnt = ((s >> 48) & 0xFF) as u8;
            if cnt < min_cnt {
                min_cnt = cnt;
                replace_idx = idx;
            }
            idx = (idx + 1) & self.accept_mask;
        }
        self.accept_slots[replace_idx] = fp | (1u64 << 48);
        self.dirty = true;
    }

    /// Fast ~5 µs memory snapshot so disk `sync_all()` never runs while holding the hook lock!
    pub fn snapshot_bytes(&mut self) -> Option<Vec<u8>> {
        if !self.dirty {
            return None;
        }
        self.dirty = false;
        let mut out = Vec::with_capacity(16 + (UNDO_SLOTS + ACCEPT_SLOTS) * 8);
        out.extend_from_slice(USER_MAGIC);
        out.extend_from_slice(&USER_VERSION.to_le_bytes());
        out.extend_from_slice(&self.total_undos.to_le_bytes());
        for &s in &self.undo_slots {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &s in &self.accept_slots {
            out.extend_from_slice(&s.to_le_bytes());
        }
        Some(out)
    }

    pub fn load_or_new(path: &Path) -> Self {
        let Ok(mut f) = File::open(path) else {
            return Self::new();
        };
        let expected_len = 16 + (UNDO_SLOTS + ACCEPT_SLOTS) * 8;
        let mut raw = Vec::new();
        if f.read_to_end(&mut raw).is_err() || raw.len() != expected_len {
            return Self::new();
        }
        if &raw[0..4] != USER_MAGIC || u32::from_le_bytes(raw[4..8].try_into().unwrap()) != USER_VERSION {
            return Self::new();
        }
        let total_undos = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let mut off = 16;
        let mut undo_slots = Vec::with_capacity(UNDO_SLOTS);
        for _ in 0..UNDO_SLOTS {
            undo_slots.push(u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
            off += 8;
        }
        let mut accept_slots = Vec::with_capacity(ACCEPT_SLOTS);
        for _ in 0..ACCEPT_SLOTS {
            accept_slots.push(u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()));
            off += 8;
        }
        Self {
            undo_slots,
            undo_mask: UNDO_SLOTS - 1,
            accept_slots,
            accept_mask: ACCEPT_SLOTS - 1,
            dirty: false,
            total_undos,
        }
    }
}
