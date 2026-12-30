//! Compact zero-copy binary model format (`ST9M` v3).
//!
//! Layout (all sections 8-byte aligned, little-endian):
//!   Header (96 bytes):
//!     magic: [u8; 4] = b"ST9M"
//!     version: u32 = 3
//!     flags: u32 (bit0=bigram, bit1=neural, bit2=chooser, bit3=lookback, bit4=morph_fuse8)
//!     total_bytes: u32
//!     sections: [(offset: u32, len: u32); 10]
//!       0: alphabets
//!       1: word_table   (6 B/slot, fastrange Robin Hood, max_probe bounded)
//!       2: char_table   (6 B/slot, fastrange Robin Hood, max_probe bounded)
//!       3: morph_fuse8  (Binary Fuse8, ~1.13 B/key, 3 probes)
//!       4: bigram_table (5 B/slot, fastrange Robin Hood, PMI(prev, next))
//!       5: neural       (`ST9N` v1 S3 bidirectional subword-state encoder)
//!       6: chooser_mlp  (`ST9P` v1)
//!       7: lookback_mlp (`ST9P` v1)
//!       8..9: reserved

use crate::fuse8::{Fuse8View, OwnedFuse8};
use crate::hash::{hash_morph, hash_ngram, hash_word, mix64};
use crate::layout::Script;
use crate::neural::{MlpHead, S3Neural};

pub const V3_MAGIC: &[u8; 4] = b"ST9M";
pub const V3_VERSION: u32 = 3;
pub const V3_HEADER_BYTES: usize = 96;
pub const NUM_SECTIONS: usize = 10;

pub const FLAG_BIGRAM: u32 = 1 << 0;
pub const FLAG_NEURAL: u32 = 1 << 1;
pub const FLAG_CHOOSER: u32 = 1 << 2;
pub const FLAG_LOOKBACK: u32 = 1 << 3;
pub const FLAG_MORPH_FUSE8: u32 = 1 << 4;

const START_CYR: char = '\u{0001}';
const END_CYR: char = '\u{0002}';
const START_LAT: char = '\u{0003}';
const END_LAT: char = '\u{0004}';
const MAX_ORDER: usize = 6;
const LOG_BACKOFF: f32 = -0.916_290_7; // ln(0.4)

pub const WORD_LOGP_MIN: f32 = -18.0;
pub const CHAR_LOGP_MIN: f32 = -16.0;
pub const BG_PMI_MIN: f32 = -4.0;
pub const BG_PMI_MAX: f32 = 10.0;

#[inline(always)]
pub fn fastrange(h: u64, n: usize) -> usize {
    ((mix64(h) as u128 * n as u128) >> 64) as usize
}

#[inline(always)]
pub fn quant_range(val: f32, min_v: f32, max_v: f32) -> u8 {
    let clamped = val.clamp(min_v, max_v);
    let norm = (clamped - min_v) / (max_v - min_v);
    (norm * 255.0).round() as u8
}

#[inline(always)]
pub fn dequant_range(q: u8, min_v: f32, max_v: f32) -> f32 {
    min_v + (q as f32 / 255.0) * (max_v - min_v)
}

#[inline(always)]
pub fn word_fp39(h: u64) -> u64 {
    let f = (h ^ (h >> 25)) & ((1u64 << 39) - 1);
    if f == 0 { 1 } else { f }
}

#[inline(always)]
pub fn char_fp37(h: u64) -> u64 {
    let f = (h ^ (h >> 27)) & ((1u64 << 37) - 1);
    if f == 0 { 1 } else { f }
}

#[inline(always)]
pub fn bigram_key_hash(prev: &[char], next: &[char], script_id: u64) -> u64 {
    let h1 = hash_word(prev);
    let h2 = hash_word(next);
    mix64(h1 ^ h2.rotate_left(17) ^ script_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

#[inline(always)]
pub fn bigram_fp32(h: u64) -> u32 {
    let f = (h ^ (h >> 32)) as u32;
    if f == 0 { 1 } else { f }
}

#[inline(always)]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
fn read_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// 6-byte packed Robin Hood table view (`num_slots, num_entries, max_probe, min_v, max_v` = 20B hdr).
struct Table6View<'a> {
    num_slots: usize,
    num_entries: usize,
    max_probe: usize,
    min_v: f32,
    max_v: f32,
    data: &'a [u8],
}

impl<'a> Table6View<'a> {
    fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 20 {
            return None;
        }
        let num_slots = read_u32(bytes, 0) as usize;
        let num_entries = read_u32(bytes, 4) as usize;
        let max_probe = read_u32(bytes, 8) as usize;
        let min_v = read_f32(bytes, 12);
        let max_v = read_f32(bytes, 16);
        let needed = num_slots.checked_mul(6)?;
        if num_slots == 0 || bytes.len() < 20 + needed {
            return None;
        }
        Some(Self {
            num_slots,
            num_entries,
            max_probe: max_probe.min(num_slots),
            min_v,
            max_v,
            data: &bytes[20..20 + needed],
        })
    }

    #[inline(always)]
    fn read_slot(&self, idx: usize) -> (u32, u16) {
        let off = idx * 6;
        let lo = u32::from_le_bytes([
            self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
        ]);
        let hi = u16::from_le_bytes([self.data[off + 4], self.data[off + 5]]);
        (lo, hi)
    }

    #[inline(always)]
    fn lookup_word(&self, h: u64, is_lat: u16) -> Option<f32> {
        let fp = word_fp39(h);
        let want_lo = fp as u32;
        let want_hi_tag = (((fp >> 32) as u16) << 9) | ((is_lat & 1) << 8);
        let mut idx = fastrange(h, self.num_slots);
        let limit = self.max_probe + 1;
        for _ in 0..limit {
            let (lo, hi) = self.read_slot(idx);
            if lo == 0 && hi == 0 {
                return None;
            }
            if lo == want_lo && (hi & 0xFF00) == want_hi_tag {
                return Some(dequant_range((hi & 0xFF) as u8, self.min_v, self.max_v));
            }
            idx += 1;
            if idx == self.num_slots {
                idx = 0;
            }
        }
        None
    }

    #[inline(always)]
    fn lookup_char(&self, h: u64, order: u16) -> Option<f32> {
        let fp = char_fp37(h);
        let want_lo = fp as u32;
        let want_hi_tag = (((fp >> 32) as u16) << 11) | ((order & 7) << 8);
        let mut idx = fastrange(h, self.num_slots);
        let limit = self.max_probe + 1;
        for _ in 0..limit {
            let (lo, hi) = self.read_slot(idx);
            if lo == 0 && hi == 0 {
                return None;
            }
            if lo == want_lo && (hi & 0xFF00) == want_hi_tag {
                return Some(dequant_range((hi & 0xFF) as u8, self.min_v, self.max_v));
            }
            idx += 1;
            if idx == self.num_slots {
                idx = 0;
            }
        }
        None
    }
}

/// 5-byte packed Robin Hood table view (`num_slots, num_entries, max_probe, min_v, max_v` = 20B hdr).
struct Table5View<'a> {
    num_slots: usize,
    num_entries: usize,
    max_probe: usize,
    min_v: f32,
    max_v: f32,
    data: &'a [u8],
}

impl<'a> Table5View<'a> {
    fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 20 {
            return None;
        }
        let num_slots = read_u32(bytes, 0) as usize;
        let num_entries = read_u32(bytes, 4) as usize;
        let max_probe = read_u32(bytes, 8) as usize;
        let min_v = read_f32(bytes, 12);
        let max_v = read_f32(bytes, 16);
        let needed = num_slots.checked_mul(5)?;
        if num_slots == 0 || bytes.len() < 20 + needed {
            return None;
        }
        Some(Self {
            num_slots,
            num_entries,
            max_probe: max_probe.min(num_slots),
            min_v,
            max_v,
            data: &bytes[20..20 + needed],
        })
    }

    #[inline(always)]
    fn lookup_fp(&self, h: u64) -> Option<f32> {
        let want_fp = bigram_fp32(h);
        let mut idx = fastrange(h, self.num_slots);
        let limit = self.max_probe + 1;
        for _ in 0..limit {
            let off = idx * 5;
            let fp = u32::from_le_bytes([
                self.data[off], self.data[off + 1], self.data[off + 2], self.data[off + 3],
            ]);
            if fp == 0 {
                return None;
            }
            if fp == want_fp {
                return Some(dequant_range(self.data[off + 4], self.min_v, self.max_v));
            }
            idx += 1;
            if idx == self.num_slots {
                idx = 0;
            }
        }
        None
    }
}

/// Zero-copy view over a complete `ST9M` v3 binary blob.
/// Note: alphabets are read once at load time (`read_v3_alphabets`) so hot lookups never allocate!
pub struct V3ModelView<'a> {
    word_table: Table6View<'a>,
    char_table: Table6View<'a>,
    morph_fuse8: Option<Fuse8View<'a>>,
    bigram_table: Option<Table5View<'a>>,
    pub neural: Option<S3Neural<'a>>,
    pub chooser: Option<MlpHead<'a>>,
    pub lookback: Option<MlpHead<'a>>,
    pub file_bytes: usize,
}

pub fn read_v3_alphabets(bytes: &[u8]) -> Option<(Vec<char>, Vec<char>)> {
    if bytes.len() < V3_HEADER_BYTES || &bytes[0..4] != V3_MAGIC {
        return None;
    }
    let total = read_u32(bytes, 12) as usize;
    let off = read_u32(bytes, 16) as usize;
    let len = read_u32(bytes, 20) as usize;
    if len < 8 || off.checked_add(len)? > total.min(bytes.len()) {
        return None;
    }
    let alpha_b = &bytes[off..off + len];
    let cyr_len = read_u32(alpha_b, 0) as usize;
    let lat_len = read_u32(alpha_b, 4) as usize;
    if cyr_len > 256 || lat_len > 256 || alpha_b.len() < 8 + (cyr_len + lat_len) * 4 {
        return None;
    }
    let mut cyr_alphabet = Vec::with_capacity(cyr_len);
    for i in 0..cyr_len {
        if let Some(c) = char::from_u32(read_u32(alpha_b, 8 + i * 4)) {
            cyr_alphabet.push(c);
        }
    }
    let mut lat_alphabet = Vec::with_capacity(lat_len);
    for i in 0..lat_len {
        if let Some(c) = char::from_u32(read_u32(alpha_b, 8 + (cyr_len + i) * 4)) {
            lat_alphabet.push(c);
        }
    }
    Some((cyr_alphabet, lat_alphabet))
}

impl<'a> V3ModelView<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < V3_HEADER_BYTES || &bytes[0..4] != V3_MAGIC {
            return None;
        }
        let ver = read_u32(bytes, 4);
        if ver != V3_VERSION {
            return None;
        }
        let _flags = read_u32(bytes, 8);
        let total = read_u32(bytes, 12) as usize;
        if total > bytes.len() || total < V3_HEADER_BYTES {
            return None;
        }
        let sec = |i: usize| -> Option<&'a [u8]> {
            let off = read_u32(bytes, 16 + i * 8) as usize;
            let len = read_u32(bytes, 20 + i * 8) as usize;
            if len == 0 {
                return Some(&[]);
            }
            if off.checked_add(len)? > total {
                return None;
            }
            Some(&bytes[off..off + len])
        };

        let word_table = Table6View::from_bytes(sec(1)?)?;
        let char_table = Table6View::from_bytes(sec(2)?)?;
        let m_b = sec(3)?;
        let morph_fuse8 = if !m_b.is_empty() { Some(Fuse8View::from_bytes(m_b)?) } else { None };
        let bg_b = sec(4)?;
        let bigram_table = if !bg_b.is_empty() { Some(Table5View::from_bytes(bg_b)?) } else { None };
        let nn_b = sec(5)?;
        let neural = if !nn_b.is_empty() { Some(S3Neural::from_bytes(nn_b)?) } else { None };
        let ch_b = sec(6)?;
        let chooser = if !ch_b.is_empty() { Some(MlpHead::from_bytes(ch_b)?) } else { None };
        let lb_b = sec(7)?;
        let lookback = if !lb_b.is_empty() { Some(MlpHead::from_bytes(lb_b)?) } else { None };

        Some(Self {
            word_table,
            char_table,
            morph_fuse8,
            bigram_table,
            neural,
            chooser,
            lookback,
            file_bytes: total,
        })
    }

    #[inline(always)]
    pub fn word_entries(&self) -> usize { self.word_table.num_entries }
    #[inline(always)]
    pub fn word_slots(&self) -> usize { self.word_table.num_slots }
    #[inline(always)]
    pub fn char_entries(&self) -> usize { self.char_table.num_entries }
    #[inline(always)]
    pub fn char_slots(&self) -> usize { self.char_table.num_slots }
    #[inline(always)]
    pub fn bigram_entries(&self) -> usize { self.bigram_table.as_ref().map(|b| b.num_entries).unwrap_or(0) }
    #[inline(always)]
    pub fn morph_bytes(&self) -> usize { self.morph_fuse8.as_ref().map(|m| m.byte_len()).unwrap_or(0) }

    #[inline(always)]
    pub fn lookup_word_logp(&self, word_norm: &[char], script: Script) -> Option<f32> {
        let tag = match script {
            Script::Cyrillic => 0u16,
            Script::Latin => 1u16,
            Script::Other => return None,
        };
        let h = hash_word(word_norm);
        self.word_table.lookup_word(h, tag)
    }

    #[inline(always)]
    pub fn is_morph_word(&self, word_norm: &[char]) -> bool {
        match &self.morph_fuse8 {
            Some(f) => f.contains(hash_morph(word_norm)),
            None => false,
        }
    }

    #[inline(always)]
    pub fn lookup_bigram_pmi(&self, prev_norm: &[char], next_norm: &[char], script: Script) -> Option<f32> {
        let sid = match script {
            Script::Cyrillic => 1u64,
            Script::Latin => 2u64,
            Script::Other => return None,
        };
        let bg = self.bigram_table.as_ref()?;
        let h = bigram_key_hash(prev_norm, next_norm, sid);
        bg.lookup_fp(h)
    }

    pub fn score_char_lm(&self, word_norm: &[char], script: Script) -> f32 {
        let (start, end) = match script {
            Script::Cyrillic => (START_CYR, END_CYR),
            Script::Latin => (START_LAT, END_LAT),
            Script::Other => return -30.0,
        };
        let mut buf = [start; 40];
        let max_len = word_norm.len().min(38);
        buf[0] = start;
        buf[1..(max_len + 1)].copy_from_slice(&word_norm[..max_len]);
        buf[max_len + 1] = end;
        let total = max_len + 2;

        let mut sum = 0.0f32;
        for i in 1..total {
            let max_k = (i + 1).min(MAX_ORDER);
            let mut found = false;
            for k in (1..=max_k).rev() {
                let slice = &buf[(i + 1 - k)..=i];
                let h = hash_ngram(slice, k);
                if let Some(lp) = self.char_table.lookup_char(h, k as u16) {
                    sum += lp + ((max_k - k) as f32) * LOG_BACKOFF;
                    found = true;
                    break;
                }
            }
            if !found {
                sum += -14.0 + (max_k as f32) * LOG_BACKOFF;
            }
        }
        sum
    }
}

// ---------- Compact Robin Hood packers ----------

#[derive(Clone, Copy)]
struct RhSlot6 {
    lo: u32,
    hi: u16,
    dist: u32,
}

pub fn pack_table6(items: &[(u64, u32, u16)], load_factor: f64, min_v: f32, max_v: f32) -> Vec<u8> {
    let n_entries = items.len();
    let num_slots = ((n_entries.max(8) as f64) / load_factor).ceil() as usize;
    let mut table = vec![RhSlot6 { lo: 0, hi: 0, dist: 0 }; num_slots];
    let mut max_probe = 0u32;
    let mut inserted = 0usize;

    for &(h, lo, hi) in items {
        let mut cur = RhSlot6 { lo, hi, dist: 0 };
        let mut idx = fastrange(h, num_slots);
        loop {
            let slot = table[idx];
            if slot.lo == 0 && slot.hi == 0 {
                if cur.dist > max_probe {
                    max_probe = cur.dist;
                }
                table[idx] = cur;
                inserted += 1;
                break;
            }
            if slot.lo == cur.lo && (slot.hi & 0xFF00) == (cur.hi & 0xFF00) {
                if (cur.hi & 0xFF) > (slot.hi & 0xFF) {
                    table[idx].hi = cur.hi;
                }
                break;
            }
            if slot.dist < cur.dist {
                if cur.dist > max_probe {
                    max_probe = cur.dist;
                }
                let displaced = slot;
                table[idx] = cur;
                cur = displaced;
            }
            cur.dist += 1;
            idx += 1;
            if idx == num_slots {
                idx = 0;
            }
        }
    }

    let mut out = Vec::with_capacity(20 + num_slots * 6);
    out.extend_from_slice(&(num_slots as u32).to_le_bytes());
    out.extend_from_slice(&(inserted as u32).to_le_bytes());
    out.extend_from_slice(&max_probe.to_le_bytes());
    out.extend_from_slice(&min_v.to_le_bytes());
    out.extend_from_slice(&max_v.to_le_bytes());
    for s in table {
        out.extend_from_slice(&s.lo.to_le_bytes());
        out.extend_from_slice(&s.hi.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct RhSlot5 {
    fp: u32,
    q: u8,
    dist: u32,
}

pub fn pack_table5(items: &[(u64, u32, u8)], load_factor: f64, min_v: f32, max_v: f32) -> Vec<u8> {
    let n_entries = items.len();
    let num_slots = ((n_entries.max(8) as f64) / load_factor).ceil() as usize;
    let mut table = vec![RhSlot5 { fp: 0, q: 0, dist: 0 }; num_slots];
    let mut max_probe = 0u32;
    let mut inserted = 0usize;

    for &(h, fp, q) in items {
        let mut cur = RhSlot5 { fp, q, dist: 0 };
        let mut idx = fastrange(h, num_slots);
        loop {
            let slot = table[idx];
            if slot.fp == 0 {
                if cur.dist > max_probe {
                    max_probe = cur.dist;
                }
                table[idx] = cur;
                inserted += 1;
                break;
            }
            if slot.fp == cur.fp {
                if cur.q > slot.q {
                    table[idx].q = cur.q;
                }
                break;
            }
            if slot.dist < cur.dist {
                if cur.dist > max_probe {
                    max_probe = cur.dist;
                }
                let displaced = slot;
                table[idx] = cur;
                cur = displaced;
            }
            cur.dist += 1;
            idx += 1;
            if idx == num_slots {
                idx = 0;
            }
        }
    }

    let mut out = Vec::with_capacity(20 + num_slots * 5);
    out.extend_from_slice(&(num_slots as u32).to_le_bytes());
    out.extend_from_slice(&(inserted as u32).to_le_bytes());
    out.extend_from_slice(&max_probe.to_le_bytes());
    out.extend_from_slice(&min_v.to_le_bytes());
    out.extend_from_slice(&max_v.to_le_bytes());
    for s in table {
        out.extend_from_slice(&s.fp.to_le_bytes());
        out.push(s.q);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn assemble_v3_blob(
    cyr_alpha: &[char],
    lat_alpha: &[char],
    word_sec: &[u8],
    char_sec: &[u8],
    morph_fuse8: Option<&OwnedFuse8>,
    bigram_sec: Option<&[u8]>,
    neural_sec: Option<&[u8]>,
    chooser_sec: Option<&[u8]>,
    lookback_sec: Option<&[u8]>,
) -> Vec<u8> {
    let mut alpha_sec = Vec::with_capacity(8 + (cyr_alpha.len() + lat_alpha.len()) * 4);
    alpha_sec.extend_from_slice(&(cyr_alpha.len() as u32).to_le_bytes());
    alpha_sec.extend_from_slice(&(lat_alpha.len() as u32).to_le_bytes());
    for &c in cyr_alpha {
        alpha_sec.extend_from_slice(&(c as u32).to_le_bytes());
    }
    for &c in lat_alpha {
        alpha_sec.extend_from_slice(&(c as u32).to_le_bytes());
    }

    let morph_owned = morph_fuse8.map(|f| f.to_bytes());
    let mut flags = 0u32;
    if bigram_sec.is_some() { flags |= FLAG_BIGRAM; }
    if neural_sec.is_some() { flags |= FLAG_NEURAL; }
    if chooser_sec.is_some() { flags |= FLAG_CHOOSER; }
    if lookback_sec.is_some() { flags |= FLAG_LOOKBACK; }
    if morph_owned.is_some() { flags |= FLAG_MORPH_FUSE8; }

    let secs: [&[u8]; NUM_SECTIONS] = [
        &alpha_sec,
        word_sec,
        char_sec,
        morph_owned.as_deref().unwrap_or(&[]),
        bigram_sec.unwrap_or(&[]),
        neural_sec.unwrap_or(&[]),
        chooser_sec.unwrap_or(&[]),
        lookback_sec.unwrap_or(&[]),
        &[],
        &[],
    ];

    let mut out = vec![0u8; V3_HEADER_BYTES];
    let mut dir = [(0u32, 0u32); NUM_SECTIONS];
    for (i, s) in secs.iter().enumerate() {
        if s.is_empty() {
            continue;
        }
        while !out.len().is_multiple_of(8) {
            out.push(0);
        }
        let off = out.len() as u32;
        out.extend_from_slice(s);
        dir[i] = (off, s.len() as u32);
    }
    let total = out.len() as u32;
    out[0..4].copy_from_slice(V3_MAGIC);
    out[4..8].copy_from_slice(&V3_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&flags.to_le_bytes());
    out[12..16].copy_from_slice(&total.to_le_bytes());
    for (i, &(off, len)) in dir.iter().enumerate() {
        out[16 + i * 8..20 + i * 8].copy_from_slice(&off.to_le_bytes());
        out[20 + i * 8..24 + i * 8].copy_from_slice(&len.to_le_bytes());
    }
    out
}
