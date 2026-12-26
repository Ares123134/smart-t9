//! Compact binary statistical language model (`ST9M` v2).
//!
//! ZERO hardcoded words — compiled directly from raw text, weighted frequency
//! corpora, Zipf-ranked web lists, and clean morphological dictionaries.
//!
//! Three compact structures (ZERO plaintext words stored anywhere):
//! 1. `char_table`: order 1..=6 char n-grams (`u64` slot, Stupid Backoff, script-isolated boundaries).
//! 2. `word_table`: 48-bit hashed word unigrams with script-tag verification (`u64` slot).
//! 3. `morph_bloom`: compact Bloom filter (~2.0 MB, 8 hashes, ~0.4% FPR) of clean morphological
//!    dictionary wordforms so rare valid inflections (like `ротации`) are never mangled.

use crate::hash::{bloom_pair, fp48, hash_morph, hash_ngram, hash_word, slot_index, MASK48};
use crate::layout::{detect_script, normalize_char, Script};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"ST9M";
const VERSION: u32 = 2;

const START_CYR: char = '\u{0001}';
const END_CYR: char = '\u{0002}';
const START_LAT: char = '\u{0003}';
const END_LAT: char = '\u{0004}';

const MAX_ORDER: usize = 6;
const LOG_BACKOFF: f32 = -0.916_290_7; // ln(0.4)

const CHAR_LOGP_MIN: f32 = -16.0;
const WORD_LOGP_MIN: f32 = -18.0;

const BLOOM_HASHES: u32 = 8;

#[inline(always)]
fn pack_entry(fp: u64, q_logp: u8, tag: u8) -> u64 {
    (fp & MASK48) | ((q_logp as u64) << 48) | ((tag as u64) << 56)
}

#[inline(always)]
fn unpack_fp(slot: u64) -> u64 {
    slot & MASK48
}

#[inline(always)]
fn unpack_q(slot: u64) -> u8 {
    ((slot >> 48) & 0xFF) as u8
}

#[inline(always)]
fn unpack_tag(slot: u64) -> u8 {
    ((slot >> 56) & 0xFF) as u8
}

#[inline(always)]
fn script_tag(script: Script) -> u8 {
    match script {
        Script::Cyrillic => 1,
        Script::Latin => 2,
        Script::Other => 0,
    }
}

#[inline(always)]
fn quantize(logp: f32, min_val: f32) -> u8 {
    let clamped = logp.clamp(min_val, 0.0);
    let norm = (clamped - min_val) / (-min_val);
    (norm * 255.0).round() as u8
}

#[inline(always)]
fn dequantize(q: u8, min_val: f32) -> f32 {
    min_val + (q as f32 / 255.0) * (-min_val)
}

#[derive(Debug, Clone)]
pub struct ModelStats {
    pub char_entries: usize,
    pub char_slots: usize,
    pub word_entries: usize,
    pub word_slots: usize,
    pub bloom_bytes: usize,
    pub cyr_alphabet_len: usize,
    pub lat_alphabet_len: usize,
    pub file_bytes: usize,
}

pub struct LanguageModel {
    char_table: Vec<u64>,
    char_mask: usize,
    word_table: Vec<u64>,
    word_mask: usize,
    /// Power-of-two byte buffer (`0` bytes when disabled).
    morph_bloom: Vec<u8>,
    morph_bit_mask: u64,
    pub cyr_alphabet: Vec<char>,
    pub lat_alphabet: Vec<char>,
    pub char_entries: usize,
    pub word_entries: usize,
}

impl LanguageModel {
    pub fn empty() -> Self {
        Self {
            char_table: vec![0; 16],
            char_mask: 15,
            word_table: vec![0; 16],
            word_mask: 15,
            morph_bloom: Vec::new(),
            morph_bit_mask: 0,
            cyr_alphabet: Vec::new(),
            lat_alphabet: Vec::new(),
            char_entries: 0,
            word_entries: 0,
        }
    }

    pub fn stats(&self) -> ModelStats {
        let header_bytes = 4 * 10 + (self.cyr_alphabet.len() + self.lat_alphabet.len()) * 4;
        ModelStats {
            char_entries: self.char_entries,
            char_slots: self.char_table.len(),
            word_entries: self.word_entries,
            word_slots: self.word_table.len(),
            bloom_bytes: self.morph_bloom.len(),
            cyr_alphabet_len: self.cyr_alphabet.len(),
            lat_alphabet_len: self.lat_alphabet.len(),
            file_bytes: header_bytes + (self.char_table.len() + self.word_table.len()) * 8 + self.morph_bloom.len(),
        }
    }

    #[inline]
    pub fn alphabet_for(&self, script: Script) -> &[char] {
        match script {
            Script::Cyrillic => &self.cyr_alphabet,
            Script::Latin => &self.lat_alphabet,
            Script::Other => &[],
        }
    }

    /// True if `word_norm` appears in the compiled morphological Bloom filter.
    #[inline]
    pub fn is_morph_word(&self, word_norm: &[char]) -> bool {
        if self.morph_bloom.is_empty() {
            return false;
        }
        let (h1, h2) = bloom_pair(hash_morph(word_norm));
        for i in 0..BLOOM_HASHES {
            let bit = h1.wrapping_add((i as u64).wrapping_mul(h2)) & self.morph_bit_mask;
            let byte = self.morph_bloom[(bit >> 3) as usize];
            if (byte & (1u8 << (bit & 7))) == 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn lookup_word_logp(&self, word_norm: &[char], script: Script) -> Option<f32> {
        let wanted = script_tag(script);
        if wanted == 0 {
            return None;
        }
        let h = hash_word(word_norm);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.word_mask);
        loop {
            let slot = self.word_table[idx];
            let tag = unpack_tag(slot);
            if tag == 0 {
                return None;
            }
            if tag == wanted && unpack_fp(slot) == fp {
                return Some(dequantize(unpack_q(slot), WORD_LOGP_MIN));
            }
            idx = (idx + 1) & self.word_mask;
        }
    }

    #[inline]
    fn lookup_char_ngram(&self, slice: &[char], order: usize) -> Option<f32> {
        let h = hash_ngram(slice, order);
        let fp = fp48(h);
        let mut idx = slot_index(h, self.char_mask);
        let wanted_tag = order as u8;
        loop {
            let slot = self.char_table[idx];
            let tag = unpack_tag(slot);
            if tag == 0 {
                return None;
            }
            if tag == wanted_tag && unpack_fp(slot) == fp {
                return Some(dequantize(unpack_q(slot), CHAR_LOGP_MIN));
            }
            idx = (idx + 1) & self.char_mask;
        }
    }

    /// True string-level log probability under char 6-gram Stupid Backoff LM.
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
                if let Some(lp) = self.lookup_char_ngram(slice, k) {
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

    /// Consistent Bayesian mixture combining corpus word-unigram and char 6-gram LM.
    /// Returns `(mixture_logp, uni_opt, char_logp)`.
    #[inline]
    pub fn score_word(&self, word_norm: &[char], script: Script, uni_weight: f32) -> (f32, Option<f32>, f32) {
        let char_lp = self.score_char_lm(word_norm, script);
        let uni_opt = self.lookup_word_logp(word_norm, script);
        let w = uni_weight.clamp(0.01, 0.99);
        let mix = match uni_opt {
            Some(uni_lp) => log_sum_exp(w.ln() + uni_lp, (1.0 - w).ln() + char_lp),
            None => (1.0 - w).ln() + char_lp,
        };
        (mix, uni_opt, char_lp)
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        w.write_all(&(self.char_table.len() as u32).to_le_bytes())?;
        w.write_all(&(self.char_entries as u32).to_le_bytes())?;
        w.write_all(&(self.word_table.len() as u32).to_le_bytes())?;
        w.write_all(&(self.word_entries as u32).to_le_bytes())?;
        w.write_all(&(self.morph_bloom.len() as u32).to_le_bytes())?;
        w.write_all(&(self.cyr_alphabet.len() as u32).to_le_bytes())?;
        w.write_all(&(self.lat_alphabet.len() as u32).to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?; // reserved
        for &c in &self.cyr_alphabet {
            w.write_all(&(c as u32).to_le_bytes())?;
        }
        for &c in &self.lat_alphabet {
            w.write_all(&(c as u32).to_le_bytes())?;
        }
        for &slot in &self.char_table {
            w.write_all(&slot.to_le_bytes())?;
        }
        for &slot in &self.word_table {
            w.write_all(&slot.to_le_bytes())?;
        }
        if !self.morph_bloom.is_empty() {
            w.write_all(&self.morph_bloom)?;
        }
        w.flush()
    }

    /// Single-pass chunked load from disk — avoids doubling peak RAM during startup.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let r = BufReader::with_capacity(64 * 1024, File::open(path)?);
        Self::load_from_reader(r)
    }

    /// Load directly from embedded bytes (`include_bytes!`) without unpacking to disk.
    pub fn load_from_bytes(bytes: &[u8]) -> std::io::Result<Self> {
        Self::load_from_reader(std::io::Cursor::new(bytes))
    }

    fn load_from_reader<R: Read>(mut r: R) -> std::io::Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad ST9M magic"));
        }
        let ver = read_u32(&mut r)?;
        if ver != VERSION {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported ST9M version"));
        }
        let char_slots = read_u32(&mut r)? as usize;
        let char_entries = read_u32(&mut r)? as usize;
        let word_slots = read_u32(&mut r)? as usize;
        let word_entries = read_u32(&mut r)? as usize;
        let bloom_bytes = read_u32(&mut r)? as usize;
        let cyr_len = read_u32(&mut r)? as usize;
        let lat_len = read_u32(&mut r)? as usize;
        let _reserved = read_u32(&mut r)?;

        if !char_slots.is_power_of_two() || !word_slots.is_power_of_two() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-power-of-two table size"));
        }
        if bloom_bytes != 0 && !bloom_bytes.is_power_of_two() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "non-power-of-two bloom size"));
        }
        if char_slots > 32_000_000 || word_slots > 16_000_000 || bloom_bytes > 32 * 1024 * 1024 || cyr_len > 256 || lat_len > 256 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "model header out of range"));
        }

        let mut cyr_alphabet = Vec::with_capacity(cyr_len);
        for _ in 0..cyr_len {
            if let Some(c) = char::from_u32(read_u32(&mut r)?) {
                cyr_alphabet.push(c);
            }
        }
        let mut lat_alphabet = Vec::with_capacity(lat_len);
        for _ in 0..lat_len {
            if let Some(c) = char::from_u32(read_u32(&mut r)?) {
                lat_alphabet.push(c);
            }
        }

        let char_table = read_u64_chunked(&mut r, char_slots)?;
        let word_table = read_u64_chunked(&mut r, word_slots)?;
        let mut morph_bloom = vec![0u8; bloom_bytes];
        if bloom_bytes > 0 {
            r.read_exact(&mut morph_bloom)?;
        }
        let morph_bit_mask = if bloom_bytes > 0 { (bloom_bytes as u64 * 8) - 1 } else { 0 };

        Ok(Self {
            char_table,
            char_mask: char_slots - 1,
            word_table,
            word_mask: word_slots - 1,
            morph_bloom,
            morph_bit_mask,
            cyr_alphabet,
            lat_alphabet,
            char_entries,
            word_entries,
        })
    }
}

#[inline(always)]
fn log_sum_exp(a: f32, b: f32) -> f32 {
    if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_chunked(r: &mut impl Read, count: usize) -> std::io::Result<Vec<u64>> {
    let mut out = Vec::with_capacity(count);
    let mut chunk = [0u8; 8 * 1024];
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(1024);
        let bytes = &mut chunk[..(take * 8)];
        r.read_exact(bytes)?;
        for c in bytes.chunks_exact(8) {
            out.push(u64::from_le_bytes(c.try_into().unwrap()));
        }
        remaining -= take;
    }
    Ok(out)
}

fn next_pow2_for(entries: usize, max_load: f64) -> usize {
    let needed = ((entries.max(8) as f64) / max_load).ceil() as usize;
    needed.next_power_of_two().max(16)
}

// =========================================================================
// Trainer (consistent raw probability scale + optional web rank + morph Bloom)
// =========================================================================

pub struct TrainOptions {
    pub min_ru_word_count: u64,
    pub min_en_word_count: u64,
    pub min_ngram_count: u64,
    pub min_ngram_docs: u32,
    pub bloom_bytes: usize,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            min_ru_word_count: 35,
            min_en_word_count: 150,
            min_ngram_count: 150,
            min_ngram_docs: 2,
            bloom_bytes: 2 * 1024 * 1024, // 2.0 MB power-of-two Bloom (~0.38% FPR on 1.45M forms)
        }
    }
}

pub fn ingest_freq_file(path: &Path, target: &mut HashMap<Vec<char>, u64>, min_count: u64) -> std::io::Result<usize> {
    let reader = BufReader::new(File::open(path)?);
    let mut kept = 0usize;
    for line in reader.lines() {
        let line = line?;
        let mut parts = line.split_whitespace();
        let Some(raw_word) = parts.next() else { continue };
        let Some(raw_cnt) = parts.next() else { continue };
        let Ok(cnt) = raw_cnt.parse::<u64>() else { continue };
        if cnt < min_count {
            continue;
        }
        let norm: Vec<char> = raw_word.chars().map(normalize_char).collect();
        if norm.is_empty() || norm.len() > 28 || detect_script(&norm) == Script::Other {
            continue;
        }
        *target.entry(norm).or_insert(0) += cnt;
        kept += 1;
    }
    Ok(kept)
}

/// Ingest a Zipf-ranked word list (e.g. Leeds web/news top-50k).
/// Synthesizes a calibrated count proportional to `scale / (rank + 10)` so web/modern
/// terms blend smoothly without overwhelming spoken corpus frequencies.
pub fn ingest_rank_file(
    path: &Path,
    target: &mut HashMap<Vec<char>, u64>,
    max_rank: usize,
    scale: f64,
) -> std::io::Result<usize> {
    let reader = BufReader::new(File::open(path)?);
    let mut kept = 0usize;
    for (idx, line) in reader.lines().enumerate() {
        if idx >= max_rank {
            break;
        }
        let line = line?;
        let raw_word = line.trim();
        if raw_word.is_empty() {
            continue;
        }
        let norm: Vec<char> = raw_word.chars().map(normalize_char).collect();
        if norm.is_empty() || norm.len() > 28 || detect_script(&norm) == Script::Other {
            continue;
        }
        let synth = (scale / ((idx as f64) + 25.0)).round().max(40.0) as u64;
        *target.entry(norm).or_insert(0) += synth;
        kept += 1;
    }
    Ok(kept)
}

pub fn ingest_text_file(path: &Path, target: &mut HashMap<Vec<char>, u64>) -> std::io::Result<usize> {
    let reader = BufReader::new(File::open(path)?);
    let mut tokens = 0usize;
    let mut cur: Vec<char> = Vec::with_capacity(32);
    for line in reader.lines() {
        let line = line?;
        cur.clear();
        for ch in line.chars().chain(std::iter::once(' ')) {
            if ch.is_alphabetic() {
                cur.push(normalize_char(ch));
            } else if !cur.is_empty() {
                if cur.len() <= 28 && detect_script(&cur) != Script::Other {
                    *target.entry(cur.clone()).or_insert(0) += 1;
                    tokens += 1;
                }
                cur.clear();
            }
        }
    }
    Ok(tokens)
}

/// Build a compact morphological Bloom filter from a clean dictionary file (one word per line).
/// Skips hyphenated/mixed/short ALL_CAPS entries to avoid polluting the filter with acronyms.
pub fn build_morph_bloom(paths: &[std::path::PathBuf], bloom_bytes: usize) -> std::io::Result<(Vec<u8>, usize)> {
    if paths.is_empty() || bloom_bytes == 0 {
        return Ok((Vec::new(), 0));
    }
    let size = bloom_bytes.next_power_of_two();
    let bit_mask = (size as u64 * 8) - 1;
    let mut bits = vec![0u8; size];
    let mut inserted = 0usize;
    for p in paths {
        let reader = BufReader::new(File::open(p)?);
        for line in reader.lines() {
            let line = line?;
            let raw = line.trim();
            if raw.is_empty() {
                continue;
            }
            let raw_chars: Vec<char> = raw.chars().collect();
            if raw_chars.len() < 3 || raw_chars.len() > 32 {
                continue;
            }
            // Skip short ALL_CAPS dictionary abbreviations (except normal lowercase words).
            if raw_chars.len() <= 3 && raw_chars.iter().all(|c| c.is_uppercase()) {
                continue;
            }
            let norm: Vec<char> = raw_chars.iter().map(|&c| normalize_char(c)).collect();
            if detect_script(&norm) == Script::Other {
                continue;
            }
            let (h1, h2) = bloom_pair(hash_morph(&norm));
            for i in 0..BLOOM_HASHES {
                let bit = h1.wrapping_add((i as u64).wrapping_mul(h2)) & bit_mask;
                bits[(bit >> 3) as usize] |= 1u8 << (bit & 7);
            }
            inserted += 1;
        }
    }
    Ok((bits, inserted))
}

#[derive(Default, Clone, Copy)]
struct NgramAgg {
    weight: u64,
    docs: u32,
}

pub fn train_model(
    word_counts: &HashMap<Vec<char>, u64>,
    morph_bloom: Vec<u8>,
    opts: &TrainOptions,
) -> LanguageModel {
    let mut cyr_total: u64 = 0;
    let mut lat_total: u64 = 0;
    let mut cyr_chars: HashMap<char, u64> = HashMap::new();
    let mut lat_chars: HashMap<char, u64> = HashMap::new();

    let mut filtered: Vec<(&[char], u64, Script)> = Vec::with_capacity(word_counts.len());
    for (word, &cnt) in word_counts {
        let script = detect_script(word);
        let floor = match script {
            Script::Cyrillic => opts.min_ru_word_count,
            Script::Latin => opts.min_en_word_count,
            Script::Other => continue,
        };
        if cnt < floor {
            continue;
        }
        filtered.push((word.as_slice(), cnt, script));
        match script {
            Script::Cyrillic => {
                cyr_total += cnt;
                for &c in word {
                    *cyr_chars.entry(c).or_insert(0) += cnt;
                }
            }
            Script::Latin => {
                lat_total += cnt;
                for &c in word {
                    *lat_chars.entry(c).or_insert(0) += cnt;
                }
            }
            Script::Other => {}
        }
    }

    let mut cyr_alphabet: Vec<char> = cyr_chars.into_keys().collect();
    cyr_alphabet.sort();
    let mut lat_alphabet: Vec<char> = lat_chars.into_keys().collect();
    lat_alphabet.sort();

    // Consistent weighting: use the exact same raw counts as word_unigrams so
    // `P_char(w)` and `P_uni(w)` live on identical calibrated probability scales.
    let mut ngram_counts: Vec<HashMap<Vec<char>, NgramAgg>> =
        (0..MAX_ORDER).map(|_| HashMap::new()).collect();
    let mut ctx_counts: Vec<HashMap<Vec<char>, u64>> =
        (0..MAX_ORDER).map(|_| HashMap::new()).collect();
    let mut cyr_char_total: u64 = 0;
    let mut lat_char_total: u64 = 0;

    let mut padded: Vec<char> = Vec::with_capacity(40);
    for &(word, w, script) in &filtered {
        let (start, end) = match script {
            Script::Cyrillic => (START_CYR, END_CYR),
            Script::Latin => (START_LAT, END_LAT),
            Script::Other => continue,
        };
        padded.clear();
        padded.push(start);
        padded.extend_from_slice(word);
        padded.push(end);

        for i in 1..padded.len() {
            match script {
                Script::Cyrillic => cyr_char_total += w,
                Script::Latin => lat_char_total += w,
                Script::Other => {}
            }
            let max_k = (i + 1).min(MAX_ORDER);
            for k in 1..=max_k {
                let slice = &padded[(i + 1 - k)..=i];
                let entry = ngram_counts[k - 1].entry(slice.to_vec()).or_default();
                entry.weight = entry.weight.saturating_add(w);
                entry.docs = entry.docs.saturating_add(1);
                if k >= 2 {
                    let ctx = &slice[..(k - 1)];
                    *ctx_counts[k - 1].entry(ctx.to_vec()).or_insert(0) += w;
                }
            }
        }
    }

    let mut char_items: Vec<(u64, u64, u8, u8)> = Vec::new();
    for k in 1..=MAX_ORDER {
        let min_w = if k <= 2 {
            (opts.min_ngram_count / 6).max(1)
        } else if k == 3 {
            (opts.min_ngram_count / 3).max(1)
        } else {
            opts.min_ngram_count.max(1)
        };
        let min_d = if k <= 4 { 1 } else { opts.min_ngram_docs };

        for (gram, agg) in &ngram_counts[k - 1] {
            if k > 1 && (agg.weight < min_w || agg.docs < min_d) {
                continue;
            }
            let denom = if k == 1 {
                let last = gram[0];
                if ('а'..='я').contains(&last) || last == END_CYR {
                    cyr_char_total.max(1)
                } else {
                    lat_char_total.max(1)
                }
            } else {
                let ctx = &gram[..(k - 1)];
                ctx_counts[k - 1].get(ctx).copied().unwrap_or(agg.weight).max(1)
            };
            let lp = ((agg.weight as f64) / (denom as f64)).ln() as f32;
            let q = quantize(lp, CHAR_LOGP_MIN);
            let h = hash_ngram(gram, k);
            char_items.push((h, fp48(h), q, k as u8));
        }
    }

    let char_slots = next_pow2_for(char_items.len(), 0.68);
    let char_mask = char_slots - 1;
    let mut char_table = vec![0u64; char_slots];
    let mut char_inserted = 0usize;
    for (h, fp, q, order) in char_items {
        let mut idx = slot_index(h, char_mask);
        loop {
            let slot = char_table[idx];
            let tag = unpack_tag(slot);
            if tag == 0 {
                char_table[idx] = pack_entry(fp, q, order);
                char_inserted += 1;
                break;
            }
            if tag == order && unpack_fp(slot) == fp {
                if q > unpack_q(slot) {
                    char_table[idx] = pack_entry(fp, q, order);
                }
                break;
            }
            idx = (idx + 1) & char_mask;
        }
    }

    let word_slots = next_pow2_for(filtered.len(), 0.65);
    let word_mask = word_slots - 1;
    let mut word_table = vec![0u64; word_slots];
    let mut word_inserted = 0usize;

    for &(word, cnt, script) in &filtered {
        let (denom, tag) = match script {
            Script::Cyrillic => (cyr_total.max(1), 1u8),
            Script::Latin => (lat_total.max(1), 2u8),
            Script::Other => continue,
        };
        let lp = ((cnt as f64) / (denom as f64)).ln() as f32;
        let q = quantize(lp, WORD_LOGP_MIN);
        let h = hash_word(word);
        let fp = fp48(h);
        let mut idx = slot_index(h, word_mask);
        loop {
            let slot = word_table[idx];
            let existing_tag = unpack_tag(slot);
            if existing_tag == 0 {
                word_table[idx] = pack_entry(fp, q, tag);
                word_inserted += 1;
                break;
            }
            if existing_tag == tag && unpack_fp(slot) == fp {
                if q > unpack_q(slot) {
                    word_table[idx] = pack_entry(fp, q, tag);
                }
                break;
            }
            idx = (idx + 1) & word_mask;
        }
    }

    let morph_bit_mask = if morph_bloom.is_empty() { 0 } else { (morph_bloom.len() as u64 * 8) - 1 };

    LanguageModel {
        char_table,
        char_mask,
        word_table,
        word_mask,
        morph_bloom,
        morph_bit_mask,
        cyr_alphabet,
        lat_alphabet,
        char_entries: char_inserted,
        word_entries: word_inserted,
    }
}
