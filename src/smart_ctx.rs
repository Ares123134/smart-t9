//! Contextual cascade engine (`ST9-V4`):
//! - Fast Path: skips neural/MLP completely for confident known words (~1-4 µs).
//! - Smart Path: bounded edit-1 + full `morph_fuse8` inflection coverage + hyphen insert +
//!   word split + bounded edit-2 -> S3-v2 12-word recurrent encoder + `ST9P` chooser MLP.
//! - Look-Back Path: re-evaluates `w_{t-1}` using `w_t` as right context (catches `я е знаю -> не`,
//!   `-тся/-ться`, `по этому -> поэтому` / `какой то -> какой-то` merges, case endings `в течении -> течение`,
//!   and real-word confusions like `не/ни`).
//! - Feature Extraction: shared directly by `dump-features` so train/serve skew is 0%.

use crate::adaptive::{KeyTimingTracker, UserProfile};
use crate::config::Config;
use crate::engine::{analyze_word, is_expressive_mash, try_layout_swap, AnalysisResult, Correction, EditKind};
use crate::features::{
    fill_chooser_features, fill_lookback_features, is_tsya_pair, lookup_bg_score, CandidateMeta,
    CHOOSER_DIM, LOOKBACK_DIM,
};
use crate::layout::{
    detect_case, detect_script, fill_adjacent_keys, key_distance, normalize_char,
    phonetic_confusions, preserve_yo_case, vowel_alt, Script, WordCase,
};
use crate::model::LanguageModel;
use crate::neural::{ContextToken, S3Neural};

pub type NnScorePairList = Vec<Option<(f32, f32)>>;
pub type NnCandScores = (NnScorePairList, NnScorePairList);

pub const CTX_LEFT: usize = 12;
const MAX_WORD: usize = 40;
const MAX_CANDS: usize = 24;
const NN_TOP_K: usize = 10;

#[derive(Clone, Copy)]
pub struct RawCand {
    pub chars: [char; MAX_WORD],
    pub len: usize,
    pub meta: CandidateMeta,
    pub removed: [u8; 8],
    pub removed_len: usize,
    pub pre_score: f32,
}

#[derive(Clone, Copy)]
pub struct NormContext<'a> {
    pub left: [&'a [char]; CTX_LEFT],
    pub left_is_bos: [bool; CTX_LEFT],
    pub right: Option<&'a [char]>,
    pub right_is_eos: bool,
}

impl<'a> NormContext<'a> {
    pub fn empty() -> Self {
        Self {
            left: [&[]; CTX_LEFT],
            left_is_bos: [false; CTX_LEFT],
            right: None,
            right_is_eos: false,
        }
    }

    pub fn from_left_slices(
        left_slices: &[&'a [char]],
        add_bos: bool,
        right: Option<&'a [char]>,
        right_is_eos: bool,
    ) -> Self {
        let mut left = [&[][..]; CTX_LEFT];
        let mut left_is_bos = [false; CTX_LEFT];
        let take = left_slices.len().min(CTX_LEFT);
        let start_src = left_slices.len() - take;
        let start_dst = CTX_LEFT - take;
        left[start_dst..start_dst + take].copy_from_slice(&left_slices[start_src..start_src + take]);
        if add_bos && start_dst > 0 {
            left_is_bos[start_dst - 1] = true;
        }
        Self { left, left_is_bos, right, right_is_eos }
    }

    pub fn last_left(&self) -> Option<&'a [char]> {
        let s = self.left[CTX_LEFT - 1];
        if s.is_empty() { None } else { Some(s) }
    }

    pub fn to_tokens(self) -> ([ContextToken<'a>; CTX_LEFT], Option<ContextToken<'a>>) {
        let mut lt = [ContextToken::Pad; CTX_LEFT];
        for (i, slot) in lt.iter_mut().enumerate() {
            if self.left_is_bos[i] {
                *slot = ContextToken::Bos;
            } else if !self.left[i].is_empty() {
                *slot = ContextToken::Word(self.left[i]);
            }
        }
        let rt = if self.right_is_eos {
            Some(ContextToken::Eos)
        } else {
            self.right.filter(|w| !w.is_empty()).map(ContextToken::Word)
        };
        (lt, rt)
    }
}

/// Push candidate into top-`MAX_CANDS` deduplicated list ranked by heuristic pre-score.
fn push_cand(list: &mut Vec<RawCand>, cand: &[char], meta: CandidateMeta, removed: &[u8], pre_score: f32) {
    if cand.is_empty() || cand.len() > MAX_WORD {
        return;
    }
    if let Some(ex) = list.iter_mut().find(|c| &c.chars[..c.len] == cand) {
        if pre_score > ex.pre_score {
            ex.meta = meta;
            ex.pre_score = pre_score;
            let rl = removed.len().min(8);
            ex.removed[..rl].copy_from_slice(&removed[..rl]);
            ex.removed_len = rl;
        }
        return;
    }
    let mut buf = [0 as char; MAX_WORD];
    buf[..cand.len()].copy_from_slice(cand);
    let mut rb = [0u8; 8];
    let rl = removed.len().min(8);
    rb[..rl].copy_from_slice(&removed[..rl]);
    let item = RawCand { chars: buf, len: cand.len(), meta, removed: rb, removed_len: rl, pre_score };
    if list.len() < MAX_CANDS {
        list.push(item);
    } else if let Some((min_i, min_s)) = list
        .iter()
        .enumerate()
        .map(|(i, c)| (i, c.pre_score))
        .min_by(|a, b| a.1.total_cmp(&b.1))
    {
        if pre_score > min_s {
            list[min_i] = item;
        }
    }
}

/// Gather candidate edits for `norm` (nonword, chatter, hyphen, split, bounded edit-2, or targeted realword/lookback).
/// Compares true lowercase `lower` (without `ё -> е`) for duplicate-letter detection so `неё`/`её` stay intact.
#[allow(clippy::too_many_arguments)]
pub fn gather_candidates(
    lower: &[char],
    norm: &[char],
    script: Script,
    char_gaps_ms: &[u32],
    cfg: &Config,
    model: &LanguageModel,
    timing: &KeyTimingTracker,
    include_realword: bool,
    out: &mut Vec<RawCand>,
) {
    out.clear();
    let len = norm.len();
    if len == 0 || len > MAX_WORD {
        return;
    }

    let (typed_score, typed_uni_opt, typed_char_lp) = model.score_word(norm, script, cfg.unigram_weight);
    let typed_has_uni = typed_uni_opt.is_some();
    let typed_uni_lp = typed_uni_opt.unwrap_or(-20.0);
    let typed_is_morph = script == Script::Cyrillic && model.is_morph_word(norm);
    let invalid_ru_start = script == Script::Cyrillic && matches!(norm[0], 'ь' | 'ъ');
    let typed_known = (typed_has_uni || (typed_is_morph && (typed_char_lp / len as f32) >= -5.2)) && !invalid_ru_start;

    let mut suspect_idx = [0u8; 16];
    let mut suspect_gap = [0u32; 16];
    let mut suspect_len = 0usize;
    for i in 1..len {
        if lower[i] == lower[i - 1] {
            let g = char_gaps_ms.get(i).copied().unwrap_or(999);
            if g < cfg.chatter_suspect_ms && suspect_len < suspect_idx.len() {
                suspect_idx[suspect_len] = i as u8;
                suspect_gap[suspect_len] = g;
                suspect_len += 1;
            }
        }
    }

    let emit = |out: &mut Vec<RawCand>,
                    cand: &[char],
                    kind: EditKind,
                    pos_idx: usize,
                    key_d: f32,
                    is_dup_ins: bool,
                    t_bonus: f32,
                    removed: &[u8],
                    allow_without_uni: bool,
                    allow_morph_fallback: bool| {
        if cand.is_empty() || cand.len() > MAX_WORD || cand == norm {
            return;
        }
        let (cand_score, cand_uni_opt, cand_char_lp) = model.score_word(cand, script, cfg.unigram_weight);
        let cand_has_uni = cand_uni_opt.is_some();
        let cand_is_morph = model.is_morph_word(cand);
        if !cand_has_uni {
            let morph_min_cpc = if cand.len() >= 6 { -4.6 } else { -3.9 };
            if allow_without_uni {
                // OK (chatter multi-collapse etc.)
            } else if allow_morph_fallback && cand_is_morph && cand.len() >= 5 && (cand_char_lp / cand.len() as f32) >= morph_min_cpc {
                // Valid rare inflection verified by both BinaryFuse8 AND char-LM phonotactics!
            } else {
                return;
            }
        }
        // Calibrated unigram estimate for morph-only words (-13.8) vs unverified OOV (-18.5)
        let cand_uni_lp = cand_uni_opt.unwrap_or(if cand_is_morph { -13.8 } else { -18.5 });
        let is_edge = pos_idx == 0 || pos_idx + 1 >= len;
        let pos_ratio = if len > 1 { pos_idx as f32 / (len - 1) as f32 } else { 0.0 };
        let tsya = is_tsya_pair(norm, cand);
        let prior_est = match kind {
            EditKind::DoubleCollapse | EditKind::MultiCollapse => t_bonus,
            EditKind::Transpose => -1.2,
            EditKind::Delete => if is_edge { -4.0 } else { -1.8 },
            EditKind::Substitute => if key_d > 2.0 { -2.6 } else if pos_idx == 0 { -2.8 } else { -1.5 },
            EditKind::PhoneticSub => if tsya { -0.4 } else if pos_idx == 0 { -3.0 } else { -1.4 },
            EditKind::Insert => if is_dup_ins { -0.1 } else if is_edge { -3.0 } else { -1.8 },
            EditKind::Vowel2 => -2.8,
            EditKind::Edit2 => -3.6,
            EditKind::HyphenInsert => -0.8,
            EditKind::Split => -2.2,
            EditKind::Merge => -1.0,
            EditKind::LayoutSwap => 0.0,
        };
        let morph_pen = if !cand_has_uni && !allow_without_uni { -1.0 } else { 0.0 };
        let pre = (cand_score - typed_score) + prior_est + morph_pen;
        let meta = CandidateMeta {
            kind,
            typed_has_uni,
            typed_uni_lp,
            typed_char_lp,
            typed_is_morph,
            typed_len: len,
            invalid_ru_start,
            cand_has_uni,
            cand_uni_lp,
            cand_char_lp,
            cand_is_morph,
            cand_len: cand.len(),
            typed_score,
            cand_score,
            script,
            edit_pos_ratio: pos_ratio,
            is_edge_edit: is_edge,
            key_distance: key_d,
            is_dup_insert: is_dup_ins,
            is_tsya_flip: tsya,
            timing_bonus: t_bonus,
            split_inner_bg: 0.0,
            min_part_uni_lp: 0.0,
        };
        push_cand(out, cand, meta, removed, pre);
    };

    let mut tmp = [0 as char; MAX_WORD];

    // 1. Single double-letter collapse (true lowercase match -> keeps `неё`/`её` untouched!)
    for i in 1..len {
        if lower[i] == lower[i - 1] {
            let gap = char_gaps_ms.get(i).copied().unwrap_or(999);
            let is_ru_ee_end = script == Script::Cyrillic && len >= 4 && i == len - 1 && norm[i] == 'е';
            if is_ru_ee_end && gap >= 45 {
                continue;
            }
            let bonus = timing.timing_bonus_nats(gap, cfg.chatter_suspect_ms);
            tmp[..i].copy_from_slice(&norm[..i]);
            tmp[i..len - 1].copy_from_slice(&norm[i + 1..len]);
            let allow_no_uni = !typed_known && bonus >= 1.2;
            emit(out, &tmp[..len - 1], EditKind::DoubleCollapse, i, 0.0, false, bonus, &[i as u8], allow_no_uni, !typed_known);
        }
    }

    // 2. Multi-collapse (only when >= 2 suspect bounce gaps)
    if suspect_len >= 2 {
        let mut ol = 0usize;
        let mut bsum = 0.0f32;
        let mut dropped_any = false;
        for (i, &c) in norm.iter().enumerate() {
            let mut drop = false;
            for s in 0..suspect_len {
                if suspect_idx[s] as usize == i {
                    let is_ru_ee_end = script == Script::Cyrillic && len >= 4 && i == len - 1 && c == 'е' && suspect_gap[s] >= 45;
                    if !is_ru_ee_end {
                        bsum += timing.timing_bonus_nats(suspect_gap[s], cfg.chatter_suspect_ms);
                        drop = true;
                        dropped_any = true;
                    }
                    break;
                }
            }
            if !drop {
                tmp[ol] = c;
                ol += 1;
            }
        }
        if dropped_any {
            let avg_b = (bsum / suspect_len as f32).min(6.0);
            emit(out, &tmp[..ol], EditKind::MultiCollapse, suspect_idx[0] as usize, 0.0, false, avg_b, &suspect_idx[..suspect_len], true, true);
        }
    }

    // 3. Targeted run collapse (>= 3 identical chars with fast bounce gap)
    {
        let mut i = 0;
        while i < len {
            let mut j = i + 1;
            while j < len && lower[j] == lower[i] {
                j += 1;
            }
            if j - i >= 3 {
                let mut best_g = 999u32;
                let mut rem = [0u8; 8];
                let mut rl = 0usize;
                for k in (i + 1)..j {
                    best_g = best_g.min(char_gaps_ms.get(k).copied().unwrap_or(999));
                    if rl < rem.len() {
                        rem[rl] = k as u8;
                        rl += 1;
                    }
                }
                if best_g < cfg.chatter_suspect_ms {
                    let bonus = timing.timing_bonus_nats(best_g, cfg.chatter_suspect_ms);
                    let mut n1 = 0usize;
                    tmp[..=i].copy_from_slice(&norm[..=i]);
                    n1 += i + 1;
                    tmp[n1..n1 + (len - j)].copy_from_slice(&norm[j..len]);
                    n1 += len - j;
                    emit(out, &tmp[..n1], EditKind::MultiCollapse, i, 0.0, false, bonus, &rem[..rl], true, true);
                    let mut n2 = 0usize;
                    tmp[..=(i + 1)].copy_from_slice(&norm[..=(i + 1)]);
                    n2 += i + 2;
                    tmp[n2..n2 + (len - j)].copy_from_slice(&norm[j..len]);
                    n2 += len - j;
                    emit(out, &tmp[..n2], EditKind::MultiCollapse, i, 0.0, false, bonus, &rem[1..rl], true, true);
                }
            }
            i = j;
        }
    }

    let alphabet = model.alphabet_for(script);

    // 4. Targeted Russian -тся <-> -ться flip (works EVEN when `typed_known` in lookback/realword mode!)
    let mut emitted_tsya_in_lb = false;
    if script == Script::Cyrillic && len >= 5 && (include_realword || !typed_known) {
        if norm[len - 4..] == ['т', 'ь', 'с', 'я'] {
            tmp[..len - 3].copy_from_slice(&norm[..len - 3]);
            tmp[len - 3..len - 1].copy_from_slice(&['с', 'я']);
            emit(out, &tmp[..len - 1], EditKind::Delete, len - 3, 0.0, false, 0.0, &[], false, true);
            if include_realword && typed_known { emitted_tsya_in_lb = true; }
        } else if norm[len - 3..] == ['т', 'с', 'я'] && len < MAX_WORD {
            tmp[..len - 2].copy_from_slice(&norm[..len - 2]);
            tmp[len - 2] = 'ь';
            tmp[len - 1] = 'с';
            tmp[len] = 'я';
            emit(out, &tmp[..len + 1], EditKind::Insert, len - 2, 0.0, false, 0.0, &[], false, true);
            if include_realword && typed_known { emitted_tsya_in_lb = true; }
        }
    }
    if emitted_tsya_in_lb {
        return;
    }

    // 5. Lookback-only 1-char -> 2-char common word recovery (`е -> не`, `а -> на`, `т -> то`, `н -> но`)
    if include_realword && len == 1 {
        for &ch in alphabet {
            tmp[0] = ch;
            tmp[1] = norm[0];
            if let Some(lp) = model.lookup_word_logp(&tmp[..2], script) {
                if lp >= -8.0 {
                    emit(out, &tmp[..2], EditKind::Insert, 0, 0.0, false, 0.0, &[], false, false);
                }
            }
            tmp[0] = norm[0];
            tmp[1] = ch;
            if let Some(lp) = model.lookup_word_logp(&tmp[..2], script) {
                if lp >= -8.0 {
                    emit(out, &tmp[..2], EditKind::Insert, 1, 0.0, false, 0.0, &[], false, false);
                }
            }
        }
        return;
    }

    // 6. Targeted 2-letter impossible `ь`/`ъ` start (`ьы -> ты`)
    if len == 2 && invalid_ru_start {
        tmp[..2].copy_from_slice(norm);
        let mut adj = [0 as char; 12];
        let n_adj = fill_adjacent_keys(norm[0], alphabet, &mut adj);
        for &nb in &adj[..n_adj] {
            tmp[0] = nb;
            let kd = key_distance(norm[0], nb).unwrap_or(1.5);
            emit(out, &tmp[..2], EditKind::Substitute, 0, kd, false, 0.0, &[], false, false);
        }
        return;
    }

    // 6b. Lookback real-word short confusables (`не/ни`, `то/но`, `на/па/по`, `он/она`, etc.)
    if include_realword && typed_known && len == 2 {
        tmp[..2].copy_from_slice(norm);
        for i in 0..2 {
            let orig_c = norm[i];
            for &alt in phonetic_confusions(orig_c, script) {
                tmp[i] = alt;
                if let Some(lp) = model.lookup_word_logp(&tmp[..2], script) {
                    if lp >= -7.8 {
                        emit(out, &tmp[..2], EditKind::PhoneticSub, i, 0.0, false, 0.0, &[], false, false);
                    }
                }
            }
            tmp[i] = orig_c;
        }
        return;
    }

    // 7. Full edit-1 + hyphen + split + bounded edit-2 (unknown words, OR targeted realword in lookback!)
    let allow_realword_edit = include_realword && len >= 3;
    let use_morph_fb = !typed_known && len >= 5;
    if (!typed_known || allow_realword_edit) && (3..=24).contains(&len) {
        // 7a. For known realwords in lookback: focus on high-value real-word confusions
        // (case-ending 1-char swaps/additions/deletions + phonetic subs + adjacent subs)
        if typed_known && include_realword {
            // Last 1..2 char inflection/case-ending swaps (`течении -> течение`, `одном -> одной`, `предоставляется -> предоставляются`)
            tmp[..len].copy_from_slice(norm);
            let start_p = len.saturating_sub(2);
            for i in start_p..len {
                let orig_c = norm[i];
                for &ch in alphabet {
                    if ch == orig_c { continue; }
                    tmp[i] = ch;
                    if model.lookup_word_logp(&tmp[..len], script).is_some() {
                        let kd = key_distance(orig_c, ch).unwrap_or(2.2);
                        let is_ph = phonetic_confusions(orig_c, script).contains(&ch);
                        let kind = if is_ph { EditKind::PhoneticSub } else { EditKind::Substitute };
                        emit(out, &tmp[..len], kind, i, kd, false, 0.0, &[], false, false);
                    }
                }
                tmp[i] = orig_c;
            }
            // Append 1 char at end (`конкурс -> конкурсе`) or delete last char
            if (4..MAX_WORD).contains(&len) {
                tmp[..len].copy_from_slice(norm);
                for &ch in &['а', 'е', 'и', 'о', 'у', 'ы', 'ю', 'я', 'й', 'м', 'х', 'ь'] {
                    tmp[len] = ch;
                    if model.lookup_word_logp(&tmp[..len + 1], script).is_some() {
                        emit(out, &tmp[..len + 1], EditKind::Insert, len, 0.0, false, 0.0, &[], false, false);
                    }
                }
            }
            // Phonetic + adjacent subs across word (`снутри -> внутри`, `одной -> одном`)
            tmp[..len].copy_from_slice(norm);
            for i in 0..len {
                let orig_c = norm[i];
                for &alt in phonetic_confusions(orig_c, script) {
                    tmp[i] = alt;
                    if model.lookup_word_logp(&tmp[..len], script).is_some() {
                        emit(out, &tmp[..len], EditKind::PhoneticSub, i, 0.0, false, 0.0, &[], false, false);
                    }
                }
                let mut adj = [0 as char; 12];
                let n_adj = fill_adjacent_keys(orig_c, alphabet, &mut adj);
                for &nb in &adj[..n_adj] {
                    tmp[i] = nb;
                    if model.lookup_word_logp(&tmp[..len], script).is_some() {
                        let kd = key_distance(orig_c, nb).unwrap_or(1.4);
                        emit(out, &tmp[..len], EditKind::Substitute, i, kd, false, 0.0, &[], false, false);
                    }
                }
                tmp[i] = orig_c;
            }
            return;
        }

        // 7b. Unknown word full edit-1 with complete `morph_fuse8` coverage!
        // Transpose
        tmp[..len].copy_from_slice(norm);
        for i in 0..len - 1 {
            if norm[i] == norm[i + 1] { continue; }
            tmp.swap(i, i + 1);
            emit(out, &tmp[..len], EditKind::Transpose, i, 0.0, false, 0.0, &[], false, use_morph_fb);
            tmp.swap(i, i + 1);
        }
        // Delete
        for i in 0..len {
            if i > 0 && norm[i] == norm[i - 1] { continue; }
            tmp[..i].copy_from_slice(&norm[..i]);
            tmp[i..len - 1].copy_from_slice(&norm[i + 1..len]);
            emit(out, &tmp[..len - 1], EditKind::Delete, i, 0.0, false, 0.0, &[], false, use_morph_fb);
        }
        // Substitution: full alphabet against word_table + adjacent/phonetic/long-word morph_fuse8!
        tmp[..len].copy_from_slice(norm);
        for i in 0..len {
            let orig_c = norm[i];
            if len >= 4 {
                for &ch in alphabet {
                    if ch == orig_c { continue; }
                    tmp[i] = ch;
                    let kd = key_distance(orig_c, ch).unwrap_or(2.8);
                    let morph_ok = use_morph_fb && (kd <= 1.46 || len >= 6);
                    if model.lookup_word_logp(&tmp[..len], script).is_some()
                        || (morph_ok && model.is_morph_word(&tmp[..len]))
                    {
                        emit(out, &tmp[..len], EditKind::Substitute, i, kd, false, 0.0, &[], false, morph_ok);
                    }
                }
            } else {
                let mut adj = [0 as char; 12];
                let n_adj = fill_adjacent_keys(orig_c, alphabet, &mut adj);
                for &nb in &adj[..n_adj] {
                    tmp[i] = nb;
                    let kd = key_distance(orig_c, nb).unwrap_or(1.4);
                    emit(out, &tmp[..len], EditKind::Substitute, i, kd, false, 0.0, &[], false, false);
                }
            }
            tmp[i] = orig_c;
        }
        // Phonetic substitution (always morph-backed for len >= 5!)
        tmp[..len].copy_from_slice(norm);
        for i in 0..len {
            let confs = phonetic_confusions(norm[i], script);
            if confs.is_empty() { continue; }
            let orig_c = norm[i];
            for &alt in confs {
                tmp[i] = alt;
                emit(out, &tmp[..len], EditKind::PhoneticSub, i, 0.0, false, 0.0, &[], false, use_morph_fb);
            }
            tmp[i] = orig_c;
        }
        // Single insertion: FULL alphabet against both `word_table` AND `morph_fuse8`!
        if len < MAX_WORD {
            for i in 0..=len {
                tmp[..i].copy_from_slice(&norm[..i]);
                tmp[i + 1..len + 1].copy_from_slice(&norm[i..len]);
                for &ch in alphabet {
                    if i >= 2 && norm[i - 1] == ch && norm[i - 2] == ch { continue; }
                    tmp[i] = ch;
                    let is_dup = (i > 0 && norm[i - 1] == ch) || (i < len && norm[i] == ch);
                    if model.lookup_word_logp(&tmp[..len + 1], script).is_some()
                        || (use_morph_fb && model.is_morph_word(&tmp[..len + 1]))
                    {
                        emit(out, &tmp[..len + 1], EditKind::Insert, i, 0.0, is_dup, 0.0, &[], false, use_morph_fb);
                    }
                }
            }
        }

        // 8. Hyphen insertion (`ктото -> кто-то`, `изза -> из-за`, `какойто -> какой-то`, `попрежнему -> по-прежнему`)
        if !typed_known && script == Script::Cyrillic && (4..=24).contains(&len) && len < MAX_WORD {
            for k in 1..len {
                tmp[..k].copy_from_slice(&norm[..k]);
                tmp[k] = '-';
                tmp[k + 1..len + 1].copy_from_slice(&norm[k..len]);
                let cand = &tmp[..len + 1];
                let hyph_uni = model.lookup_word_logp(cand, Script::Cyrillic);
                let hyph_morph = len >= 7 && model.is_morph_word(cand);
                if hyph_uni.is_some() || hyph_morph {
                    let c1 = model.score_char_lm(&norm[..k], script);
                    let c2 = model.score_char_lm(&norm[k..len], script);
                    let cand_char_lp = c1 + c2;
                    let cand_uni_lp = hyph_uni.unwrap_or(-13.5);
                    let cand_score = cfg.unigram_weight * cand_uni_lp + cand_char_lp;
                    let pre = (cand_score - typed_score) + 3.0;
                    let meta = CandidateMeta {
                        kind: EditKind::HyphenInsert,
                        typed_has_uni,
                        typed_uni_lp,
                        typed_char_lp,
                        typed_is_morph,
                        typed_len: len,
                        invalid_ru_start,
                        cand_has_uni: hyph_uni.is_some(),
                        cand_uni_lp,
                        cand_char_lp,
                        cand_is_morph: hyph_morph || hyph_uni.is_some(),
                        cand_len: len + 1,
                        typed_score,
                        cand_score,
                        script,
                        edit_pos_ratio: k as f32 / (len as f32),
                        is_edge_edit: false,
                        key_distance: 0.0,
                        is_dup_insert: false,
                        is_tsya_flip: false,
                        timing_bonus: 0.0,
                        split_inner_bg: 0.0,
                        min_part_uni_lp: 0.0,
                    };
                    push_cand(out, cand, meta, &[], pre);
                }
            }
        }

        // 9. Word split (`незнаю -> не знаю`, `потомучто -> потому что`, `всеравно -> все равно`, `чтож -> что ж`)
        if !typed_known && (5..=24).contains(&len) && len < MAX_WORD {
            for k in 1..len {
                let w1 = &norm[..k];
                let w2 = &norm[k..len];
                let (Some(u1), Some(u2)) = (model.lookup_word_logp(w1, script), model.lookup_word_logp(w2, script)) else {
                    continue;
                };
                let ok_parts = if k == 1 {
                    u1 >= -6.8 && u2 >= -11.5
                } else if len - k == 1 {
                    u2 >= -6.8 && u1 >= -11.5
                } else {
                    u1 >= -12.8 && u2 >= -12.8
                };
                if !ok_parts {
                    continue;
                }
                // If `w1-w2` is an actual Russian hyphenated word in `word_table` (`что-то`, `какой-то`, `из-за`),
                // prefer `HyphenInsert` instead of emitting a competing space-split `что то`!
                if script == Script::Cyrillic {
                    tmp[..k].copy_from_slice(w1);
                    tmp[k] = '-';
                    tmp[k + 1..len + 1].copy_from_slice(w2);
                    if model.lookup_word_logp(&tmp[..len + 1], Script::Cyrillic).is_some() {
                        continue;
                    }
                }
                let inner_bg = lookup_bg_score(model, w1, w2, script);
                let min_part = u1.min(u2);
                let c1 = model.score_char_lm(w1, script);
                let c2 = model.score_char_lm(w2, script);
                let cand_char_lp = c1 + c2;
                let cand_uni_lp = 0.5 * (u1 + u2) + 0.35 * inner_bg.max(0.0);
                let cand_score = cfg.unigram_weight * cand_uni_lp + cand_char_lp;
                let pre = (cand_score - typed_score) + 0.4 * inner_bg - 1.8;
                tmp[..k].copy_from_slice(w1);
                tmp[k] = ' ';
                tmp[k + 1..len + 1].copy_from_slice(w2);
                let meta = CandidateMeta {
                    kind: EditKind::Split,
                    typed_has_uni,
                    typed_uni_lp,
                    typed_char_lp,
                    typed_is_morph,
                    typed_len: len,
                    invalid_ru_start,
                    cand_has_uni: true,
                    cand_uni_lp,
                    cand_char_lp,
                    cand_is_morph: true,
                    cand_len: len + 1,
                    typed_score,
                    cand_score,
                    script,
                    edit_pos_ratio: k as f32 / (len as f32),
                    is_edge_edit: false,
                    key_distance: 0.0,
                    is_dup_insert: false,
                    is_tsya_flip: false,
                    timing_bonus: 0.0,
                    split_inner_bg: inner_bg,
                    min_part_uni_lp: min_part,
                };
                push_cand(out, &tmp[..len + 1], meta, &[], pre);
            }
        }

        // 10. Bounded 2-vowel reduction recovery (`харашо -> хорошо`; len >= 6)
        if !typed_known && len >= 6 {
            let mut v_pos = [0usize; 6];
            let mut v_alt = [0 as char; 6];
            let mut v_cnt = 0usize;
            for (i, &c) in norm.iter().enumerate() {
                if let Some(a) = vowel_alt(c, script) {
                    if v_cnt < 6 {
                        v_pos[v_cnt] = i;
                        v_alt[v_cnt] = a;
                        v_cnt += 1;
                    }
                }
            }
            if v_cnt >= 2 {
                tmp[..len].copy_from_slice(norm);
                for a in 0..v_cnt {
                    for b in (a + 1)..v_cnt {
                        let pa = v_pos[a];
                        let pb = v_pos[b];
                        tmp[pa] = v_alt[a];
                        tmp[pb] = v_alt[b];
                        emit(out, &tmp[..len], EditKind::Vowel2, pa, 0.0, false, 0.0, &[], false, use_morph_fb);
                        tmp[pa] = norm[pa];
                        tmp[pb] = norm[pb];
                    }
                }
            }
        }

        // 11. Bounded Edit-2 for unknown Cyrillic words len >= 6 (`делему -> дилемму`, `геникологу -> гинекологу`,
        // `радовацца -> радоваться`, `фотограяи -> фотография`, `существовует -> существует`, `пожайлусто -> пожалуйста`)
        if !typed_known && script == Script::Cyrillic && (6..=22).contains(&len) {
            // 11a. Russian phonological `-ца`/`-цца` -> `-тся`/`-ться`
            if len >= 6 && norm[len - 2..] == ['ц', 'а'] && len + 2 <= MAX_WORD {
                let stem_end = if len >= 7 && norm[len - 3] == 'ц' { len - 3 } else { len - 2 };
                tmp[..stem_end].copy_from_slice(&norm[..stem_end]);
                tmp[stem_end..stem_end + 3].copy_from_slice(&['т', 'с', 'я']);
                emit(out, &tmp[..stem_end + 3], EditKind::Edit2, stem_end, 0.0, false, 0.0, &[], false, true);
                tmp[stem_end..stem_end + 4].copy_from_slice(&['т', 'ь', 'с', 'я']);
                emit(out, &tmp[..stem_end + 4], EditKind::Edit2, stem_end, 0.0, false, 0.0, &[], false, true);
            }

            let best_pre = out.iter().map(|c| c.pre_score).fold(f32::NEG_INFINITY, f32::max);
            if best_pre < 6.5 {
                // 11b. Phonetic swap + duplicate letter insert (`делему -> дилемму`, `апеляция -> апелляция`)
                if len < MAX_WORD {
                    let mut pbuf = [0 as char; MAX_WORD];
                    pbuf[..len].copy_from_slice(norm);
                    for i in 0..len {
                        let oc = norm[i];
                        for &alt in phonetic_confusions(oc, script) {
                            pbuf[i] = alt;
                            for j in 1..len {
                                let ch = pbuf[j];
                                if j > 0 && pbuf[j - 1] == ch { continue; }
                                tmp[..j].copy_from_slice(&pbuf[..j]);
                                tmp[j] = ch;
                                tmp[j + 1..len + 1].copy_from_slice(&pbuf[j..len]);
                                if model.lookup_word_logp(&tmp[..len + 1], script).is_some()
                                    || model.is_morph_word(&tmp[..len + 1])
                                {
                                    emit(out, &tmp[..len + 1], EditKind::Edit2, i, 0.0, true, 0.0, &[], false, true);
                                }
                            }
                        }
                        pbuf[i] = oc;
                    }
                }
                // 11c. Fast 2-step char-LM beam (width=2): catches `фотограяи -> фотография`,
                // `существовует -> существует`, `пожайлусто -> пожалуйста`, `геникологу -> гинекологу`!
                let mut beam: [([char; MAX_WORD], usize, f32); 2] = [([0 as char; MAX_WORD], 0, f32::NEG_INFINITY); 2];
                let mut push_beam = |cand: &[char], lp: f32| {
                    if lp > beam[0].2 {
                        beam[1] = beam[0];
                        beam[0].0[..cand.len()].copy_from_slice(cand);
                        beam[0].1 = cand.len();
                        beam[0].2 = lp;
                    } else if lp > beam[1].2 && &beam[0].0[..beam[0].1] != cand {
                        beam[1].0[..cand.len()].copy_from_slice(cand);
                        beam[1].1 = cand.len();
                        beam[1].2 = lp;
                    }
                };
                // Step 1 intermediates: delete + phonetic + adjacent
                for i in 1..len {
                    tmp[..i].copy_from_slice(&norm[..i]);
                    tmp[i..len - 1].copy_from_slice(&norm[i + 1..len]);
                    let lp = model.score_char_lm(&tmp[..len - 1], script);
                    if lp > typed_char_lp + 2.0 { push_beam(&tmp[..len - 1], lp); }
                }
                tmp[..len].copy_from_slice(norm);
                for i in 0..len {
                    let oc = norm[i];
                    for &alt in phonetic_confusions(oc, script) {
                        tmp[i] = alt;
                        let lp = model.score_char_lm(&tmp[..len], script);
                        if lp > typed_char_lp + 1.5 { push_beam(&tmp[..len], lp); }
                    }
                    let mut adj = [0 as char; 12];
                    let na = fill_adjacent_keys(oc, alphabet, &mut adj);
                    for &nb in &adj[..na] {
                        tmp[i] = nb;
                        let lp = model.score_char_lm(&tmp[..len], script);
                        if lp > typed_char_lp + 2.5 { push_beam(&tmp[..len], lp); }
                    }
                    tmp[i] = oc;
                }
                // Step 2: expand top-2 intermediates by 1 edit into word_table (strict!)
                for b_item in &beam {
                    let blen = b_item.1;
                    if blen < 5 { continue; }
                    let base = &b_item.0[..blen];
                    // Transpose
                    tmp[..blen].copy_from_slice(base);
                    for i in 0..blen - 1 {
                        if base[i] == base[i + 1] { continue; }
                        tmp.swap(i, i + 1);
                        if model.lookup_word_logp(&tmp[..blen], script).is_some() {
                            emit(out, &tmp[..blen], EditKind::Edit2, i, 0.0, false, 0.0, &[], false, false);
                        }
                        tmp.swap(i, i + 1);
                    }
                    // Delete
                    for i in 0..blen {
                        tmp[..i].copy_from_slice(&base[..i]);
                        tmp[i..blen - 1].copy_from_slice(&base[i + 1..blen]);
                        if model.lookup_word_logp(&tmp[..blen - 1], script).is_some() {
                            emit(out, &tmp[..blen - 1], EditKind::Edit2, i, 0.0, false, 0.0, &[], false, false);
                        }
                    }
                    // Phonetic + adjacent sub
                    tmp[..blen].copy_from_slice(base);
                    for i in 0..blen {
                        let oc = base[i];
                        for &alt in phonetic_confusions(oc, script) {
                            tmp[i] = alt;
                            if model.lookup_word_logp(&tmp[..blen], script).is_some() {
                                emit(out, &tmp[..blen], EditKind::Edit2, i, 0.0, false, 0.0, &[], false, false);
                            }
                        }
                        let mut adj = [0 as char; 12];
                        let na = fill_adjacent_keys(oc, alphabet, &mut adj);
                        for &nb in &adj[..na] {
                            tmp[i] = nb;
                            if model.lookup_word_logp(&tmp[..blen], script).is_some() {
                                emit(out, &tmp[..blen], EditKind::Edit2, i, 1.4, false, 0.0, &[], false, false);
                            }
                        }
                        tmp[i] = oc;
                    }
                    // Insert (into word_table)
                    if blen < MAX_WORD {
                        for i in 0..=blen {
                            tmp[..i].copy_from_slice(&base[..i]);
                            tmp[i + 1..blen + 1].copy_from_slice(&base[i..blen]);
                            for &ch in alphabet {
                                tmp[i] = ch;
                                if model.lookup_word_logp(&tmp[..blen + 1], script).is_some() {
                                    let is_dup = (i > 0 && base[i - 1] == ch) || (i < blen && base[i] == ch);
                                    emit(out, &tmp[..blen + 1], EditKind::Edit2, i, 0.0, is_dup, 0.0, &[], false, false);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Evaluate S3-v2 left (and optionally bi) query + top-K candidate neural scores.
/// Properly factorizes `Split(w1, w2)` as `0.5 * (S(w1 | left) + S(w2 | left + w1))`!
fn score_cands_neural(
    nn: &S3Neural<'_>,
    ctx: NormContext<'_>,
    typed_norm: &[char],
    cands: &[RawCand],
    need_bi: bool,
) -> NnCandScores {
    let d = nn.dim;
    let (lt, rt) = ctx.to_tokens();
    let mut q_l = [0.0f32; 256];
    let mut q_bi = [0.0f32; 256];
    if need_bi && rt.is_some() {
        nn.encode_queries(&lt, rt, &mut q_l[..d], Some(&mut q_bi[..d]));
    } else {
        nn.encode_queries(&lt, None, &mut q_l[..d], None);
    }
    let (t_l, t_bi) = if need_bi && rt.is_some() {
        nn.score_candidate_both(&q_l[..d], &q_bi[..d], typed_norm)
    } else {
        (nn.score_candidate_left(&q_l[..d], typed_norm), 0.0)
    };
    let mut left_out = vec![None; cands.len()];
    let mut bi_out = vec![None; cands.len()];
    for (i, c) in cands.iter().enumerate() {
        let cs = &c.chars[..c.len];
        if c.meta.kind == EditKind::Split {
            if let Some(sp) = cs.iter().position(|&ch| ch == ' ') {
                let w1 = &cs[..sp];
                let w2 = &cs[sp + 1..];
                let s1 = nn.score_candidate_left(&q_l[..d], w1);
                // Shift left tokens by 1 and append w1 to score w2 in true sequential context!
                let mut lt2 = [ContextToken::Pad; CTX_LEFT];
                lt2[..CTX_LEFT - 1].copy_from_slice(&lt[1..]);
                lt2[CTX_LEFT - 1] = ContextToken::Word(w1);
                let mut q_l2 = [0.0f32; 256];
                nn.encode_queries(&lt2, None, &mut q_l2[..d], None);
                let s2 = nn.score_candidate_left(&q_l2[..d], w2);
                let combined = 0.5 * (s1 + s2);
                left_out[i] = Some((t_l, combined));
                continue;
            }
        }
        if need_bi && rt.is_some() {
            let (cl, cbi) = nn.score_candidate_both(&q_l[..d], &q_bi[..d], cs);
            left_out[i] = Some((t_l, cl));
            bi_out[i] = Some((t_bi, cbi));
        } else {
            let cl = nn.score_candidate_left(&q_l[..d], cs);
            left_out[i] = Some((t_l, cl));
        }
    }
    (left_out, bi_out)
}

/// Main contextual cascade analysis (typing time: up to 12 left context words).
/// Falls back to legacy `analyze_word` if no `chooser` MLP is loaded.
#[allow(clippy::too_many_arguments)]
pub fn analyze_word_ctx(
    original: &str,
    char_gaps_ms: &[u32],
    ctx: NormContext<'_>,
    cfg: &Config,
    model: &LanguageModel,
    user: &UserProfile,
    timing: &KeyTimingTracker,
) -> (AnalysisResult, bool) {
    let Some(chooser) = model.chooser_view() else {
        return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
    };
    if chooser.in_dim != CHOOSER_DIM {
        return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
    }

    let mut raw_buf = [0 as char; MAX_WORD];
    let mut len = 0usize;
    for c in original.chars() {
        if len >= MAX_WORD {
            return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
        }
        raw_buf[len] = c;
        len += 1;
    }
    if len < 2 {
        return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
    }
    let chars = &raw_buf[..len];
    let script = detect_script(chars);
    if script == Script::Other {
        return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
    }
    let case = detect_case(chars);
    if case == WordCase::Mixed {
        return (analyze_word(original, char_gaps_ms, cfg, model, user, timing), false);
    }

    let mut lower_buf = [0 as char; MAX_WORD];
    let mut norm_buf = [0 as char; MAX_WORD];
    for i in 0..len {
        lower_buf[i] = chars[i].to_lowercase().next().unwrap_or(chars[i]);
        norm_buf[i] = normalize_char(chars[i]);
    }
    let lower = &lower_buf[..len];
    let norm = &norm_buf[..len];

    let (typed_score, typed_uni_opt, typed_char_lp) = model.score_word(norm, script, cfg.unigram_weight);
    let typed_has_uni = typed_uni_opt.is_some();
    let typed_is_morph = script == Script::Cyrillic && model.is_morph_word(norm);
    let invalid_ru_start = script == Script::Cyrillic && matches!(norm[0], 'ь' | 'ъ');
    let typed_known = (typed_has_uni || (typed_is_morph && (typed_char_lp / len as f32) >= -5.2)) && !invalid_ru_start;

    let has_suspect_dup = (1..len).any(|i| {
        lower[i] == lower[i - 1] && char_gaps_ms.get(i).copied().unwrap_or(999) < cfg.chatter_suspect_ms
    });

    // Ironclad safety guards (ML never overrides these!)
    if (case == WordCase::Upper && len <= 5 && !has_suspect_dup)
        || user.is_undo_protected(norm)
        || (!typed_known && user.accept_count(norm) >= 3 && !has_suspect_dup)
    {
        return (
            AnalysisResult {
                typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
                correction: None, skipped_reason: Some("guard"),
            },
            false,
        );
    }
    if (len >= 4 && !typed_known) || has_suspect_dup {
        let mut i = 0;
        let mut long_non_chatter = false;
        while i < len {
            let mut j = i + 1;
            while j < len && lower[j] == lower[i] {
                j += 1;
            }
            if j - i >= 3 {
                let any_fast = ((i + 1)..j).any(|k| char_gaps_ms.get(k).copied().unwrap_or(999) < 62);
                if !any_fast {
                    long_non_chatter = true;
                    break;
                }
            }
            i = j;
        }
        if long_non_chatter || (!typed_known && is_expressive_mash(norm)) {
            return (
                AnalysisResult {
                    typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
                    correction: None, skipped_reason: Some("expressive_guard"),
                },
                false,
            );
        }
    }

    // Optional automatic keyboard-layout swap (`ghbdtn -> привет`, `руддщ -> hello`).
    if cfg.autofix_layout && !typed_known && len >= 3 && typed_score < -15.0 {
        if let Some(corr) = try_layout_swap(original, chars, typed_score, Some(typed_char_lp), typed_known, cfg, model, user) {
            return (
                AnalysisResult {
                    typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
                    correction: Some(corr), skipped_reason: None,
                },
                false,
            );
        }
    }

    // Fast Path: known clean word with no suspect bounce -> instant KEEP!
    // (Real-word grammar / `-тся/-ться` / merge checks run in bidirectional `lookback` once right word arrives.)
    if typed_known && !has_suspect_dup {
        return (
            AnalysisResult {
                typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
                correction: None, skipped_reason: None,
            },
            false,
        );
    }

    // Smart Path: gather candidates, invoke S3-v2 left encoder + chooser MLP
    let mut cands = Vec::with_capacity(MAX_CANDS);
    gather_candidates(
        lower, norm, script, char_gaps_ms, cfg, model, timing, false, &mut cands,
    );
    if cands.is_empty() {
        return (
            AnalysisResult {
                typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
                correction: None, skipped_reason: None,
            },
            false,
        );
    }

    cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
    let k = cands.len().min(NN_TOP_K);
    let top_cands = &cands[..k];

    let used_nn;
    let nn_scores = if let Some(nn) = model.neural_view() {
        used_nn = true;
        score_cands_neural(&nn, ctx, norm, top_cands, false).0
    } else {
        used_nn = false;
        vec![None; k]
    };

    let prev = ctx.last_left();
    let bg_typed = prev.map(|p| lookup_bg_score(model, p, norm, script));

    let mut best: Option<(usize, f32)> = None;
    let mut feats = [0.0f32; CHOOSER_DIM];
    for (i, c) in top_cands.iter().enumerate() {
        let is_coll = matches!(c.meta.kind, EditKind::DoubleCollapse | EditKind::MultiCollapse);
        if !is_coll && !cfg.autocorrect_typos {
            continue;
        }
        if len == 2 && !is_coll && !invalid_ru_start {
            continue;
        }
        // For Split, left bigram is against the FIRST split word `w1`
        let cand_first: &[char] = if c.meta.kind == EditKind::Split {
            let cs = &c.chars[..c.len];
            cs.iter().position(|&ch| ch == ' ').map(|sp| &cs[..sp]).unwrap_or(cs)
        } else {
            &c.chars[..c.len]
        };
        let bg_cand = prev.map(|p| lookup_bg_score(model, p, cand_first, script));
        let bg_gain = match (bg_typed, bg_cand) {
            (Some(bt), Some(bc)) => bc - bt,
            _ => 0.0,
        };
        let nn_gain = nn_scores[i].map(|(nt, nc)| nc - nt).unwrap_or(0.0);
        let strong_ctx = prev.is_some() && (bg_gain >= 1.5 || nn_gain >= 2.2);

        // Short-word protection: keep 3-4 letter acronyms/slang (`пгд`, `акк`, `тг`, `кста`, `json`, `wasm`, `вайб`)
        // safe unless ultra-frequent target (`teh -> the`, `иили -> или`), bounce collapse, or context-backed.
        if !is_coll && !matches!(c.meta.kind, EditKind::HyphenInsert) && len <= cfg.short_word_guard_len && len > 2 && !strong_ctx {
            let lp_cut = if len == 3 { -7.0 } else { -7.2 };
            if c.meta.cand_uni_lp < lp_cut {
                continue;
            }
        }
        if is_coll && c.meta.cand_has_uni && c.meta.cand_uni_lp < -12.0 && (c.meta.cand_char_lp - typed_char_lp) < 1.5 && c.meta.timing_bonus < 3.0 {
            continue;
        }
        if is_coll && len == 2 && c.meta.timing_bonus < 1.2 {
            continue;
        }
        fill_chooser_features(&c.meta, bg_typed, bg_cand, nn_scores[i], &mut feats);
        let mut logit = chooser.predict_logit(&feats);
        // Compound-word protection for `Split`: never split real Russian compounds (`видеоархив`,
        // `стеклопакеты`, `европаспорт`, `госорганизаций`, `фотошпионы`) that have NO corpus bigram
        // between the two parts unless the neural context + MLP strongly confirm a glued space typo!
        if c.meta.kind == EditKind::Split {
            let no_inner_bg = c.meta.split_inner_bg <= -1.5;
            if no_inner_bg && (nn_gain < 2.0 || logit < 1.2) {
                continue;
            }
        }
        // Structural tie-break for missing double (`отуда -> оттуда`, `длинее -> длиннее`)
        if c.meta.is_dup_insert && (c.meta.cand_uni_lp >= -12.0 || c.meta.cand_is_morph) {
            logit += 1.8;
        }
        // Prefer exact `-тся <-> -ться` soft-sign repair over competing stem mutations (`пытаеться -> пытается`, `выпиливатся -> выпиливаться`)
        if c.meta.is_tsya_flip {
            logit += 2.8;
        }
        // Rescue unmistakable double-letter collapses (`ттрее -> трее`, `щасс -> щас`)
        if logit < chooser.threshold && !typed_known && is_coll {
            let delta_char = c.meta.cand_char_lp - typed_char_lp;
            let strong_coll = c.meta.cand_has_uni
                && len >= 3
                && (c.meta.cand_score - typed_score) >= 8.0
                && (c.meta.timing_bonus >= 0.8 || c.meta.cand_uni_lp >= -11.5);
            let strong_fb = len >= 4 && c.meta.timing_bonus >= 1.5 && delta_char >= 12.0;
            if strong_coll || strong_fb {
                logit = chooser.threshold + 0.05;
            }
        }
        // When typing an isolated word (no left context at all) that already has natural Russian/English
        // phonotactics (`краша`, `скилы`, `багом`), require positive MLP logit (> 0.0) before rewriting.
        let typed_per_ch = typed_char_lp / (len as f32);
        if prev.is_none()
            && !is_coll
            && !matches!(c.meta.kind, EditKind::HyphenInsert | EditKind::Split)
            && typed_per_ch >= -4.15
            && logit < 0.05
        {
            continue;
        }
        if logit >= chooser.threshold && best.is_none_or(|b| logit > b.1) {
            best = Some((i, logit));
        }
    }

    let correction = best.map(|(idx, logit)| {
        let b = &top_cands[idx];
        let fixed = if b.meta.kind == EditKind::Split {
            apply_case_to_phrase(chars, &b.chars[..b.len], case)
        } else {
            preserve_yo_case(chars, &b.chars[..b.len], case)
        };
        let removed_indices = b.removed[..b.removed_len].iter().map(|&x| x as usize).collect();
        Correction {
            original: original.to_string(),
            fixed,
            kind: b.meta.kind,
            typed_score,
            best_score: b.meta.cand_score,
            posterior_gain: logit,
            timing_bonus: b.meta.timing_bonus,
            removed_indices,
        }
    });

    (
        AnalysisResult {
            typed_score, typed_known, typed_has_uni, typed_is_morph, typed_char_lp,
            correction, skipped_reason: None,
        },
        used_nn,
    )
}

fn apply_case_to_phrase(orig: &[char], cand: &[char], case: WordCase) -> String {
    match case {
        WordCase::Upper => cand.iter().flat_map(|c| c.to_uppercase()).collect(),
        WordCase::Title => {
            let mut s = String::with_capacity(cand.len() * 2);
            for (i, &c) in cand.iter().enumerate() {
                if i == 0 {
                    for u in c.to_uppercase() { s.push(u); }
                } else {
                    s.push(c);
                }
            }
            s
        }
        _ => {
            // Preserve `ё` if original had `ё` at matching positions
            let mut s = String::with_capacity(cand.len() * 2);
            let mut oi = 0usize;
            for &c in cand {
                if c == ' ' || c == '-' {
                    s.push(c);
                } else {
                    if oi < orig.len() && (orig[oi] == 'ё' || orig[oi] == 'Ё') && c == 'е' {
                        s.push(if orig[oi] == 'Ё' { 'Ё' } else { 'ё' });
                    } else {
                        s.push(c);
                    }
                    oi += 1;
                }
            }
            s
        }
    }
}

/// Gather merge candidates combining `prev_norm` + `right_norm` (`по этому -> поэтому`, `какой то -> какой-то`).
pub fn gather_merge_candidates(
    prev_norm: &[char],
    right_norm: &[char],
    script: Script,
    cfg: &Config,
    model: &LanguageModel,
    out: &mut Vec<RawCand>,
) {
    if script != Script::Cyrillic || prev_norm.is_empty() || right_norm.is_empty() {
        return;
    }
    let total = prev_norm.len() + right_norm.len();
    if !(4..=24).contains(&total) || total + 1 > MAX_WORD {
        return;
    }
    let prev_uni = model.lookup_word_logp(prev_norm, script).unwrap_or(-18.0);
    let right_uni = model.lookup_word_logp(right_norm, script).unwrap_or(-18.0);
    let typed_uni_lp = 0.5 * (prev_uni + right_uni);
    let typed_char_lp = model.score_char_lm(prev_norm, script) + model.score_char_lm(right_norm, script);
    let typed_score = cfg.unigram_weight * typed_uni_lp + typed_char_lp;
    let pair_bg = lookup_bg_score(model, prev_norm, right_norm, script);

    let mut tmp = [0 as char; MAX_WORD];

    // 1. Direct concatenation (`по этому -> поэтому`, `что бы -> чтобы`, `на пример -> например`, `жизн ь -> жизнь`, `сверх чувствительным -> сверхчувствительным`)
    tmp[..prev_norm.len()].copy_from_slice(prev_norm);
    tmp[prev_norm.len()..total].copy_from_slice(right_norm);
    let m_uni_opt = model.lookup_word_logp(&tmp[..total], script);
    let m_morph = total >= 8 && model.is_morph_word(&tmp[..total]);
    if m_uni_opt.is_some_and(|u| u >= -13.0) || m_morph {
        let m_uni = m_uni_opt.unwrap_or(-13.5);
        let m_ch = model.score_char_lm(&tmp[..total], script);
        let m_sc = cfg.unigram_weight * m_uni + m_ch;
        let meta = CandidateMeta {
            kind: EditKind::Merge,
            typed_has_uni: prev_uni > -17.5 && right_uni > -17.5,
            typed_uni_lp,
            typed_char_lp,
            typed_is_morph: true,
            typed_len: total + 1,
            invalid_ru_start: false,
            cand_has_uni: m_uni_opt.is_some(),
            cand_uni_lp: m_uni,
            cand_char_lp: m_ch,
            cand_is_morph: true,
            cand_len: total,
            typed_score,
            cand_score: m_sc,
            script,
            edit_pos_ratio: prev_norm.len() as f32 / (total as f32),
            is_edge_edit: false,
            key_distance: 0.0,
            is_dup_insert: false,
            is_tsya_flip: false,
            timing_bonus: 0.0,
            split_inner_bg: pair_bg,
            min_part_uni_lp: prev_uni.min(right_uni),
        };
        push_cand(out, &tmp[..total], meta, &[], (m_sc - typed_score) - 0.5 * pair_bg);
    }

    // 2. Hyphen merge (`какой то -> какой-то`, `что то -> что-то`, `из за -> из-за`, `все таки -> все-таки`, `по любому -> по-любому`)
    tmp[..prev_norm.len()].copy_from_slice(prev_norm);
    tmp[prev_norm.len()] = '-';
    tmp[prev_norm.len() + 1..total + 1].copy_from_slice(right_norm);
    let h_uni_opt = model.lookup_word_logp(&tmp[..total + 1], script);
    let h_morph = total >= 8 && model.is_morph_word(&tmp[..total + 1]);
    if h_uni_opt.is_some_and(|u| u >= -13.0) || h_morph {
        let h_uni = h_uni_opt.unwrap_or(-13.5);
        let m_ch = typed_char_lp;
        let m_sc = cfg.unigram_weight * h_uni + m_ch;
        let meta = CandidateMeta {
            kind: EditKind::Merge,
            typed_has_uni: prev_uni > -17.5 && right_uni > -17.5,
            typed_uni_lp,
            typed_char_lp,
            typed_is_morph: true,
            typed_len: total + 1,
            invalid_ru_start: false,
            cand_has_uni: h_uni_opt.is_some(),
            cand_uni_lp: h_uni,
            cand_char_lp: m_ch,
            cand_is_morph: true,
            cand_len: total + 1,
            typed_score,
            cand_score: m_sc,
            script,
            edit_pos_ratio: prev_norm.len() as f32 / (total as f32),
            is_edge_edit: false,
            key_distance: 0.0,
            is_dup_insert: false,
            is_tsya_flip: false,
            timing_bonus: 0.0,
            split_inner_bg: pair_bg,
            min_part_uni_lp: prev_uni.min(right_uni),
        };
        push_cand(out, &tmp[..total + 1], meta, &[], (m_sc - typed_score) - 0.5 * pair_bg + 2.0);
    }
}

/// Retroactive look-back check for `prev_original` once `right_original` is typed.
/// Handles: 1-char drop (`я е знаю -> не`), `-тся/-ться`, real-word case-ending & particle flips
/// (`в течении года -> течение`, `не/ни`, `одном/одной`), AND 2-word merges (`по этому -> поэтому`, `какой то -> какой-то`).
#[allow(clippy::too_many_arguments)]
pub fn analyze_lookback_ctx(
    prev_original: &str,
    ctx: NormContext<'_>,
    cfg: &Config,
    model: &LanguageModel,
    user: &UserProfile,
    timing: &KeyTimingTracker,
) -> Option<Correction> {
    let lb = model.lookback_view()?;
    if lb.in_dim != LOOKBACK_DIM || !cfg.autocorrect_typos {
        return None;
    }
    let mut raw_buf = [0 as char; MAX_WORD];
    let mut len = 0usize;
    for c in prev_original.chars() {
        if len >= MAX_WORD { return None; }
        raw_buf[len] = c;
        len += 1;
    }
    if !(1..=20).contains(&len) {
        return None;
    }
    let chars = &raw_buf[..len];
    let script = detect_script(chars);
    if script == Script::Other {
        return None;
    }
    let case = detect_case(chars);
    if case == WordCase::Mixed || (case == WordCase::Upper && len <= 5) {
        return None;
    }

    let mut lower_buf = [0 as char; MAX_WORD];
    let mut norm_buf = [0 as char; MAX_WORD];
    for i in 0..len {
        lower_buf[i] = chars[i].to_lowercase().next().unwrap_or(chars[i]);
        norm_buf[i] = normalize_char(chars[i]);
    }
    let lower = &lower_buf[..len];
    let norm = &norm_buf[..len];

    if user.is_undo_protected(norm) {
        return None;
    }

    let left_w = ctx.last_left();
    let right_w = ctx.right.filter(|w| !w.is_empty());

    // Check if a valid merge exists with `right_w` (`по этому -> поэтому`, `какой то -> какой-то`)
    let mut merge_cands = Vec::with_capacity(4);
    if let Some(rw) = right_w {
        gather_merge_candidates(norm, rw, script, cfg, model, &mut merge_cands);
    }

    let is_tsya = script == Script::Cyrillic
        && len >= 5
        && (norm[len - 3..] == ['т', 'с', 'я'] || norm[len - 4..] == ['т', 'ь', 'с', 'я']);
    let typed_uni = model.lookup_word_logp(norm, script);
    let bg_l_t = left_w.map(|p| lookup_bg_score(model, p, norm, script));
    let bg_r_t = right_w.map(|r| lookup_bg_score(model, norm, r, script));
    let weak_ctx = bg_l_t.is_none_or(|v| v <= -1.5) && bg_r_t.is_none_or(|v| v <= -1.5);
    let is_confusable_short = script == Script::Cyrillic
        && matches!(norm, ['н','е'] | ['н','и'] | ['т','о'] | ['н','о'] | ['п','а'] | ['н','а']);
    let check_realword = len == 1
        || is_tsya
        || is_confusable_short
        || typed_uni.is_none_or(|lp| lp < -10.5)
        || (weak_ctx && len >= 4 && typed_uni.is_some_and(|lp| lp < -6.8));

    if !check_realword && merge_cands.is_empty() {
        return None;
    }

    let gaps = [160u32; MAX_WORD];
    let mut cands = Vec::with_capacity(MAX_CANDS);
    if check_realword {
        gather_candidates(lower, norm, script, &gaps[..len], cfg, model, timing, true, &mut cands);
    }
    for mc in merge_cands {
        push_cand(&mut cands, &mc.chars[..mc.len], mc.meta, &[], mc.pre_score);
    }
    if cands.is_empty() {
        return None;
    }

    for c in &mut cands {
        if c.meta.kind == EditKind::Merge {
            let bl = left_w.map(|p| lookup_bg_score(model, p, &c.chars[..c.len], script)).unwrap_or(0.0);
            c.pre_score += 0.8 * bl + 2.0;
        } else {
            let bl = left_w.map(|p| lookup_bg_score(model, p, &c.chars[..c.len], script)).unwrap_or(0.0);
            let br = right_w.map(|r| lookup_bg_score(model, &c.chars[..c.len], r, script)).unwrap_or(0.0);
            c.pre_score += 0.7 * (bl + br);
        }
    }
    cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
    let k = cands.len().min(NN_TOP_K);
    let top_cands = &cands[..k];

    let (nn_l, nn_bi) = if let Some(nn) = model.neural_view() {
        score_cands_neural(&nn, ctx, norm, top_cands, true)
    } else {
        (vec![None; k], vec![None; k])
    };

    let mut best: Option<(usize, f32)> = None;
    let mut feats = [0.0f32; LOOKBACK_DIM];
    for (i, c) in top_cands.iter().enumerate() {
        let bl_pair = left_w.map(|p| (bg_l_t.unwrap_or(-2.0), lookup_bg_score(model, p, &c.chars[..c.len], script)));
        let br_pair = if c.meta.kind == EditKind::Merge {
            None
        } else {
            right_w.map(|r| (bg_r_t.unwrap_or(-2.0), lookup_bg_score(model, &c.chars[..c.len], r, script)))
        };
        fill_lookback_features(&c.meta, bl_pair, nn_l[i], br_pair, nn_bi[i], &mut feats);
        let logit = lb.predict_logit(&feats);
        // For already-valid dictionary words (not 1-char drops, not -тся/-ться, not Merge),
        // require high bidirectional certainty before rewriting (`в течении года -> течение` stays,
        // valid nouns/adjectives like `операций`, `работнике`, `инфраструктуре` stay untouched!).
        let req_th = if len >= 2 && !is_tsya && c.meta.kind != EditKind::Merge && typed_uni.is_some() {
            lb.threshold + 2.0
        } else {
            lb.threshold
        };
        if logit >= req_th && best.is_none_or(|b| logit > b.1) {
            best = Some((i, logit));
        }
    }

    best.map(|(idx, logit)| {
        let b = &top_cands[idx];
        let fixed = if b.meta.kind == EditKind::Merge {
            apply_case_to_phrase(chars, &b.chars[..b.len], case)
        } else {
            preserve_yo_case(chars, &b.chars[..b.len], case)
        };
        Correction {
            original: prev_original.to_string(),
            fixed,
            kind: b.meta.kind,
            typed_score: b.meta.typed_score,
            best_score: b.meta.cand_score,
            posterior_gain: logit,
            timing_bonus: 0.0,
            removed_indices: Vec::new(),
        }
    })
}

/// Expose exact neural scoring helper for `dump-features`.
pub fn eval_nn_for_cands(
    model: &LanguageModel,
    ctx: NormContext<'_>,
    typed_norm: &[char],
    cands: &[RawCand],
    need_bi: bool,
) -> NnCandScores {
    if let Some(nn) = model.neural_view() {
        score_cands_neural(&nn, ctx, typed_norm, cands, need_bi)
    } else {
        (vec![None; cands.len()], vec![None; cands.len()])
    }
}
