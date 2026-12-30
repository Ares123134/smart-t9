//! Zero-allocation Bayesian noisy-channel correction engine.
//!
//! - Applies `channel_prior` before comparing against acceptance thresholds.
//! - Uses `morph_bloom` to protect valid inflections and a short-word guard for slang.
//! - Supports double/multi-letter collapse, transposition, delete, adjacent-key
//!   substitution, phonetic/vowel confusion, insert, bounded 2-vowel reduction,
//!   and optional layout swap.
//! - Uses fixed `[char; 40]` stack buffers in the analysis hot path.

use crate::adaptive::{KeyTimingTracker, UserProfile};
use crate::config::Config;
use crate::layout::{
    detect_case, detect_script, fill_adjacent_keys, is_en_layout_punct, is_trailing_sentence_punct,
    normalize_char, phonetic_confusions, preserve_yo_case, try_map_layout, vowel_alt, Script, WordCase,
};
use crate::model::LanguageModel;

const MAX_WORD: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditKind {
    DoubleCollapse,
    MultiCollapse,
    Transpose,
    Delete,
    Substitute,
    PhoneticSub,
    Insert,
    Vowel2,
    Edit2,
    HyphenInsert,
    Split,
    Merge,
    LayoutSwap,
}

#[derive(Debug, Clone)]
pub struct Correction {
    pub original: String,
    pub fixed: String,
    pub kind: EditKind,
    pub typed_score: f32,
    pub best_score: f32,
    pub posterior_gain: f32,
    pub timing_bonus: f32,
    pub removed_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct AnalysisResult {
    pub typed_score: f32,
    pub typed_known: bool,
    pub typed_has_uni: bool,
    pub typed_is_morph: bool,
    pub typed_char_lp: f32,
    pub correction: Option<Correction>,
    pub skipped_reason: Option<&'static str>,
}

#[derive(Clone, Copy)]
struct BestCand {
    chars: [char; MAX_WORD],
    len: usize,
    kind: EditKind,
    cand_score: f32,
    timing_bonus: f32,
    posterior_gain: f32,
    removed: [u8; 8],
    removed_len: usize,
}

pub fn analyze_word(
    original: &str,
    char_gaps_ms: &[u32],
    cfg: &Config,
    model: &LanguageModel,
    user: &UserProfile,
    timing: &KeyTimingTracker,
) -> AnalysisResult {
    let mut raw_buf = [0 as char; MAX_WORD];
    let mut len = 0usize;
    for c in original.chars() {
        if len >= MAX_WORD {
            return skip("too_long");
        }
        raw_buf[len] = c;
        len += 1;
    }
    if len < 2 {
        return skip("too_short");
    }
    let chars = &raw_buf[..len];

    let script = detect_script(chars);
    if script == Script::Other {
        if cfg.autofix_layout {
            // Check if peeling surrounding quotes / trailing sentence punctuation leaves an
            // already-known English word (`it.`, `he,`, `dc.`, `re,`, `hello,`, `world.`) —
            // never layout-swap real English words into Russian!
            let mut lead = 0usize;
            while lead < len && matches!(chars[lead], '"' | '\'') {
                lead += 1;
            }
            let mut stem_end = len;
            while stem_end > lead && is_trailing_sentence_punct(chars[stem_end - 1]) {
                stem_end -= 1;
            }
            let stem_is_known_en = if stem_end > lead && stem_end < len {
                let slice = &chars[lead..stem_end];
                if detect_script(slice) == Script::Latin {
                    let mut ln = [0 as char; MAX_WORD];
                    for (i, &c) in slice.iter().enumerate() {
                        ln[i] = normalize_char(c);
                    }
                    model.lookup_word_logp(&ln[..slice.len()], Script::Latin).is_some()
                } else {
                    false
                }
            } else {
                false
            };

            // 1. Full-token layout swap (covers `,kz` -> `бля`, `t,fk` -> `ебал`, `pyf.` -> `знаю`, `nj;t` -> `тоже`).
            if !stem_is_known_en && len >= 3 {
                if let Some(corr) = try_layout_swap(original, chars, -99.0, None, false, cfg, model, user) {
                    return AnalysisResult {
                        typed_score: -99.0,
                        typed_known: false,
                        typed_has_uni: false,
                        typed_is_morph: false,
                        typed_char_lp: -99.0,
                        correction: Some(corr),
                        skipped_reason: None,
                    };
                }
            }
            // 2. Peel surrounding quotes / trailing sentence punctuation so normal
            //    `helloo,` / `becuase.` / `"helloo"` / `ghbdtn,` still fix cleanly while `config.ini` skips.
            if (lead > 0 || stem_end < len) && stem_end.saturating_sub(lead) >= 2 {
                let prefix: String = chars[..lead].iter().collect();
                let stem_str: String = chars[lead..stem_end].iter().collect();
                let suffix: String = chars[stem_end..len].iter().collect();
                let g_end = char_gaps_ms.len().min(stem_end);
                let g_start = lead.min(g_end);
                let stem_gaps = &char_gaps_ms[g_start..g_end];
                let mut sub = analyze_word(&stem_str, stem_gaps, cfg, model, user, timing);
                if let Some(ref mut corr) = sub.correction {
                    corr.original = original.to_string();
                    corr.fixed = format!("{prefix}{}{suffix}", corr.fixed);
                    return sub;
                }
            }
        }
        return skip("non_alpha_or_mixed_script");
    }

    let case = detect_case(chars);
    if case == WordCase::Mixed {
        return skip("mixed_case_identifier");
    }

    let mut norm_buf = [0 as char; MAX_WORD];
    for i in 0..len {
        norm_buf[i] = normalize_char(chars[i]);
    }
    let norm = &norm_buf[..len];

    let (typed_score, typed_uni_opt, typed_char_lp) = model.score_word(norm, script, cfg.unigram_weight);
    let typed_has_uni = typed_uni_opt.is_some();
    let typed_is_morph = script == Script::Cyrillic && model.is_morph_word(norm);
    // In Russian, no valid word starts with `ь` or `ъ` — catches corpus-leaked typos like `ьы` (`ты`).
    let invalid_ru_start = script == Script::Cyrillic && matches!(norm[0], 'ь' | 'ъ');
    let typed_known = (typed_has_uni || (typed_is_morph && (typed_char_lp / len as f32) >= -5.2)) && !invalid_ru_start;

    // Collect duplicate letter slots with suspiciously short hardware gap.
    // Compare true lowercase letters (WITHOUT folding `ё -> е`) so `неё` / `её` are never treated as chatter!
    let mut lower_buf = [0 as char; MAX_WORD];
    for i in 0..len {
        lower_buf[i] = chars[i].to_lowercase().next().unwrap_or(chars[i]);
    }
    let lower = &lower_buf[..len];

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
    let has_suspect_dup = suspect_len > 0;

    // Never touch short ALL_CAPS acronyms unless hardware chatter flagged a duplicate letter.
    if case == WordCase::Upper && len <= 5 && !has_suspect_dup {
        return AnalysisResult {
            typed_score,
            typed_known,
            typed_has_uni,
            typed_is_morph,
            typed_char_lp,
            correction: None,
            skipped_reason: Some("short_acronym"),
        };
    }

    // Dedicated undo-protection table (never evicted by ordinary words).
    if user.is_undo_protected(norm) {
        return AnalysisResult {
            typed_score,
            typed_known,
            typed_has_uni,
            typed_is_morph,
            typed_char_lp,
            correction: None,
            skipped_reason: Some("user_undo_protected"),
        };
    }

    // Unknown words accepted >= 3 times by the user are treated as personal slang/names.
    if !typed_known && user.accept_count(norm) >= 3 && !has_suspect_dup {
        return AnalysisResult {
            typed_score,
            typed_known,
            typed_has_uni,
            typed_is_morph,
            typed_char_lp,
            correction: None,
            skipped_reason: Some("user_accepted_word"),
        };
    }

    // Expressive elongation guard (`даааа`, `привееет`, `блииин`, `еблааан`, `лооол`):
    // 3+ identical letters stay untouched unless a gap is genuinely hardware-bounce fast (< 62ms).
    if has_long_run_without_chatter(lower, char_gaps_ms) {
        return AnalysisResult {
            typed_score,
            typed_known,
            typed_has_uni,
            typed_is_morph,
            typed_char_lp,
            correction: None,
            skipped_reason: Some("expressive_elongation"),
        };
    }

    // Laughter / alternating keyboard-mash guard (`ахахаха`, `ахахха`, `ахваыхах`, `ываываыв`, `hahaha`).
    if !typed_known && is_expressive_mash(norm) {
        return AnalysisResult {
            typed_score,
            typed_known,
            typed_has_uni,
            typed_is_morph,
            typed_char_lp,
            correction: None,
            skipped_reason: Some("expressive_mash"),
        };
    }

    // Optional automatic keyboard-layout swap (`ghbdtn -> привет`, `руддщ -> hello`), OFF by default.
    if cfg.autofix_layout && !typed_known && len >= 3 && typed_score < -15.0 {
        if let Some(corr) = try_layout_swap(original, chars, typed_score, Some(typed_char_lp), typed_known, cfg, model, user) {
            return AnalysisResult {
                typed_score,
                typed_known,
                typed_has_uni,
                typed_is_morph,
                typed_char_lp,
                correction: Some(corr),
                skipped_reason: None,
            };
        }
    }

    let is_short = len <= cfg.short_word_guard_len;
    let mut best: Option<BestCand> = None;

    let consider = |best: &mut Option<BestCand>,
                    cand: &[char],
                    kind: EditKind,
                    timing_bonus: f32,
                    channel_prior: f32,
                    removed: &[u8],
                    min_lp_override: Option<f32>| {
        if cand.is_empty() || cand.len() > MAX_WORD || cand == norm {
            return;
        }
        let (cand_score, cand_uni_opt, cand_char_lp) = model.score_word(cand, script, cfg.unigram_weight);
        let cand_has_uni = cand_uni_opt.is_some();
        let cand_uni_lp = cand_uni_opt.unwrap_or(-99.0);

        match kind {
            EditKind::DoubleCollapse | EditKind::MultiCollapse => {
                // Don't collapse 2-letter tokens (`ыы`, `аа`) into 1-letter words without fast bounce timing.
                if len == 2 && timing_bonus < 0.8 {
                    return;
                }
                // Unknown target (`киллаура`, `фуллстек`, `спрее -> спре`): require fast timing
                // AND either an extreme bounce (< ~40 ms) or clearly broken char transitions (`ттрее`).
                if !cand_has_uni
                    && (timing_bonus < 0.8 || (timing_bonus < 3.0 && (cand_char_lp - typed_char_lp) < 5.0))
                {
                    return;
                }
                // Protect legitimate corpus/dictionary doubles (`оттуда`, `класс`, `акк`, `оффлайн`, `address`):
                // require genuine fast bounce timing AND an overwhelming posterior win.
                if typed_known && (timing_bonus < 1.2 || (cand_score + timing_bonus + channel_prior - typed_score) < 5.5) {
                    return;
                }
                // Protect plausible unseen forms (e.g. Russian `-ее` endings like `трее`) from
                // collapsing into a rare corpus word (`тре`) on moderately fast human taps.
                if cand_has_uni && cand_uni_lp < -12.0 && (cand_char_lp - typed_char_lp) < 1.5 && timing_bonus < 3.0 {
                    return;
                }
            }
            EditKind::Transpose | EditKind::Delete | EditKind::Substitute | EditKind::PhoneticSub | EditKind::Insert | EditKind::Vowel2 => {
                if !cfg.autocorrect_typos || !cand_has_uni {
                    return;
                }
                if len == 2 {
                    // Only fix structurally impossible Russian starts (`ьы -> ты`, `ьо -> то`, `ьи -> ли`).
                    // Never rewrite valid 2-letter acronyms/slang (`тг`, `дм`, `зп`, `тз`, `gl`, `ux`, `js`, `hd`).
                    if !invalid_ru_start || cand_uni_lp < -7.5 || (cand_score - typed_score) < 8.0 {
                        return;
                    }
                } else {
                    if typed_known {
                        return;
                    }
                    // Short-word guard: protect slang (`вайб`, `спс`, `кста`, `чот`, `акк`, `прод`)
                    // while still allowing ultra-high-frequency fixes like `teh -> the`!
                    if is_short && cand_uni_lp < -7.5 {
                        return;
                    }
                }
                // Never replace a plausible unknown word with an obscure low-freq corpus word.
                // Longer words (len >= 7) have sparse edit-1 neighborhoods, so rarer words stay recoverable.
                let min_cand_lp = if let Some(ov) = min_lp_override {
                    ov
                } else if len >= 7 {
                    match kind {
                        EditKind::Vowel2 => -13.0,
                        _ => -16.8,
                    }
                } else {
                    match kind {
                        EditKind::Vowel2 => -10.5,
                        EditKind::PhoneticSub => -12.0,
                        EditKind::Delete => -11.5,
                        EditKind::Substitute | EditKind::Transpose => -12.5,
                        EditKind::Insert => -12.8,
                        _ => -18.0,
                    }
                };
                if cand_uni_lp < min_cand_lp {
                    return;
                }
            }
            EditKind::LayoutSwap | EditKind::Edit2 | EditKind::HyphenInsert | EditKind::Split | EditKind::Merge => return,
        }

        // Apply channel_prior before comparing against the acceptance threshold.
        let posterior_gain = (cand_score - typed_score) + timing_bonus + channel_prior;
        let base_threshold = match kind {
            EditKind::DoubleCollapse | EditKind::MultiCollapse => {
                if timing_bonus >= 1.2 {
                    cfg.min_gain_collapse_timed
                } else {
                    cfg.min_gain_collapse
                }
            }
            EditKind::Transpose => cfg.min_gain_transpose,
            EditKind::Delete => cfg.min_gain_delete,
            EditKind::Substitute => cfg.min_gain_substitute,
            EditKind::PhoneticSub => cfg.min_gain_phonetic,
            EditKind::Insert => cfg.min_gain_insert,
            EditKind::Vowel2 => cfg.min_gain_vowel2,
            EditKind::Edit2 | EditKind::HyphenInsert | EditKind::Split | EditKind::Merge | EditKind::LayoutSwap => 8.0,
        };
        let threshold = if is_short && len > 2 && !matches!(kind, EditKind::DoubleCollapse | EditKind::MultiCollapse) {
            base_threshold + 2.5
        } else {
            base_threshold
        };

        if posterior_gain < threshold {
            return;
        }
        // Guard plausible unknown slang/inflections (`багов`, `багом`, `багах`, `краша`, `видос`,
        // `скила`, `дропа`, `форка`, `винде`, `вебка`, `аватарка`, `залутал`, `кикнуть`, `саппорт`,
        // `билда`, `тикет`) against being replaced by unrelated rarer dictionary words.
        if len >= 3 && !matches!(kind, EditKind::DoubleCollapse | EditKind::MultiCollapse) {
            let typed_per_ch = typed_char_lp / len as f32;
            let cand_per_ch = cand_char_lp / cand.len().max(1) as f32;
            let delta_char = cand_char_lp - typed_char_lp;
            if kind == EditKind::Delete && cand_uni_lp < -6.5 && posterior_gain < 16.0 {
                return;
            }
            if cand_uni_lp < -10.0 && typed_per_ch >= -5.5 {
                let clear_phonetic = matches!(kind, EditKind::PhoneticSub | EditKind::Vowel2)
                    && cand_uni_lp >= -12.5
                    && cand_per_ch >= -2.1
                    && delta_char >= 6.5;
                let long_phonetic_slang = kind == EditKind::PhoneticSub && len >= 8 && posterior_gain >= 12.0;
                if !clear_phonetic && !long_phonetic_slang && posterior_gain < 18.0 {
                    return;
                }
            }
        }
        let replace = match best {
            None => true,
            Some(b) => posterior_gain > b.posterior_gain,
        };
        if replace {
            let mut cb = [0 as char; MAX_WORD];
            cb[..cand.len()].copy_from_slice(cand);
            let mut rb = [0u8; 8];
            let rl = removed.len().min(8);
            rb[..rl].copy_from_slice(&removed[..rl]);
            *best = Some(BestCand {
                chars: cb,
                len: cand.len(),
                kind,
                cand_score,
                timing_bonus,
                posterior_gain,
                removed: rb,
                removed_len: rl,
            });
        }
    };

    let mut tmp = [0 as char; MAX_WORD];

    // 1. Single double-letter collapse (always active for chatter & doubles; skips `её` / `неё`!)
    for i in 1..len {
        if lower[i] == lower[i - 1] {
            let gap = char_gaps_ms.get(i).copied().unwrap_or(999);
            let bonus = timing.timing_bonus_nats(gap, cfg.chatter_suspect_ms);
            tmp[..i].copy_from_slice(&norm[..i]);
            tmp[i..(len - 1)].copy_from_slice(&norm[(i + 1)..len]);
            let rem = [i as u8];
            consider(&mut best, &tmp[..(len - 1)], EditKind::DoubleCollapse, bonus, 0.0, &rem, None);
        }
    }

    // 2. Multi-collapse (multiple doubles or runs with suspicious hardware gaps)
    if suspect_len >= 2 {
        let mut out_len = 0usize;
        let mut bonus_sum = 0.0f32;
        for (i, &c) in norm.iter().enumerate() {
            let mut skip_i = false;
            for s in 0..suspect_len {
                if suspect_idx[s] as usize == i {
                    bonus_sum += timing.timing_bonus_nats(suspect_gap[s], cfg.chatter_suspect_ms);
                    skip_i = true;
                    break;
                }
            }
            if !skip_i {
                tmp[out_len] = c;
                out_len += 1;
            }
        }
        let (_, mc_uni_opt, mc_char_lp) = model.score_word(&tmp[..out_len], script, cfg.unigram_weight);
        let mut keep_multi = true;
        if let Some(mc_uni_lp) = mc_uni_opt {
            if mc_uni_lp < -12.0 {
                let mut inter = [0 as char; MAX_WORD];
                for (s, &gap) in suspect_gap.iter().enumerate().take(suspect_len) {
                    if gap < 45 {
                        continue;
                    }
                    let mut il = 0usize;
                    for (i, &c) in norm.iter().enumerate() {
                        let drop_i = (0..suspect_len).any(|k| k != s && suspect_idx[k] as usize == i);
                        if !drop_i {
                            inter[il] = c;
                            il += 1;
                        }
                    }
                    let (_, _, inter_char_lp) = model.score_word(&inter[..il], script, cfg.unigram_weight);
                    if (mc_char_lp - inter_char_lp) < 1.5 {
                        keep_multi = false;
                        break;
                    }
                }
            }
        }
        if keep_multi {
            let avg_bonus = (bonus_sum / suspect_len as f32).min(6.0);
            consider(&mut best, &tmp[..out_len], EditKind::MultiCollapse, avg_bonus, -0.15, &suspect_idx[..suspect_len], None);
        }
    }

    {
        let mut i = 0;
        while i < len {
            let mut j = i + 1;
            while j < len && lower[j] == lower[i] {
                j += 1;
            }
            if j - i >= 3 {
                let mut best_run_gap = 999u32;
                let mut rem = [0u8; 8];
                let mut rl = 0usize;
                for k in (i + 1)..j {
                    best_run_gap = best_run_gap.min(char_gaps_ms.get(k).copied().unwrap_or(999));
                    if rl < rem.len() {
                        rem[rl] = k as u8;
                        rl += 1;
                    }
                }
                if best_run_gap < cfg.chatter_suspect_ms {
                    let bonus = timing.timing_bonus_nats(best_run_gap, cfg.chatter_suspect_ms);
                    // Collapse run to 1 char (`приветтт` -> `привет`)
                    let mut n1 = 0usize;
                    tmp[..=i].copy_from_slice(&norm[..=i]);
                    n1 += i + 1;
                    tmp[n1..(n1 + (len - j))].copy_from_slice(&norm[j..len]);
                    n1 += len - j;
                    consider(&mut best, &tmp[..n1], EditKind::MultiCollapse, bonus, -0.1, &rem[..rl], None);
                    // Collapse run to 2 chars (`класссик` -> `классик`)
                    let mut n2 = 0usize;
                    tmp[..=(i + 1)].copy_from_slice(&norm[..=(i + 1)]);
                    n2 += i + 2;
                    tmp[n2..(n2 + (len - j))].copy_from_slice(&norm[j..len]);
                    n2 += len - j;
                    consider(&mut best, &tmp[..n2], EditKind::MultiCollapse, bonus, -0.1, &rem[1..rl], None);
                }
            }
            i = j;
        }
    }

    // 2b. Targeted 2-letter recovery strictly for impossible `ь`/`ъ` starts (`ьы -> ты`, `ьо -> то`, `ьи -> ли`).
    if cfg.autocorrect_typos && len == 2 && invalid_ru_start {
        let alphabet = model.alphabet_for(script);
        tmp[..2].copy_from_slice(norm);
        let mut adj = [0 as char; 12];
        let n_adj = fill_adjacent_keys(norm[0], alphabet, &mut adj);
        for &nb in &adj[..n_adj] {
            tmp[0] = nb;
            if model.lookup_word_logp(&tmp[..2], script).is_some() {
                consider(&mut best, &tmp[..2], EditKind::Substitute, 0.0, -1.2, &[], None);
            }
        }
        tmp[0] = norm[0];
    }

    // 3..8. General typos (only if autocorrect is enabled and word is unknown)
    if cfg.autocorrect_typos && !typed_known && (3..=24).contains(&len) {
        let alphabet = model.alphabet_for(script);

        // 3. Adjacent transposition (`пирвет` -> `привет`, `првиет` -> `привет`, `teh` -> `the`)
        tmp[..len].copy_from_slice(norm);
        for i in 0..(len - 1) {
            if norm[i] == norm[i + 1] {
                continue;
            }
            tmp.swap(i, i + 1);
            if model.lookup_word_logp(&tmp[..len], script).is_some() {
                consider(&mut best, &tmp[..len], EditKind::Transpose, 0.0, -1.4, &[], None);
            }
            tmp.swap(i, i + 1);
        }

        // 4. Single deletion (`привкет` -> `привет`); strong boundary guards stop `превет -> ревет`,
        //    `абалдеть -> балдеть`, `заебали -> заебал`, and `нормас -> норма`.
        for i in 0..len {
            if i > 0 && norm[i] == norm[i - 1] {
                continue;
            }
            tmp[..i].copy_from_slice(&norm[..i]);
            tmp[i..(len - 1)].copy_from_slice(&norm[(i + 1)..len]);
            if let Some(cand_lp) = model.lookup_word_logp(&tmp[..(len - 1)], script) {
                let is_edge = i == 0 || i == len - 1;
                if !(is_edge && cand_lp < -10.5) {
                    let prior = if is_edge { -8.0 } else { -3.0 };
                    consider(&mut best, &tmp[..(len - 1)], EditKind::Delete, 0.0, prior, &[], None);
                }
            }
        }

        // 5. Adjacent-key substitution (`приыет` -> `привет`, `пртвет` -> `привет`, `ппивет` -> `привет`)
        tmp[..len].copy_from_slice(norm);
        let mut adj = [0 as char; 12];
        for i in 0..len {
            let n_adj = fill_adjacent_keys(norm[i], alphabet, &mut adj);
            let orig_c = norm[i];
            for &nb in &adj[..n_adj] {
                tmp[i] = nb;
                if let Some(cand_lp) = model.lookup_word_logp(&tmp[..len], script) {
                    // Guard word-initial consonant/letter flips into rarer corpus words (`челик -> велик`).
                    if !(i == 0 && !invalid_ru_start && cand_lp < -10.0) {
                        let prior = if i == 0 { -3.4 } else { -2.4 };
                        consider(&mut best, &tmp[..len], EditKind::Substitute, 0.0, prior, &[], None);
                    }
                }
            }
            tmp[i] = orig_c;
        }

        // 6. Phonetic / unstressed-vowel substitution (`превет` -> `привет`, `спасиба` -> `спасибо`, `ошыбка` -> `ошибка`)
        tmp[..len].copy_from_slice(norm);
        for i in 0..len {
            let confs = phonetic_confusions(norm[i], script);
            if confs.is_empty() {
                continue;
            }
            let orig_c = norm[i];
            for &alt in confs {
                tmp[i] = alt;
                if let Some(cand_lp) = model.lookup_word_logp(&tmp[..len], script) {
                    // Protect word-initial slang spellings (`ахуенно`, `афигеть`) and trailing
                    // inflectional vowel flips (`заебала -> заебало`), while keeping high-frequency
                    // corrections (`спасибо`, `огромный`) and `-са -> -ся` reflexive typos.
                    let block_initial = i == 0 && cand_lp < -11.5;
                    let block_ending = i == len - 1 && !matches!((orig_c, alt), ('а', 'я')) && cand_lp < -10.5;
                    if !block_initial && !block_ending {
                        let prior = if i == 0 { -4.2 } else { -2.2 };
                        consider(&mut best, &tmp[..len], EditKind::PhoneticSub, 0.0, prior, &[], None);
                    }
                }
            }
            tmp[i] = orig_c;
        }

        // 7. Single insertion (missing letters and missing doubles)
        if len < MAX_WORD {
            for i in 0..=len {
                tmp[..i].copy_from_slice(&norm[..i]);
                tmp[(i + 1)..(len + 1)].copy_from_slice(&norm[i..len]);
                let is_mid_dead_word = len >= 6 && i > 0 && i < len && typed_score < -28.0;
                for &ch in alphabet {
                    if i >= 2 && norm[i - 1] == ch && norm[i - 2] == ch {
                        continue;
                    }
                    tmp[i] = ch;
                    if model.lookup_word_logp(&tmp[..(len + 1)], script).is_some() {
                        let is_dup = (i > 0 && norm[i - 1] == ch) || (i < len && norm[i] == ch);
                        let prior = if is_dup {
                            -0.6
                        } else if i == 0 || i == len {
                            -5.0
                        } else {
                            -2.6
                        };
                        let min_lp_ov = if is_mid_dead_word {
                            Some(if len >= 7 { -16.8 } else { -16.0 })
                        } else {
                            None
                        };
                        consider(&mut best, &tmp[..(len + 1)], EditKind::Insert, 0.0, prior, &[], min_lp_ov);
                    }
                }
            }
        }

        // 8. Bounded 2-vowel reduction recovery (`харашо` -> `хорошо`, `малако` -> `молоко`, `карова` -> `корова`).
        // Only triggers on words >= 5 chars and strictly caps vowel slots to avoid combinatorics.
        if len >= 5 {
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
                        if model.lookup_word_logp(&tmp[..len], script).is_some() {
                            consider(&mut best, &tmp[..len], EditKind::Vowel2, 0.0, -3.5, &[], None);
                        }
                        tmp[pa] = norm[pa];
                        tmp[pb] = norm[pb];
                    }
                }
            }
        }
    }

    let correction = best.map(|b| {
        let fixed = preserve_yo_case(chars, &b.chars[..b.len], case);
        let removed_indices = b.removed[..b.removed_len].iter().map(|&x| x as usize).collect();
        Correction {
            original: original.to_string(),
            fixed,
            kind: b.kind,
            typed_score,
            best_score: b.cand_score,
            posterior_gain: b.posterior_gain,
            timing_bonus: b.timing_bonus,
            removed_indices,
        }
    });

    AnalysisResult {
        typed_score,
        typed_known,
        typed_has_uni,
        typed_is_morph,
        typed_char_lp,
        correction,
        skipped_reason: None,
    }
}

fn has_long_run_without_chatter(norm: &[char], char_gaps_ms: &[u32]) -> bool {
    // Only treat a 3+ identical-letter run as hardware chatter if at least one duplicate
    // arrived in the true switch-bounce range (< 62 ms). Rapid manual stretching at 70-120 ms stays intact.
    const RUN_CHATTER_CUTOFF_MS: u32 = 62;
    let mut i = 0;
    while i < norm.len() {
        let mut j = i + 1;
        while j < norm.len() && norm[j] == norm[i] {
            j += 1;
        }
        if j - i >= 3 {
            let mut any_fast = false;
            for k in (i + 1)..j {
                if char_gaps_ms.get(k).copied().unwrap_or(999) < RUN_CHATTER_CUTOFF_MS {
                    any_fast = true;
                    break;
                }
            }
            if !any_fast {
                return true;
            }
        }
        i = j;
    }
    false
}

/// Structural detector for laughter / alternating key-mash bursts (ZERO hardcoded words):
/// - `ахах`, `ахаха`, `ахахха`, `ахпхпх`, `ахваыхах`, `ываываыв`, `хдхдхд`, `hahaha`, `lololo`.
pub(crate) fn is_expressive_mash(norm: &[char]) -> bool {
    let n = norm.len();
    if n < 4 {
        return false;
    }
    // Count distinct letters using a tiny stack array.
    let mut uniq = ['\0'; 16];
    let mut uniq_cnt = 0usize;
    for &c in norm {
        let mut seen = false;
        for &u in &uniq[..uniq_cnt] {
            if u == c {
                seen = true;
                break;
            }
        }
        if !seen {
            if uniq_cnt == uniq.len() {
                // High-entropy word (>16 distinct chars) is not a keyboard mash burst.
                return false;
            }
            uniq[uniq_cnt] = c;
            uniq_cnt += 1;
        }
    }
    // Only 2 distinct letters alternating over >= 4 chars (`ахах`, `хахаха`, `хдхд`, `lolo`),
    // without blocking 4-char double-bounce typos like `иили` (`или`), `aall` (`all`), `ssee` (`see`).
    if uniq_cnt <= 2 && (n >= 5 || (n == 4 && norm[0] == norm[2] && norm[1] == norm[3])) {
        return true;
    }
    // Low entropy burst (e.g. `ахахха`, `ахпхпх`, `ываываыв`, `ахахах`): <= 3 distinct chars over >= 6 chars
    // with repeating non-adjacent characters (len >= 6 avoids blocking 5-char words like `чтото`, `ктото`).
    if uniq_cnt <= 3 && n >= 6 {
        let mut alt_hits = 0usize;
        for i in 2..n {
            if norm[i] == norm[i - 2] || (i >= 3 && norm[i] == norm[i - 3]) {
                alt_hits += 1;
            }
        }
        if alt_hits >= 2 {
            return true;
        }
    }
    // Alternating period-2 or period-3 pattern spanning >= 4 positions inside a longer mash (`ахваыхах`).
    if n >= 6 && uniq_cnt * 2 <= n {
        let mut alt_hits = 0usize;
        for i in 2..n {
            if norm[i] == norm[i - 2] || (i >= 3 && norm[i] == norm[i - 3]) {
                alt_hits += 1;
            }
        }
        if alt_hits >= 3 {
            return true;
        }
    }
    false
}

/// Retroactively map a preceding 1-2 char token into `target_script` when the next word
/// just triggered a confirmed `LayoutSwap` (`z t,fk` -> `я ебал`, `z yt pyf.` -> `я не знаю`).
pub fn map_preceding_short_for_layout(
    raw: &str,
    target_script: Script,
    model: &LanguageModel,
    user: &UserProfile,
) -> Option<String> {
    let mut chars = [0 as char; MAX_WORD];
    let mut len = 0usize;
    for c in raw.chars() {
        if len >= 2 {
            return None;
        }
        chars[len] = c;
        len += 1;
    }
    if len == 0 {
        return None;
    }
    let mut raw_norm = [0 as char; 2];
    for i in 0..len {
        raw_norm[i] = normalize_char(chars[i]);
    }
    if user.is_undo_protected(&raw_norm[..len]) {
        return None;
    }
    let mut mapped_raw = [0 as char; MAX_WORD];
    let mut mapped_norm = [0 as char; MAX_WORD];
    let (mapped_script, mlen) = try_map_layout(&chars[..len], &mut mapped_raw, &mut mapped_norm)?;
    if mapped_script != target_script {
        return None;
    }
    if target_script == Script::Cyrillic && matches!(mapped_norm[0], 'ь' | 'ъ') {
        return None;
    }
    let uni_lp = model.lookup_word_logp(&mapped_norm[..mlen], target_script)?;
    let min_lp = if mlen == 1 { -7.0 } else { -8.0 };
    if uni_lp < min_lp {
        return None;
    }
    // Never steal a common real 2-letter word in its source script (e.g. `ok`, `no`, `he`, `it`, `re`, `to`, `in`).
    if mlen == 2 {
        let src_script = if target_script == Script::Cyrillic {
            Script::Latin
        } else {
            Script::Cyrillic
        };
        if let Some(raw_lp) = model.lookup_word_logp(&raw_norm[..len], src_script) {
            if raw_lp >= -10.0 || (uni_lp - raw_lp) < 5.0 {
                return None;
            }
        }
    }
    Some(mapped_raw[..mlen].iter().collect())
}

#[inline]
fn has_vowel(norm: &[char], script: Script) -> bool {
    match script {
        Script::Cyrillic => norm
            .iter()
            .any(|&c| matches!(c, 'а' | 'е' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я')),
        Script::Latin => norm
            .iter()
            .any(|&c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')),
        Script::Other => false,
    }
}

/// Returns `true` if a punctuation-bearing ASCII token looks like code, math, or English
/// (`foo,bar`, `don't`, `user.name`, `x,y,z`, `i'm`), so phonotactic layout fallback skips it.
fn is_punctuated_latin_phrase(chars: &[char], model: &LanguageModel) -> bool {
    let mut run = [0 as char; MAX_WORD];
    let mut run_len = 0usize;
    let mut long_runs = 0usize;
    let mut english_runs = 0usize;

    let mut check_run = |buf: &[char], after_char: Option<char>| -> bool {
        if buf.len() < 2 {
            return false;
        }
        long_runs += 1;
        let known = model.lookup_word_logp(buf, Script::Latin).is_some();
        if after_char == Some('\'') && known {
            return true;
        }
        let plausible_en = known
            || (buf.len() >= 3 && (model.score_char_lm(buf, Script::Latin) / buf.len() as f32) >= -4.8);
        if plausible_en {
            english_runs += 1;
        }
        false
    };

    for &c in chars {
        if c.is_ascii_alphabetic() {
            if run_len < MAX_WORD {
                run[run_len] = c.to_ascii_lowercase();
                run_len += 1;
            }
        } else {
            if check_run(&run[..run_len], Some(c)) {
                return true;
            }
            run_len = 0;
        }
    }
    if check_run(&run[..run_len], None) {
        return true;
    }
    long_runs == 0 || english_runs == long_runs
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_layout_swap(
    original: &str,
    chars: &[char],
    typed_score: f32,
    typed_char_lp: Option<f32>,
    typed_known: bool,
    cfg: &Config,
    model: &LanguageModel,
    user: &UserProfile,
) -> Option<Correction> {
    if typed_known || chars.len() < 3 {
        return None;
    }
    let mut raw_norm = [0 as char; MAX_WORD];
    for (i, &c) in chars.iter().enumerate() {
        raw_norm[i] = normalize_char(c);
    }
    if user.is_undo_protected(&raw_norm[..chars.len()]) {
        return None;
    }
    let mut mapped_raw = [0 as char; MAX_WORD];
    let mut mapped_norm = [0 as char; MAX_WORD];
    let (target_script, mlen) = try_map_layout(chars, &mut mapped_raw, &mut mapped_norm)?;
    let (cand_score, cand_uni_opt, cand_char_lp) = model.score_word(&mapped_norm[..mlen], target_script, cfg.unigram_weight);
    let has_layout_punct = chars.iter().any(|&c| is_en_layout_punct(c));
    let is_morph = target_script == Script::Cyrillic && model.is_morph_word(&mapped_norm[..mlen]);
    let user_known = user.accept_count(&mapped_norm[..mlen]) >= 1 && (mlen >= 4 || has_layout_punct);

    // Handle RU -> EN contractions/punctuated words mapped from Cyrillic (`вщтэт -> don't`, `руддщб -> hello,`).
    let mapped_has_en_punct = target_script == Script::Latin && mapped_norm[..mlen].iter().any(|&c| is_en_layout_punct(c));
    if mapped_has_en_punct {
        let mut pe = mlen;
        while pe > 0 && is_trailing_sentence_punct(mapped_norm[pe - 1]) {
            pe -= 1;
        }
        let stem_known = pe >= 3 && model.lookup_word_logp(&mapped_norm[..pe], Script::Latin).is_some();
        let all_parts_known = !stem_known
            && mapped_norm[..pe].contains(&'\'')
            && mapped_norm[..pe].split(|&c| c == '\'').all(|part| {
                part.is_empty()
                    || model.lookup_word_logp(part, Script::Latin).is_some()
                    || matches!(part, ['t'] | ['s'] | ['m'] | ['d'] | ['l', 'l'] | ['r', 'e'] | ['v', 'e'])
            });
        if stem_known || all_parts_known {
            let fixed: String = mapped_raw[..mlen].iter().collect();
            return Some(Correction {
                original: original.to_string(),
                fixed,
                kind: EditKind::LayoutSwap,
                typed_score,
                best_score: cand_score,
                posterior_gain: (cand_score - typed_score).max(20.0),
                timing_bonus: 0.0,
                removed_indices: Vec::new(),
            });
        }
        return None;
    }

    let min_uni = match (mlen, has_layout_punct) {
        (3, true) => -12.5,  // `,kz` -> `бля`, `[eq` -> `хуй`, `'nj` -> `это`
        (3, false) => -9.5,  // keep EN 3-letter acronyms (`exe`->учу, `fps`->азы, `brb`->ики) safe
        (4, true) => -16.5,  // `t,fk` -> `ебал`, `nj;t` -> `тоже`, `pyf.` -> `знаю`
        (4, false) => -14.0,
        (_, true) => -17.5,  // `t,kfy` -> `еблан`, `pft,fkcz` -> `заебался`, `gj[eq` -> `похуй`
        (_, false) => -16.5,
    };

    let bad_ru_edges = target_script == Script::Cyrillic
        && (matches!(mapped_norm[0], 'ь' | 'ъ') || mapped_norm[mlen - 1] == 'ъ');
    let cand_per_ch = cand_char_lp / mlen as f32;
    let mut accepted = match cand_uni_opt {
        Some(lp) => lp >= min_uni,
        None => {
            is_morph
                && !bad_ru_edges
                && cand_per_ch >= -5.5
                && ((has_layout_punct && mlen >= 5 && !is_punctuated_latin_phrase(chars, model))
                    || (!has_layout_punct && mlen >= 6 && typed_score < -25.0))
        }
    };

    // Personal self-learned slang/names from `user_state.bin` (hashed only, zero plaintext).
    if !accepted && user_known {
        let raw_dead = if has_layout_punct {
            !is_punctuated_latin_phrase(chars, model)
        } else {
            typed_char_lp.is_some_and(|lp| (lp / mlen as f32) <= -6.2)
        };
        if raw_dead {
            accepted = true;
        }
    }

    // Phonotactic char-LM fallback for unseen compounds/profanity/neologisms (`gbplfkbp -> пиздализ`,
    // `pft,fkb -> заебали`, `f[etyyj -> ахуенно`, `уеуктшч -> eternix`) — zero hardcoded words.
    if !accepted && has_vowel(&mapped_norm[..mlen], target_script) {
        let cand_per_ch = cand_char_lp / mlen as f32;
        let bad_ru_edges = target_script == Script::Cyrillic
            && (matches!(mapped_norm[0], 'ь' | 'ъ') || mapped_norm[mlen - 1] == 'ъ');
        // If trailing sentence punctuation follows an already-known Russian stem (`ghbdtn,` -> `привет` + `,`),
        // leave the punctuation intact instead of absorbing it as a letter (`приветб`).
        let trailing_punct_after_known = is_trailing_sentence_punct(chars[mlen - 1])
            && mlen >= 4
            && (model.lookup_word_logp(&mapped_norm[..mlen - 1], target_script).is_some()
                || (target_script == Script::Cyrillic && model.is_morph_word(&mapped_norm[..mlen - 1])));
        if !bad_ru_edges && !trailing_punct_after_known {
            if has_layout_punct && target_script == Script::Cyrillic && mlen >= 5 {
                let min_cand_per_ch = if mlen == 5 { -5.25 } else { -5.75 };
                if cand_per_ch >= min_cand_per_ch && !is_punctuated_latin_phrase(chars, model) {
                    accepted = true;
                }
            } else if !has_layout_punct {
                if let Some(raw_lp) = typed_char_lp {
                    let raw_per_ch = raw_lp / mlen as f32;
                    let delta_per_ch = cand_per_ch - raw_per_ch;
                    let ok = match target_script {
                        Script::Cyrillic => mlen >= 6 && raw_per_ch <= -7.5 && cand_per_ch >= -5.5 && delta_per_ch >= 2.8,
                        Script::Latin => mlen >= 5 && raw_per_ch <= -7.0 && cand_per_ch >= -4.8 && delta_per_ch >= 2.7,
                        Script::Other => false,
                    };
                    if ok {
                        accepted = true;
                    }
                }
            }
        }
    }

    if !accepted {
        return None;
    }
    let gain = cand_score - typed_score;
    let min_gain = if user_known {
        2.0
    } else if cand_uni_opt.is_some() {
        8.0
    } else {
        12.0
    };
    if gain < min_gain {
        return None;
    }
    let fixed: String = mapped_raw[..mlen].iter().collect();
    Some(Correction {
        original: original.to_string(),
        fixed,
        kind: EditKind::LayoutSwap,
        typed_score,
        best_score: cand_score,
        posterior_gain: gain,
        timing_bonus: 0.0,
        removed_indices: Vec::new(),
    })
}

fn skip(reason: &'static str) -> AnalysisResult {
    AnalysisResult {
        typed_score: 0.0,
        typed_known: false,
        typed_has_uni: false,
        typed_is_morph: false,
        typed_char_lp: 0.0,
        correction: None,
        skipped_reason: Some(reason),
    }
}
