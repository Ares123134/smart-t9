//! Shared zero-allocation feature extractor for the `ST9P` chooser and lookback MLPs (`v4`).
//!
//! Used identically during Rust `dump-features`, CLI `eval`, and live `win_hook`
//! inference — guarantees zero train/serve feature skew.

use crate::engine::EditKind;
use crate::layout::Script;
use crate::model::LanguageModel;

pub const CHOOSER_DIM: usize = 45;
pub const LOOKBACK_DIM: usize = 52;

pub const MISSING_BIGRAM_PMI: f32 = -2.0;

#[derive(Clone, Copy)]
pub struct CandidateMeta {
    pub kind: EditKind,
    pub typed_has_uni: bool,
    pub typed_uni_lp: f32,
    pub typed_char_lp: f32,
    pub typed_is_morph: bool,
    pub typed_len: usize,
    pub invalid_ru_start: bool,
    pub cand_has_uni: bool,
    pub cand_uni_lp: f32,
    pub cand_char_lp: f32,
    pub cand_is_morph: bool,
    pub cand_len: usize,
    pub typed_score: f32,
    pub cand_score: f32,
    pub script: Script,
    pub edit_pos_ratio: f32,
    pub is_edge_edit: bool,
    pub key_distance: f32,
    pub is_dup_insert: bool,
    pub is_tsya_flip: bool,
    pub timing_bonus: f32,
    /// For `Split`: `bigram(w1, w2)`. For `Merge`: `bigram(prev, curr)`. Otherwise `0.0`.
    pub split_inner_bg: f32,
    /// For `Split`: `min(uni(w1), uni(w2))`. Otherwise `0.0`.
    pub min_part_uni_lp: f32,
}

#[inline]
pub fn is_tsya_pair(a: &[char], b: &[char]) -> bool {
    let ends_tsya = |w: &[char]| w.len() >= 4 && w[w.len() - 3..] == ['т', 'с', 'я'];
    let ends_ttsya = |w: &[char]| w.len() >= 5 && w[w.len() - 4..] == ['т', 'ь', 'с', 'я'];
    if ends_tsya(a) && ends_ttsya(b) {
        return a[..a.len() - 3] == b[..b.len() - 4];
    }
    if ends_ttsya(a) && ends_tsya(b) {
        return a[..a.len() - 4] == b[..b.len() - 3];
    }
    false
}

#[inline]
pub fn lookup_bg_score(model: &LanguageModel, a: &[char], b: &[char], script: Script) -> f32 {
    model.lookup_bigram_pmi(a, b, script).unwrap_or(MISSING_BIGRAM_PMI)
}

#[inline]
pub fn fill_chooser_features(
    m: &CandidateMeta,
    bg_left_typed: Option<f32>,
    bg_left_cand: Option<f32>,
    nn_left: Option<(f32, f32)>,
    out: &mut [f32; CHOOSER_DIM],
) {
    let t_len = m.typed_len.max(1) as f32;
    let c_len = m.cand_len.max(1) as f32;
    let t_uni = if m.typed_has_uni { m.typed_uni_lp.clamp(-20.0, 0.0) } else { -20.0 };
    let c_uni = m.cand_uni_lp.clamp(-20.0, 0.0);
    let t_ch = m.typed_char_lp.clamp(-60.0, 0.0);
    let c_ch = m.cand_char_lp.clamp(-60.0, 0.0);
    let t_cpc = (t_ch / t_len).clamp(-15.0, 0.0);
    let c_cpc = (c_ch / c_len).clamp(-15.0, 0.0);

    out[0] = if m.typed_has_uni { 1.0 } else { 0.0 };
    out[1] = t_uni;
    out[2] = t_ch;
    out[3] = t_cpc;
    out[4] = if m.typed_is_morph { 1.0 } else { 0.0 };
    out[5] = (t_len / 12.0).clamp(0.0, 3.0);
    out[6] = if m.script == Script::Cyrillic { 1.0 } else { 0.0 };
    out[7] = if m.invalid_ru_start { 1.0 } else { 0.0 };
    out[8] = c_uni;
    out[9] = c_ch;
    out[10] = c_cpc;
    out[11] = if m.cand_is_morph { 1.0 } else { 0.0 };
    out[12] = c_uni - t_uni;
    out[13] = c_ch - t_ch;
    out[14] = c_cpc - t_cpc;
    out[15] = (m.cand_score - m.typed_score).clamp(-30.0, 30.0);
    out[16] = (m.cand_len as f32) - (m.typed_len as f32);

    out[17] = if matches!(m.kind, EditKind::DoubleCollapse | EditKind::MultiCollapse) { 1.0 } else { 0.0 };
    out[18] = if m.kind == EditKind::Transpose { 1.0 } else { 0.0 };
    out[19] = if m.kind == EditKind::Delete { 1.0 } else { 0.0 };
    out[20] = if m.kind == EditKind::Substitute { 1.0 } else { 0.0 };
    out[21] = if m.kind == EditKind::PhoneticSub { 1.0 } else { 0.0 };
    out[22] = if m.kind == EditKind::Insert { 1.0 } else { 0.0 };
    out[23] = if m.kind == EditKind::Vowel2 { 1.0 } else { 0.0 };

    out[24] = m.edit_pos_ratio.clamp(0.0, 1.0);
    out[25] = if m.is_edge_edit { 1.0 } else { 0.0 };
    out[26] = m.key_distance.clamp(0.0, 3.0);
    out[27] = if m.is_dup_insert { 1.0 } else { 0.0 };
    out[28] = if m.is_tsya_flip { 1.0 } else { 0.0 };
    out[29] = m.timing_bonus.clamp(0.0, 8.0);

    match (bg_left_typed, bg_left_cand) {
        (Some(bt), Some(bc)) => {
            out[30] = 1.0;
            out[31] = bt;
            out[32] = bc;
            out[33] = bc - bt;
        }
        _ => {
            out[30] = 0.0;
            out[31] = 0.0;
            out[32] = 0.0;
            out[33] = 0.0;
        }
    }
    match nn_left {
        Some((nt, nc)) => {
            out[34] = 1.0;
            out[35] = nt.clamp(-20.0, 20.0);
            out[36] = nc.clamp(-20.0, 20.0);
            out[37] = (nc - nt).clamp(-25.0, 25.0);
        }
        None => {
            out[34] = 0.0;
            out[35] = 0.0;
            out[36] = 0.0;
            out[37] = 0.0;
        }
    }
    out[38] = if m.cand_has_uni { 1.0 } else { 0.0 };
    out[39] = if m.kind == EditKind::Edit2 { 1.0 } else { 0.0 };
    out[40] = if m.kind == EditKind::HyphenInsert { 1.0 } else { 0.0 };
    out[41] = if m.kind == EditKind::Split { 1.0 } else { 0.0 };
    out[42] = if m.kind == EditKind::Merge { 1.0 } else { 0.0 };
    out[43] = m.split_inner_bg.clamp(-6.0, 10.0);
    out[44] = m.min_part_uni_lp.clamp(-20.0, 0.0);
}

#[inline]
pub fn fill_lookback_features(
    m: &CandidateMeta,
    bg_left: Option<(f32, f32)>,
    nn_left: Option<(f32, f32)>,
    bg_right: Option<(f32, f32)>,
    nn_bi: Option<(f32, f32)>,
    out: &mut [f32; LOOKBACK_DIM],
) {
    let mut base = [0.0f32; CHOOSER_DIM];
    fill_chooser_features(
        m,
        bg_left.map(|x| x.0),
        bg_left.map(|x| x.1),
        nn_left,
        &mut base,
    );
    out[..CHOOSER_DIM].copy_from_slice(&base);
    match bg_right {
        Some((bt, bc)) => {
            out[45] = 1.0;
            out[46] = bt;
            out[47] = bc;
            out[48] = bc - bt;
        }
        None => {
            out[45] = 0.0;
            out[46] = 0.0;
            out[47] = 0.0;
            out[48] = 0.0;
        }
    }
    match nn_bi {
        Some((nt, nc)) => {
            out[49] = nt.clamp(-20.0, 20.0);
            out[50] = nc.clamp(-20.0, 20.0);
            out[51] = (nc - nt).clamp(-25.0, 25.0);
        }
        None => {
            out[49] = 0.0;
            out[50] = 0.0;
            out[51] = 0.0;
        }
    }
}
