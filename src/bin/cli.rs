//! CLI tool for training models, checking words, running tests/benchmarks, and console mode.

use smart_t9::adaptive::{KeyTimingTracker, UserProfile};
use smart_t9::config::Config;
use smart_t9::engine::{analyze_word, map_preceding_short_for_layout};
use smart_t9::layout::{detect_script, normalize_char, Script};
use smart_t9::model::{
    build_morph_bloom, ingest_freq_file, ingest_rank_file, ingest_text_file, train_model, LanguageModel, TrainOptions,
};
use smart_t9::win_hook;
use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("help");

    match cmd {
        "train" => cmd_train(&args[2..]),
        "pack-v3" => cmd_pack_v3(&args[2..]),
        "dump-features" => cmd_dump_features(&args[2..]),
        "hash-check" => cmd_hash_check(),
        "check" => cmd_check(&args[2..]),
        "repl" => cmd_repl(&args[2..]),
        "test" => cmd_test(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "run" => cmd_run(&args[2..]),
        _ => print_help(),
    }
}

fn print_help() {
    println!(
        "smart-t9-cli commands:\n\
         \n  train --out <model.bin> [--freq <file>]... [--rank <file> <max_rank> <scale>]... [--text <file>]... [--morph <file>]... [--min-ru N] [--min-en N] [--min-ng N] [--bloom-mb N]\
         \n  check <word> [--gap-ms N] [--model <model.bin>]\
         \n  repl [--model <model.bin>]\
         \n  test [--model <model.bin>]\
         \n  bench [--model <model.bin>]\
         \n  eval [--model <model.bin>] [--suite <dir>] [--dump-errors N]\
         \n  run [--model <model.bin>]"
    );
}

fn req_arg<'a>(args: &'a [String], idx: usize, flag: &str) -> &'a str {
    args.get(idx).map(|s| s.as_str()).unwrap_or_else(|| {
        eprintln!("Missing value for {flag}");
        std::process::exit(2);
    })
}

fn parse_arg<T: std::str::FromStr>(args: &[String], idx: usize, flag: &str) -> T {
    req_arg(args, idx, flag).parse::<T>().unwrap_or_else(|_| {
        eprintln!("Invalid value for {flag}");
        std::process::exit(2);
    })
}

fn cmd_dump_features(args: &[String]) {
    use smart_t9::engine::EditKind;
    use smart_t9::features::{
        fill_chooser_features, fill_lookback_features, lookup_bg_score, CHOOSER_DIM, LOOKBACK_DIM,
    };
    use smart_t9::layout::{fill_adjacent_keys, is_valid_hyphenated_cyrillic, phonetic_confusions};
    use smart_t9::smart_ctx::{eval_nn_for_cands, gather_candidates, gather_merge_candidates, NormContext, CTX_LEFT};
    use std::collections::HashSet;

    let mp = find_model(args);
    let mut train_ru = PathBuf::from("tools/v3/cache/train_ru.txt");
    let mut train_en = PathBuf::from("tools/v3/cache/train_en.txt");
    let mut out_ch = PathBuf::from("tools/v3/cache/chooser_feats_v4.bin");
    let mut out_lb = PathBuf::from("tools/v3/cache/lookback_feats_v4.bin");
    let mut max_sents_ru: usize = 100_000;
    let mut max_sents_en: usize = 14_000;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 2; }
            "--train-ru" => { train_ru = PathBuf::from(req_arg(args, i + 1, "--train-ru")); i += 2; }
            "--train-en" => { train_en = PathBuf::from(req_arg(args, i + 1, "--train-en")); i += 2; }
            "--out-chooser" => { out_ch = PathBuf::from(req_arg(args, i + 1, "--out-chooser")); i += 2; }
            "--out-lookback" => { out_lb = PathBuf::from(req_arg(args, i + 1, "--out-lookback")); i += 2; }
            "--max-ru" => { max_sents_ru = parse_arg(args, i + 1, "--max-ru"); i += 2; }
            "--max-en" => { max_sents_en = parse_arg(args, i + 1, "--max-en"); i += 2; }
            _ => { i += 1; }
        }
    }

    let (cfg, model, _user, timing) = load_env(&mp);
    println!("dump-features v4 using {} (neural={}, bigram={})", mp.display(), model.has_neural(), model.has_bigram());

    // Load ONLY sub-threshold (`cnt < 35`) verified multi-doc live words so unseen-slang negatives are
    // 100% CLEAN (never the 3,105 corpus typos that `sanitize_typos` just stripped from `word_table`!).
    let mut clean_live_rare: HashSet<Vec<char>> = HashSet::new();
    if let Ok(f) = std::fs::File::open("tools/v3/cache/live_ru_clean.tsv") {
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let (Some(w), Some(cs)) = (it.next(), it.next()) else { continue };
            let Ok(cnt) = cs.parse::<u64>() else { continue };
            if cnt < 35 {
                let norm: Vec<char> = w.chars().map(normalize_char).collect();
                if norm.len() >= 3 {
                    clean_live_rare.insert(norm);
                }
            }
        }
    }
    // Load high-frequency hyphenated Russian words from `data/raw/ru_full.txt` (count >= 80), sorted top-first
    let mut hyph_words: Vec<Vec<char>> = Vec::new();
    if let Ok(f) = std::fs::File::open("data/raw/ru_full.txt") {
        for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let (Some(w), Some(cs)) = (it.next(), it.next()) else { continue };
            let Ok(cnt) = cs.parse::<u64>() else { continue };
            if cnt < 80 { continue; }
            let norm: Vec<char> = w.chars().map(normalize_char).collect();
            if is_valid_hyphenated_cyrillic(&norm) {
                hyph_words.push(norm);
            }
        }
    }
    println!("Loaded clean_live_rare={} | hyph_words={}", clean_live_rare.len(), hyph_words.len());

    let mut seed: u64 = 0x2026_1231_DEAD_BEEF;
    let mut rng_next = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let mut ch_rows: Vec<u8> = Vec::with_capacity(12_000_000);
    let mut ch_cnt: u32 = 0;
    let mut lb_rows: Vec<u8> = Vec::with_capacity(10_000_000);
    let mut lb_cnt: u32 = 0;

    let push_row = |buf: &mut Vec<u8>, cnt: &mut u32, feats: &[f32], y: u8, grp: u8| {
        for &v in feats {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.push(y);
        buf.push(grp);
        *cnt += 1;
    };

    let t0 = Instant::now();
    let mut cands = Vec::with_capacity(24);

    for (path, script, max_s) in [
        (&train_ru, Script::Cyrillic, max_sents_ru),
        (&train_en, Script::Latin, max_sents_en),
    ] {
        let Ok(f) = std::fs::File::open(path) else { continue };
        let alphabet = model.alphabet_for(script);
        let reader = std::io::BufReader::new(f);
        let stride = if script == Script::Cyrillic { 18usize } else { 5usize };
        let mut sent_idx = 0usize;

        for (raw_line_idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            if !raw_line_idx.is_multiple_of(stride) { continue; }
            if sent_idx >= max_s { break; }
            let Some((_, text)) = line.split_once('\t') else { continue };
            let raw_words: Vec<&str> = text.split_whitespace().collect();
            if raw_words.len() < 3 { continue; }
            let toks_low: Vec<Vec<char>> = raw_words.iter().map(|w| w.chars().flat_map(|c| c.to_lowercase()).collect()).collect();
            let toks_norm: Vec<Vec<char>> = raw_words.iter().map(|w| w.chars().map(normalize_char).collect()).collect();
            let grp = if sent_idx.is_multiple_of(10) { 1u8 } else { 0u8 };
            sent_idx += 1;

            for pos in 0..toks_norm.len() {
                let w_norm = &toks_norm[pos];
                let w_low = &toks_low[pos];
                if detect_script(w_norm) != script { continue; }
                let n = w_norm.len();
                let r = rng_next() % 1000;

                let l_start = pos.saturating_sub(CTX_LEFT);
                let l_slices_full: Vec<&[char]> = toks_norm[l_start..pos].iter().map(|v| v.as_slice()).collect();
                let r_slice: Option<&[char]> = toks_norm.get(pos + 1).map(|v| v.as_slice());
                let r_eos = r_slice.is_none();
                let drop_left_ctx = (rng_next() % 5) == 0;
                let ctx_l = if drop_left_ctx {
                    NormContext::from_left_slices(&[], true, r_slice, r_eos)
                } else {
                    NormContext::from_left_slices(&l_slices_full, l_start == 0, r_slice, r_eos)
                };
                let left_w = ctx_l.last_left();
                let right_w = r_slice;

                let is_tsya = script == Script::Cyrillic
                    && n >= 5
                    && (w_norm[n - 3..] == ['т', 'с', 'я'] || w_norm[n - 4..] == ['т', 'ь', 'с', 'я']);
                let is_short_2 = script == Script::Cyrillic
                    && n == 2
                    && matches!(w_norm.as_slice(), ['н','е'] | ['н','а'] | ['н','о'] | ['т','о'] | ['д','а'] | ['з','а'] | ['п','о'] | ['д','о'] | ['о','т'] | ['и','з'] | ['м','ы'] | ['в','ы'] | ['т','ы'] | ['о','н'] | ['л','и'] | ['ж','е'] | ['б','ы'] | ['н','и']);
                let has_dbl = (1..n).any(|k| w_low[k] == w_low[k - 1]);
                let has_uni = model.lookup_word_logp(w_norm, script).is_some();
                let is_morph = model.is_morph_word(w_norm);
                let is_known = has_uni || is_morph;
                let is_morph_only = !has_uni && is_morph;

                // === A. LOOKBACK samples (1-char drop, -тся/-ться, Merge, real-word case/particle confusions) ===
                if is_short_2 && pos >= 1 && pos + 1 < toks_norm.len() && r < 150 {
                    let drop_i = if rng_next() % 10 < 7 { 0 } else { 1 };
                    let bad = vec![w_norm[1 - drop_i]];
                    let gaps = [160u32];
                    gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, true, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(8);
                        let top = &cands[..k];
                        let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, &bad, top, true);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                        let br_t = right_w.map(|rr| lookup_bg_score(&model, &bad, rr, script));
                        let mut feats = [0.0f32; LOOKBACK_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                            let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                            let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                            fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats);
                            push_row(&mut lb_rows, &mut lb_cnt, &feats, label, grp);
                        }
                    }
                } else if n == 1 && pos >= 1 && pos + 1 < toks_norm.len() && r < 240 {
                    let gaps = [160u32];
                    gather_candidates(w_low, w_norm, script, &gaps, &cfg, &model, &timing, true, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(6);
                        let top = &cands[..k];
                        let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, w_norm, top, true);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, w_norm, script));
                        let br_t = right_w.map(|rr| lookup_bg_score(&model, w_norm, rr, script));
                        let mut feats = [0.0f32; LOOKBACK_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                            let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                            fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats);
                            push_row(&mut lb_rows, &mut lb_cnt, &feats, 0u8, grp | 2);
                        }
                    }
                } else if is_tsya && r < 700 {
                    let mut bad = w_norm.clone();
                    if w_norm[n - 4..] == ['т', 'ь', 'с', 'я'] {
                        bad.remove(n - 3);
                    } else {
                        bad.insert(n - 2, 'ь');
                    }
                    let gaps = vec![160u32; bad.len()];
                    gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, true, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(6);
                        let top = &cands[..k];
                        let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, &bad, top, true);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                        let br_t = right_w.map(|rr| lookup_bg_score(&model, &bad, rr, script));
                        let bad_known = model.lookup_word_logp(&bad, script).is_some() || model.is_morph_word(&bad);
                        let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                        let mut feats_ch = [0.0f32; CHOOSER_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                            let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                            let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                            fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats_lb);
                            push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, label, grp);
                            if !bad_known {
                                fill_chooser_features(&c.meta, bl.map(|x| x.0), bl.map(|x| x.1), nn_l[ci], &mut feats_ch);
                                push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, label, grp);
                            }
                        }
                    }
                    let cgaps = vec![160u32; w_norm.len()];
                    gather_candidates(w_low, w_norm, script, &cgaps, &cfg, &model, &timing, true, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(6);
                        let top = &cands[..k];
                        let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, w_norm, top, true);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, w_norm, script));
                        let br_t = right_w.map(|rr| lookup_bg_score(&model, w_norm, rr, script));
                        let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                            let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                            fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats_lb);
                            push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, 0u8, grp | 2);
                        }
                    }
                }

                // === A2. Real-word lookback positives (case-ending / particle flip) & HEAVY clean realword negatives ===
                if script == Script::Cyrillic && has_uni && pos >= 1 && pos + 1 < toks_norm.len() && lb_cnt < 360_000 {
                    // Clean realword negative (teaches lookback NOT to touch valid `близко`, `стойки`, `мест`, `листе`, `не`!)
                    if r < 70 && (n == 2 || n >= 4) {
                        let cgaps = vec![160u32; n];
                        gather_candidates(w_low, w_norm, script, &cgaps, &cfg, &model, &timing, true, &mut cands);
                        if let Some(rw) = right_w {
                            gather_merge_candidates(w_norm, rw, script, &cfg, &model, &mut cands);
                        }
                        if !cands.is_empty() {
                            cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                            let k = cands.len().min(6);
                            let top = &cands[..k];
                            let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, w_norm, top, true);
                            let bl_t = left_w.map(|p| lookup_bg_score(&model, p, w_norm, script));
                            let br_t = right_w.map(|rr| lookup_bg_score(&model, w_norm, rr, script));
                            let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                            for (ci, c) in top.iter().enumerate() {
                                let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                                let br = if c.meta.kind == EditKind::Merge {
                                    None
                                } else {
                                    right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)))
                                };
                                fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats_lb);
                                push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, 0u8, grp | 2);
                            }
                        }
                    }
                    // Positive realword case-ending / short-particle flip (`течение -> течении`, `не -> ни`, `одной -> одном`)
                    if (70..115).contains(&r) && (matches!(w_norm.as_slice(), ['н','е'] | ['н','и'] | ['т','о'] | ['н','о']) || n >= 5) {
                        let mut bad = w_norm.clone();
                        let idx = if n == 2 { 1 } else { n - 1 };
                        let confs = phonetic_confusions(bad[idx], script);
                        if !confs.is_empty() {
                            bad[idx] = confs[(rng_next() as usize) % confs.len()];
                            if bad != *w_norm && model.lookup_word_logp(&bad, script).is_some() {
                                let gaps = vec![160u32; bad.len()];
                                gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, true, &mut cands);
                                if !cands.is_empty() {
                                    cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                                    let k = cands.len().min(6);
                                    let top = &cands[..k];
                                    let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, &bad, top, true);
                                    let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                                    let br_t = right_w.map(|rr| lookup_bg_score(&model, &bad, rr, script));
                                    let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                                    for (ci, c) in top.iter().enumerate() {
                                        let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                                        let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                                        let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                                        fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats_lb);
                                        push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, label, grp);
                                    }
                                }
                            }
                        }
                    }
                    // Positive Merge sample (`поэтому -> по этому`, `чтобы -> что бы`, `например -> на пример`, AND `какой-то -> какой то`)
                    if (115..160).contains(&r) && (5..=14).contains(&n) {
                        for split_k in 2..(n - 1) {
                            let p1 = &w_norm[..split_k];
                            let p2 = &w_norm[split_k..];
                            if model.lookup_word_logp(p1, script).is_some() && model.lookup_word_logp(p2, script).is_some() {
                                cands.clear();
                                gather_merge_candidates(p1, p2, script, &cfg, &model, &mut cands);
                                if !cands.is_empty() {
                                    let m_ctx = NormContext::from_left_slices(&l_slices_full, l_start == 0, Some(p2), false);
                                    let (nn_l, nn_bi) = eval_nn_for_cands(&model, m_ctx, p1, &cands, true);
                                    let bl_t = left_w.map(|p| lookup_bg_score(&model, p, p1, script));
                                    let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                                    for (ci, c) in cands.iter().enumerate() {
                                        let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                                        let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                                        fill_lookback_features(&c.meta, bl, nn_l[ci], None, nn_bi[ci], &mut feats_lb);
                                        push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, label, grp);
                                    }
                                }
                                break;
                            }
                        }
                    }
                    // Positive Hyphen-Merge sample (`какой то -> какой-то`, `по любому -> по-любому`, `из за -> из-за`)
                    if (160..172).contains(&r) && !hyph_words.is_empty() {
                        let pool = hyph_words.len().min(220);
                        let hw = &hyph_words[(rng_next() as usize) % pool];
                        if let Some(hp) = hw.iter().position(|&c| c == '-') {
                            let p1 = &hw[..hp];
                            let p2 = &hw[hp + 1..];
                            cands.clear();
                            gather_merge_candidates(p1, p2, script, &cfg, &model, &mut cands);
                            if !cands.is_empty() {
                                let m_ctx = NormContext::from_left_slices(&l_slices_full, l_start == 0, Some(p2), false);
                                let (nn_l, nn_bi) = eval_nn_for_cands(&model, m_ctx, p1, &cands, true);
                                let bl_t = left_w.map(|p| lookup_bg_score(&model, p, p1, script));
                                let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                                for (ci, c) in cands.iter().enumerate() {
                                    let label = if &c.chars[..c.len] == hw.as_slice() { 1u8 } else { 0u8 };
                                    let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                                    fill_lookback_features(&c.meta, bl, nn_l[ci], None, nn_bi[ci], &mut feats_lb);
                                    push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, label, grp);
                                }
                            }
                        }
                    }
                }

                // === B. CLEAN Hard Negatives for CHOOSER (zero raw 2ch typo poisoning!) ===
                // B1: Intentional double letters at human gaps (65..160ms)
                if has_dbl && is_known && r < 240 {
                    let g_dup = [65u32, 72, 85, 95, 110, 160][(rng_next() % 6) as usize];
                    let mut cgaps = vec![160u32; n];
                    for k in 1..n {
                        if w_low[k] == w_low[k - 1] { cgaps[k] = g_dup; }
                    }
                    gather_candidates(w_low, w_norm, script, &cgaps, &cfg, &model, &timing, false, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(6);
                        let top = &cands[..k];
                        let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, w_norm, top, false);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, w_norm, script));
                        let mut feats_ch = [0.0f32; CHOOSER_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let bl_c = left_w.map(|p| lookup_bg_score(&model, p, &c.chars[..c.len], script));
                            fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                            push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, 0u8, grp | 2);
                        }
                    }
                }
                // B2: VERIFIED unseen slang/name negatives ONLY (`clean_live_rare` with natural phonotactics, or mid-sentence capitalized proper noun)
                let is_cap_name = pos > 0 && raw_words[pos].chars().next().is_some_and(|c| c.is_uppercase());
                let is_clean_rare = !is_known
                    && (3..=16).contains(&n)
                    && (clean_live_rare.contains(w_norm) || is_cap_name)
                    && (model.score_char_lm(w_norm, script) / n as f32) >= -4.25;
                if is_clean_rare && r < 450 {
                    let cgaps = vec![160u32; n];
                    gather_candidates(w_low, w_norm, script, &cgaps, &cfg, &model, &timing, false, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(6);
                        let top = &cands[..k];
                        let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, w_norm, top, false);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, w_norm, script));
                        let mut feats_ch = [0.0f32; CHOOSER_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let cand_first: &[char] = if c.meta.kind == EditKind::Split {
                                let cs = &c.chars[..c.len];
                                cs.iter().position(|&ch| ch == ' ').map(|sp| &cs[..sp]).unwrap_or(cs)
                            } else {
                                &c.chars[..c.len]
                            };
                            let bl_c = left_w.map(|p| lookup_bg_score(&model, p, cand_first, script));
                            fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                            push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, 0u8, grp | 2);
                        }
                    }
                }
                // B3: Rare-ending / unknown-word fast chatter (`ттрее -> трее` positive)
                if !is_known && clean_live_rare.contains(w_norm) && script == Script::Cyrillic && (4..=14).contains(&n) && r < 180 {
                    let mut bad = w_norm.clone();
                    bad.insert(0, w_norm[0]);
                    let mut gaps = vec![160u32; bad.len()];
                    gaps[1] = [38u32, 48, 58][(rng_next() % 3) as usize];
                    gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, false, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(4);
                        let top = &cands[..k];
                        let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, &bad, top, false);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                        let mut feats_ch = [0.0f32; CHOOSER_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let label = if &c.chars[..c.len] == w_norm.as_slice() && c.meta.cand_char_lp - c.meta.typed_char_lp >= 6.0 { 1u8 } else { 0u8 };
                            let bl_c = left_w.map(|p| lookup_bg_score(&model, p, &c.chars[..c.len], script));
                            fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                            push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, label, grp);
                        }
                    }
                }

                // === C0. Positive SPLIT (`незнаю -> не знаю`) & HYPHEN (`ктото -> кто-то`) samples ===
                if script == Script::Cyrillic && has_uni && pos + 1 < toks_norm.len() && ch_cnt < 780_000 && (200..235).contains(&r) {
                    let w2 = &toks_norm[pos + 1];
                    if detect_script(w2) == Script::Cyrillic && model.lookup_word_logp(w2, script).is_some()
                        && n >= 1 && !w2.is_empty() && (5..=16).contains(&(n + w2.len()))
                    {
                        let mut glued = w_norm.clone();
                        glued.extend_from_slice(w2);
                        if model.lookup_word_logp(&glued, script).is_none() && !model.is_morph_word(&glued) {
                            let gaps = vec![160u32; glued.len()];
                            gather_candidates(&glued, &glued, script, &gaps, &cfg, &model, &timing, false, &mut cands);
                            if !cands.is_empty() {
                                cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                                let k = cands.len().min(8);
                                let top = &cands[..k];
                                let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, &glued, top, false);
                                let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &glued, script));
                                let mut exp = w_norm.clone();
                                exp.push(' ');
                                exp.extend_from_slice(w2);
                                let mut feats_ch = [0.0f32; CHOOSER_DIM];
                                for (ci, c) in top.iter().enumerate() {
                                    let label = if &c.chars[..c.len] == exp.as_slice() { 1u8 } else { 0u8 };
                                    let cand_first: &[char] = if c.meta.kind == EditKind::Split {
                                        let cs = &c.chars[..c.len];
                                        cs.iter().position(|&ch| ch == ' ').map(|sp| &cs[..sp]).unwrap_or(cs)
                                    } else {
                                        &c.chars[..c.len]
                                    };
                                    let bl_c = left_w.map(|p| lookup_bg_score(&model, p, cand_first, script));
                                    fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                                    push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, label, grp);
                                }
                            }
                        }
                    }
                }
                if script == Script::Cyrillic && !hyph_words.is_empty() && ch_cnt < 780_000 && r >= 980 {
                    // Sample a frequent hyphenated word from ru_full.txt with '-' stripped (`ктото -> кто-то`)
                    let pool = if (rng_next() % 4) < 3 { hyph_words.len().min(200) } else { hyph_words.len() };
                    let hw = &hyph_words[(rng_next() as usize) % pool];
                    let bare: Vec<char> = hw.iter().copied().filter(|&c| c != '-').collect();
                    if model.lookup_word_logp(&bare, script).is_none() && !model.is_morph_word(&bare) {
                        let gaps = vec![160u32; bare.len()];
                        gather_candidates(&bare, &bare, script, &gaps, &cfg, &model, &timing, false, &mut cands);
                        if !cands.is_empty() {
                            cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                            let k = cands.len().min(6);
                            let top = &cands[..k];
                            let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, &bare, top, false);
                            let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bare, script));
                            let mut feats_ch = [0.0f32; CHOOSER_DIM];
                            for (ci, c) in top.iter().enumerate() {
                                let label = if &c.chars[..c.len] == hw.as_slice() { 1u8 } else { 0u8 };
                                let bl_c = left_w.map(|p| lookup_bg_score(&model, p, &c.chars[..c.len], script));
                                fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                                push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, label, grp);
                            }
                        }
                    }
                }

                // === C. Positive typo samples + wrong-candidate negatives for CHOOSER ===
                // Oversample `morph_fuse8`-only inflections (`r < 800` vs `r < 220`) so chooser loves rare valid forms!
                let sample_cut = if is_morph_only { 850 } else { 220 };
                if is_known && (3..=20).contains(&n) && r < sample_cut && ch_cnt < 800_000 {
                    let kind_pick = rng_next() % 22;
                    let mut bad: Vec<char> = w_norm.clone();
                    let mut dup_gap = 160u32;
                    let mut ok = false;
                    match kind_pick {
                        0 | 1 => {
                            let idx = (rng_next() as usize) % n;
                            bad.insert(idx, w_norm[idx]);
                            dup_gap = [38u32, 46, 54, 62, 72][(rng_next() % 5) as usize];
                            ok = true;
                        }
                        2 => {
                            let mode = rng_next() % 2;
                            if mode == 0 && n >= 4 {
                                let i1 = (rng_next() as usize) % (n / 2);
                                let i2 = (n / 2) + ((rng_next() as usize) % (n - n / 2));
                                bad.insert(i2, bad[i2]);
                                bad.insert(i1, bad[i1]);
                                dup_gap = [42u32, 50, 56][(rng_next() % 3) as usize];
                                ok = true;
                            } else {
                                let idx = (rng_next() as usize) % n;
                                let ch = bad[idx];
                                bad.insert(idx, ch);
                                bad.insert(idx, ch);
                                dup_gap = [36u32, 44, 52][(rng_next() % 3) as usize];
                                ok = true;
                            }
                        }
                        3 => {
                            if n >= 3 {
                                let idx = (rng_next() as usize) % n;
                                bad.insert(idx, w_norm[idx]);
                                ok = true;
                            }
                        }
                        4 | 5 => {
                            if n >= 3 {
                                let idx = (rng_next() as usize) % (n - 1);
                                if bad[idx] != bad[idx + 1] {
                                    bad.swap(idx, idx + 1);
                                    ok = true;
                                }
                            }
                        }
                        6..=9 => {
                            if n >= 4 {
                                if has_dbl && (rng_next() % 4 < 3) {
                                    if let Some(p) = (0..n - 1).find(|&k| w_norm[k] == w_norm[k + 1]) {
                                        bad.remove(p);
                                        ok = true;
                                    }
                                } else {
                                    let idx = if n >= 5 { 1 + (rng_next() as usize) % (n - 2) } else { (rng_next() as usize) % n };
                                    bad.remove(idx);
                                    ok = true;
                                }
                            }
                        }
                        10 | 11 => {
                            let idx = if n >= 4 { 1 + (rng_next() as usize) % (n - 1) } else { (rng_next() as usize) % n };
                            let mut adj = [0 as char; 12];
                            let na = fill_adjacent_keys(bad[idx], alphabet, &mut adj);
                            if na > 0 {
                                bad[idx] = adj[(rng_next() as usize) % na];
                                ok = true;
                            }
                        }
                        12..=14 => {
                            let idx = if n >= 4 { 1 + (rng_next() as usize) % (n - 1) } else { (rng_next() as usize) % n };
                            let cs = phonetic_confusions(bad[idx], script);
                            if !cs.is_empty() {
                                bad[idx] = cs[(rng_next() as usize) % cs.len()];
                                ok = true;
                            }
                        }
                        15 => {
                            if n >= 5 && !alphabet.is_empty() {
                                let idx = 1 + (rng_next() as usize) % (n - 1);
                                let ch = alphabet[(rng_next() as usize) % alphabet.len()];
                                if ch != bad[idx] {
                                    bad[idx] = ch;
                                    ok = true;
                                }
                            }
                        }
                        16 | 17 => {
                            // Insert stray adjacent char (so chooser learns `EditKind::Delete` on `выдумываюрт`, `сервегр`, `чистеки`!)
                            if n >= 4 {
                                let idx = 1 + (rng_next() as usize) % (n - 1);
                                let mut adj = [0 as char; 12];
                                let na = fill_adjacent_keys(bad[idx], alphabet, &mut adj);
                                if na > 0 {
                                    let ch = adj[(rng_next() as usize) % na];
                                    if ch != bad[idx] && ch != bad[idx - 1] {
                                        bad.insert(idx, ch);
                                        ok = true;
                                    }
                                }
                            }
                        }
                        18 => {
                            // 2-vowel reduction (`хорошо -> харашо`, `len >= 6`)
                            if n >= 6 {
                                let mut vpos: Vec<(usize, char)> = Vec::new();
                                for (vi, &vc) in bad.iter().enumerate() {
                                    if let Some(va) = smart_t9::layout::vowel_alt(vc, script) {
                                        vpos.push((vi, va));
                                    }
                                }
                                if vpos.len() >= 2 {
                                    let a = (rng_next() as usize) % vpos.len();
                                    let mut b = (rng_next() as usize) % (vpos.len() - 1);
                                    if b >= a { b += 1; }
                                    bad[vpos[a].0] = vpos[a].1;
                                    bad[vpos[b].0] = vpos[b].1;
                                    ok = true;
                                }
                            }
                        }
                        19 => {
                            // Edit2: phonetic + missing double (`дилемму -> делему`)
                            if script == Script::Cyrillic && n >= 6 && has_dbl {
                                if let Some(p) = (0..n - 1).find(|&k| bad[k] == bad[k + 1]) {
                                    bad.remove(p);
                                    let idx = 1 + (rng_next() as usize) % (bad.len() - 2);
                                    let cs = phonetic_confusions(bad[idx], script);
                                    if !cs.is_empty() {
                                        bad[idx] = cs[(rng_next() as usize) % cs.len()];
                                        ok = true;
                                    }
                                }
                            }
                        }
                        20 => {
                            // Edit2: `-тся/-ться` -> `-ца`/`-цца` (`радоваться -> радовацца`)
                            if script == Script::Cyrillic && is_tsya && n >= 6 {
                                let cut = if bad[n - 4..] == ['т', 'ь', 'с', 'я'] { n - 4 } else { n - 3 };
                                bad.truncate(cut);
                                if rng_next() % 2 == 0 {
                                    bad.extend_from_slice(&['ц', 'ц', 'а']);
                                } else {
                                    bad.extend_from_slice(&['ц', 'а']);
                                }
                                ok = true;
                            }
                        }
                        _ => {
                            // Edit2: double phonetic or delete + adjacent (`фотография -> фотограяи`, `гинекологу -> геникологу`)
                            if script == Script::Cyrillic && n >= 7 {
                                let i1 = 1 + (rng_next() as usize) % (n - 2);
                                let cs1 = phonetic_confusions(bad[i1], script);
                                if !cs1.is_empty() {
                                    bad[i1] = cs1[(rng_next() as usize) % cs1.len()];
                                    let i2 = 1 + (rng_next() as usize) % (n - 2);
                                    if i2 != i1 {
                                        let cs2 = phonetic_confusions(bad[i2], script);
                                        if !cs2.is_empty() {
                                            bad[i2] = cs2[(rng_next() as usize) % cs2.len()];
                                            ok = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !ok || bad == *w_norm {
                        continue;
                    }
                    let bad_is_known = model.lookup_word_logp(&bad, script).is_some() || model.is_morph_word(&bad);
                    if bad_is_known {
                        if lb_cnt < 360_000 && pos >= 1 && pos + 1 < toks_norm.len() {
                            let gaps = vec![160u32; bad.len()];
                            gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, true, &mut cands);
                            if !cands.is_empty() {
                                cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                                let k = cands.len().min(6);
                                let top = &cands[..k];
                                let (nn_l, nn_bi) = eval_nn_for_cands(&model, ctx_l, &bad, top, true);
                                let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                                let br_t = right_w.map(|rr| lookup_bg_score(&model, &bad, rr, script));
                                let mut feats_lb = [0.0f32; LOOKBACK_DIM];
                                for (ci, c) in top.iter().enumerate() {
                                    let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                                    let bl = left_w.map(|p| (bl_t.unwrap_or(-2.0), lookup_bg_score(&model, p, &c.chars[..c.len], script)));
                                    let br = right_w.map(|rr| (br_t.unwrap_or(-2.0), lookup_bg_score(&model, &c.chars[..c.len], rr, script)));
                                    fill_lookback_features(&c.meta, bl, nn_l[ci], br, nn_bi[ci], &mut feats_lb);
                                    push_row(&mut lb_rows, &mut lb_cnt, &feats_lb, label, grp);
                                }
                            }
                        }
                        continue;
                    }
                    let mut gaps = vec![160u32; bad.len()];
                    for k in 1..bad.len() {
                        if bad[k] == bad[k - 1] { gaps[k] = dup_gap; }
                    }
                    gather_candidates(&bad, &bad, script, &gaps, &cfg, &model, &timing, false, &mut cands);
                    if !cands.is_empty() {
                        cands.sort_by(|a, b| b.pre_score.total_cmp(&a.pre_score));
                        let k = cands.len().min(10);
                        let top = &cands[..k];
                        let (nn_l, _) = eval_nn_for_cands(&model, ctx_l, &bad, top, false);
                        let bl_t = left_w.map(|p| lookup_bg_score(&model, p, &bad, script));
                        let mut feats_ch = [0.0f32; CHOOSER_DIM];
                        for (ci, c) in top.iter().enumerate() {
                            let label = if &c.chars[..c.len] == w_norm.as_slice() { 1u8 } else { 0u8 };
                            let cand_first: &[char] = if c.meta.kind == EditKind::Split {
                                let cs = &c.chars[..c.len];
                                cs.iter().position(|&ch| ch == ' ').map(|sp| &cs[..sp]).unwrap_or(cs)
                            } else {
                                &c.chars[..c.len]
                            };
                            let bl_c = left_w.map(|p| lookup_bg_score(&model, p, cand_first, script));
                            fill_chooser_features(&c.meta, bl_t, bl_c, nn_l[ci], &mut feats_ch);
                            push_row(&mut ch_rows, &mut ch_cnt, &feats_ch, label, grp);
                        }
                    }
                }
            }
        }
    }

    let write_bin = |p: &Path, dim: u32, cnt: u32, body: &[u8]| {
        if let Some(par) = p.parent() { std::fs::create_dir_all(par).ok(); }
        let mut out = Vec::with_capacity(16 + body.len());
        out.extend_from_slice(b"ST9F");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&dim.to_le_bytes());
        out.extend_from_slice(&cnt.to_le_bytes());
        out.extend_from_slice(body);
        std::fs::write(p, &out).expect("write feat bin");
    };
    write_bin(&out_ch, CHOOSER_DIM as u32, ch_cnt, &ch_rows);
    write_bin(&out_lb, LOOKBACK_DIM as u32, lb_cnt, &lb_rows);
    println!(
        "Dumped chooser={} ({:.2} MB) | lookback={} ({:.2} MB) in {:.2}s",
        ch_cnt, ch_rows.len() as f64 / (1024.0 * 1024.0),
        lb_cnt, lb_rows.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
}

fn cmd_hash_check() {
    use smart_t9::fuse8::{Fuse8View, OwnedFuse8};
    use smart_t9::neural::{fill_subword_hashes, hash_to_signed_pair, word_signed_slots, MAX_SUB_FEATS};

    type SlotTuple = (usize, f32, usize, f32);
    type HashCase = (&'static str, SlotTuple, usize, SlotTuple, SlotTuple);
    let cases: &[HashCase] = &[
        ("привет", (15546, -1.0, 6811, -1.0), 11, (6110, 1.0, 4604, 1.0), (13868, -1.0, 13628, -1.0)),
        ("не", (6490, -1.0, 5388, -1.0), 6, (7188, 1.0, 31590, 1.0), (8751, 1.0, 11246, -1.0)),
        ("заебался", (11896, -1.0, 15843, -1.0), 15, (1435, -1.0, 24824, -1.0), (16053, 1.0, 11581, -1.0)),
        ("hello", (1935, -1.0, 13808, 1.0), 9, (7593, -1.0, 735, 1.0), (3085, 1.0, 27960, -1.0)),
        ("the", (9918, -1.0, 3556, 1.0), 9, (16756, 1.0, 19941, 1.0), (19529, 1.0, 26395, -1.0)),
        ("a", (5642, -1.0, 6401, -1.0), 3, (26782, 1.0, 10330, 1.0), (18109, 1.0, 32249, -1.0)),
    ];
    for &(w, ew, en, es0, esl) in cases {
        let norm: Vec<char> = w.chars().map(normalize_char).collect();
        let gw = word_signed_slots(&norm, 16_383);
        let mut sh = [0u64; MAX_SUB_FEATS];
        let gn = fill_subword_hashes(&norm, &mut sh);
        let gs0 = hash_to_signed_pair(sh[0], 32_767);
        let gsl = hash_to_signed_pair(sh[gn - 1], 32_767);
        assert_eq!(gw, ew, "word slot mismatch for {w}: {gw:?} != {ew:?}");
        assert_eq!(gn, en, "sub count mismatch for {w}: {gn} != {en}");
        assert_eq!(gs0, es0, "sub0 mismatch for {w}: {gs0:?} != {es0:?}");
        assert_eq!(gsl, esl, "sub_last mismatch for {w}: {gsl:?} != {esl:?}");
    }
    println!("S3 golden hash parity: OK (6/6 exact match with Python)");

    // BinaryFuse8 self-test (200k keys)
    let mut keys: Vec<u64> = (1..=200_000u64).map(smart_t9::hash::mix64).collect();
    let t0 = Instant::now();
    let fuse = OwnedFuse8::build(&mut keys).expect("fuse8 build failed");
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    let raw = fuse.to_bytes();
    let view = Fuse8View::from_bytes(&raw).expect("fuse8 parse failed");
    for i in 1..=200_000u64 {
        assert!(view.contains(smart_t9::hash::mix64(i)), "fuse8 false negative at {i}");
    }
    let mut fp = 0usize;
    for i in 1_000_000..1_100_000u64 {
        if view.contains(smart_t9::hash::mix64(i)) {
            fp += 1;
        }
    }
    println!(
        "BinaryFuse8 200k: OK in {:.1}ms | {:.3} B/key ({:.2} MB) | FPR={:.4}%",
        dt,
        fuse.fps.len() as f64 / 200_000.0,
        fuse.fps.len() as f64 / (1024.0 * 1024.0),
        fp as f64 * 100.0 / 100_000.0
    );
}

fn cmd_pack_v3(args: &[String]) {
    let mut out = PathBuf::from("data/model_v3.bin");
    let mut freqs: Vec<PathBuf> = Vec::new();
    let mut live_freqs: Vec<(PathBuf, u64)> = Vec::new();
    let mut ranks: Vec<(PathBuf, usize, f64)> = Vec::new();
    let mut morphs: Vec<PathBuf> = Vec::new();
    let mut bigrams: Option<PathBuf> = None;
    let mut neural: Option<PathBuf> = None;
    let mut chooser: Option<PathBuf> = None;
    let mut lookback: Option<PathBuf> = None;
    let mut opts = TrainOptions::default();
    let mut sanitize = true;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--out" => { out = PathBuf::from(req_arg(args, i + 1, flag)); i += 2; }
            "--freq" => { freqs.push(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--live-freq" => {
                let p = PathBuf::from(req_arg(args, i + 1, flag));
                let scale: u64 = parse_arg(args, i + 2, flag);
                live_freqs.push((p, scale));
                i += 3;
            }
            "--rank" => {
                let p = PathBuf::from(req_arg(args, i + 1, flag));
                let max_r = parse_arg(args, i + 2, flag);
                let scale = parse_arg(args, i + 3, flag);
                ranks.push((p, max_r, scale));
                i += 4;
            }
            "--morph" => { morphs.push(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--bigrams" => { bigrams = Some(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--neural" => { neural = Some(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--chooser" => { chooser = Some(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--lookback" => { lookback = Some(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--min-ru" => { opts.min_ru_word_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-en" => { opts.min_en_word_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-ng" => { opts.min_ngram_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-docs" => { opts.min_ngram_docs = parse_arg(args, i + 1, flag); i += 2; }
            "--no-sanitize" => { sanitize = false; i += 1; }
            other => { eprintln!("Unknown pack-v3 arg: {other}"); std::process::exit(2); }
        }
    }

    let t0 = Instant::now();
    let mut counts: HashMap<Vec<char>, u64> = HashMap::new();
    let mut protected_morph: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut protected_rank: std::collections::HashSet<u64> = std::collections::HashSet::new();

    for f in &freqs {
        // Apply aggressive pre-floor per filename so single-occurrence junk never eats gigabytes of RAM.
        let fname = f.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        let pre_min = if fname.starts_with("en_") {
            opts.min_en_word_count.min(30)
        } else {
            opts.min_ru_word_count.min(10)
        };
        let kept = ingest_freq_file(f, &mut counts, pre_min).expect("ingest freq failed");
        println!("Ingested freq {} (min={}): {} lines", f.display(), pre_min, kept);
    }
    for (lf, scale) in &live_freqs {
        let reader = std::io::BufReader::new(std::fs::File::open(lf).expect("open live-freq"));
        let mut kept = 0usize;
        for line in reader.lines().map_while(Result::ok) {
            let mut it = line.split_whitespace();
            let (Some(w), Some(cs)) = (it.next(), it.next()) else { continue };
            let Ok(c) = cs.parse::<u64>() else { continue };
            let norm: Vec<char> = w.chars().map(normalize_char).collect();
            if norm.is_empty() || norm.len() > 28 || detect_script(&norm) == Script::Other {
                continue;
            }
            *counts.entry(norm).or_insert(0) += c.saturating_mul(*scale);
            kept += 1;
        }
        println!("Ingested live-freq {} (x{}): {} words", lf.display(), scale, kept);
    }
    for (r, max_r, scale) in &ranks {
        let reader = std::io::BufReader::new(std::fs::File::open(r).expect("open rank"));
        for (idx, line) in reader.lines().map_while(Result::ok).enumerate() {
            if idx >= *max_r { break; }
            let raw = line.trim();
            if raw.is_empty() { continue; }
            let norm: Vec<char> = raw.chars().map(normalize_char).collect();
            if norm.is_empty() || norm.len() > 28 || detect_script(&norm) == Script::Other { continue; }
            // Protect only high-confidence top-25k web words unconditionally; tail ranks (25k..50k)
            // still undergo typo sanitization unless confirmed by the morphological dictionary!
            if idx < 25_000 {
                protected_rank.insert(smart_t9::hash::hash_word(&norm));
            }
        }
        let kept = ingest_rank_file(r, &mut counts, *max_r, *scale).expect("ingest rank failed");
        println!("Ingested rank {} (top {}): {} words", r.display(), max_r, kept);
    }
    if sanitize {
        for mp in &morphs {
            let reader = std::io::BufReader::new(std::fs::File::open(mp).expect("open morph"));
            let mut norm = Vec::with_capacity(32);
            for line in reader.lines().map_while(Result::ok) {
                let raw = line.trim();
                if raw.len() < 3 { continue; }
                norm.clear();
                norm.extend(raw.chars().map(normalize_char));
                if norm.len() >= 3 && detect_script(&norm) != Script::Other {
                    protected_morph.insert(smart_t9::hash::hash_morph(&norm));
                }
            }
        }
    }
    println!("Protected sets: morph={} rank={}", protected_morph.len(), protected_rank.len());

    let blob = smart_t9::model::build_v3_blob(
        &counts,
        &protected_morph,
        &protected_rank,
        &morphs,
        bigrams.as_deref(),
        neural.as_deref(),
        chooser.as_deref(),
        lookback.as_deref(),
        &opts,
        sanitize,
    )
    .expect("build_v3_blob failed");
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).expect("create_dir_all");
    }
    std::fs::write(&out, &blob).expect("write model_v3.bin");
    println!("Packed {} = {:.3} MB ({} bytes) in {:.2}s", out.display(), blob.len() as f64 / (1024.0 * 1024.0), blob.len(), t0.elapsed().as_secs_f64());
}

fn cmd_train(args: &[String]) {
    let mut out = PathBuf::from("data/model.bin");
    let mut freqs: Vec<PathBuf> = Vec::new();
    let mut ranks: Vec<(PathBuf, usize, f64)> = Vec::new();
    let mut texts: Vec<PathBuf> = Vec::new();
    let mut morphs: Vec<PathBuf> = Vec::new();
    let mut opts = TrainOptions::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--out" => { out = PathBuf::from(req_arg(args, i + 1, flag)); i += 2; }
            "--freq" => { freqs.push(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--rank" => {
                let p = PathBuf::from(req_arg(args, i + 1, flag));
                let max_r = parse_arg(args, i + 2, flag);
                let scale = parse_arg(args, i + 3, flag);
                ranks.push((p, max_r, scale));
                i += 4;
            }
            "--text" => { texts.push(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--morph" => { morphs.push(PathBuf::from(req_arg(args, i + 1, flag))); i += 2; }
            "--min-ru" => { opts.min_ru_word_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-en" => { opts.min_en_word_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-ng" => { opts.min_ngram_count = parse_arg(args, i + 1, flag); i += 2; }
            "--min-docs" => { opts.min_ngram_docs = parse_arg(args, i + 1, flag); i += 2; }
            "--bloom-mb" => {
                let mb: usize = parse_arg(args, i + 1, flag);
                opts.bloom_bytes = mb * 1024 * 1024;
                i += 2;
            }
            other => {
                eprintln!("Unknown train arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let t0 = Instant::now();
    let mut counts: HashMap<Vec<char>, u64> = HashMap::new();
    for f in &freqs {
        let kept = ingest_freq_file(f, &mut counts, 1).expect("ingest freq failed");
        println!("Ingested freq {}: {} lines", f.display(), kept);
    }
    for (r, max_r, scale) in &ranks {
        let kept = ingest_rank_file(r, &mut counts, *max_r, *scale).expect("ingest rank failed");
        println!("Ingested rank {} (top {}): {} words", r.display(), max_r, kept);
    }
    for t in &texts {
        let toks = ingest_text_file(t, &mut counts).expect("ingest text failed");
        println!("Ingested text {}: {} tokens", t.display(), toks);
    }
    let (bloom, morph_cnt) = build_morph_bloom(&morphs, opts.bloom_bytes).expect("build morph bloom failed");
    println!(
        "Unique raw tokens: {} | morph bloom words: {} ({:.2} MB) [elapsed {:.2}s]",
        counts.len(),
        morph_cnt,
        bloom.len() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let model = train_model(&counts, bloom, &opts);
    model.save(&out).expect("save model failed");
    let st = model.stats();
    println!(
        "Trained & saved {} in {:.2}s:\n  size: {:.2} MB\n  char_ngrams: {} / {} slots (load {:.1}%)\n  word_unigrams: {} / {} slots (load {:.1}%)\n  morph_bloom: {:.2} MB\n  alphabets: cyr={} lat={}",
        out.display(),
        t1.elapsed().as_secs_f64(),
        st.file_bytes as f64 / (1024.0 * 1024.0),
        st.char_entries,
        st.char_slots,
        st.char_entries as f64 * 100.0 / st.char_slots as f64,
        st.word_entries,
        st.word_slots,
        st.word_entries as f64 * 100.0 / st.word_slots as f64,
        st.bloom_bytes as f64 / (1024.0 * 1024.0),
        st.cyr_alphabet_len,
        st.lat_alphabet_len
    );
}

fn find_model(args: &[String]) -> PathBuf {
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--model" && i + 1 < args.len() {
            return PathBuf::from(&args[i + 1]);
        }
        i += 1;
    }
    PathBuf::from("data/model.bin")
}

/// CLI never creates stray `config.ini` files in arbitrary working directories.
fn load_env(model_path: &Path) -> (Config, LanguageModel, UserProfile, KeyTimingTracker) {
    let cfg = Config::load_if_exists(Path::new("config.ini"));
    let model = LanguageModel::load(model_path).expect("failed to load model.bin");
    let user = UserProfile::new();
    let timing = KeyTimingTracker::new(cfg.chatter_initial_ms, cfg.chatter_max_block_ms);
    (cfg, model, user, timing)
}

fn make_gaps(word: &str, dup_gap_ms: u32) -> Vec<u32> {
    let chars: Vec<char> = word.chars().collect();
    let mut gaps = vec![160u32; chars.len()];
    if !gaps.is_empty() {
        gaps[0] = 999;
    }
    for i in 1..chars.len() {
        if normalize_char(chars[i]) == normalize_char(chars[i - 1]) {
            gaps[i] = dup_gap_ms;
        }
    }
    gaps
}

fn cmd_check(args: &[String]) {
    let word = args.first().expect("missing <word>");
    let mut dup_gap = 160u32;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--gap-ms" {
            dup_gap = parse_arg(args, i + 1, "--gap-ms");
            i += 2;
        } else if args[i] == "--model" {
            i += 2;
        } else {
            i += 1;
        }
    }
    let mp = find_model(args);
    let (cfg, model, user, timing) = load_env(&mp);
    let gaps = make_gaps(word, dup_gap);
    let (res, used_nn) = smart_t9::smart_ctx::analyze_word_ctx(
        word,
        &gaps,
        smart_t9::smart_ctx::NormContext::empty(),
        &cfg,
        &model,
        &user,
        &timing,
    );
    let norm: Vec<char> = word.chars().map(normalize_char).collect();
    let script = detect_script(&norm);
    println!(
        "Word: '{}' (gap={}ms, script={:?}, nn={})\n  has_uni={} | morph={} | known={} | char_lp={:.2} | mix={:.2} | skip={:?}",
        word, dup_gap, script, used_nn, res.typed_has_uni, res.typed_is_morph, res.typed_known, res.typed_char_lp, res.typed_score, res.skipped_reason
    );
    if let Some(c) = res.correction {
        println!(
            "  => FIX '{}' ({:?}) | cand_score={:.2} | timing={:.2} | post_gain={:.2}",
            c.fixed, c.kind, c.best_score, c.timing_bonus, c.posterior_gain
        );
    } else {
        println!("  => KEEP '{}'", word);
    }
}

fn cmd_repl(args: &[String]) {
    let mp = find_model(args);
    let (cfg, model, user, timing) = load_env(&mp);
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        let (word, gap) = match line.split_once('@') {
            Some((w, g)) => (w, g.parse::<u32>().unwrap_or(160)),
            None => (line, 160),
        };
        let gaps = make_gaps(word, gap);
        let res = analyze_word(word, &gaps, &cfg, &model, &user, &timing);
        if let Some(c) = res.correction {
            println!("  '{}' -> '{}' ({:?}, post={:.2}, t={:.2})", word, c.fixed, c.kind, c.posterior_gain, c.timing_bonus);
        } else {
            println!("  '{}' -> KEEP (uni={}, morph={}, score={:.2}, skip={:?})", word, res.typed_has_uni, res.typed_is_morph, res.typed_score, res.skipped_reason);
        }
        let _ = stdout.flush();
    }
}

fn cmd_test(args: &[String]) {
    let mp = find_model(args);
    let t0 = Instant::now();
    let (cfg, model, user, timing) = load_env(&mp);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let cases: &[(&str, u32, &str, &str)] = &[
        // 1. Key chatter & accidental double letters
        ("приветт", 160, "привет", "manual_double_end"),
        ("приветт", 65, "привет", "chatter_double_end"),
        ("прривет", 55, "привет", "chatter_double_start"),
        ("прриветт", 55, "привет", "chatter_multi_double"),
        ("приветтт", 45, "привет", "chatter_triple_bounce"),
        ("сделатть", 160, "сделать", "manual_double_mid"),
        ("потомму", 160, "потому", "manual_double_mid"),
        ("ххорошо", 160, "хорошо", "manual_double_start"),
        ("Приветт", 160, "Привет", "titlecase_double"),
        ("ПРИВЕТТ", 55, "ПРИВЕТ", "caps_chatter_fix"),
        ("спасиибо", 60, "спасибо", "chatter_vowel_double"),
        ("бууду", 55, "буду", "chatter_vowel_double"),
        ("программуу", 60, "программу", "ru_chatter_end_vowel"),
        ("работатьь", 55, "работать", "ru_chatter_softsign"),
        ("скажжи", 60, "скажи", "ru_chatter_mid"),
        ("ппочему", 55, "почему", "ru_chatter_start"),
        ("пппочему", 45, "почему", "ru_chatter_triple_start"),
        ("сделаюю", 160, "сделаю", "ru_manual_double_end"),
        ("щасс", 160, "щас", "ru_short_double"),
        ("корочче", 160, "короче", "ru_double_mid"),
        ("программированние", 60, "программирование", "ru_long_chatter"),
        ("helloo", 60, "hello", "en_chatter_double"),
        ("thhis", 60, "this", "en_chatter_double"),
        ("goingg", 160, "going", "en_manual_double"),
        ("addresss", 55, "address", "en_chatter_triple_end"),
        ("possiblle", 60, "possible", "en_chatter_mid"),
        // 2. Intentional double letters (MUST KEEP even fast!)
        ("оттуда", 70, "оттуда", "ru_intent_double_fast"),
        ("класс", 70, "класс", "ru_intent_double_fast"),
        ("КЛАСС", 70, "КЛАСС", "caps_intent_double_keep"),
        ("группа", 70, "группа", "ru_intent_double_fast"),
        ("эффект", 70, "эффект", "ru_intent_double_fast"),
        ("аттестат", 70, "аттестат", "ru_intent_double_fast"),
        ("ванна", 70, "ванна", "ru_intent_double_fast"),
        ("масса", 70, "масса", "ru_intent_double_fast"),
        ("русский", 70, "русский", "ru_intent_double_fast"),
        ("длинный", 70, "длинный", "ru_intent_double_fast"),
        ("осенний", 70, "осенний", "ru_intent_double_fast"),
        ("ранний", 70, "ранний", "ru_intent_double_fast"),
        ("комиссия", 70, "комиссия", "ru_intent_double_fast"),
        ("программа", 70, "программа", "ru_intent_double_fast"),
        ("миллион", 70, "миллион", "ru_intent_double_fast"),
        ("аккаунт", 70, "аккаунт", "ru_intent_double_fast"),
        ("процесс", 70, "процесс", "ru_intent_double_fast"),
        ("оффлайн", 160, "оффлайн", "ru_loanword_offline"),
        ("оффтоп", 160, "оффтоп", "ru_loanword_offtop"),
        ("коллега", 70, "коллега", "ru_intent_double_fast"),
        ("теннис", 70, "теннис", "ru_intent_double_fast"),
        ("тонна", 70, "тонна", "ru_intent_double_fast"),
        ("сумма", 70, "сумма", "ru_intent_double_fast"),
        ("шоссе", 70, "шоссе", "ru_intent_double_fast"),
        ("касса", 70, "касса", "ru_intent_double_fast"),
        ("трасса", 70, "трасса", "ru_intent_double_fast"),
        ("пресс", 70, "пресс", "ru_intent_double_fast"),
        ("босс", 70, "босс", "ru_intent_double_fast"),
        ("ссора", 70, "ссора", "ru_intent_double_fast"),
        ("вожжи", 70, "вожжи", "ru_intent_double_fast"),
        ("дрожжи", 70, "дрожжи", "ru_intent_double_fast"),
        ("поддерживаю", 70, "поддерживаю", "ru_intent_double_fast"),
        ("отточить", 70, "отточить", "ru_intent_double_fast"),
        ("бессмысленно", 70, "бессмысленно", "ru_intent_double_fast"),
        ("искусство", 70, "искусство", "ru_intent_double_fast"),
        ("расстаться", 70, "расстаться", "ru_intent_double_fast"),
        ("грамм", 70, "грамм", "ru_intent_double_fast"),
        ("hello", 70, "hello", "en_intent_double_fast"),
        ("letter", 70, "letter", "en_intent_double_fast"),
        ("success", 70, "success", "en_intent_double_fast"),
        ("address", 70, "address", "en_intent_double_fast"),
        ("committee", 70, "committee", "en_intent_double_fast"),
        ("different", 70, "different", "en_intent_double_fast"),
        ("possible", 70, "possible", "en_intent_double_fast"),
        ("better", 70, "better", "en_intent_double_fast"),
        ("running", 70, "running", "en_intent_double_fast"),
        ("stopping", 70, "stopping", "en_intent_double_fast"),
        // 3. Expressive elongations (normal AND fast human rhythm => KEEP!)
        ("даааа", 140, "даааа", "elongation_keep"),
        ("привееет", 140, "привееет", "elongation_keep"),
        ("блииин", 140, "блииин", "elongation_keep"),
        ("еблааан", 90, "еблааан", "elongation_fast_keep"),
        ("даааа", 90, "даааа", "elongation_fast_keep"),
        ("привееет", 90, "привееет", "elongation_fast_keep"),
        ("сукааа", 90, "сукааа", "elongation_fast_keep"),
        ("лооол", 90, "лооол", "elongation_fast_keep"),
        // 3b. Laughter / rapid alternating key-mash (MUST KEEP!)
        ("ахахаха", 55, "ахахаха", "laugh_keep"),
        ("ахахах", 55, "ахахах", "laugh_keep"),
        ("ахахха", 55, "ахахха", "laugh_keep"),
        ("ахпхпх", 55, "ахпхпх", "laugh_keep"),
        ("ахваыхах", 55, "ахваыхах", "laugh_keep"),
        ("ываываыв", 55, "ываываыв", "laugh_keep"),
        ("хдхдхд", 55, "хдхдхд", "laugh_keep"),
        ("hahaha", 55, "hahaha", "laugh_en_keep"),
        ("lololo", 55, "lololo", "laugh_en_lol_keep"),
        // 3c. Profanity / slang 1-edit typos & valid slang/inflection preservation
        ("заебался", 160, "заебался", "slang_zaebalsya_keep"),
        ("заебала", 160, "заебала", "slang_zaebala_keep"),
        ("заебали", 160, "заебали", "slang_zaebali_keep"),
        ("ахуительно", 160, "ахуительно", "slang_ahuitelno_keep"),
        ("афигенно", 160, "афигенно", "slang_afigenno_keep"),
        ("еблан", 160, "еблан", "slang_eblan_keep"),
        ("заабался", 160, "заебался", "slang_zaebalsya_a"),
        ("заебалса", 160, "заебался", "slang_zaebalsya_end_a"),
        ("зоебался", 160, "заебался", "slang_zaebalsya_o"),
        ("заибался", 160, "заебался", "slang_zaebalsya_i"),
        ("заебвлся", 160, "заебался", "slang_zaebalsya_adj"),
        ("заеблся", 160, "заебался", "slang_zaebalsya_miss_a"),
        ("опробывать", 160, "опробовать", "ru_oprobovat"),
        // 3d. 2-letter soft/hard-sign starts, 6-char dead-word inserts, and edge guards
        ("ьы", 160, "ты", "ru_2letter_soft_ty"),
        ("ьо", 160, "то", "ru_2letter_soft_to"),
        ("хз", 160, "хз", "ru_2letter_hz_keep"),
        ("пж", 160, "пж", "ru_2letter_pj_keep"),
        ("ок", 160, "ок", "ru_2letter_ok_keep"),
        ("мб", 160, "мб", "ru_2letter_mb_keep"),
        ("ща", 160, "ща", "ru_2letter_scha_keep"),
        ("чз", 160, "чз", "ru_2letter_chz_keep"),
        ("шо", 160, "шо", "ru_2letter_sho_keep"),
        ("пиорас", 160, "пидорас", "slang_pidoras_miss_d"),
        ("пдорас", 160, "пидорас", "slang_pidoras_miss_i"),
        ("пидаас", 160, "пидарас", "slang_pidaras_miss_r"),
        ("пидорас", 160, "пидорас", "slang_pidoras_keep"),
        ("пидарас", 160, "пидарас", "slang_pidaras_keep"),
        ("абалдеть", 160, "абалдеть", "edge_fp_abaldet_keep"),
        ("нормас", 160, "нормас", "edge_fp_normas_keep"),
        ("челик", 160, "челик", "edge_fp_chelik_keep"),
        // 2-letter acronyms & dev/gaming slang inflections (must NOT falsely rewrite!)
        ("тг", 160, "тг", "fp_2letter_tg_keep"),
        ("дм", 160, "дм", "fp_2letter_dm_keep"),
        ("зп", 160, "зп", "fp_2letter_zp_keep"),
        ("тз", 160, "тз", "fp_2letter_tz_keep"),
        ("ыы", 160, "ыы", "fp_2letter_yy_keep"),
        ("gl", 160, "gl", "fp_2letter_gl_keep"),
        ("ux", 160, "ux", "fp_2letter_ux_keep"),
        ("js", 160, "js", "fp_2letter_js_keep"),
        ("hd", 160, "hd", "fp_2letter_hd_keep"),
        ("багов", 160, "багов", "fp_slang_bagov_keep"),
        ("багом", 160, "багом", "fp_slang_bagom_keep"),
        ("багах", 160, "багах", "fp_slang_bagah_keep"),
        ("краша", 160, "краша", "fp_slang_krasha_keep"),
        ("видос", 160, "видос", "fp_slang_vidos_keep"),
        ("скила", 160, "скила", "fp_slang_skila_keep"),
        ("скилы", 160, "скилы", "fp_slang_skily_keep"),
        ("дропа", 160, "дропа", "fp_slang_dropa_keep"),
        ("форка", 160, "форка", "fp_slang_forka_keep"),
        ("форки", 160, "форки", "fp_slang_forki_keep"),
        ("треи", 160, "треи", "fp_slang_trei_keep"),
        ("винде", 160, "винде", "fp_slang_vinde_keep"),
        ("вебка", 160, "вебка", "fp_slang_vebka_keep"),
        ("аватарка", 160, "аватарка", "fp_slang_avatarka_keep"),
        ("аватарку", 160, "аватарку", "fp_slang_avatarku_keep"),
        ("залутал", 160, "залутал", "fp_slang_zalutal_keep"),
        ("кикнуть", 160, "кикнуть", "fp_slang_kiknut_keep"),
        ("саппорт", 160, "саппорт", "fp_slang_support_keep"),
        ("билда", 160, "билда", "fp_slang_bilda_keep"),
        ("тикет", 160, "тикет", "fp_slang_tiket_keep"),
        // Rare-candidate double-collapse guards (`-ее` case endings vs rare stems)
        ("трее", 80, "трее", "rare_collapse_tree_80_keep"),
        ("трее", 60, "трее", "rare_collapse_tree_60_keep"),
        ("трее", 30, "тре", "rare_collapse_tree_30_bounce"),
        ("ттрее", 60, "трее", "multi_collapse_ttree_keep_ee"),
        ("дисплее", 65, "дисплее", "rare_collapse_displee_keep"),
        ("музее", 65, "музее", "rare_collapse_muzee_keep"),
        ("спрее", 65, "спрее", "rare_collapse_spree_keep"),
        ("идее", 65, "идее", "rare_collapse_idee_keep"),
        // 4. Transpositions, missing/extra, adjacent-key, missing doubles
        ("пирвет", 160, "привет", "ru_transpose"),
        ("првиет", 160, "привет", "ru_transpose"),
        ("потоум", 160, "потому", "ru_transpose"),
        ("пртвет", 160, "привет", "ru_adjacent_sub"),
        ("приыет", 160, "привет", "ru_adjacent_sub"),
        ("ппивет", 160, "привет", "ru_adjacent_sub"),
        ("привеи", 160, "привет", "ru_adjacent_sub"),
        ("хлрошо", 160, "хорошо", "ru_adjacent_sub"),
        ("првет", 160, "привет", "ru_insert"),
        ("нормално", 160, "нормально", "ru_insert"),
        ("привкет", 160, "привет", "ru_delete"),
        ("отуда", 160, "оттуда", "ru_missing_double"),
        ("група", 160, "группа", "ru_missing_double"),
        ("эфект", 160, "эффект", "ru_missing_double"),
        ("атестат", 160, "аттестат", "ru_missing_double"),
        ("teh", 160, "the", "en_short_common_transpose"),
        ("becuase", 160, "because", "en_transpose"),
        // 5. Phonetic / vowel typos
        ("превет", 160, "привет", "ru_phonetic_e_i"),
        ("спасиба", 160, "спасибо", "ru_phonetic_a_o"),
        ("пажалуйста", 160, "пожалуйста", "ru_phonetic_a_o"),
        ("канечно", 160, "конечно", "ru_phonetic_a_o"),
        ("понемаю", 160, "понимаю", "ru_phonetic_e_i"),
        ("ошыбка", 160, "ошибка", "ru_phonetic_y_i"),
        ("помошник", 160, "помощник", "ru_phonetic_sh_sch"),
        ("харашо", 160, "хорошо", "ru_vowel2"),
        ("малако", 160, "молоко", "ru_vowel2"),
        ("карова", 160, "корова", "ru_vowel2"),
        // 6. Modern slang, profanity, dev terms
        ("вайб", 160, "вайб", "v1_fp_vaib"),
        ("спс", 160, "спс", "v1_fp_sps"),
        ("кста", 160, "кста", "v1_fp_ksta"),
        ("чот", 160, "чот", "v1_fp_chot"),
        ("акк", 160, "акк", "v1_fp_akk"),
        ("прод", 160, "прод", "v1_fp_prod"),
        ("нехуй", 160, "нехуй", "v1_fp_nehuy"),
        ("фикшу", 160, "фикшу", "v1_fp_fikshu"),
        ("ротации", 160, "ротации", "v1_fp_rotacii"),
        ("ахуенно", 160, "ахуенно", "slang_keep"),
        ("пиздато", 160, "пиздато", "slang_keep"),
        ("похуй", 160, "похуй", "slang_keep"),
        ("заебись", 160, "заебись", "slang_keep"),
        ("хуйня", 160, "хуйня", "slang_keep"),
        ("кринж", 160, "кринж", "slang_keep"),
        ("норм", 160, "норм", "slang_keep"),
        ("компилит", 160, "компилит", "dev_keep"),
        ("дебажить", 160, "дебажить", "dev_keep"),
        ("забилдил", 160, "забилдил", "dev_keep"),
        ("отрефакторить", 160, "отрефакторить", "dev_keep"),
        ("запушил", 160, "запушил", "dev_keep"),
        ("смержил", 160, "смержил", "dev_keep"),
        ("миксин", 160, "миксин", "dev_keep"),
        ("десинк", 160, "десинк", "dev_keep"),
        ("сетбек", 160, "сетбек", "dev_keep"),
        ("киллаура", 160, "киллаура", "dev_keep"),
        ("коллбэк", 160, "коллбэк", "dev_double_keep"),
        ("роллбек", 160, "роллбек", "dev_double_keep"),
        ("фуллстек", 160, "фуллстек", "dev_double_keep"),
        ("фаерволл", 160, "фаерволл", "dev_double_keep"),
        ("дедлайн", 160, "дедлайн", "dev_keep"),
        ("батлпасс", 160, "батлпасс", "dev_double_keep"),
        ("нравится", 160, "нравится", "tsya_keep"),
        ("нравиться", 160, "нравиться", "tsya_inf_keep"),
        ("refactoring", 160, "refactoring", "en_dev_keep"),
        ("middleware", 160, "middleware", "en_dev_keep"),
        ("deserialize", 160, "deserialize", "en_dev_keep"),
        ("eternix", 160, "eternix", "en_brand_keep"),
        // 7. Guards & 'ё'
        ("heloо", 55, "heloо", "mixed_script_guard"),
        ("user_name", 160, "user_name", "code_token_keep"),
        ("HTTP", 160, "HTTP", "acronym_keep"),
        ("TODO", 160, "TODO", "acronym_keep"),
        ("myFunc", 160, "myFunc", "camelcase_keep"),
        ("v123", 160, "v123", "digits_keep"),
        ("config.ini", 160, "config.ini", "filename_keep"),
        ("https://x", 160, "https://x", "url_keep"),
        ("ещё", 160, "ещё", "yo_keep"),
        ("всё", 160, "всё", "yo_keep"),
    ];

    let mut pass = 0usize;
    let mut fail = 0usize;
    for &(input, gap, expected, label) in cases {
        let gaps = make_gaps(input, gap);
        let (res, _) = smart_t9::smart_ctx::analyze_word_ctx(
            input,
            &gaps,
            smart_t9::smart_ctx::NormContext::empty(),
            &cfg,
            &model,
            &user,
            &timing,
        );
        let got = res
            .correction
            .as_ref()
            .map(|c| c.fixed.as_str())
            .unwrap_or(input);
        if got == expected {
            pass += 1;
        } else {
            fail += 1;
            println!(
                "FAIL [{label}] '{input}' (gap={gap}ms) -> got='{got}' expected='{expected}' | uni={} morph={} score={:.2} skip={:?} corr={:?}",
                res.typed_has_uni,
                res.typed_is_morph,
                res.typed_score,
                res.skipped_reason,
                res.correction.as_ref().map(|c| (c.kind, c.posterior_gain, c.best_score, c.timing_bonus))
            );
        }
    }

    // Stateful and hardware timing checks

    // A. Split UserProfile isolation: pushing 20,000 normal words must NEVER evict undo_protect!
    let mut up = UserProfile::new();
    let protected: Vec<char> = "приветт".chars().collect();
    up.record_undo_protect(&protected);
    for idx in 0..20_000u32 {
        let w: Vec<char> = format!("slangword{}", idx).chars().collect();
        up.record_unknown_accept(&w);
    }
    assert!(up.is_undo_protected(&protected), "undo_protect MUST survive 20k accept inserts");
    let after_u = analyze_word("приветт", &make_gaps("приветт", 160), &cfg, &model, &up, &timing);
    assert!(after_u.correction.is_none());

    // B. Healthy switch over 1 month (2 stray 42ms taps among 500 normal taps) MUST NOT raise threshold!
    let kt_healthy = KeyTimingTracker::new(26, 52);
    let mut t = 1_000u32;
    for i in 0..500u32 {
        kt_healthy.on_keydown(b'E', t, true);
        kt_healthy.on_keyup(b'E', t + 50);
        t = t.wrapping_add(50);
        let gap = if i == 10 || i == 300 { 42 } else { 140 };
        t = t.wrapping_add(gap);
    }
    kt_healthy.on_keydown(b'E', t, true);
    kt_healthy.on_keyup(b'E', t + 50);
    assert!(!kt_healthy.on_keydown(b'E', t + 50 + 38, true).block, "healthy key E must NOT adapt up from 2 stray taps");

    // C. kb.time u32::MAX wraparound test (49.7 day overflow: MAX-5 -> MAX -> 0 -> 10 == 16ms)
    let kt_wrap = KeyTimingTracker::new(26, 52);
    kt_wrap.on_keydown(b'K', u32::MAX - 20, true);
    kt_wrap.on_keyup(b'K', u32::MAX - 5);
    let wrapped_bounce = kt_wrap.on_keydown(b'K', 10, true);
    assert!(wrapped_bounce.block && wrapped_bounce.gap_ms == Some(16), "wraparound bounce failed: {:?}", wrapped_bounce);

    // D. Dying switch bimodal adaptation + false-block backoff + healthy key isolation + persistence roundtrip
    let kt = KeyTimingTracker::new(26, 52);
    let d0 = kt.on_keydown(b'T', 100, true);
    assert!(!d0.block && !d0.is_repeat);
    let dr = kt.on_keydown(b'T', 105, true);
    assert!(!dr.block && dr.is_repeat);
    kt.on_keyup(b'T', 180);
    assert!(kt.on_keydown(b'T', 194, true).block);
    kt.on_keyup(b'T', 200);

    let mut ts = 500u32;
    for _ in 0..6 {
        kt.on_keydown(b'T', ts, true);
        kt.on_keyup(b'T', ts + 50);
        kt.on_keydown(b'O', ts + 90, true);
        kt.on_keyup(b'O', ts + 140);
        let tp = ts + 180;
        kt.on_keydown(b'T', tp, true);
        kt.on_keyup(b'T', tp + 50);
        let bt = tp + 50 + 36;
        let _ = kt.on_keydown(b'T', bt, true);
        kt.on_keyup(b'T', bt + 10);
        ts = bt + 300;
    }
    kt.on_keydown(b'T', ts, true);
    kt.on_keyup(b'T', ts + 50);
    let check_bt = ts + 50 + 36;
    assert!(kt.on_keydown(b'T', check_bt, true).block, "dying switch T must adapt up to block 36ms");
    kt.on_keyup(b'T', check_bt + 10);

    let before_ms = kt.key_snapshot_sorted().into_iter().find(|k| k.vk == b'T').unwrap().block_ms;
    kt.on_keydown(b'T', check_bt + 220, true);
    kt.on_keyup(b'T', check_bt + 270);
    let after_ms = kt.key_snapshot_sorted().into_iter().find(|k| k.vk == b'T').unwrap().block_ms;
    assert!(after_ms < before_ms, "backoff must lower threshold ({before_ms} -> {after_ms})");

    // Persistence roundtrip check (temp file in %TEMP%)
    let tmp_keys = env::temp_dir().join("smart_t9_test_keys.bin");
    let snap = kt.snapshot_bytes().expect("dirty key state should snapshot");
    smart_t9::adaptive::write_bytes_atomic(&tmp_keys, &snap).unwrap();
    let kt_reloaded = KeyTimingTracker::new(26, 52);
    kt_reloaded.load_state(&tmp_keys);
    let _ = std::fs::remove_file(&tmp_keys);
    let reloaded_ms = kt_reloaded.key_snapshot_sorted().into_iter().find(|k| k.vk == b'T').unwrap().block_ms;
    assert_eq!(reloaded_ms, after_ms, "reloaded threshold must match saved");

    // E. Alternating laughter/mash bursts (`ахахаха`, `а-ха-ха-ха`) & non-blockable keys (Space/Enter)
    //    MUST NOT block and MUST NOT poison per-key thresholds.
    let kt_laugh = KeyTimingTracker::new(26, 52);
    let mut tl = 1_000u32;
    let vk_a = 0x46u8;
    let vk_h = 0xDBu8;
    let vk_dash = 0xBDu8;
    for _ in 0..20 {
        assert!(!kt_laugh.on_keydown(vk_a, tl, true).block, "alternating А in ахахаха must not block");
        kt_laugh.on_keyup(vk_a, tl + 15);
        tl += 20;
        assert!(!kt_laugh.on_keydown(vk_h, tl, true).block, "alternating Х in ахахаха must not block");
        kt_laugh.on_keyup(vk_h, tl + 15);
        tl += 20;
    }
    for _ in 0..20 {
        assert!(!kt_laugh.on_keydown(vk_a, tl, true).block, "alternating А in а-ха-ха must not block");
        kt_laugh.on_keyup(vk_a, tl + 12);
        tl += 16;
        assert!(!kt_laugh.on_keydown(vk_dash, tl, true).block, "dash in а-ха-ха must not block");
        kt_laugh.on_keyup(vk_dash, tl + 12);
        tl += 16;
        assert!(!kt_laugh.on_keydown(vk_h, tl, true).block, "alternating Х in а-ха-ха must not block");
        kt_laugh.on_keyup(vk_h, tl + 12);
        tl += 16;
    }
    for _ in 0..20 {
        assert!(!kt_laugh.on_keydown(0x20, tl, false).block, "space allow_block=false must never block");
        kt_laugh.on_keyup(0x20, tl + 20);
        tl += 35;
        assert!(!kt_laugh.on_keydown(0x0D, tl, false).block, "enter allow_block=false must never block");
        kt_laugh.on_keyup(0x0D, tl + 20);
        tl += 35;
    }
    assert!(
        kt_laugh.key_snapshot_sorted().is_empty(),
        "alternating laughter and unblocked keys must NOT poison thresholds: {:?}",
        kt_laugh.key_snapshot_sorted().into_iter().map(|k| (k.vk, k.block_ms, k.short_bounces)).collect::<Vec<_>>()
    );

    // F. Updater semver + fail-closed asset digest + FIPS 180-4 SHA-256 + Game-Chat Gate + rare-key heal
    assert!(smart_t9::updater::is_newer_version("v0.4.1", "0.4.0"));
    assert!(smart_t9::updater::is_newer_version("0.10.0", "0.3.9"));
    assert!(!smart_t9::updater::is_newer_version("v0.4.1", "0.4.1"));
    assert!(!smart_t9::updater::is_newer_version("v0.2.9", "0.4.0"));
    assert_eq!(
        smart_t9::updater::sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let sample_digest = "4dda87e1a3ba681e1389f09a452c78999646063e5217866d1bc7b4d369b052da";
    let json_with_digest = format!(
        r#"{{"tag_name":"v9.9.9","body":"notes","assets":[{{"name":"smart-t9.exe","digest":"sha256:{sample_digest}","browser_download_url":"https://github.com/AresW-dev/smart-t9/releases/download/v9.9.9/smart-t9.exe"}}]}}"#
    );
    let parsed_ok = smart_t9::updater::parse_release_json(&json_with_digest, "0.4.1")
        .expect("asset digest must parse")
        .expect("newer version expected");
    assert_eq!(parsed_ok.expected_sha256, sample_digest);

    let json_no_hash = r#"{"tag_name":"v9.9.9","body":"no hash here","assets":[{"name":"smart-t9.exe","browser_download_url":"https://github.com/AresW-dev/smart-t9/releases/download/v9.9.9/smart-t9.exe"}]}"#;
    assert!(smart_t9::updater::parse_release_json(json_no_hash, "0.4.1").is_err(), "updater MUST fail-closed without SHA-256");

    let json_bad_host = format!(
        r#"{{"tag_name":"v9.9.9","body":"","assets":[{{"name":"smart-t9.exe","digest":"sha256:{sample_digest}","browser_download_url":"https://evil.example/smart-t9.exe"}}]}}"#
    );
    assert!(smart_t9::updater::parse_release_json(&json_bad_host, "0.4.1").is_err(), "updater MUST reject non-GitHub hosts");

    // Ensure digest is bound strictly to the smart-t9.exe asset object (not sibling asset or body).
    let json_wrong_asset_digest = format!(
        r#"{{"tag_name":"v9.9.9","body":"digest: \"{sample_digest}\" \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0430","assets":[{{"name":"smart-t9.exe","digest":null,"browser_download_url":"https:\/\/github.com\/AresW-dev\/smart-t9\/releases\/download\/v9.9.9\/smart-t9.exe"}},{{"name":"other.bin","digest":"sha256:{sample_digest}","browser_download_url":"https://github.com/AresW-dev/smart-t9/releases/download/v9.9.9/other.bin"}}]}}"#
    );
    assert!(
        smart_t9::updater::parse_release_json(&json_wrong_asset_digest, "0.4.1").is_err(),
        "updater MUST NOT borrow digest from another asset or body"
    );
    assert!(smart_t9::updater::resolve_redirect_url("github.com", "https://release-assets.githubusercontent.com/file", false).is_ok());
    assert!(smart_t9::updater::resolve_redirect_url("github.com", "http://release-assets.githubusercontent.com/file", false).is_err());
    assert!(smart_t9::updater::resolve_redirect_url("github.com", "https://evil.example/file", false).is_err());
    let mut cfg_nan = Config::default();
    cfg_nan.apply_ini("min_gain_collapse = NaN\nunigram_weight = inf\n");
    assert!(cfg_nan.min_gain_collapse.is_finite() && cfg_nan.unigram_weight.is_finite());

    // Rare-key periodic heal check (using kt_reloaded where key 'T' has raised threshold > 26ms).
    let pre_heal = kt_reloaded.key_snapshot_sorted().into_iter().find(|k| k.vk == b'T').unwrap().block_ms;
    for _ in 0..8 {
        kt_reloaded.periodic_heal_rare_keys();
    }
    let post_heal = kt_reloaded.key_snapshot_sorted().into_iter().find(|k| k.vk == b'T').unwrap().block_ms;
    assert!(post_heal < pre_heal, "stale raised key must heal down ({pre_heal} -> {post_heal})");

    assert!(!win_hook::game_chat_allows(false, false, false, false, 80, 15.0)); // hidden cursor = 3D camera
    assert!(!win_hook::game_chat_allows(true, true, true, false, 80, 15.0));   // locked clip = 3D camera
    assert!(!win_hook::game_chat_allows(true, false, false, true, 80, 15.0));  // W+A overlap
    assert!(!win_hook::game_chat_allows(true, false, false, false, 300, 15.0)); // held movement key
    assert!(!win_hook::game_chat_allows(true, false, false, false, 90, 4.5));  // weak gain without I-beam
    assert!(win_hook::game_chat_allows(true, false, false, false, 90, 8.0));   // clean chat tap + visible cursor
    assert!(win_hook::game_chat_allows(true, false, true, false, 280, 4.5));   // I-beam cursor over chat box

    // G. Optional layout auto-fix (`ghbdtn -> привет`, `руддщ -> hello`), OFF by default.
    assert!(!cfg.autofix_layout, "autofix_layout MUST default to false");
    assert!(analyze_word("ghbdtn", &make_gaps("ghbdtn", 160), &cfg, &model, &user, &timing).correction.is_none());

    let mut cfg_lay = cfg.clone();
    cfg_lay.autofix_layout = true;
    let layout_cases: &[(&str, &str)] = &[
        ("ghbdtn", "привет"),
        ("Ghbdtn", "Привет"),
        ("GHBDTN", "ПРИВЕТ"),
        ("ghbdtn,", "привет,"),
        ("[jhjij", "хорошо"),
        ("{jhjij", "Хорошо"),
        ("'nj", "это"),
        ("\"nj", "Это"),
        (",kz", "бля"),
        ("<kz", "Бля"),
        (",kznm", "блять"),
        (",kzlm", "блядь"),
        ("t,fk", "ебал"),
        ("t,kfy", "еблан"),
        ("pft,fkcz", "заебался"),
        // Unseen compounds / profanity / slang caught purely via char-LM phonotactics (zero hardcoded words)
        ("gbplfkbp", "пиздализ"),
        ("gbplfnj", "пиздато"),
        ("gbplfnsq", "пиздатый"),
        ("gbplf,jk", "пиздабол"),
        ("pft,fkb", "заебали"),
        ("pft,fkf", "заебала"),
        ("pft,fkbcm", "заебались"),
        ("pft,tim", "заебешь"),
        ("f[etyyj", "ахуенно"),
        ("f[ebntkmyj", "ахуительно"),
        ("f[etnm", "ахуеть"),
        ("dst,sdf.cm", "выебываюсь"),
        ("gjl]t,yek", "подъебнул"),
        ("hfp]t,fk", "разъебал"),
        ("ljk,ft,", "долбаеб"),
        ("t,kfybot", "ебланище"),
        ("[etdsq", "хуевый"),
        ("yft,fkjdj", "наебалово"),
        // Unseen EN tech/brand words typed on RU layout via char-LM phonotactics
        ("уеуктшч", "eternix"),
        ("куафсещк", "refactor"),
        ("вуигп", "debug"),
        ("ыукву", "serde"),
        ("ьфддщс", "malloc"),
        ("сщташп", "config"),
        // Extra code / translit / hex traps (MUST KEEP!)
        ("println", "println"),
        ("hashmap", "hashmap"),
        ("vecdeque", "vecdeque"),
        ("winhttp", "winhttp"),
        ("dwmapi", "dwmapi"),
        ("constexpr", "constexpr"),
        ("nullptr", "nullptr"),
        ("deadbeef", "deadbeef"),
        ("wasdwasd", "wasdwasd"),
        ("foo,bar", "foo,bar"),
        ("key,val", "key,val"),
        ("src,dst", "src,dst"),
        ("cmd.exe", "cmd.exe"),
        ("main.rs", "main.rs"),
        ("hello,world", "hello,world"),
        ("privet", "privet"),
        ("spasibo", "spasibo"),
        ("horosho", "horosho"),
        ("pizdec", "pizdec"),
        ("chelik", "chelik"),
        ("you're", "you're"),
        ("we'll", "we'll"),
        ("they've", "they've"),
        ("[eq", "хуй"),
        ("gj[eq", "похуй"),
        ("yf[eq", "нахуй"),
        ("gbpltw", "пиздец"),
        (",eltn", "будет"),
        (",skj", "было"),
        (",snm", "быть"),
        (",jkmit", "больше"),
        ("nt,z", "тебя"),
        ("ct,z", "себя"),
        ("cgfcb,j", "спасибо"),
        ("hf,jnf", "работа"),
        ("vj;yj", "можно"),
        ("ye;yj", "нужно"),
        ("nj;t", "тоже"),
        ("lf;t", "даже"),
        ("vj;tn", "может"),
        (";bpym", "жизнь"),
        (";tyf", "жена"),
        ("pyf.", "знаю"),
        ("k.,k.", "люблю"),
        ("k.lb", "люди"),
        ("c.lf", "сюда"),
        ("rfr", "как"),
        ("ltkf", "дела"),
        ("gjxtve", "почему"),
        ("xnj", "что"),
        ("fuf", "ага"),
        ("ljv", "дом"),
        ("vjq", "мой"),
        ("rnj", "кто"),
        ("ytn", "нет"),
        ("vjcrdf", "москва"),
        ("gfhjkm", "пароль"),
        ("gthtl", "перед"),
        ("руддщ", "hello"),
        ("Руддщ", "Hello"),
        ("цщкдв", "world"),
        ("еуые", "test"),
        ("гзвфеу", "update"),
        ("ыгзук", "super"),
        ("зкщоусе", "project"),
        // Trailing punctuation preserved on regular fixes & real EN words kept untouched
        ("helloo,", "hello,"),
        ("becuase.", "because."),
        ("\"helloo\"", "\"hello\""),
        ("it.", "it."),
        ("he,", "he,"),
        ("dc.", "dc."),
        ("re,", "re,"),
        // RU -> EN layout swap with mapped punctuation (`don't`, `hello,`, `test.`)
        ("вщтэе", "don't"),
        ("руддщб", "hello,"),
        ("еуыею", "test."),
        // MUST KEEP (real words, slang, dev acronyms, contractions, filenames, code)
        ("hello", "hello"),
        ("hello,", "hello,"),
        ("world.", "world."),
        ("config.ini", "config.ini"),
        ("foo.bar", "foo.bar"),
        ("foo[bar]", "foo[bar]"),
        ("std::vec", "std::vec"),
        ("a,b", "a,b"),
        ("x,y", "x,y"),
        ("i,j", "i,j"),
        ("i.e", "i.e"),
        ("e.g", "e.g"),
        ("rust", "rust"),
        ("github", "github"),
        ("commit", "commit"),
        ("config", "config"),
        ("git", "git"),
        ("vim", "vim"),
        ("npm", "npm"),
        ("exe", "exe"),
        ("dll", "dll"),
        ("png", "png"),
        ("api", "api"),
        ("sdk", "sdk"),
        ("fps", "fps"),
        ("idk", "idk"),
        ("btw", "btw"),
        ("tbh", "tbh"),
        ("brb", "brb"),
        ("afk", "afk"),
        ("cpu", "cpu"),
        ("gpu", "gpu"),
        ("ram", "ram"),
        ("rgb", "rgb"),
        ("json", "json"),
        ("yaml", "yaml"),
        ("html", "html"),
        ("rgba", "rgba"),
        ("http", "http"),
        ("grpc", "grpc"),
        ("wasm", "wasm"),
        ("toml", "toml"),
        ("don't", "don't"),
        ("it's", "it's"),
        ("can't", "can't"),
        ("i'm", "i'm"),
        ("привет", "привет"),
        ("как", "как"),
        ("дела", "дела"),
        ("вайб", "вайб"),
    ];
    let mut lay_fail = 0usize;
    for &(inp, exp) in layout_cases {
        let (r, _) = smart_t9::smart_ctx::analyze_word_ctx(
            inp,
            &make_gaps(inp, 160),
            smart_t9::smart_ctx::NormContext::empty(),
            &cfg_lay,
            &model,
            &user,
            &timing,
        );
        let got = r.correction.as_ref().map(|c| c.fixed.as_str()).unwrap_or(inp);
        if got != exp {
            lay_fail += 1;
            println!("FAIL [layout] '{inp}' -> got='{got}' expected='{exp}' (score={:.2}, skip={:?})", r.typed_score, r.skipped_reason);
        }
    }

    // Personal self-learned slang (`user_state.bin`) picked up automatically by layout swap.
    let mut user_learned = UserProfile::new();
    let custom_word: Vec<char> = "кекв".chars().collect();
    user_learned.record_unknown_accept(&custom_word);
    let r_learned = analyze_word("rtrd", &make_gaps("rtrd", 160), &cfg_lay, &model, &user_learned, &timing);
    assert_eq!(
        r_learned.correction.as_ref().map(|c| c.fixed.as_str()),
        Some("кекв"),
        "user-accepted word must be recovered via layout swap"
    );

    // Retroactive 1-2 char layout prefix mapping (`z t,fk` -> `я ебал`, `z yt pyf.` -> `я не знаю`).
    assert_eq!(map_preceding_short_for_layout("z", Script::Cyrillic, &model, &user).as_deref(), Some("я"));
    assert_eq!(map_preceding_short_for_layout("Z", Script::Cyrillic, &model, &user).as_deref(), Some("Я"));
    assert_eq!(map_preceding_short_for_layout("d", Script::Cyrillic, &model, &user).as_deref(), Some("в"));
    assert_eq!(map_preceding_short_for_layout("b", Script::Cyrillic, &model, &user).as_deref(), Some("и"));
    assert_eq!(map_preceding_short_for_layout("yt", Script::Cyrillic, &model, &user).as_deref(), Some("не"));
    assert_eq!(map_preceding_short_for_layout("lf", Script::Cyrillic, &model, &user).as_deref(), Some("да"));
    assert_eq!(map_preceding_short_for_layout("ns", Script::Cyrillic, &model, &user).as_deref(), Some("ты"));
    assert_eq!(map_preceding_short_for_layout("vs", Script::Cyrillic, &model, &user).as_deref(), Some("мы"));
    assert_eq!(map_preceding_short_for_layout("ok", Script::Cyrillic, &model, &user), None);
    assert_eq!(map_preceding_short_for_layout("no", Script::Cyrillic, &model, &user), None);
    assert_eq!(map_preceding_short_for_layout("i", Script::Cyrillic, &model, &user), None);
    assert_eq!(map_preceding_short_for_layout("ф", Script::Latin, &model, &user).as_deref(), Some("a"));
    assert_eq!(map_preceding_short_for_layout("ш", Script::Latin, &model, &user).as_deref(), Some("i"));
    assert_eq!(map_preceding_short_for_layout("тщ", Script::Latin, &model, &user).as_deref(), Some("no"));

    println!(
        "\nResult: {}/{} passed ({} failed) | layout={}/{} | load={:.1}ms | RAM={:.2} MB | undo-iso=OK | healthy-aging=OK | wrap=OK | laugh-guard=OK | chatter-adapt={}->{}ms | persist=OK | updater=OK | game-chat-gate=OK",
        pass,
        cases.len(),
        fail,
        layout_cases.len() - lay_fail,
        layout_cases.len(),
        load_ms,
        win_hook::current_working_set_mb(),
        before_ms,
        after_ms
    );
}

fn cmd_bench(args: &[String]) {
    let mp = find_model(args);
    let t0 = Instant::now();
    let (cfg, model, user, timing) = load_env(&mp);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let words = ["приветт", "оттуда", "пирвет", "превет", "спасиба", "харашо", "вайб", "ротации", "класс", "hello", "becuase", "првет"];
    let iters = 300;
    let tb = Instant::now();
    for _ in 0..iters {
        for &w in &words {
            let g = make_gaps(w, 65);
            let _ = std::hint::black_box(analyze_word(w, &g, &cfg, &model, &user, &timing));
        }
    }
    let total_calls = (iters * words.len()) as f64;
    let avg_us = tb.elapsed().as_secs_f64() * 1_000_000.0 / total_calls;
    println!(
        "Load: {:.1} ms | Avg analyze_word: {:.2} µs ({} calls) | Working Set RAM: {:.2} MB",
        load_ms,
        avg_us,
        total_calls as usize,
        win_hook::current_working_set_mb()
    );
}

fn cmd_run(args: &[String]) {
    let mp = find_model(args);
    let base = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if let Err(e) = win_hook::run_daemon(base, mp, true) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

#[derive(Debug)]
struct EvalRow {
    tag: String,
    kind: String,
    left: Vec<String>,
    typed: String,
    right: Vec<String>,
    expected: String,
    merge_prev: Option<String>,
    gap_ms: u32,
}

fn json_extract_str_array(line: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{key}\"");
    let Some(kpos) = line.find(&pat) else { return Vec::new() };
    let rest = line[kpos + pat.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':') else { return Vec::new() };
    let rest = rest.trim_start();
    let Some(rest) = rest.strip_prefix('[') else { return Vec::new() };
    let Some(end) = rest.find(']') else { return Vec::new() };
    let inner = &rest[..end];
    let mut out = Vec::new();
    let mut i = 0;
    let bytes = inner.as_bytes();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] != b'"' {
            i += 1;
        }
        if i >= bytes.len() { break; }
        i += 1;
        let mut s = String::new();
        while i < bytes.len() {
            let ch = inner[i..].chars().next().unwrap();
            if ch == '"' {
                i += 1;
                break;
            }
            s.push(ch);
            i += ch.len_utf8();
        }
        if !s.is_empty() {
            out.push(s);
        }
    }
    out
}

fn json_extract_str(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let kpos = line.find(&pat)? + pat.len();
    let rest = line[kpos..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let bytes = rest.as_bytes();
    let mut i = 0;
    let mut out = String::new();
    while i < bytes.len() {
        let ch = rest[i..].chars().next()?;
        if ch == '\\' {
            i += 1;
            let esc = rest[i..].chars().next()?;
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            i += esc.len_utf8();
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

fn json_extract_u32(line: &str, key: &str) -> Option<u32> {
    let pat = format!("\"{key}\"");
    let kpos = line.find(&pat)? + pat.len();
    let rest = line[kpos..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse::<u32>().ok()
}

fn load_eval_jsonl(path: &Path) -> Vec<EvalRow> {
    let Ok(f) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let reader = std::io::BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines().map_while(Result::ok) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(typed) = json_extract_str(line, "typed") else { continue };
        let Some(expected) = json_extract_str(line, "expected") else { continue };
        let kind = json_extract_str(line, "kind").unwrap_or_default();
        let tag = json_extract_str(line, "domain")
            .or_else(|| json_extract_str(line, "src"))
            .unwrap_or_default();
        let gap_ms = json_extract_u32(line, "gap_ms").unwrap_or(160);
        let left = json_extract_str_array(line, "left");
        let right = json_extract_str_array(line, "right");
        let merge_prev = json_extract_str(line, "merge_prev");
        out.push(EvalRow { tag, kind, left, typed, right, expected, merge_prev, gap_ms });
    }
    out
}

fn eval_private_ram_mb() -> (f64, f64) {
    #[cfg(target_os = "windows")]
    unsafe {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut pmc: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
        if GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut pmc as *mut _ as *mut PROCESS_MEMORY_COUNTERS,
            pmc.cb,
        ) != 0
        {
            return (
                pmc.WorkingSetSize as f64 / (1024.0 * 1024.0),
                pmc.PrivateUsage as f64 / (1024.0 * 1024.0),
            );
        }
    }
    (win_hook::current_working_set_mb(), 0.0)
}

fn norm_yo_str(s: &str) -> String {
    s.to_lowercase().replace('ё', "е")
}

fn cmd_eval(args: &[String]) {
    let mp = find_model(args);
    let mut suite = PathBuf::from("data/eval/suite");
    let mut dump_errors = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" => { suite = PathBuf::from(req_arg(args, i + 1, "--suite")); i += 2; }
            "--dump-errors" => { dump_errors = parse_arg(args, i + 1, "--dump-errors"); i += 2; }
            "--model" => { i += 2; }
            _ => { i += 1; }
        }
    }

    let t0 = Instant::now();
    let (cfg, model, user, timing) = load_env(&mp);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let model_mb = std::fs::metadata(&mp).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);

    let files = [
        "ruspellgold.jsonl",
        "ru_split_merge_hyphen.jsonl",
        "ru_chat_typo.jsonl",
        "ru_chat_clean.jsonl",
        "ru_slang_profanity.jsonl",
        "ru_lookback.jsonl",
        "en_chat_typo.jsonl",
        "en_chat_clean.jsonl",
    ];

    let mut fast_lat_ns: Vec<u64> = Vec::with_capacity(60_000);
    let mut nn_lat_ns: Vec<u64> = Vec::with_capacity(10_000);
    let mut lb_lat_ns: Vec<u64> = Vec::with_capacity(20_000);
    println!(
        "=== EVAL model={} ({:.2} MB) load={:.2}ms | v3={} bg={} nn={} ch={} lb={} ===",
        mp.display(), model_mb, load_ms, model.is_v3(), model.has_bigram(),
        model.has_neural(), model.chooser_view().is_some(), model.lookback_view().is_some()
    );

    for fname in files {
        let rows = load_eval_jsonl(&suite.join(fname));
        if rows.is_empty() {
            continue;
        }
        let use_lookback = fname == "ru_lookback.jsonl" || fname == "ruspellgold.jsonl" || fname == "ru_split_merge_hyphen.jsonl";
        let mut should_fix = 0usize;
        let mut did_fix_correct = 0usize;
        let mut did_fix_wrong_target = 0usize;
        let mut clean_total = 0usize;
        let mut clean_fp = 0usize;
        let mut by_kind: std::collections::BTreeMap<String, (usize, usize, usize)> = std::collections::BTreeMap::new();
        let mut by_tag: std::collections::BTreeMap<String, (usize, usize, usize, usize)> = std::collections::BTreeMap::new();
        let mut errs: Vec<String> = Vec::new();

        for r in &rows {
            let l_vecs: Vec<Vec<char>> = r.left.iter().map(|s| s.chars().map(normalize_char).collect()).collect();
            let r_vec: Option<Vec<char>> = r.right.first().map(|s| s.chars().map(normalize_char).collect());

            let (typed_display, got_string) = if let Some(ref mp_word) = r.merge_prev {
                // Merge lookback case: `left` ends with `mp_word`, `typed` is the right word
                let before_len = l_vecs.len().saturating_sub(1);
                let l_slices: Vec<&[char]> = l_vecs[..before_len].iter().map(|v| v.as_slice()).collect();
                let curr_vec: Vec<char> = r.typed.chars().map(normalize_char).collect();
                let ctx = smart_t9::smart_ctx::NormContext::from_left_slices(&l_slices, l_slices.len() < 12, Some(curr_vec.as_slice()), false);
                let tl = Instant::now();
                let lb_c = smart_t9::smart_ctx::analyze_lookback_ctx(mp_word, ctx, &cfg, &model, &user, &timing);
                lb_lat_ns.push(tl.elapsed().as_nanos() as u64);
                let orig_pair = format!("{mp_word} {}", r.typed);
                let got_s = match lb_c {
                    Some(c) if c.kind == smart_t9::engine::EditKind::Merge => c.fixed,
                    Some(c) => format!("{} {}", c.fixed, r.typed),
                    None => orig_pair.clone(),
                };
                (orig_pair, got_s)
            } else {
                let gaps = make_gaps(&r.typed, r.gap_ms);
                let l_slices: Vec<&[char]> = l_vecs.iter().map(|v| v.as_slice()).collect();
                let ctx = smart_t9::smart_ctx::NormContext::from_left_slices(&l_slices, l_slices.len() < 12, r_vec.as_deref(), r_vec.is_none());

                let ts = Instant::now();
                let (res, used_nn) = smart_t9::smart_ctx::analyze_word_ctx(&r.typed, &gaps, ctx, &cfg, &model, &user, &timing);
                let dt_ns = ts.elapsed().as_nanos() as u64;
                if used_nn {
                    nn_lat_ns.push(dt_ns);
                } else {
                    fast_lat_ns.push(dt_ns);
                }

                let mut got_opt = res.correction.as_ref().map(|c| c.fixed.clone());
                if got_opt.is_none() && use_lookback && model.lookback_view().is_some() {
                    let tl = Instant::now();
                    if let Some(lb_c) = smart_t9::smart_ctx::analyze_lookback_ctx(&r.typed, ctx, &cfg, &model, &user, &timing) {
                        if lb_c.kind != smart_t9::engine::EditKind::Merge {
                            got_opt = Some(lb_c.fixed);
                        }
                    }
                    lb_lat_ns.push(tl.elapsed().as_nanos() as u64);
                }
                (r.typed.clone(), got_opt.unwrap_or_else(|| r.typed.clone()))
            };

            let got = got_string.as_str();
            let got_n = norm_yo_str(got);
            let typed_n = norm_yo_str(&typed_display);
            let exp_n = norm_yo_str(&r.expected);
            let changed = got_n != typed_n;
            let is_clean = typed_n == exp_n;

            let ek = by_kind.entry(r.kind.clone()).or_insert((0, 0, 0));
            ek.0 += 1;
            let et = by_tag.entry(r.tag.clone()).or_insert((0, 0, 0, 0));

            if is_clean {
                clean_total += 1;
                et.2 += 1;
                if changed {
                    clean_fp += 1;
                    ek.2 += 1;
                    et.3 += 1;
                    if errs.len() < dump_errors {
                        errs.push(format!("  FP [{}|{}] '{}' -> '{}' (exp keep)", r.tag, r.kind, typed_display, got));
                    }
                } else {
                    ek.1 += 1;
                }
            } else {
                should_fix += 1;
                et.0 += 1;
                if got_n == exp_n {
                    did_fix_correct += 1;
                    ek.1 += 1;
                    et.1 += 1;
                } else if changed {
                    did_fix_wrong_target += 1;
                    ek.2 += 1;
                    if errs.len() < dump_errors {
                        errs.push(format!("  WRONG [{}|{}] '{}' -> '{}' (exp '{}')", r.tag, r.kind, typed_display, got, r.expected));
                    }
                } else if errs.len() < dump_errors {
                    errs.push(format!("  MISS [{}|{}] '{}' -> KEEP (exp '{}')", r.tag, r.kind, typed_display, r.expected));
                }
            }
        }

        let tp = did_fix_correct as f64;
        let fp_total = (clean_fp + did_fix_wrong_target) as f64;
        let fn_total = (should_fix - did_fix_correct) as f64;
        let prec = if tp + fp_total > 0.0 { tp / (tp + fp_total) } else { 0.0 };
        let rec = if tp + fn_total > 0.0 { tp / (tp + fn_total) } else { 0.0 };
        let f05 = if 0.25 * prec + rec > 0.0 { 1.25 * prec * rec / (0.25 * prec + rec) } else { 0.0 };
        let f1 = if prec + rec > 0.0 { 2.0 * prec * rec / (prec + rec) } else { 0.0 };
        let fp_rate = if clean_total > 0 { clean_fp as f64 * 100.0 / clean_total as f64 } else { 0.0 };

        println!(
            "\n[{fname}] rows={} | typos={}/{} ({:.2}%) wrong={} | clean_fp={}/{} ({:.3}%) | P={:.3} R={:.3} F0.5={:.3} F1={:.3}",
            rows.len(), did_fix_correct, should_fix, rec * 100.0, did_fix_wrong_target, clean_fp, clean_total, fp_rate, prec, rec, f05, f1
        );
        for (k, (tot, ok, bad)) in &by_kind {
            if k.contains("clean") {
                println!("    kind={:<18} keep={}/{} fp={} ({:.3}%)", k, ok, tot, bad, (*bad as f64 * 100.0) / (*tot).max(1) as f64);
            } else {
                println!("    kind={:<18} fix={}/{} ({:.2}%) wrong={}", k, ok, tot, (*ok as f64 * 100.0) / (*tot).max(1) as f64, bad);
            }
        }
        if fname == "ruspellgold.jsonl" {
            for (tag, (t_tot, t_ok, c_tot, c_fp)) in &by_tag {
                println!(
                    "    domain={:<12} fix={}/{} ({:.1}%) clean_fp={}/{} ({:.3}%)",
                    tag, t_ok, t_tot, (*t_ok as f64 * 100.0) / (*t_tot).max(1) as f64, c_fp, c_tot, (*c_fp as f64 * 100.0) / (*c_tot).max(1) as f64
                );
            }
        }
        for e in errs {
            println!("{e}");
        }
    }

    let stats_us = |v: &mut Vec<u64>| -> (f64, f64, f64, f64) {
        if v.is_empty() { return (0.0, 0.0, 0.0, 0.0); }
        v.sort_unstable();
        let n = v.len();
        let mean = v.iter().sum::<u64>() as f64 / n as f64 / 1000.0;
        let p50 = v[n / 2] as f64 / 1000.0;
        let p95 = v[(n * 95) / 100] as f64 / 1000.0;
        let p99 = v[(n * 99) / 100] as f64 / 1000.0;
        (mean, p50, p95, p99)
    };
    let (fm, fp50, fp95, fp99) = stats_us(&mut fast_lat_ns);
    let (nm, np50, np95, np99) = stats_us(&mut nn_lat_ns);
    let (lm, lp50, lp95, lp99) = stats_us(&mut lb_lat_ns);
    let (ws_mb, priv_mb) = eval_private_ram_mb();
    println!(
        "\nFast path ({} words): mean={:.2}us p50={:.2}us p95={:.2}us p99={:.2}us\nNeural path ({} words): mean={:.2}us p50={:.2}us p95={:.2}us p99={:.2}us\nLookback path ({} words): mean={:.2}us p50={:.2}us p95={:.2}us p99={:.2}us\nRAM: WS={:.2} MB, Private={:.2} MB",
        fast_lat_ns.len(), fm, fp50, fp95, fp99,
        nn_lat_ns.len(), nm, np50, np95, np99,
        lb_lat_ns.len(), lm, lp50, lp95, lp99,
        ws_mb, priv_mb
    );
}
