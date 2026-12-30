//! Physical keyboard geometry (ЙЦУКЕН / QWERTY) and phonetic/vowel
//! confusion classes with zero-allocation stack APIs (no hardcoded word lists).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Script {
    Cyrillic,
    Latin,
    Other,
}

#[inline]
pub fn classify_char(c: char) -> Script {
    let lc = c.to_lowercase().next().unwrap_or(c);
    if ('а'..='я').contains(&lc) || lc == 'ё' {
        Script::Cyrillic
    } else if lc.is_ascii_lowercase() {
        Script::Latin
    } else {
        Script::Other
    }
}

/// Lowercase and fold `ё` -> `е` for model lookup only.
#[inline]
pub fn normalize_char(c: char) -> char {
    let lc = c.to_lowercase().next().unwrap_or(c);
    if lc == 'ё' { 'е' } else { lc }
}

pub fn detect_script(chars: &[char]) -> Script {
    let mut has_cyr = false;
    let mut has_lat = false;
    for &c in chars {
        match classify_char(c) {
            Script::Cyrillic => has_cyr = true,
            Script::Latin => has_lat = true,
            Script::Other => return Script::Other,
        }
    }
    match (has_cyr, has_lat) {
        (true, false) => Script::Cyrillic,
        (false, true) => Script::Latin,
        _ => Script::Other,
    }
}

/// True for well-formed single-hyphen Russian words (`что-то`, `кто-то`, `из-за`, `по-прежнему`).
#[inline]
pub fn is_valid_hyphenated_cyrillic(chars: &[char]) -> bool {
    let n = chars.len();
    if !(4..=28).contains(&n) || chars[0] == '-' || chars[n - 1] == '-' {
        return false;
    }
    let mut hyph = 0usize;
    for &c in chars {
        if c == '-' {
            hyph += 1;
            if hyph > 1 {
                return false;
            }
        } else if classify_char(c) != Script::Cyrillic {
            return false;
        }
    }
    hyph == 1
}

fn phys_pos_qwerty(c: char) -> Option<(f32, f32)> {
    let (r, col): (f32, f32) = match c.to_ascii_lowercase() {
        'q' => (0.0, 0.0), 'w' => (0.0, 1.0), 'e' => (0.0, 2.0), 'r' => (0.0, 3.0), 't' => (0.0, 4.0),
        'y' => (0.0, 5.0), 'u' => (0.0, 6.0), 'i' => (0.0, 7.0), 'o' => (0.0, 8.0), 'p' => (0.0, 9.0),
        'a' => (1.0, 0.25), 's' => (1.0, 1.25), 'd' => (1.0, 2.25), 'f' => (1.0, 3.25), 'g' => (1.0, 4.25),
        'h' => (1.0, 5.25), 'j' => (1.0, 6.25), 'k' => (1.0, 7.25), 'l' => (1.0, 8.25),
        'z' => (2.0, 0.75), 'x' => (2.0, 1.75), 'c' => (2.0, 2.75), 'v' => (2.0, 3.75), 'b' => (2.0, 4.75),
        'n' => (2.0, 5.75), 'm' => (2.0, 6.75),
        _ => return None,
    };
    Some((r, col))
}

fn phys_pos_jcuken(c: char) -> Option<(f32, f32)> {
    let (r, col): (f32, f32) = match normalize_char(c) {
        'й' => (0.0, 0.0), 'ц' => (0.0, 1.0), 'у' => (0.0, 2.0), 'к' => (0.0, 3.0), 'е' => (0.0, 4.0),
        'н' => (0.0, 5.0), 'г' => (0.0, 6.0), 'ш' => (0.0, 7.0), 'щ' => (0.0, 8.0), 'з' => (0.0, 9.0),
        'х' => (0.0, 10.0), 'ъ' => (0.0, 11.0),
        'ф' => (1.0, 0.25), 'ы' => (1.0, 1.25), 'в' => (1.0, 2.25), 'а' => (1.0, 3.25), 'п' => (1.0, 4.25),
        'р' => (1.0, 5.25), 'о' => (1.0, 6.25), 'л' => (1.0, 7.25), 'д' => (1.0, 8.25), 'ж' => (1.0, 9.25),
        'э' => (1.0, 10.25),
        'я' => (2.0, 0.75), 'ч' => (2.0, 1.75), 'с' => (2.0, 2.75), 'м' => (2.0, 3.75), 'и' => (2.0, 4.75),
        'т' => (2.0, 5.75), 'ь' => (2.0, 6.75), 'б' => (2.0, 7.75), 'ю' => (2.0, 8.75),
        _ => return None,
    };
    Some((r, col))
}

#[inline]
pub fn key_distance(a: char, b: char) -> Option<f32> {
    let pa = phys_pos_jcuken(a)
        .zip(phys_pos_jcuken(b))
        .or_else(|| phys_pos_qwerty(a).zip(phys_pos_qwerty(b)))?;
    let dr = pa.0 .0 - pa.1 .0;
    let dc = pa.0 .1 - pa.1 .1;
    Some((dr * dr + dc * dc).sqrt())
}

/// Fill `out` with physically adjacent keys (distance <= 1.45 key widths) — zero heap alloc.
pub fn fill_adjacent_keys(c: char, alphabet: &[char], out: &mut [char; 12]) -> usize {
    let mut n = 0usize;
    let nc = normalize_char(c);
    for &cand in alphabet {
        if cand == nc {
            continue;
        }
        if let Some(d) = key_distance(nc, cand) {
            if d <= 1.45 && n < out.len() {
                out[n] = cand;
                n += 1;
            }
        }
    }
    n
}

/// Generic phonetic, unstressed-vowel, and voicing confusion partners.
#[inline]
pub fn phonetic_confusions(c: char, script: Script) -> &'static [char] {
    match script {
        Script::Cyrillic => match normalize_char(c) {
            'а' => &['о', 'я', 'е'],
            'о' => &['а', 'ы'],
            'е' => &['и', 'я', 'э', 'а'],
            'и' => &['е', 'ы', 'я', 'й'],
            'й' => &['и'],
            'ы' => &['и', 'о'],
            'я' => &['е', 'и', 'а'],
            'э' => &['е'],
            'у' => &['ю'],
            'ю' => &['у'],
            'п' => &['б'],
            'б' => &['п'],
            'т' => &['д'],
            'д' => &['т'],
            'к' => &['г'],
            'г' => &['к'],
            'в' => &['ф'],
            'ф' => &['в'],
            'с' => &['з'],
            'з' => &['с'],
            'ж' => &['ш'],
            'ш' => &['ж', 'щ'],
            'щ' => &['ш'],
            _ => &[],
        },
        Script::Latin => match c.to_ascii_lowercase() {
            'a' => &['e'],
            'e' => &['a', 'i'],
            'i' => &['e', 'y'],
            'y' => &['i'],
            'o' => &['u'],
            'u' => &['o'],
            _ => &[],
        },
        Script::Other => &[],
    }
}

/// Unstressed vowel swap for bounded 2-vowel reduction recovery (e.g. `харашо` -> `хорошо`).
#[inline]
pub fn vowel_alt(c: char, script: Script) -> Option<char> {
    match script {
        Script::Cyrillic => match normalize_char(c) {
            'а' => Some('о'),
            'о' => Some('а'),
            'е' => Some('и'),
            'и' => Some('е'),
            _ => None,
        },
        Script::Latin => match c.to_ascii_lowercase() {
            'a' => Some('e'),
            'e' => Some('i'),
            'i' => Some('e'),
            _ => None,
        },
        Script::Other => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordCase {
    Lower,
    Title,
    Upper,
    Mixed,
}

pub fn detect_case(chars: &[char]) -> WordCase {
    if chars.is_empty() {
        return WordCase::Lower;
    }
    let first_upper = chars[0].is_uppercase();
    let rest_upper = chars[1..].iter().filter(|c| c.is_uppercase()).count();
    let rest_lower = chars[1..].iter().filter(|c| c.is_lowercase()).count();
    if !first_upper && rest_upper == 0 {
        WordCase::Lower
    } else if first_upper && rest_upper == 0 {
        WordCase::Title
    } else if first_upper && rest_lower == 0 && chars.len() > 1 {
        WordCase::Upper
    } else {
        WordCase::Mixed
    }
}

pub fn apply_case(target: &[char], case: WordCase) -> String {
    let mut out = String::with_capacity(target.len() * 2);
    match case {
        WordCase::Lower | WordCase::Mixed => {
            for &c in target {
                out.push(c);
            }
        }
        WordCase::Title => {
            for (i, &c) in target.iter().enumerate() {
                if i == 0 {
                    for u in c.to_uppercase() {
                        out.push(u);
                    }
                } else {
                    out.push(c);
                }
            }
        }
        WordCase::Upper => {
            for &c in target {
                for u in c.to_uppercase() {
                    out.push(u);
                }
            }
        }
    }
    out
}

pub fn preserve_yo_case(typed: &[char], fixed_norm: &[char], case: WordCase) -> String {
    let mut fixed = [0 as char; 40];
    let flen = fixed_norm.len().min(40);
    fixed[..flen].copy_from_slice(&fixed_norm[..flen]);

    let mut ti = 0usize;
    let mut fi = 0usize;
    while ti < typed.len() && fi < flen {
        let tlc = typed[ti].to_lowercase().next().unwrap_or(typed[ti]);
        if tlc == 'ё' && fixed[fi] == 'е' {
            fixed[fi] = 'ё';
            ti += 1;
            fi += 1;
        } else if normalize_char(typed[ti]) == fixed[fi] {
            ti += 1;
            fi += 1;
        } else if ti + 1 < typed.len() && normalize_char(typed[ti + 1]) == fixed[fi] {
            ti += 1;
        } else if fi + 1 < flen && normalize_char(typed[ti]) == fixed[fi + 1] {
            fi += 1;
        } else {
            ti += 1;
            fi += 1;
        }
    }
    apply_case(&fixed[..flen], case)
}

/// Returns `true` for ASCII punctuation keys that produce Cyrillic letters on ЙЦУКЕН
/// (`б`, `ю`, `ж`, `э`, `х`, `ъ`, `ё` and their shifted uppercase variants).
#[inline]
pub fn is_en_layout_punct(c: char) -> bool {
    matches!(
        c,
        '[' | ']' | '{' | '}' | '\'' | '"' | '`' | '~' | ',' | '<' | '.' | '>' | ';' | ':'
    )
}

/// Trailing ASCII punctuation that may end a normal word when buffered for layout detection.
#[inline]
pub fn is_trailing_sentence_punct(c: char) -> bool {
    matches!(c, ',' | '.' | ';' | ':' | '"' | ']' | '}')
}

/// Detect the script of alphabetic characters in `chars`, ignoring punctuation.
pub fn detect_alpha_script(chars: &[char]) -> Script {
    let mut has_cyr = false;
    let mut has_lat = false;
    for &c in chars {
        match classify_char(c) {
            Script::Cyrillic => has_cyr = true,
            Script::Latin => has_lat = true,
            Script::Other => {}
        }
    }
    match (has_cyr, has_lat) {
        (true, false) => Script::Cyrillic,
        (false, true) => Script::Latin,
        _ => Script::Other,
    }
}

/// Map a single physical QWERTY key character to its ЙЦУКЕН counterpart.
pub fn map_en_to_ru_char(c: char) -> Option<char> {
    let mapped = match c {
        '`' => 'ё', '~' => 'Ё',
        'q' => 'й', 'Q' => 'Й', 'w' => 'ц', 'W' => 'Ц', 'e' => 'у', 'E' => 'У',
        'r' => 'к', 'R' => 'К', 't' => 'е', 'T' => 'Е', 'y' => 'н', 'Y' => 'Н',
        'u' => 'г', 'U' => 'Г', 'i' => 'ш', 'I' => 'Ш', 'o' => 'щ', 'O' => 'Щ',
        'p' => 'з', 'P' => 'З', '[' => 'х', '{' => 'Х', ']' => 'ъ', '}' => 'Ъ',
        'a' => 'ф', 'A' => 'Ф', 's' => 'ы', 'S' => 'Ы', 'd' => 'в', 'D' => 'В',
        'f' => 'а', 'F' => 'А', 'g' => 'п', 'G' => 'П', 'h' => 'р', 'H' => 'Р',
        'j' => 'о', 'J' => 'О', 'k' => 'л', 'K' => 'Л', 'l' => 'д', 'L' => 'Д',
        ';' => 'ж', ':' => 'Ж', '\'' => 'э', '"' => 'Э',
        'z' => 'я', 'Z' => 'Я', 'x' => 'ч', 'X' => 'Ч', 'c' => 'с', 'C' => 'С',
        'v' => 'м', 'V' => 'М', 'b' => 'и', 'B' => 'И', 'n' => 'т', 'N' => 'Т',
        'm' => 'ь', 'M' => 'Ь', ',' => 'б', '<' => 'Б', '.' => 'ю', '>' => 'Ю',
        _ => return None,
    };
    Some(mapped)
}

/// Map a single physical ЙЦУКЕН letter to its QWERTY counterpart.
pub fn map_ru_to_en_char(c: char) -> Option<char> {
    let lc = c.to_lowercase().next().unwrap_or(c);
    let upper = c.is_uppercase();
    let base = match lc {
        'ё' => '`',
        'й' => 'q', 'ц' => 'w', 'у' => 'e', 'к' => 'r', 'е' => 't', 'н' => 'y',
        'г' => 'u', 'ш' => 'i', 'щ' => 'o', 'з' => 'p', 'х' => '[', 'ъ' => ']',
        'ф' => 'a', 'ы' => 's', 'в' => 'd', 'а' => 'f', 'п' => 'g', 'р' => 'h',
        'о' => 'j', 'л' => 'k', 'д' => 'l', 'ж' => ';', 'э' => '\'',
        'я' => 'z', 'ч' => 'x', 'с' => 'c', 'м' => 'v', 'и' => 'b', 'т' => 'n',
        'ь' => 'm', 'б' => ',', 'ю' => '.',
        _ => return None,
    };
    if !upper {
        return Some(base);
    }
    let shifted = match base {
        '`' => '~',
        '[' => '{',
        ']' => '}',
        ';' => ':',
        '\'' => '"',
        ',' => '<',
        '.' => '>',
        ch if ch.is_ascii_alphabetic() => ch.to_ascii_uppercase(),
        ch => ch,
    };
    Some(shifted)
}

/// Try converting a mistyped-layout token (`ghbdtn` -> `привет`, `,kz` -> `бля`, `t,fk` -> `ебал`, `руддщ` -> `hello`, `вщтэт` -> `don't`).
/// Returns `(target_script, len)` and writes raw/normalized mapped chars into fixed stack buffers.
pub fn try_map_layout(
    chars: &[char],
    raw_out: &mut [char; 40],
    norm_out: &mut [char; 40],
) -> Option<(Script, usize)> {
    let len = chars.len();
    if !(1..=40).contains(&len) {
        return None;
    }
    let has_ascii_alpha = chars.iter().any(|c| c.is_ascii_alphabetic());
    let has_cyr = chars.iter().any(|c| classify_char(*c) == Script::Cyrillic);

    if has_ascii_alpha && !has_cyr {
        for (i, &c) in chars.iter().enumerate() {
            let m = map_en_to_ru_char(c)?;
            raw_out[i] = m;
            norm_out[i] = normalize_char(m);
        }
        // Reject mapped strings containing punctuation (e.g. non-letters).
        if norm_out[..len].iter().all(|c| classify_char(*c) == Script::Cyrillic) {
            return Some((Script::Cyrillic, len));
        }
    } else if has_cyr && !has_ascii_alpha {
        let mut any_en_alpha = false;
        for (i, &c) in chars.iter().enumerate() {
            let m = map_ru_to_en_char(c)?;
            raw_out[i] = m;
            let lc = m.to_ascii_lowercase();
            norm_out[i] = lc;
            if lc.is_ascii_lowercase() {
                any_en_alpha = true;
            }
        }
        // Allow mapped EN layout punctuation (e.g. `б`->`,`, `ю`->`.`, `э`->`'`, `ж`->`;`).
        if any_en_alpha
            && norm_out[..len]
                .iter()
                .all(|&c| c.is_ascii_lowercase() || is_en_layout_punct(c))
        {
            return Some((Script::Latin, len));
        }
    }
    None
}
