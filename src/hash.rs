//! Deterministic 64-bit hashing helpers (SplitMix64-based) for compact
//! open-addressing tables, Bloom filters, and privacy-preserving user state.

pub const MASK48: u64 = (1u64 << 48) - 1;

#[inline(always)]
pub fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
pub fn hash_chars(chars: &[char], seed: u64) -> u64 {
    let mut h = seed ^ 0x517c_c1b7_2722_0a95;
    for &c in chars {
        h = mix64(h ^ (c as u64));
    }
    mix64(h ^ ((chars.len() as u64) << 1))
}

#[inline(always)]
pub fn hash_word(word: &[char]) -> u64 {
    hash_chars(word, 0xA24B_AED4_963E_E407)
}

#[inline(always)]
pub fn hash_morph(word: &[char]) -> u64 {
    hash_chars(word, 0x6A09_E667_F3BC_C908)
}

#[inline(always)]
pub fn hash_user_word(word: &[char]) -> u64 {
    hash_chars(word, 0x9FB2_1C65_1E98_DF25)
}

#[inline(always)]
pub fn hash_undo_word(word: &[char]) -> u64 {
    hash_chars(word, 0x3C6E_F372_FE94_F82B)
}

/// Kirsch-Mitzenmacher pair `(h1, h2)` for fast k-probe Bloom filter lookup.
#[inline(always)]
pub fn bloom_pair(h: u64) -> (u64, u64) {
    let h1 = h;
    let h2 = mix64(h ^ 0xBB67_AE85_84CA_A73B) | 1;
    (h1, h2)
}

/// Hash a character n-gram with order salt; keeps order 1..=6 distinct.
#[inline(always)]
pub fn hash_ngram(slice: &[char], order: usize) -> u64 {
    let mut h = 0xD1B5_4A32_D192_ED03u64 ^ ((order as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for &c in slice {
        h = mix64(h ^ (c as u64));
    }
    h
}

#[inline(always)]
pub fn fp48(h: u64) -> u64 {
    let f = (h ^ (h >> 16)) & MASK48;
    if f == 0 { 1 } else { f }
}

#[inline(always)]
pub fn slot_index(h: u64, mask: usize) -> usize {
    (mix64(h) as usize) & mask
}
