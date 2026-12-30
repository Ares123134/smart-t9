"""Exact bit-for-bit hashing & subword feature extraction shared between Python trainer and Rust runtime.

Matches `src/hash.rs::mix64` (SplitMix64) on UTF-32 code points after lowercase + yo->e fold.
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1
WORD_BUCKETS = 16_384
SUB_BUCKETS = 32_768
MAX_SUB_FEATS = 20  # capped per word so Rust runtime stays strictly O(1) bounded

SEED_INIT = 0x517CC1B727220A95
SEED_FULL = 0xA24BAED4963EE407
SEED_SUB = 0x6A09E667F3BCC908
SEED_HASH2 = 0xBB67AE8584CAA73B
SEED_SIGN1 = 0x9FB21C651E98DF25
SEED_SIGN2 = 0x3C6EF372FE94F82B


def mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def norm_word(w: str) -> str:
    return w.lower().replace("ё", "е")


def hash_str_chars(s: str, seed: int) -> int:
    h = seed ^ SEED_INIT
    for ch in s:
        h = mix64(h ^ ord(ch))
    return mix64(h ^ ((len(s) << 1) & MASK64))


def hash_to_signed_pair(h: int, buckets_mask: int) -> tuple[int, int, int, int]:
    """Returns (idx1, sign1, idx2, sign2) where sign in {-1, +1}."""
    h1 = h
    h2 = mix64(h ^ SEED_HASH2)
    idx1 = h1 & buckets_mask
    idx2 = h2 & buckets_mask
    s1 = 1 if (mix64(h ^ SEED_SIGN1) & 1) == 0 else -1
    s2 = 1 if (mix64(h ^ SEED_SIGN2) & 1) == 0 else -1
    return idx1, s1, idx2, s2


def word_signed_slots(w: str) -> tuple[int, int, int, int]:
    nw = norm_word(w)
    h = hash_str_chars(nw, SEED_FULL)
    return hash_to_signed_pair(h, WORD_BUCKETS - 1)


def subword_hashes(w: str) -> list[int]:
    """Deterministic subword n-grams wrapped with `<` and `>` boundaries."""
    nw = norm_word(w)
    if not nw:
        return []
    padded = "<" + nw[:24] + ">"
    n = len(padded)
    out: list[int] = []
    # Always include char 2-grams for short words (crucial for 1-2 char particles/prepositions!)
    if len(nw) <= 3:
        for i in range(n - 1):
            out.append(hash_str_chars(padded[i:i + 2], SEED_SUB))
    # Char 3-grams
    for i in range(n - 2):
        out.append(hash_str_chars(padded[i:i + 3], SEED_SUB))
        if len(out) >= MAX_SUB_FEATS:
            return out
    # Char 4-grams
    if n >= 4:
        for i in range(n - 3):
            out.append(hash_str_chars(padded[i:i + 4], SEED_SUB))
            if len(out) >= MAX_SUB_FEATS:
                return out
    return out


def encode_word_slots(w: str) -> tuple[tuple[int, int, int, int], list[tuple[int, int, int, int]]]:
    w_pair = word_signed_slots(w)
    s_pairs = [hash_to_signed_pair(h, SUB_BUCKETS - 1) for h in subword_hashes(w)]
    return w_pair, s_pairs


def pack_word_ids_signed(w: str) -> tuple[list[int], list[float]]:
    """Packed indices into unified embedding space `[0..WORD_BUCKETS)` and `[WORD_BUCKETS..WORD_BUCKETS+SUB_BUCKETS)`."""
    w_idx1, w_s1, w_idx2, w_s2 = word_signed_slots(w)
    shs = subword_hashes(w)
    # Weights: word pair carries 0.5 each (sum |w| = 1.0); subword pairs normalized by 1/sqrt(m) or 1/m
    ids = [w_idx1, w_idx2]
    wts = [0.5 * w_s1, 0.5 * w_s2]
    if shs:
        sw = 0.5 / len(shs)  # each subword hash produces 2 signed slots -> total subweight sum = 1.0
        for h in shs:
            i1, s1, i2, s2 = hash_to_signed_pair(h, SUB_BUCKETS - 1)
            ids.append(WORD_BUCKETS + i1)
            wts.append(sw * s1)
            ids.append(WORD_BUCKETS + i2)
            wts.append(sw * s2)
    return ids, wts


if __name__ == "__main__":
    # Golden vectors to assert bit-for-bit equality in Rust unit test!
    for test_w in ["привет", "не", "заебался", "hello", "the", "a"]:
        wp, sp = encode_word_slots(test_w)
        print(f"GOLD {test_w}: word={wp} n_sub={len(sp)} sub0={sp[0] if sp else None} sub_last={sp[-1] if sp else None}")
