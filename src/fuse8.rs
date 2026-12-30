//! Zero-copy Binary Fuse8 filter (Graf & Lemire 2022, arXiv:2201.01174).
//!
//! ~1.13 bytes/key (~9 bits/key), ~0.39% FPR (1/256), 3 memory lookups per query.
//! Header layout (32 bytes, little-endian):
//!   seed: u64
//!   segment_length: u32
//!   segment_length_mask: u32
//!   segment_count: u32
//!   segment_count_length: u32
//!   num_keys: u32
//!   _pad: u32
//! Followed by `fingerprints: [u8; (segment_count + 2) * segment_length]`.

use crate::hash::mix64;

pub const FUSE8_HEADER_BYTES: usize = 32;

#[inline(always)]
fn hash_slots(h: u64, seg_len: u32, seg_len_mask: u32, seg_count_len: u32) -> (usize, usize, usize) {
    let h0 = ((h as u128 * seg_count_len as u128) >> 64) as u32;
    let mut h1 = h0 + seg_len;
    let mut h2 = h1 + seg_len;
    h1 ^= ((h >> 18) as u32) & seg_len_mask;
    h2 ^= (h as u32) & seg_len_mask;
    (h0 as usize, h1 as usize, h2 as usize)
}

#[inline(always)]
fn fingerprint8(h: u64) -> u8 {
    (h ^ (h >> 32)) as u8
}

/// Zero-copy read-only view over a Binary Fuse8 section.
pub struct Fuse8View<'a> {
    seed: u64,
    seg_len: u32,
    seg_len_mask: u32,
    seg_count_len: u32,
    fps: &'a [u8],
}

impl<'a> Fuse8View<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < FUSE8_HEADER_BYTES {
            return None;
        }
        let seed = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
        let seg_len = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let seg_len_mask = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
        let seg_count = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
        let seg_count_len = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
        let _num_keys = u32::from_le_bytes(bytes[24..28].try_into().ok()?);
        if seg_len == 0 || !seg_len.is_power_of_two() || seg_len_mask != seg_len - 1 {
            return None;
        }
        let expected_fp = (seg_count.checked_add(2)? as usize).checked_mul(seg_len as usize)?;
        if bytes.len() < FUSE8_HEADER_BYTES + expected_fp {
            return None;
        }
        if seg_count_len != seg_count.saturating_mul(seg_len) {
            return None;
        }
        Some(Self {
            seed,
            seg_len,
            seg_len_mask,
            seg_count_len,
            fps: &bytes[FUSE8_HEADER_BYTES..FUSE8_HEADER_BYTES + expected_fp],
        })
    }

    #[inline(always)]
    pub fn contains(&self, key: u64) -> bool {
        let h = mix64(key ^ self.seed);
        let f = fingerprint8(h);
        let (h0, h1, h2) = hash_slots(h, self.seg_len, self.seg_len_mask, self.seg_count_len);
        (self.fps[h0] ^ self.fps[h1] ^ self.fps[h2]) == f
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.fps.len()
    }
}

/// Owned Binary Fuse8 builder result, serializable via `to_bytes`.
pub struct OwnedFuse8 {
    pub seed: u64,
    pub seg_len: u32,
    pub seg_len_mask: u32,
    pub seg_count: u32,
    pub seg_count_len: u32,
    pub num_keys: u32,
    pub fps: Vec<u8>,
}

impl OwnedFuse8 {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FUSE8_HEADER_BYTES + self.fps.len());
        out.extend_from_slice(&self.seed.to_le_bytes());
        out.extend_from_slice(&self.seg_len.to_le_bytes());
        out.extend_from_slice(&self.seg_len_mask.to_le_bytes());
        out.extend_from_slice(&self.seg_count.to_le_bytes());
        out.extend_from_slice(&self.seg_count_len.to_le_bytes());
        out.extend_from_slice(&self.num_keys.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.fps);
        out
    }

    pub fn build(keys_in: &mut [u64]) -> Result<Self, &'static str> {
        keys_in.sort_unstable();
        let mut unique_len = 0usize;
        for i in 0..keys_in.len() {
            if i == 0 || keys_in[i] != keys_in[i - 1] {
                keys_in[unique_len] = keys_in[i];
                unique_len += 1;
            }
        }
        let keys = &keys_in[..unique_len];
        let size = keys.len();
        if size == 0 {
            return Err("empty key set");
        }
        let ln_s = (size.max(2) as f64).ln();
        let seg_len = (1u32 << ((ln_s / 3.33f64.ln() + 2.25).floor() as u32)).clamp(4, 262_144);
        let seg_len_mask = seg_len - 1;
        let base_factor = (0.875 + 0.25 * 1_000_000f64.ln() / ln_s).max(1.125);

        let mut capacity = ((size as f64) * base_factor).ceil() as usize;
        let mut t2count: Vec<u32> = Vec::new();
        let mut t2hash: Vec<u64> = Vec::new();
        let mut alone: Vec<u32> = Vec::with_capacity(size / 4 + 64);
        let mut stack_h: Vec<u64> = Vec::with_capacity(size);
        let mut stack_i: Vec<u32> = Vec::with_capacity(size);

        for attempt in 0..64u64 {
            let init_seg_count = capacity.div_ceil(seg_len as usize).saturating_sub(2);
            let mut seg_count = init_seg_count.max(1) as u32;
            if seg_count <= 2 && size > 100 {
                seg_count = 1;
            }
            let array_len = (seg_count as usize + 2) * seg_len as usize;
            let seg_count_len = seg_count * seg_len;
            let seed = mix64(0x5EED_CAFE_1234_0001u64.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)));

            t2count.clear();
            t2count.resize(array_len, 0);
            t2hash.clear();
            t2hash.resize(array_len, 0);

            for &k in keys {
                let h = mix64(k ^ seed);
                let (h0, h1, h2) = hash_slots(h, seg_len, seg_len_mask, seg_count_len);
                t2count[h0] += 1;
                t2hash[h0] ^= h;
                t2count[h1] += 1;
                t2hash[h1] ^= h;
                t2count[h2] += 1;
                t2hash[h2] ^= h;
            }

            alone.clear();
            for (idx, &c) in t2count.iter().enumerate() {
                if c == 1 {
                    alone.push(idx as u32);
                }
            }

            stack_h.clear();
            stack_i.clear();
            while let Some(idx_u32) = alone.pop() {
                let idx = idx_u32 as usize;
                if t2count[idx] != 1 {
                    continue;
                }
                let h = t2hash[idx];
                let (h0, h1, h2) = hash_slots(h, seg_len, seg_len_mask, seg_count_len);
                stack_h.push(h);
                stack_i.push(idx_u32);
                t2count[idx] = 0;
                for other in [h0, h1, h2] {
                    if other != idx {
                        t2count[other] -= 1;
                        t2hash[other] ^= h;
                        if t2count[other] == 1 {
                            alone.push(other as u32);
                        }
                    }
                }
            }

            if stack_h.len() == size {
                let mut fps = vec![0u8; array_len];
                for j in (0..size).rev() {
                    let h = stack_h[j];
                    let idx = stack_i[j] as usize;
                    let (h0, h1, h2) = hash_slots(h, seg_len, seg_len_mask, seg_count_len);
                    let f = fingerprint8(h);
                    fps[idx] = f ^ fps[h0] ^ fps[h1] ^ fps[h2];
                }
                return Ok(Self {
                    seed,
                    seg_len,
                    seg_len_mask,
                    seg_count,
                    seg_count_len,
                    num_keys: size as u32,
                    fps,
                });
            }

            // Bump capacity gently if peeling hit a cycle on tight load factor.
            if attempt >= 4 && attempt % 2 == 0 {
                capacity = ((capacity as f64) * 1.04).ceil() as usize + seg_len as usize;
            }
        }
        Err("BinaryFuse8 build failed after 64 attempts")
    }
}
