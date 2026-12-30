//! Zero-copy `S3` (Subword-State Neural Engine) & micro-MLP heads (`ST9N` v1).
//!
//! - Zero giant per-word tables, zero `UNK`:
//!   - `word_bank`: `[WORD_BUCKETS, D]` symmetric INT4 (-7..+7) with `fp16` per-row scale.
//!   - `sub_bank`:  `[SUB_BUCKETS, D]` symmetric INT4 (-7..+7) with `fp16` per-row scale.
//! - Causal gated linear state over up to 4 left tokens + SwiGLU positional fusion -> `q_L`.
//! - Right look-back fusion over 1 right token -> `q_bi`.
//! - Tied contrastive target projection -> cosine similarity * scale.
//! - Uses runtime-dispatched AVX2 SIMD where available with pure-Rust scalar fallback.

use crate::hash::mix64;
use crate::layout::normalize_char;

const MAGIC: &[u8; 4] = b"ST9N";
const VERSION: u32 = 1;
const HEADER_BYTES: usize = 40;

pub const MAX_SUB_FEATS: usize = 20;
const SEED_INIT: u64 = 0x517C_C1B7_2722_0A95;
const SEED_FULL: u64 = 0xA24B_AED4_963E_E407;
const SEED_SUB: u64 = 0x6A09_E667_F3BC_C908;
const SEED_HASH2: u64 = 0xBB67_AE85_84CA_A73B;
const SEED_SIGN1: u64 = 0x9FB2_1C65_1E98_DF25;
const SEED_SIGN2: u64 = 0x3C6E_F372_FE94_F82B;

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline(always)]
fn hash_chars_seed(chars: &[char], seed: u64) -> u64 {
    let mut h = seed ^ SEED_INIT;
    for &c in chars {
        h = mix64(h ^ (c as u64));
    }
    mix64(h ^ ((chars.len() as u64) << 1))
}

#[inline(always)]
pub fn hash_to_signed_pair(h: u64, mask: usize) -> (usize, f32, usize, f32) {
    let h2 = mix64(h ^ SEED_HASH2);
    let i1 = (h as usize) & mask;
    let i2 = (h2 as usize) & mask;
    let s1 = if (mix64(h ^ SEED_SIGN1) & 1) == 0 { 1.0 } else { -1.0 };
    let s2 = if (mix64(h ^ SEED_SIGN2) & 1) == 0 { 1.0 } else { -1.0 };
    (i1, s1, i2, s2)
}

#[inline]
pub fn word_signed_slots(word_norm: &[char], mask: usize) -> (usize, f32, usize, f32) {
    let h = hash_chars_seed(word_norm, SEED_FULL);
    hash_to_signed_pair(h, mask)
}

#[inline]
pub fn fill_subword_hashes(word_norm: &[char], out: &mut [u64; MAX_SUB_FEATS]) -> usize {
    if word_norm.is_empty() {
        return 0;
    }
    let mut padded = ['<'; 26];
    let take = word_norm.len().min(24);
    padded[1..1 + take].copy_from_slice(&word_norm[..take]);
    padded[1 + take] = '>';
    let n = take + 2;
    let mut cnt = 0usize;
    if word_norm.len() <= 3 {
        for i in 0..n - 1 {
            out[cnt] = hash_chars_seed(&padded[i..i + 2], SEED_SUB);
            cnt += 1;
            if cnt >= MAX_SUB_FEATS {
                return cnt;
            }
        }
    }
    if n >= 3 {
        for i in 0..=n - 3 {
            out[cnt] = hash_chars_seed(&padded[i..i + 3], SEED_SUB);
            cnt += 1;
            if cnt >= MAX_SUB_FEATS {
                return cnt;
            }
        }
    }
    if n >= 4 {
        for i in 0..=n - 4 {
            out[cnt] = hash_chars_seed(&padded[i..i + 4], SEED_SUB);
            cnt += 1;
            if cnt >= MAX_SUB_FEATS {
                return cnt;
            }
        }
    }
    cnt
}

#[derive(Clone, Copy)]
struct QInt4Bank<'a> {
    packed: &'a [u8],
    scales_f16: &'a [u8],
    row_bytes: usize,
}

impl<'a> QInt4Bank<'a> {
    fn parse(bytes: &'a [u8], cursor: &mut usize, rows: usize, cols: usize) -> Option<Self> {
        let row_bytes = cols / 2;
        let p_len = rows.checked_mul(row_bytes)?;
        let s_len = rows.checked_mul(2)?;
        if *cursor + p_len + s_len > bytes.len() {
            return None;
        }
        let packed = &bytes[*cursor..*cursor + p_len];
        *cursor += p_len;
        let scales_f16 = &bytes[*cursor..*cursor + s_len];
        *cursor += s_len;
        Some(Self { packed, scales_f16, row_bytes })
    }

    #[inline(always)]
    fn accum_row(&self, row: usize, weight: f32, out: &mut [f32]) {
        let sc_off = row * 2;
        let sc = f16_to_f32(u16::from_le_bytes([self.scales_f16[sc_off], self.scales_f16[sc_off + 1]])) * weight;
        let p = &self.packed[row * self.row_bytes..(row + 1) * self.row_bytes];
        for (j, &byte) in p.iter().enumerate() {
            let v0 = ((byte & 0x0F) as i32) - 8;
            let v1 = ((byte >> 4) as i32) - 8;
            let idx = j * 2;
            out[idx] += (v0 as f32) * sc;
            out[idx + 1] += (v1 as f32) * sc;
        }
    }
}

#[derive(Clone, Copy)]
struct QLinearView<'a> {
    q: &'a [u8],
    scales: &'a [u8],
    bias: Option<&'a [u8]>,
    in_f: usize,
    out_f: usize,
}

impl<'a> QLinearView<'a> {
    fn parse(bytes: &'a [u8], cursor: &mut usize, in_f: usize, out_f: usize, has_bias: bool) -> Option<Self> {
        let q_len = in_f.checked_mul(out_f)?;
        let s_len = out_f.checked_mul(4)?;
        let b_len = if has_bias { out_f.checked_mul(4)? } else { 0 };
        if *cursor + q_len + s_len + b_len > bytes.len() {
            return None;
        }
        let q = &bytes[*cursor..*cursor + q_len];
        *cursor += q_len;
        let scales = &bytes[*cursor..*cursor + s_len];
        *cursor += s_len;
        let bias = if has_bias {
            let b = &bytes[*cursor..*cursor + b_len];
            *cursor += b_len;
            Some(b)
        } else {
            None
        };
        Some(Self { q, scales, bias, in_f, out_f })
    }

    #[inline(always)]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                unsafe {
                    self.forward_avx2(x, out);
                }
                return;
            }
        }
        self.forward_scalar(x, out);
    }

    #[inline]
    fn forward_scalar(&self, x: &[f32], out: &mut [f32]) {
        let in_f = self.in_f;
        for (o, slot) in out.iter_mut().enumerate().take(self.out_f) {
            let row = &self.q[o * in_f..(o + 1) * in_f];
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += x[i] * (row[i] as i8 as f32);
            }
            let sc = read_f32_le(self.scales, o);
            let b = self.bias.map(|bb| read_f32_le(bb, o)).unwrap_or(0.0);
            *slot = acc * sc + b;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn forward_avx2(&self, x: &[f32], out: &mut [f32]) {
        use std::arch::x86_64::*;
        let in_f = self.in_f;
        let chunks = in_f / 8;
        let rem_start = chunks * 8;
        for (o, slot) in out.iter_mut().enumerate().take(self.out_f) {
            let row_ptr = self.q.as_ptr().add(o * in_f) as *const i8;
            let mut acc_v = _mm256_setzero_ps();
            for c in 0..chunks {
                let q8 = _mm_loadl_epi64(row_ptr.add(c * 8) as *const __m128i);
                let q32 = _mm256_cvtepi8_epi32(q8);
                let qf = _mm256_cvtepi32_ps(q32);
                let xf = _mm256_loadu_ps(x.as_ptr().add(c * 8));
                acc_v = _mm256_add_ps(acc_v, _mm256_mul_ps(qf, xf));
            }
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc_v);
            let mut acc = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            for (i, &xi) in x.iter().enumerate().take(in_f).skip(rem_start) {
                acc += xi * (*row_ptr.add(i) as f32);
            }
            let sc = read_f32_le(self.scales, o);
            let b = self.bias.map(|bb| read_f32_le(bb, o)).unwrap_or(0.0);
            *slot = acc * sc + b;
        }
    }
}

#[inline(always)]
fn read_f32_le(bytes: &[u8], idx: usize) -> f32 {
    let off = idx * 4;
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn rms_norm_scale(x: &mut [f32], weight_bytes: &[u8]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / (n.max(1) as f32) + 1e-5).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = *v * inv_rms * read_f32_le(weight_bytes, i);
    }
}

#[inline]
fn l2_normalize(x: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let norm = ss.sqrt().max(1e-6);
    let inv = 1.0 / norm;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        s += a[i] * b[i];
    }
    s
}

/// Zero-copy view of the `ST9N` S3 bidirectional encoder.
pub struct S3Neural<'a> {
    pub dim: usize,
    pub hid: usize,
    pub right_hid: usize,
    pub word_mask: usize,
    pub sub_mask: usize,
    pub scale_l: f32,
    pub scale_bi: f32,
    word_bank: QInt4Bank<'a>,
    sub_bank: QInt4Bank<'a>,
    bos_emb: &'a [u8],
    eos_emb: &'a [u8],
    w_g: QLinearView<'a>,
    w_u: QLinearView<'a>,
    w_lg: QLinearView<'a>,
    w_lu: QLinearView<'a>,
    w_ld: QLinearView<'a>,
    norm_l: &'a [u8],
    w_r1: QLinearView<'a>,
    w_r2: QLinearView<'a>,
    norm_bi: &'a [u8],
    w_t: QLinearView<'a>,
    norm_t: &'a [u8],
}

#[derive(Clone, Copy)]
pub enum ContextToken<'a> {
    Pad,
    Bos,
    Eos,
    Word(&'a [char]),
}

impl<'a> S3Neural<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < HEADER_BYTES || &bytes[0..4] != MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if ver != VERSION {
            return None;
        }
        let dim = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let hid = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let right_hid = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        let word_buckets = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
        let sub_buckets = u32::from_le_bytes(bytes[24..28].try_into().ok()?) as usize;
        let scale_l = f32::from_le_bytes(bytes[28..32].try_into().ok()?);
        let scale_bi = f32::from_le_bytes(bytes[32..36].try_into().ok()?);
        if dim == 0 || dim > 256 || !dim.is_multiple_of(2) || hid > 512 || right_hid > 512 {
            return None;
        }
        if !word_buckets.is_power_of_two() || !sub_buckets.is_power_of_two() {
            return None;
        }
        let mut c = HEADER_BYTES;
        let word_bank = QInt4Bank::parse(bytes, &mut c, word_buckets, dim)?;
        let sub_bank = QInt4Bank::parse(bytes, &mut c, sub_buckets, dim)?;
        let sp_bytes = dim * 4;
        if c + sp_bytes * 2 > bytes.len() {
            return None;
        }
        let bos_emb = &bytes[c..c + sp_bytes];
        c += sp_bytes;
        let eos_emb = &bytes[c..c + sp_bytes];
        c += sp_bytes;

        let w_g = QLinearView::parse(bytes, &mut c, dim * 2, dim, true)?;
        let w_u = QLinearView::parse(bytes, &mut c, dim, dim, true)?;
        let w_lg = QLinearView::parse(bytes, &mut c, dim * 3, hid, true)?;
        let w_lu = QLinearView::parse(bytes, &mut c, dim * 3, hid, true)?;
        let w_ld = QLinearView::parse(bytes, &mut c, hid, dim, true)?;
        if c + sp_bytes > bytes.len() {
            return None;
        }
        let norm_l = &bytes[c..c + sp_bytes];
        c += sp_bytes;
        let w_r1 = QLinearView::parse(bytes, &mut c, dim * 2, right_hid, true)?;
        let w_r2 = QLinearView::parse(bytes, &mut c, right_hid, dim, true)?;
        if c + sp_bytes > bytes.len() {
            return None;
        }
        let norm_bi = &bytes[c..c + sp_bytes];
        c += sp_bytes;
        let w_t = QLinearView::parse(bytes, &mut c, dim, dim, false)?;
        if c + sp_bytes > bytes.len() {
            return None;
        }
        let norm_t = &bytes[c..c + sp_bytes];

        Some(Self {
            dim,
            hid,
            right_hid,
            word_mask: word_buckets - 1,
            sub_mask: sub_buckets - 1,
            scale_l,
            scale_bi,
            word_bank,
            sub_bank,
            bos_emb,
            eos_emb,
            w_g,
            w_u,
            w_lg,
            w_lu,
            w_ld,
            norm_l,
            w_r1,
            w_r2,
            norm_bi,
            w_t,
            norm_t,
        })
    }

    pub fn embed_word_norm(&self, word_norm: &[char], out: &mut [f32]) {
        for v in out[..self.dim].iter_mut() {
            *v = 0.0;
        }
        let (wi1, ws1, wi2, ws2) = word_signed_slots(word_norm, self.word_mask);
        self.word_bank.accum_row(wi1, 0.5 * ws1, &mut out[..self.dim]);
        self.word_bank.accum_row(wi2, 0.5 * ws2, &mut out[..self.dim]);
        let mut sh = [0u64; MAX_SUB_FEATS];
        let n = fill_subword_hashes(word_norm, &mut sh);
        if n > 0 {
            let sw = 0.5 / n as f32;
            for &h in &sh[..n] {
                let (si1, ss1, si2, ss2) = hash_to_signed_pair(h, self.sub_mask);
                self.sub_bank.accum_row(si1, sw * ss1, &mut out[..self.dim]);
                self.sub_bank.accum_row(si2, sw * ss2, &mut out[..self.dim]);
            }
        }
    }

    fn embed_token(&self, tok: ContextToken<'_>, out: &mut [f32]) {
        match tok {
            ContextToken::Pad => {
                for v in out[..self.dim].iter_mut() {
                    *v = 0.0;
                }
            }
            ContextToken::Bos => {
                for (i, v) in out[..self.dim].iter_mut().enumerate() {
                    *v = read_f32_le(self.bos_emb, i);
                }
            }
            ContextToken::Eos => {
                for (i, v) in out[..self.dim].iter_mut().enumerate() {
                    *v = read_f32_le(self.eos_emb, i);
                }
            }
            ContextToken::Word(w) => self.embed_word_norm(w, out),
        }
    }

    /// Encode arbitrary-length left token slice (up to 12+ tokens) into normalized `q_l` (`dim`),
    /// and optionally fuse 1 right token into `q_bi`. Zero heap allocation in hot path!
    pub fn encode_queries(
        &self,
        left: &[ContextToken<'_>],
        right: Option<ContextToken<'_>>,
        q_l_out: &mut [f32],
        q_bi_out: Option<&mut [f32]>,
    ) {
        let d = self.dim;
        let mut x_cur = [0.0f32; 256];
        let mut x_m1 = [0.0f32; 256];
        let mut x_m2 = [0.0f32; 256];
        let mut s = [0.0f32; 256];
        let mut cat2 = [0.0f32; 512];
        let mut gate = [0.0f32; 256];
        let mut cand = [0.0f32; 256];

        let t_len = left.len();
        for (t, &tok) in left.iter().enumerate() {
            match tok {
                ContextToken::Pad => continue,
                tok => {
                    self.embed_token(tok, &mut x_cur[..d]);
                    if t + 1 == t_len {
                        x_m1[..d].copy_from_slice(&x_cur[..d]);
                    } else if t + 2 == t_len {
                        x_m2[..d].copy_from_slice(&x_cur[..d]);
                    }
                    cat2[..d].copy_from_slice(&s[..d]);
                    cat2[d..2 * d].copy_from_slice(&x_cur[..d]);
                    self.w_g.forward(&cat2[..2 * d], &mut gate[..d]);
                    self.w_u.forward(&x_cur[..d], &mut cand[..d]);
                    for i in 0..d {
                        let g = sigmoid(gate[i]);
                        let u = silu(cand[i]);
                        s[i] = g * s[i] + (1.0 - g) * u;
                    }
                }
            }
        }

        let mut cat3 = [0.0f32; 768];
        cat3[..d].copy_from_slice(&s[..d]);
        cat3[d..2 * d].copy_from_slice(&x_m1[..d]);
        cat3[2 * d..3 * d].copy_from_slice(&x_m2[..d]);

        let mut hg = [0.0f32; 512];
        let mut hu = [0.0f32; 512];
        self.w_lg.forward(&cat3[..3 * d], &mut hg[..self.hid]);
        self.w_lu.forward(&cat3[..3 * d], &mut hu[..self.hid]);
        for i in 0..self.hid {
            hg[i] = silu(hg[i]) * hu[i];
        }
        let mut h_l = [0.0f32; 256];
        self.w_ld.forward(&hg[..self.hid], &mut h_l[..d]);
        for i in 0..d {
            h_l[i] += s[i];
        }
        rms_norm_scale(&mut h_l[..d], self.norm_l);

        // Save unnormalized-L2 `h_l` before finalizing `q_l_out` (Python passes pre-L2 `q_l` into right fusion!)
        q_l_out[..d].copy_from_slice(&h_l[..d]);
        l2_normalize(&mut q_l_out[..d]);

        if let (Some(rtok), Some(bi_out)) = (right, q_bi_out) {
            let mut xr = [0.0f32; 256];
            self.embed_token(rtok, &mut xr[..d]);
            cat2[..d].copy_from_slice(&h_l[..d]);
            cat2[d..2 * d].copy_from_slice(&xr[..d]);
            let mut rh = [0.0f32; 512];
            self.w_r1.forward(&cat2[..2 * d], &mut rh[..self.right_hid]);
            for v in rh[..self.right_hid].iter_mut() {
                *v = silu(*v);
            }
            let mut dr = [0.0f32; 256];
            self.w_r2.forward(&rh[..self.right_hid], &mut dr[..d]);
            for i in 0..d {
                bi_out[i] = h_l[i] + dr[i];
            }
            rms_norm_scale(&mut bi_out[..d], self.norm_bi);
            l2_normalize(&mut bi_out[..d]);
        }
    }

    pub fn score_candidate_left(&self, q_l: &[f32], word_norm: &[char]) -> f32 {
        let d = self.dim;
        let mut x = [0.0f32; 256];
        let mut t = [0.0f32; 256];
        self.embed_word_norm(word_norm, &mut x[..d]);
        self.w_t.forward(&x[..d], &mut t[..d]);
        for i in 0..d {
            t[i] += x[i];
        }
        rms_norm_scale(&mut t[..d], self.norm_t);
        l2_normalize(&mut t[..d]);
        dot_f32(&q_l[..d], &t[..d]) * self.scale_l
    }

    pub fn score_candidate_both(&self, q_l: &[f32], q_bi: &[f32], word_norm: &[char]) -> (f32, f32) {
        let d = self.dim;
        let mut x = [0.0f32; 256];
        let mut t = [0.0f32; 256];
        self.embed_word_norm(word_norm, &mut x[..d]);
        self.w_t.forward(&x[..d], &mut t[..d]);
        for i in 0..d {
            t[i] += x[i];
        }
        rms_norm_scale(&mut t[..d], self.norm_t);
        l2_normalize(&mut t[..d]);
        (
            dot_f32(&q_l[..d], &t[..d]) * self.scale_l,
            dot_f32(&q_bi[..d], &t[..d]) * self.scale_bi,
        )
    }

    pub fn normalize_str_buf(s: &str, out: &mut [char; 40]) -> usize {
        let mut n = 0usize;
        for c in s.chars() {
            if n >= 40 {
                break;
            }
            out[n] = normalize_char(c);
            n += 1;
        }
        n
    }
}

/// Zero-copy micro-MLP head (`ST9P` v1) for `chooser` and `lookback`.
/// Format:
///   magic: b"ST9P" (4)
///   ver: u32 = 1
///   in_dim: u32, h1: u32, h2: u32
///   threshold: f32 (logit cutoff calibrated on dev split)
///   mean: [f32; in_dim], inv_std: [f32; in_dim]
///   w1: [f32; h1*in_dim], b1: [f32; h1]
///   w2: [f32; h2*h1], b2: [f32; h2]
///   w3: [f32; h2], b3: f32
pub struct MlpHead<'a> {
    pub in_dim: usize,
    pub h1: usize,
    pub h2: usize,
    pub threshold: f32,
    mean: &'a [u8],
    inv_std: &'a [u8],
    w1: &'a [u8],
    b1: &'a [u8],
    w2: &'a [u8],
    b2: &'a [u8],
    w3: &'a [u8],
    b3: f32,
}

impl<'a> MlpHead<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 24 || &bytes[0..4] != b"ST9P" {
            return None;
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        if ver != 1 {
            return None;
        }
        let in_dim = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
        let h1 = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let h2 = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;
        let threshold = f32::from_le_bytes(bytes[20..24].try_into().ok()?);
        if in_dim == 0 || in_dim > 128 || h1 == 0 || h1 > 256 || h2 > 256 {
            return None;
        }
        let mut c = 24usize;
        let take = |bytes: &'a [u8], cur: &mut usize, n_f32: usize| -> Option<&'a [u8]> {
            let blen = n_f32.checked_mul(4)?;
            if *cur + blen > bytes.len() {
                return None;
            }
            let s = &bytes[*cur..*cur + blen];
            *cur += blen;
            Some(s)
        };
        let mean = take(bytes, &mut c, in_dim)?;
        let inv_std = take(bytes, &mut c, in_dim)?;
        let w1 = take(bytes, &mut c, h1 * in_dim)?;
        let b1 = take(bytes, &mut c, h1)?;
        let w2 = take(bytes, &mut c, h2 * h1)?;
        let b2 = take(bytes, &mut c, h2)?;
        let w3 = take(bytes, &mut c, h2)?;
        let b3_b = take(bytes, &mut c, 1)?;
        let b3 = read_f32_le(b3_b, 0);
        Some(Self { in_dim, h1, h2, threshold, mean, inv_std, w1, b1, w2, b2, w3, b3 })
    }

    #[inline]
    pub fn predict_logit(&self, feats: &[f32]) -> f32 {
        let mut xn = [0.0f32; 128];
        for i in 0..self.in_dim {
            let m = read_f32_le(self.mean, i);
            let s = read_f32_le(self.inv_std, i);
            xn[i] = ((feats[i] - m) * s).clamp(-10.0, 10.0);
        }
        let mut z1 = [0.0f32; 256];
        for (o, slot) in z1.iter_mut().enumerate().take(self.h1) {
            let base = o * self.in_dim;
            let mut acc = read_f32_le(self.b1, o);
            for (i, &xi) in xn.iter().enumerate().take(self.in_dim) {
                acc += xi * read_f32_le(self.w1, base + i);
            }
            *slot = silu(acc);
        }
        let mut z2 = [0.0f32; 256];
        for (o, slot) in z2.iter_mut().enumerate().take(self.h2) {
            let base = o * self.h1;
            let mut acc = read_f32_le(self.b2, o);
            for (i, &zi) in z1.iter().enumerate().take(self.h1) {
                acc += zi * read_f32_le(self.w2, base + i);
            }
            *slot = silu(acc);
        }
        let mut out = self.b3;
        for (i, &zi) in z2.iter().enumerate().take(self.h2) {
            out += zi * read_f32_le(self.w3, i);
        }
        out
    }
}
