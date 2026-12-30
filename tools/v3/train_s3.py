"""Train & QAT-quantize the S3 (Subword-State Neural Engine) bidirectional context encoder.

Zero giant per-word tables, zero UNK:
- word_bank: [16384, D] signed 2-hash INT4 symmetric (-7..+7, fp16 per-row scale)
- sub_bank:  [32768, D] signed 2-hash INT4 symmetric (-7..+7, fp16 per-row scale)
- Causal gated linear state (4 left tokens) + positional mixer -> q_L (typing time)
- Right fusion gate (1 right token) -> q_bi (look-back time)
- Tied contrastive target head (0 bytes vocab softmax)

Exports compact little-endian `ST9N` binary section ready for zero-copy Rust inference.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from s3_features import (
    MAX_SUB_FEATS,
    SUB_BUCKETS,
    WORD_BUCKETS,
    hash_str_chars,
    hash_to_signed_pair,
    norm_word,
    subword_hashes,
    word_signed_slots,
)

CACHE = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "ckpt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_N = 3
MAX_SLOTS = 2 + MAX_SUB_FEATS * 2  # 2 word + up to 40 subword signed slots = 42

HARD_CONFUSABLE_GROUPS = [
    ["не", "ни", "е", "ну", "на", "но"],
    ["на", "а", "не", "за", "над", "по"],
    ["но", "н", "не", "то", "ни", "ну"],
    ["то", "т", "та", "те", "но", "до"],
    ["да", "д", "до", "на", "за", "та"],
    ["за", "а", "на", "да", "из"],
    ["по", "о", "па", "до", "но", "про"],
    ["до", "д", "то", "по", "но", "да"],
    ["от", "т", "о", "он", "из", "до"],
    ["из", "и", "з", "за", "от", "в"],
    ["в", "во", "и", "с", "к"],
    ["с", "со", "в", "к", "и"],
    ["к", "ко", "в", "с", "у"],
    ["о", "об", "обо", "по", "а", "и"],
    ["я", "а", "и", "ты", "он"],
    ["мы", "м", "вы", "ты", "он"],
    ["вы", "в", "мы", "ты", "они"],
    ["ты", "т", "вы", "мы", "он"],
    ["он", "о", "н", "она", "оно", "они"],
    ["ли", "л", "и", "бы", "же", "не"],
    ["бы", "б", "вы", "ты", "ли", "же"],
    ["же", "ж", "уже", "не", "ли", "бы"],
    ["и", "в", "а", "о", "с"],
    ["а", "и", "о", "в", "на"],
    ["течение", "течении", "течением"],
    ["также", "такоже", "тоже"],
    ["вполне", "полнее"],
    ["the", "teh", "a", "to", "he", "be"],
    ["to", "too", "do", "so", "no", "go"],
    ["in", "on", "is", "it", "an"],
    ["is", "it", "in", "as", "if", "his"],
    ["of", "off", "if", "on", "or", "to"],
    ["a", "an", "i", "in", "at", "as"],
    ["no", "not", "on", "so", "do", "to"],
    ["be", "me", "we", "he", "by"],
]


def load_corpus_sents(path: Path, max_sents: int = 0) -> list[list[str]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            _, text = line.rstrip("\n").split("\t", 1)
            toks = [norm_word(t) for t in text.split()]
            if len(toks) >= 3:
                out.append(toks)
                if max_sents and len(out) >= max_sents:
                    break
    return out


def build_vocab_and_tables(ru_train, en_train, ru_dev, en_dev, max_vocab: int = 200_000):
    cnt = Counter()
    for s in ru_train:
        cnt.update(s)
    for s in en_train:
        cnt.update(s)

    vocab = ["<PAD>", "<BOS>", "<EOS>"]
    for w, c in cnt.most_common(max_vocab):
        if c < 2:
            break
        vocab.append(w)
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    print(f"Vocab size: {V} (top freq={cnt[vocab[3]]}, min freq={cnt[vocab[-1]]})", flush=True)

    # Precompute exact signed-hash slots & weights for every vocab word
    slot_ids = np.zeros((V, MAX_SLOTS), dtype=np.int32)
    slot_wts = np.zeros((V, MAX_SLOTS), dtype=np.float32)

    for i in range(SPECIAL_N, V):
        w = vocab[i]
        wi1, ws1, wi2, ws2 = word_signed_slots(w)
        slot_ids[i, 0] = wi1
        slot_wts[i, 0] = 0.5 * ws1
        slot_ids[i, 1] = wi2
        slot_wts[i, 1] = 0.5 * ws2
        shs = subword_hashes(w)
        if shs:
            sw = 0.5 / len(shs)
            p = 2
            for h in shs:
                si1, ss1, si2, ss2 = hash_to_signed_pair(h, SUB_BUCKETS - 1)
                slot_ids[i, p] = WORD_BUCKETS + si1
                slot_wts[i, p] = sw * ss1
                slot_ids[i, p + 1] = WORD_BUCKETS + si2
                slot_wts[i, p + 1] = sw * ss2
                p += 2

    # Build hard-negative lookup table per vocab word (real confusables + tsya/tsa + edit-1 real words!)
    hard_negs: dict[int, list[int]] = defaultdict(list)

    def add_hn(a: str, b: str):
        ia = w2i.get(a)
        ib = w2i.get(b)
        if ia and ib and ia != ib:
            if ib not in hard_negs[ia] and len(hard_negs[ia]) < 8:
                hard_negs[ia].append(ib)

    for grp in HARD_CONFUSABLE_GROUPS:
        for a in grp:
            for b in grp:
                if a != b:
                    add_hn(a, b)

    # Morphological -тся / -ться pairs across entire vocab
    for i in range(SPECIAL_N, V):
        w = vocab[i]
        if w.endswith("ться") and len(w) >= 5:
            add_hn(w, w[:-4] + "тся")
            add_hn(w[:-4] + "тся", w)
        elif w.endswith("тся") and len(w) >= 4:
            add_hn(w, w[:-3] + "ться")
            add_hn(w[:-3] + "ться", w)

    # Prefix/suffix/stem collisions among top 35k frequent words (same len, 1 char diff, or drop 1 char)
    by_skel = defaultdict(list)
    top_n = min(V, 35_000)
    for i in range(SPECIAL_N, top_n):
        w = vocab[i]
        L = len(w)
        if L >= 3 and L <= 14:
            # First-drop & last-drop & mid-mask skeletons (fast O(L*top_n)!)
            for p in range(min(L, 8)):
                if L <= 10:
                    by_skel[(L, p, w[:p] + w[p + 1:])].append(i)
    for _, ids in by_skel.items():
        if 2 <= len(ids) <= 8:
            for a in ids:
                if len(hard_negs[a]) >= 6:
                    continue
                for b in ids:
                    if a != b and b not in hard_negs[a]:
                        hard_negs[a].append(b)
                        if len(hard_negs[a]) >= 6:
                            break
    del by_skel

    # Also build direct drop-1-char negatives for frequent short words (2..3 chars)
    # stored as synthetic negative strings so `я _ знаю -> не vs е` is hammered directly!
    hn_mat = np.zeros((V, 6), dtype=np.int32)
    hn_cnt = np.zeros(V, dtype=np.uint8)
    for i, lst in hard_negs.items():
        k = min(len(lst), 6)
        hn_mat[i, :k] = lst[:k]
        hn_cnt[i] = k
    print(f"Words with hard negatives: {int((hn_cnt > 0).sum())}/{V}", flush=True)

    # Flatten sentences into compact int32 token stream with BOS/EOS boundaries
    def encode_stream(sents, max_examples: int = 0):
        left_list = []
        tgt_list = []
        right_list = []
        # Pre-allocate rough arrays
        N_est = sum(len(s) for s in sents)
        if max_examples and N_est > max_examples:
            N_est = max_examples
        left = np.zeros((N_est, 4), dtype=np.int32)
        tgt = np.zeros(N_est, dtype=np.int32)
        right = np.zeros(N_est, dtype=np.int32)
        idx = 0
        for s in sents:
            ids = [w2i.get(w, 0) for w in s]
            # Wrap with BOS / EOS so edge words get real context
            seq = [BOS_ID] + ids + [EOS_ID]
            L = len(ids)
            for p in range(1, L + 1):
                tid = seq[p]
                if tid < SPECIAL_N:
                    continue
                # Extract 4 left tokens (padded on left with PAD_ID=0)
                l0 = seq[p - 4] if p >= 4 else PAD_ID
                l1 = seq[p - 3] if p >= 3 else PAD_ID
                l2 = seq[p - 2] if p >= 2 else PAD_ID
                l3 = seq[p - 1]
                rid = seq[p + 1]
                left[idx, 0] = l0
                left[idx, 1] = l1
                left[idx, 2] = l2
                left[idx, 3] = l3
                tgt[idx] = tid
                right[idx] = rid
                idx += 1
                if idx >= N_est:
                    return left[:idx], tgt[:idx], right[:idx]
        return left[:idx], tgt[:idx], right[:idx]

    return vocab, w2i, slot_ids, slot_wts, hn_mat, hn_cnt, encode_stream


def fake_quant_int4_per_row(w: torch.Tensor) -> torch.Tensor:
    """Symmetric INT4 (-7..+7) per-row scale with straight-through estimator."""
    abs_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = abs_max / 7.0
    q = torch.clamp(torch.round(w / scale), -7.0, 7.0) * scale
    return w + (q - w).detach()


def fake_quant_int8_per_row(w: torch.Tensor) -> torch.Tensor:
    """Symmetric INT8 (-127..+127) per-row scale with straight-through estimator."""
    abs_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = abs_max / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (q - w).detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class QLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        w = fake_quant_int8_per_row(self.weight) if qat else self.weight
        return F.linear(x, w, self.bias)


class S3Model(nn.Module):
    def __init__(self, dim: int = 128, hid: int = 256, right_hid: int = 192):
        super().__init__()
        self.dim = dim
        self.hid = hid
        self.right_hid = right_hid
        self.total_buckets = WORD_BUCKETS + SUB_BUCKETS

        # Unified storage split cleanly into word_bank [0..WORD_BUCKETS) and sub_bank [WORD_BUCKETS..total)
        self.word_bank = nn.Parameter(torch.randn(WORD_BUCKETS, dim) * 0.12)
        self.sub_bank = nn.Parameter(torch.randn(SUB_BUCKETS, dim) * 0.08)
        self.special_emb = nn.Parameter(torch.randn(SPECIAL_N, dim) * 0.1)  # PAD=0 (masked), BOS=1, EOS=2

        # Selective gated linear state cell: [s_{t-1}, x_t] -> gate, x_t -> cand
        self.w_g = QLinear(dim * 2, dim, bias=True)
        self.w_u = QLinear(dim, dim, bias=True)
        nn.init.constant_(self.w_g.bias, 0.8)  # keep memory initially

        # Local positional fusion: [s_last, x_{-1}, x_{-2}] -> SwiGLU(hid) -> dim
        self.w_lg = QLinear(dim * 3, hid, bias=True)
        self.w_lu = QLinear(dim * 3, hid, bias=True)
        self.w_ld = QLinear(hid, dim, bias=True)
        self.norm_l = RMSNorm(dim)

        # Right look-back fusion: [q_L, x_{+1}] -> silu(right_hid) -> dim
        self.w_r1 = QLinear(dim * 2, right_hid, bias=True)
        self.w_r2 = QLinear(right_hid, dim, bias=True)
        self.norm_bi = RMSNorm(dim)

        # Tied target projection: e = RMSNorm(x + W_t(x))
        self.w_t = QLinear(dim, dim, bias=False)
        self.norm_t = RMSNorm(dim)

        # Temperature (cosine similarity * scale)
        self.log_scale_l = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_bi = nn.Parameter(torch.tensor(math.log(14.0)))

    def embed_ids(self, ids: torch.Tensor, slot_ids: torch.Tensor, slot_wts: torch.Tensor, qat: bool = False) -> torch.Tensor:
        """ids: [...], returns [..., D] using exact signed-hash sum."""
        # Clamp special tokens cleanly
        wb = fake_quant_int4_per_row(self.word_bank) if qat else self.word_bank
        sb = fake_quant_int4_per_row(self.sub_bank) if qat else self.sub_bank
        bank = torch.cat([wb, sb], dim=0)  # [49152, D]

        orig_shape = ids.shape
        flat = ids.reshape(-1)
        s_idx = slot_ids[flat]           # [N, 42]
        s_wt = slot_wts[flat].unsqueeze(-1)  # [N, 42, 1]

        # Faster than fancy indexing when using fp16/bf16 on GPU
        gathered = F.embedding(s_idx, bank)  # [N, 42, D]
        out = (gathered * s_wt.to(gathered.dtype)).sum(dim=1)  # [N, D]

        # Override special tokens (PAD=0 -> zero, BOS=1, EOS=2)
        sp_mask = flat < SPECIAL_N
        if sp_mask.any():
            sp_vals = self.special_emb[flat[sp_mask]].to(out.dtype)
            # Force PAD=0 to exact zeros
            is_pad = flat[sp_mask] == PAD_ID
            sp_vals = torch.where(is_pad.unsqueeze(-1), torch.zeros_like(sp_vals), sp_vals)
            out = out.clone()
            out[sp_mask] = sp_vals
        return out.view(*orig_shape, self.dim)

    def encode_context(self, x_left: torch.Tensor, x_right: torch.Tensor, left_mask: torch.Tensor, qat: bool = False):
        """x_left: [B, 4, D], x_right: [B, D], left_mask: [B, 4] (1=real/BOS, 0=PAD)."""
        B, T, D = x_left.shape
        s = x_left.new_zeros(B, D)
        for t in range(T):
            xt = x_left[:, t, :]
            mt = left_mask[:, t:t + 1].to(xt.dtype)
            g = torch.sigmoid(self.w_g(torch.cat([s, xt], dim=-1), qat))
            u = F.silu(self.w_u(xt, qat))
            s_new = g * s + (1.0 - g) * u
            s = torch.where(mt > 0.5, s_new, s)

        x_m1 = x_left[:, 3, :]
        x_m2 = x_left[:, 2, :]
        ctx_l = torch.cat([s, x_m1, x_m2], dim=-1)
        h_l = self.w_ld(F.silu(self.w_lg(ctx_l, qat)) * self.w_lu(ctx_l, qat), qat)
        q_l = self.norm_l(h_l + s)

        ctx_bi = torch.cat([q_l, x_right], dim=-1)
        delta_r = self.w_r2(F.silu(self.w_r1(ctx_bi, qat)), qat)
        q_bi = self.norm_bi(q_l + delta_r)

        q_l = F.normalize(q_l, dim=-1)
        q_bi = F.normalize(q_bi, dim=-1)
        return q_l, q_bi

    def encode_target(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        e = self.norm_t(x + self.w_t(x, qat))
        return F.normalize(e, dim=-1)

    def forward_fast(self, left_ids, tgt_id, right_id, hn_ids, slot_ids, slot_wts, qat: bool = False):
        # Embed all context + targets in one pass (avoids concatenating bank 3 times!)
        wb = fake_quant_int4_per_row(self.word_bank) if qat else self.word_bank
        sb = fake_quant_int4_per_row(self.sub_bank) if qat else self.sub_bank
        bank = torch.cat([wb, sb], dim=0)

        def emb(ids):
            shape = ids.shape
            flat = ids.reshape(-1)
            s_idx = slot_ids[flat]
            s_wt = slot_wts[flat].unsqueeze(-1)
            out = (F.embedding(s_idx, bank) * s_wt.to(bank.dtype)).sum(dim=1)
            sp_mask = flat < SPECIAL_N
            if sp_mask.any():
                sv = self.special_emb[flat[sp_mask]].to(out.dtype)
                sv = torch.where((flat[sp_mask] == PAD_ID).unsqueeze(-1), torch.zeros_like(sv), sv)
                out = out.clone()
                out[sp_mask] = sv
            return out.view(*shape, self.dim)

        x_l = emb(left_ids)
        x_r = emb(right_id)
        x_t = emb(tgt_id)
        x_hn = emb(hn_ids)  # [B, H, D]

        left_mask = (left_ids != PAD_ID)
        q_l, q_bi = self.encode_context(x_l, x_r, left_mask, qat)
        e_t = self.encode_target(x_t, qat)       # [B, D]
        e_hn = self.encode_target(x_hn, qat)     # [B, H, D]

        scale_l = self.log_scale_l.exp().clamp(2.0, 40.0)
        scale_bi = self.log_scale_bi.exp().clamp(2.0, 40.0)

        # In-batch logits [B, B] + hard-negative logits [B, H]
        logits_ib_l = (q_l @ e_t.t()) * scale_l
        logits_ib_bi = (q_bi @ e_t.t()) * scale_bi

        logits_hn_l = (q_l.unsqueeze(1) * e_hn).sum(dim=-1) * scale_l
        logits_hn_bi = (q_bi.unsqueeze(1) * e_hn).sum(dim=-1) * scale_bi

        # Mask out duplicate target ids in in-batch negatives (except diagonal) and PAD hard negatives
        B = tgt_id.shape[0]
        same = (tgt_id.unsqueeze(1) == tgt_id.unsqueeze(0))
        same.fill_diagonal_(False)
        logits_ib_l = logits_ib_l.float().masked_fill(same, -1e4)
        logits_ib_bi = logits_ib_bi.float().masked_fill(same, -1e4)

        hn_valid = hn_ids >= SPECIAL_N
        logits_hn_l = logits_hn_l.float().masked_fill(~hn_valid, -1e4)
        logits_hn_bi = logits_hn_bi.float().masked_fill(~hn_valid, -1e4)

        labels = torch.arange(B, device=tgt_id.device)
        loss_l = F.cross_entropy(torch.cat([logits_ib_l, logits_hn_l], dim=-1), labels)
        loss_bi = F.cross_entropy(torch.cat([logits_ib_bi, logits_hn_bi], dim=-1), labels)

        # Contrastive margin metric: accuracy against first valid hard neg + in-batch top1
        with torch.no_grad():
            pos_l = torch.diag(logits_ib_l)
            pos_bi = torch.diag(logits_ib_bi)
            hn_acc_l = ((pos_l.unsqueeze(1) > logits_hn_l) | ~hn_valid).all(dim=-1).float().mean()
            hn_acc_bi = ((pos_bi.unsqueeze(1) > logits_hn_bi) | ~hn_valid).all(dim=-1).float().mean()
            ib_acc_l = (logits_ib_l.argmax(dim=-1) == labels).float().mean()
            ib_acc_bi = (logits_ib_bi.argmax(dim=-1) == labels).float().mean()

        return 0.45 * loss_l + 0.55 * loss_bi, {
            "loss_l": loss_l.item(),
            "loss_bi": loss_bi.item(),
            "ib_l": ib_acc_l.item(),
            "ib_bi": ib_acc_bi.item(),
            "hn_l": hn_acc_l.item(),
            "hn_bi": hn_acc_bi.item(),
        }


def quant_int4_pack(mat: np.ndarray) -> tuple[bytes, bytes]:
    """Quantize [rows, cols] float32 (cols even) -> packed signed nibbles (2 per byte) + fp16 per-row scales."""
    rows, cols = mat.shape
    assert cols % 2 == 0
    abs_max = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-6)
    scales = (abs_max / 7.0).astype(np.float16)
    q = np.clip(np.rint(mat / scales.astype(np.float32)), -7, 7).astype(np.int8)
    # Offset by +8 so each value is in [1..15] (4-bit unsigned nibble; Rust decodes `(nib as i8) - 8`).
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return packed.tobytes(), scales.tobytes()


def quant_int8_pack(mat: np.ndarray) -> tuple[bytes, bytes]:
    """Quantize [rows, cols] float32 -> int8 matrix + float32 per-row scales."""
    abs_max = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-6)
    scales = (abs_max / 127.0).astype(np.float32)
    q = np.clip(np.rint(mat / scales), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def export_st9n(model: S3Model, path: Path) -> int:
    """Export `ST9N` v1 binary blob with exact layout matching Rust `src/neural.rs`."""
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}

    # Header: magic(4) ver(4) dim(4) hid(4) right_hid(4) word_buckets(4) sub_buckets(4) scale_l(f32) scale_bi(f32) reserved(4) = 40 bytes
    scale_l = float(np.clip(np.exp(sd["log_scale_l"]), 2.0, 40.0))
    scale_bi = float(np.clip(np.exp(sd["log_scale_bi"]), 2.0, 40.0))
    buf = bytearray()
    buf += struct.pack(
        "<4s6I2fI",
        b"ST9N",
        1,
        model.dim,
        model.hid,
        model.right_hid,
        WORD_BUCKETS,
        SUB_BUCKETS,
        scale_l,
        scale_bi,
        0,
    )

    def put_int4(name: str):
        packed, scales = quant_int4_pack(sd[name])
        buf.extend(packed)
        buf.extend(scales)

    def put_f32(name: str):
        buf.extend(sd[name].astype(np.float32).tobytes())

    def put_qlinear(prefix: str, has_bias: bool = True):
        q, sc = quant_int8_pack(sd[f"{prefix}.weight"])
        buf.extend(q)
        buf.extend(sc)
        if has_bias:
            buf.extend(sd[f"{prefix}.bias"].astype(np.float32).tobytes())

    put_int4("word_bank")
    put_int4("sub_bank")
    # special_emb: [BOS, EOS] (2 * dim f32; PAD is always exact 0)
    buf.extend(sd["special_emb"][1:3].astype(np.float32).tobytes())

    put_qlinear("w_g", True)
    put_qlinear("w_u", True)
    put_qlinear("w_lg", True)
    put_qlinear("w_lu", True)
    put_qlinear("w_ld", True)
    put_f32("norm_l.weight")
    put_qlinear("w_r1", True)
    put_qlinear("w_r2", True)
    put_f32("norm_bi.weight")
    put_qlinear("w_t", False)
    put_f32("norm_t.weight")

    path.write_bytes(buf)
    return len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--right-hid", type=int, default=192)
    ap.add_argument("--max-train", type=int, default=2_400_000)
    ap.add_argument("--max-dev", type=int, default=80_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--qat-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "s3_neural.bin"))
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | dim={args.dim} hid={args.hid} right_hid={args.right_hid}", flush=True)

    t0 = time.time()
    ru_train = load_corpus_sents(CACHE / "train_ru.txt", max_sents=900_000)
    en_train = load_corpus_sents(CACHE / "train_en.txt", max_sents=100_000)
    ru_dev = load_corpus_sents(CACHE / "dev_ru.txt", max_sents=25_000)
    en_dev = load_corpus_sents(CACHE / "dev_en.txt", max_sents=5_000)
    print(f"Loaded sents: ru_tr={len(ru_train)} en_tr={len(en_train)} ru_dev={len(ru_dev)} en_dev={len(en_dev)} ({time.time()-t0:.1f}s)", flush=True)

    # Interleave RU and EN fairly
    rng = random.Random(42)
    tr_all = ru_train + en_train
    rng.shuffle(tr_all)
    dv_all = ru_dev + en_dev

    vocab, w2i, slot_ids_np, slot_wts_np, hn_mat_np, hn_cnt_np, encode_stream = build_vocab_and_tables(
        ru_train, en_train, ru_dev, en_dev
    )
    del ru_train, en_train, ru_dev, en_dev

    tr_l, tr_t, tr_r = encode_stream(tr_all, max_examples=args.max_train)
    dv_l, dv_t, dv_r = encode_stream(dv_all, max_examples=args.max_dev)
    del tr_all, dv_all
    print(f"Examples: train={len(tr_t)} dev={len(dv_t)} ({time.time()-t0:.1f}s)", flush=True)

    # Keep slot lookup tables on GPU (~40 MB total — super tiny for 8GB 3060 Ti!)
    slot_ids = torch.from_numpy(slot_ids_np).to(device=device, dtype=torch.int32)
    slot_wts = torch.from_numpy(slot_wts_np).to(device=device, dtype=torch.float16)
    hn_mat = torch.from_numpy(hn_mat_np).to(device=device, dtype=torch.int32)
    del slot_ids_np, slot_wts_np, hn_mat_np

    model = S3Model(dim=args.dim, hid=args.hid, right_hid=args.right_hid).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params/1e6:.2f}M", flush=True)

    # Weight decay on linear weights only, not banks/norms
    bank_params = [model.word_bank, model.sub_bank, model.special_emb]
    other_params = [p for n, p in model.named_parameters() if n not in ("word_bank", "sub_bank", "special_emb")]
    opt = torch.optim.AdamW(
        [
            {"params": bank_params, "lr": args.lr * 1.5, "weight_decay": 1e-4},
            {"params": other_params, "lr": args.lr, "weight_decay": 1e-2},
        ]
    )
    total_epochs = args.epochs + args.qat_epochs
    B = args.batch
    steps_per_ep = len(tr_t) // B
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_epochs * steps_per_ep), eta_min=args.lr * 0.05)

    def eval_dev(qat: bool) -> dict:
        model.eval()
        sums = defaultdict(float)
        nb = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(dv_t) - B + 1, B):
                bl = torch.from_numpy(dv_l[s:s + B]).to(device, non_blocking=True)
                bt = torch.from_numpy(dv_t[s:s + B]).to(device, non_blocking=True)
                br = torch.from_numpy(dv_r[s:s + B]).to(device, non_blocking=True)
                bhn = hn_mat[bt]
                loss, m = model.forward_fast(bl, bt, br, bhn, slot_ids, slot_wts, qat=qat)
                sums["loss"] += loss.item()
                for k, v in m.items():
                    sums[k] += v
                nb += 1
        return {k: v / max(nb, 1) for k, v in sums.items()}

    best_score = -1.0
    best_state = None

    for ep in range(1, total_epochs + 1):
        qat = ep > args.epochs
        model.train()
        perm = np.random.permutation(len(tr_t))
        t_ep = time.time()
        loss_acc = 0.0
        nb = 0

        for step in range(steps_per_ep):
            idx = perm[step * B:(step + 1) * B]
            bl = torch.from_numpy(tr_l[idx]).to(device, non_blocking=True)
            bt = torch.from_numpy(tr_t[idx]).to(device, non_blocking=True)
            br = torch.from_numpy(tr_r[idx]).to(device, non_blocking=True)
            bhn = hn_mat[bt]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.forward_fast(bl, bt, br, bhn, slot_ids, slot_wts, qat=qat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += loss.item()
            nb += 1

        dv_fp = eval_dev(qat=False)
        dv_q = eval_dev(qat=True)
        dt = time.time() - t_ep
        print(
            f"Ep {ep}/{total_epochs} [{'QAT' if qat else 'FP '}] ({dt:.1f}s) tr_loss={loss_acc/nb:.3f} | "
            f"dev_FP: ib_L={dv_fp['ib_l']:.3f} ib_Bi={dv_fp['ib_bi']:.3f} hn_L={dv_fp['hn_l']:.3f} hn_Bi={dv_fp['hn_bi']:.3f} | "
            f"dev_Q: ib_L={dv_q['ib_l']:.3f} ib_Bi={dv_q['ib_bi']:.3f} hn_L={dv_q['hn_l']:.3f} hn_Bi={dv_q['hn_bi']:.3f} loss={dv_q['loss']:.3f}",
            flush=True,
        )
        score = dv_q["ib_bi"] + dv_q["hn_bi"] + 0.5 * (dv_q["ib_l"] + dv_q["hn_l"])
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    out_pt = Path(args.out).with_suffix(".pt")
    torch.save({"state_dict": best_state, "args": vars(args), "vocab_top": vocab[:5000]}, out_pt)
    nbytes = export_st9n(model, Path(args.out))
    print(f"Exported {args.out}: {nbytes/1e6:.3f} MB ({nbytes} bytes) | best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
