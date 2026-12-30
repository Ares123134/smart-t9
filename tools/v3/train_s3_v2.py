"""Train & QAT-quantize `S3-v2` (12-word gated recurrent context, dim=160, 32k+32k INT4 banks).

Exact same zero-copy `ST9N` v1 binary format — 100% compatible with `src/neural.rs`!
Size budget: ~5.68 MiB (`32768 + 32768` INT4 rows @ dim=160 + INT8 linear layers).
"""

from __future__ import annotations

import argparse
import math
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
    hash_to_signed_pair,
    norm_word,
    subword_hashes,
    hash_str_chars,
    SEED_FULL,
)

CACHE = Path(__file__).resolve().parent / "cache"
OUT_DIR = Path(__file__).resolve().parent / "ckpt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_N = 3
MAX_SLOTS = 2 + MAX_SUB_FEATS * 2  # 42
CTX_LEFT = 12

HARD_CONFUSABLE_GROUPS = [
    ["не", "ни", "е", "ну", "на", "но"],
    ["на", "а", "не", "за", "над", "по", "па"],
    ["но", "н", "не", "то", "ни", "ну"],
    ["то", "т", "та", "те", "но", "до"],
    ["да", "д", "до", "на", "за", "та"],
    ["за", "а", "на", "да", "из"],
    ["по", "о", "па", "до", "но", "про"],
    ["до", "д", "то", "по", "но", "да"],
    ["от", "т", "о", "он", "из", "до"],
    ["из", "и", "з", "за", "от", "в"],
    ["в", "во", "и", "с", "к", "у"],
    ["с", "со", "в", "к", "и", "у"],
    ["к", "ко", "в", "с", "у", "о"],
    ["о", "об", "обо", "по", "а", "и"],
    ["я", "а", "и", "ты", "он"],
    ["мы", "м", "вы", "ты", "он"],
    ["вы", "в", "мы", "ты", "они"],
    ["ты", "т", "вы", "мы", "он"],
    ["он", "о", "н", "она", "оно", "они"],
    ["его", "ее", "их", "ему", "ей"],
    ["этот", "эта", "это", "эти", "этого", "этой", "этом"],
    ["один", "одна", "одно", "одни", "одном", "одной", "одну", "одного"],
    ["весь", "вся", "все", "всю", "всей", "всем", "всех"],
    ["свой", "своя", "свое", "свои", "своем", "своей", "свою"],
    ["мой", "моя", "мое", "мои", "моем", "моей", "мою"],
    ["ли", "л", "и", "бы", "же", "не"],
    ["бы", "б", "вы", "ты", "ли", "же"],
    ["же", "ж", "уже", "не", "ли", "бы"],
    ["и", "в", "а", "о", "с", "у"],
    ["а", "и", "о", "в", "на"],
    ["течение", "течении", "течением"],
    ["продолжение", "продолжении"],
    ["следствие", "следствии", "вследствие"],
    ["также", "тоже", "так"],
    ["чтобы", "что", "чтоб"],
    ["поэтому", "потому", "потом"],
    ["причем", "притом", "почем"],
    ["затем", "зачем", "потом"],
    ["впрочем", "причем", "прочем"],
    ["например", "пример"],
    ["наверно", "наверное", "наверняка"],
    ["вообще", "общем", "вобще"],
    ["сначала", "начало", "сначало"],
    ["можно", "нужно", "должно"],
    ["the", "teh", "a", "to", "he", "be"],
    ["to", "too", "do", "so", "no", "go"],
    ["in", "on", "is", "it", "an"],
    ["is", "it", "in", "as", "if", "his"],
    ["of", "off", "if", "on", "or", "to"],
    ["a", "an", "i", "in", "at", "as"],
    ["no", "not", "on", "so", "do", "to"],
    ["be", "me", "we", "he", "by"],
    ["your", "you", "our", "yours"],
    ["their", "there", "they", "these"],
]


def word_signed_slots_b(word_norm: str, word_buckets: int):
    h = hash_str_chars(word_norm, SEED_FULL)
    return hash_to_signed_pair(h, word_buckets - 1)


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


def build_vocab_and_tables(
    ru_train, en_train, word_buckets: int, sub_buckets: int, max_vocab: int = 240_000
):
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

    slot_ids = np.zeros((V, MAX_SLOTS), dtype=np.int32)
    slot_wts = np.zeros((V, MAX_SLOTS), dtype=np.float32)

    for i in range(SPECIAL_N, V):
        w = vocab[i]
        wi1, ws1, wi2, ws2 = word_signed_slots_b(w, word_buckets)
        slot_ids[i, 0] = wi1
        slot_wts[i, 0] = 0.5 * ws1
        slot_ids[i, 1] = wi2
        slot_wts[i, 1] = 0.5 * ws2
        shs = subword_hashes(w)
        if shs:
            sw = 0.5 / len(shs)
            p = 2
            for h in shs:
                si1, ss1, si2, ss2 = hash_to_signed_pair(h, sub_buckets - 1)
                slot_ids[i, p] = word_buckets + si1
                slot_wts[i, p] = sw * ss1
                slot_ids[i, p + 1] = word_buckets + si2
                slot_wts[i, p + 1] = sw * ss2
                p += 2

    # Hard negatives: confusables + -тся/-ться + case-ending suffix siblings + 1-edit real neighbors!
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

    for i in range(SPECIAL_N, V):
        w = vocab[i]
        if w.endswith("ться") and len(w) >= 5:
            add_hn(w, w[:-4] + "тся")
            add_hn(w[:-4] + "тся", w)
        elif w.endswith("тся") and len(w) >= 4:
            add_hn(w, w[:-3] + "ться")
            add_hn(w[:-3] + "ться", w)

    # Case-ending / inflectional siblings (same stem len >= 4, differing in last 1..2 chars!)
    by_stem = defaultdict(list)
    top_n = min(V, 55_000)
    for i in range(SPECIAL_N, top_n):
        w = vocab[i]
        L = len(w)
        if L >= 5:
            by_stem[w[:-1]].append(i)
        if L >= 6:
            by_stem[w[:-2]].append(i)
    for _, ids in by_stem.items():
        if 2 <= len(ids) <= 8:
            for a in ids:
                if len(hard_negs[a]) >= 8:
                    continue
                for b in ids:
                    if a != b and b not in hard_negs[a]:
                        hard_negs[a].append(b)
                        if len(hard_negs[a]) >= 8:
                            break
    del by_stem

    # 1-char edit skeletons among top 35k words
    by_skel = defaultdict(list)
    for i in range(SPECIAL_N, min(V, 35_000)):
        w = vocab[i]
        L = len(w)
        if 3 <= L <= 10:
            for p in range(L):
                by_skel[(L, p, w[:p] + w[p + 1:])].append(i)
    for _, ids in by_skel.items():
        if 2 <= len(ids) <= 6:
            for a in ids:
                if len(hard_negs[a]) >= 8:
                    continue
                for b in ids:
                    if a != b and b not in hard_negs[a]:
                        hard_negs[a].append(b)
                        if len(hard_negs[a]) >= 8:
                            break
    del by_skel

    hn_mat = np.zeros((V, 8), dtype=np.int32)
    hn_cnt = np.zeros(V, dtype=np.uint8)
    for i, lst in hard_negs.items():
        k = min(len(lst), 8)
        hn_mat[i, :k] = lst[:k]
        hn_cnt[i] = k
    print(f"Words with hard negatives: {int((hn_cnt > 0).sum())}/{V}", flush=True)

    def encode_stream(sents, max_examples: int = 0):
        N_est = sum(len(s) for s in sents)
        if max_examples and N_est > max_examples:
            N_est = max_examples
        left = np.zeros((N_est, CTX_LEFT), dtype=np.int32)
        tgt = np.zeros(N_est, dtype=np.int32)
        right = np.zeros(N_est, dtype=np.int32)
        idx = 0
        for s in sents:
            ids = [w2i.get(w, 0) for w in s]
            seq = [BOS_ID] + ids + [EOS_ID]
            L = len(ids)
            for p in range(1, L + 1):
                tid = seq[p]
                if tid < SPECIAL_N:
                    continue
                # Fill up to CTX_LEFT left tokens (right-aligned so left[:, -1] is always w_{t-1})
                take = min(p, CTX_LEFT)
                left[idx, CTX_LEFT - take:CTX_LEFT] = seq[p - take:p]
                tgt[idx] = tid
                right[idx] = seq[p + 1]
                idx += 1
                if idx >= N_est:
                    return left[:idx], tgt[:idx], right[:idx]
        return left[:idx], tgt[:idx], right[:idx]

    return vocab, w2i, slot_ids, slot_wts, hn_mat, hn_cnt, encode_stream


def fake_quant_int4_per_row(w: torch.Tensor) -> torch.Tensor:
    abs_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    scale = abs_max / 7.0
    q = torch.clamp(torch.round(w / scale), -7.0, 7.0) * scale
    return w + (q - w).detach()


def fake_quant_int8_per_row(w: torch.Tensor) -> torch.Tensor:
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


class S3ModelV2(nn.Module):
    def __init__(
        self,
        dim: int = 160,
        hid: int = 320,
        right_hid: int = 224,
        word_buckets: int = 32768,
        sub_buckets: int = 32768,
    ):
        super().__init__()
        self.dim = dim
        self.hid = hid
        self.right_hid = right_hid
        self.word_buckets = word_buckets
        self.sub_buckets = sub_buckets

        self.word_bank = nn.Parameter(torch.randn(word_buckets, dim) * 0.11)
        self.sub_bank = nn.Parameter(torch.randn(sub_buckets, dim) * 0.08)
        self.special_emb = nn.Parameter(torch.randn(SPECIAL_N, dim) * 0.1)

        self.w_g = QLinear(dim * 2, dim, bias=True)
        self.w_u = QLinear(dim, dim, bias=True)
        nn.init.constant_(self.w_g.bias, 1.2)  # stronger retention for 12-token memory!

        self.w_lg = QLinear(dim * 3, hid, bias=True)
        self.w_lu = QLinear(dim * 3, hid, bias=True)
        self.w_ld = QLinear(hid, dim, bias=True)
        self.norm_l = RMSNorm(dim)

        self.w_r1 = QLinear(dim * 2, right_hid, bias=True)
        self.w_r2 = QLinear(right_hid, dim, bias=True)
        self.norm_bi = RMSNorm(dim)

        self.w_t = QLinear(dim, dim, bias=False)
        self.norm_t = RMSNorm(dim)

        self.log_scale_l = nn.Parameter(torch.tensor(math.log(14.0)))
        self.log_scale_bi = nn.Parameter(torch.tensor(math.log(14.0)))

    def embed_ids(self, ids: torch.Tensor, slot_ids: torch.Tensor, slot_wts: torch.Tensor, qat: bool = False) -> torch.Tensor:
        wb = fake_quant_int4_per_row(self.word_bank) if qat else self.word_bank
        sb = fake_quant_int4_per_row(self.sub_bank) if qat else self.sub_bank
        bank = torch.cat([wb, sb], dim=0)
        orig_shape = ids.shape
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
        return out.view(*orig_shape, self.dim)

    def encode_context(self, x_left: torch.Tensor, x_right: torch.Tensor, left_mask: torch.Tensor, qat: bool = False):
        B, T, D = x_left.shape
        s = x_left.new_zeros(B, D)
        for t in range(T):
            xt = x_left[:, t, :]
            mt = left_mask[:, t:t + 1].to(xt.dtype)
            g = torch.sigmoid(self.w_g(torch.cat([s, xt], dim=-1), qat))
            u = F.silu(self.w_u(xt, qat))
            s_new = g * s + (1.0 - g) * u
            s = torch.where(mt > 0.5, s_new, s)

        x_m1 = x_left[:, T - 1, :]
        x_m2 = x_left[:, T - 2, :]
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
        x_hn = emb(hn_ids)

        left_mask = (left_ids != PAD_ID)
        q_l, q_bi = self.encode_context(x_l, x_r, left_mask, qat)
        e_t = self.encode_target(x_t, qat)
        e_hn = self.encode_target(x_hn, qat)

        scale_l = self.log_scale_l.exp().clamp(2.0, 40.0)
        scale_bi = self.log_scale_bi.exp().clamp(2.0, 40.0)

        logits_ib_l = (q_l @ e_t.t()) * scale_l
        logits_ib_bi = (q_bi @ e_t.t()) * scale_bi
        logits_hn_l = (q_l.unsqueeze(1) * e_hn).sum(dim=-1) * scale_l
        logits_hn_bi = (q_bi.unsqueeze(1) * e_hn).sum(dim=-1) * scale_bi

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
    rows, cols = mat.shape
    assert cols % 2 == 0
    abs_max = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-6)
    scales = (abs_max / 7.0).astype(np.float16)
    q = np.clip(np.rint(mat / scales.astype(np.float32)), -7, 7).astype(np.int8)
    u = (q + 8).astype(np.uint8)
    packed = (u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)
    return packed.tobytes(), scales.tobytes()


def quant_int8_pack(mat: np.ndarray) -> tuple[bytes, bytes]:
    abs_max = np.maximum(np.max(np.abs(mat), axis=1, keepdims=True), 1e-6)
    scales = (abs_max / 127.0).astype(np.float32)
    q = np.clip(np.rint(mat / scales), -127, 127).astype(np.int8)
    return q.tobytes(), scales.tobytes()


def export_st9n_v2(model: S3ModelV2, path: Path) -> int:
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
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
        model.word_buckets,
        model.sub_buckets,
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
    buf.extend(sd["special_emb"][BOS_ID].astype(np.float32).tobytes())
    buf.extend(sd["special_emb"][EOS_ID].astype(np.float32).tobytes())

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
    ap.add_argument("--dim", type=int, default=160)
    ap.add_argument("--hid", type=int, default=320)
    ap.add_argument("--right-hid", type=int, default=224)
    ap.add_argument("--word-buckets", type=int, default=32768)
    ap.add_argument("--sub-buckets", type=int, default=32768)
    ap.add_argument("--train-examples", type=int, default=3_600_000)
    ap.add_argument("--dev-examples", type=int, default=80_000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--qat-start", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3.2e-3)
    ap.add_argument("--out-pt", default=str(OUT_DIR / "s3_v2.pt"))
    ap.add_argument("--out-bin", default=str(OUT_DIR / "s3_v2.bin"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | dim={args.dim} hid={args.hid} right_hid={args.right_hid} wb={args.word_buckets} sb={args.sub_buckets} ctx_left={CTX_LEFT}", flush=True)

    t0 = time.time()
    ru_train = load_corpus_sents(CACHE / "train_ru.txt", 900_000)
    en_train = load_corpus_sents(CACHE / "train_en.txt", 90_000)
    ru_dev = load_corpus_sents(CACHE / "dev_ru.txt", 30_000)
    en_dev = load_corpus_sents(CACHE / "dev_en.txt", 5_000)
    random.Random(42).shuffle(ru_train)
    random.Random(42).shuffle(en_train)
    print(f"Loaded sents in {time.time()-t0:.1f}s: ru_tr={len(ru_train)} en_tr={len(en_train)}", flush=True)

    vocab, w2i, slot_ids_np, slot_wts_np, hn_mat_np, hn_cnt_np, encode_stream = build_vocab_and_tables(
        ru_train, en_train, args.word_buckets, args.sub_buckets
    )
    en_tr_n = min(args.train_examples // 8, 450_000)
    ru_tr_n = args.train_examples - en_tr_n
    l_ru, t_ru, r_ru = encode_stream(ru_train, ru_tr_n)
    l_en, t_en, r_en = encode_stream(en_train, en_tr_n)
    tr_l = np.concatenate([l_ru, l_en], axis=0)
    tr_t = np.concatenate([t_ru, t_en], axis=0)
    tr_r = np.concatenate([r_ru, r_en], axis=0)

    l_dr, t_dr, r_dr = encode_stream(ru_dev, args.dev_examples - 10_000)
    l_de, t_de, r_de = encode_stream(en_dev, 10_000)
    dv_l = np.concatenate([l_dr, l_de], axis=0)
    dv_t = np.concatenate([t_dr, t_de], axis=0)
    dv_r = np.concatenate([r_dr, r_de], axis=0)
    print(f"Examples: train={len(tr_t)} dev={len(dv_t)}", flush=True)

    slot_ids = torch.from_numpy(slot_ids_np).to(device)
    slot_wts = torch.from_numpy(slot_wts_np).to(device, dtype=torch.float16)
    hn_mat = torch.from_numpy(hn_mat_np).to(device)

    model = S3ModelV2(
        dim=args.dim,
        hid=args.hid,
        right_hid=args.right_hid,
        word_buckets=args.word_buckets,
        sub_buckets=args.sub_buckets,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"S3-v2 params: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    B = args.batch
    steps_per_ep = len(tr_t) // B
    total_steps = steps_per_ep * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    def eval_dev(qat: bool):
        model.eval()
        m_sum = Counter()
        cnt_b = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, len(dv_t) - B + 1, B):
                bl = torch.from_numpy(dv_l[s:s + B]).to(device, non_blocking=True)
                bt = torch.from_numpy(dv_t[s:s + B]).to(device, non_blocking=True)
                br = torch.from_numpy(dv_r[s:s + B]).to(device, non_blocking=True)
                bh = hn_mat[bt]
                _, m = model.forward_fast(bl, bt, br, bh, slot_ids, slot_wts, qat=qat)
                for k, v in m.items():
                    m_sum[k] += v
                cnt_b += 1
        return {k: v / max(cnt_b, 1) for k, v in m_sum.items()}

    best_score = -1.0
    best_sd = None
    for ep in range(1, args.epochs + 1):
        qat = ep >= args.qat_start
        model.train()
        perm = np.random.permutation(len(tr_t))
        t_ep = time.time()
        run_loss = 0.0
        for step in range(steps_per_ep):
            idx = perm[step * B:(step + 1) * B]
            bl = torch.from_numpy(tr_l[idx]).to(device, non_blocking=True)
            bt = torch.from_numpy(tr_t[idx]).to(device, non_blocking=True)
            br = torch.from_numpy(tr_r[idx]).to(device, non_blocking=True)
            bh = hn_mat[bt]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.forward_fast(bl, bt, br, bh, slot_ids, slot_wts, qat=qat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % 600 == 0:
                print(f"  ep {ep}/{args.epochs} (qat={qat}) step {step+1}/{steps_per_ep} loss={run_loss/600:.4f} ({time.time()-t_ep:.1f}s)", flush=True)
                run_loss = 0.0

        dfp = eval_dev(qat=False)
        dq = eval_dev(qat=True)
        sc = dq["ib_bi"] + 0.5 * dq["hn_bi"] + 0.3 * dq["ib_l"]
        print(
            f"Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s) | "
            f"dev_FP: ib_L={dfp['ib_l']:.3f} ib_Bi={dfp['ib_bi']:.3f} hn_L={dfp['hn_l']:.3f} hn_Bi={dfp['hn_bi']:.3f} | "
            f"dev_Q: ib_L={dq['ib_l']:.3f} ib_Bi={dq['ib_bi']:.3f} hn_L={dq['hn_l']:.3f} hn_Bi={dq['hn_bi']:.3f}",
            flush=True,
        )
        if sc > best_score:
            best_score = sc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    torch.save({"state_dict": best_sd, "args": vars(args)}, args.out_pt)
    nb = export_st9n_v2(model, Path(args.out_bin))
    print(f"Exported {args.out_bin}: {nb:,} bytes ({nb/(1024*1024):.3f} MiB)", flush=True)


if __name__ == "__main__":
    main()
