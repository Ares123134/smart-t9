"""Deep Cross-Architecture Distillation v2:
Extract soft `[MASK]` top-12 distributions from `ai-forever/ruBert-base` on 240,000
diverse FULL-SENTENCE (12 left + 4 right) Russian contexts (prepositions, case endings,
-тся/-ться, pronouns, verbs, rare nouns, split/merge boundaries), then QAT fine-tune
`S3-v2` with KL + CE + English anchor (zero English regression!).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers.utils.import_utils as _iu

_iu.is_torchaudio_available = lambda: False
sys.modules["torchaudio"] = types.ModuleType("torchaudio")
from transformers import AutoModelForMaskedLM, AutoTokenizer

from s3_features import MAX_SUB_FEATS, hash_to_signed_pair, norm_word, subword_hashes
from train_s3_v2 import (
    BOS_ID,
    CTX_LEFT,
    EOS_ID,
    MAX_SLOTS,
    PAD_ID,
    SPECIAL_N,
    S3ModelV2,
    export_st9n_v2,
    word_signed_slots_b,
)

CACHE = Path(__file__).resolve().parent / "cache"
CKPT = Path(__file__).resolve().parent / "ckpt"


def is_clean_ru_word(w: str) -> bool:
    return 1 <= len(w) <= 22 and all("а" <= c <= "я" or c == "ё" for c in w)


def sample_hard_contexts_v2(train_path: Path, n_target: int = 240_000, seed: int = 777):
    """Balanced sampling across ALL 5 RU corpus sources (toxic, 2ch24, 2chb, sub, soc)."""
    rng = random.Random(seed)
    by_src: dict[str, list] = {}
    priority_words = {
        "не", "ни", "на", "но", "то", "да", "за", "по", "до", "от", "из", "в", "во", "с", "со",
        "к", "ко", "о", "об", "у", "и", "а", "я", "ты", "он", "она", "оно", "мы", "вы", "они",
        "бы", "же", "ли", "течение", "течении", "тоже", "также", "что", "чтобы", "потому",
        "поэтому", "как", "если", "когда", "причем", "затем", "зачем", "впрочем", "например",
        "один", "одна", "одно", "одном", "одной", "этот", "эта", "это", "этом", "этой",
        "его", "ее", "их", "свой", "своем", "своей", "можно", "нужно", "сначала",
    }
    per_src_cap = max(n_target // 4, 65_000)
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            src, text = line.rstrip("\n").split("\t", 1)
            bucket = by_src.setdefault(src, [])
            if len(bucket) >= per_src_cap:
                continue
            if rng.random() > 0.16:
                continue
            toks = [norm_word(t) for t in text.split()]
            if len(toks) < 5:
                continue
            hard = []
            normal = []
            for p in range(1, len(toks) - 1):
                w = toks[p]
                if not is_clean_ru_word(w):
                    continue
                if w in priority_words or w.endswith("тся") or w.endswith("ться") or len(w) <= 3:
                    hard.append(p)
                elif len(w) >= 5:
                    normal.append(p)
            if not hard and not normal:
                continue
            pos = rng.choice(hard) if (hard and (not normal or rng.random() < 0.55)) else rng.choice(normal)
            left = toks[max(0, pos - CTX_LEFT):pos]
            tgt = toks[pos]
            right_full = toks[pos + 1:pos + 5]
            bucket.append((left, tgt, right_full))
    # Interleave evenly across sources up to n_target
    print("Source buckets:", {k: len(v) for k, v in by_src.items()}, flush=True)
    out = []
    for k in by_src:
        rng.shuffle(by_src[k])
    keys = sorted(by_src.keys())
    idx = {k: 0 for k in keys}
    while len(out) < n_target:
        progressed = False
        for k in keys:
            if idx[k] < len(by_src[k]) and len(out) < n_target:
                out.append(by_src[k][idx[k]])
                idx[k] += 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(out)
    return out


def extract_teacher_v2(model_name: str, samples, out_json: Path, batch_size: int = 256, top_k: int = 12):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading teacher {model_name} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mlm = AutoModelForMaskedLM.from_pretrained(model_name, dtype=torch.float16, local_files_only=True).to(device).eval()
    mask_id = tok.mask_token_id
    mask_tok = tok.mask_token

    id2word = {}
    for tid in range(len(tok)):
        piece = tok.convert_ids_to_tokens(tid)
        if not piece or piece.startswith("##") or piece.startswith("["):
            continue
        pw = norm_word(piece)
        if is_clean_ru_word(pw):
            id2word[tid] = pw
    valid_ids_t = torch.tensor(sorted(id2word.keys()), device=device, dtype=torch.long)
    print(f"Valid single-word teacher tokens: {len(id2word)}", flush=True)

    t0 = time.time()
    written = 0
    with out_json.open("w", encoding="utf-8") as fw:
        for s in range(0, len(samples), batch_size):
            chunk = samples[s:s + batch_size]
            texts = [
                (" ".join(l) + f" {mask_tok} " + " ".join(rf)).strip()
                for l, _, rf in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=48).to(device)
            with torch.no_grad():
                logits = mlm(**enc).logits
            input_ids = enc["input_ids"]
            for bi, (left, tgt, rf) in enumerate(chunk):
                mpos = (input_ids[bi] == mask_id).nonzero(as_tuple=False)
                if mpos.numel() == 0:
                    continue
                pos = int(mpos[0, 0].item())
                row = logits[bi, pos, valid_ids_t]
                vals, idxs = torch.topk(row.float(), k=top_k)
                words = [id2word[int(valid_ids_t[j].item())] for j in idxs.tolist()]
                fw.write(json.dumps({
                    "l": left, "t": tgt, "r": rf[0] if rf else "",
                    "tw": words, "tl": [round(float(v), 3) for v in vals.tolist()],
                }, ensure_ascii=False) + "\n")
                written += 1
            if (s // batch_size) % 100 == 0:
                print(f"  teacher {s}/{len(samples)} written={written} ({time.time()-t0:.1f}s)", flush=True)
    print(f"Saved {written} teacher samples to {out_json} in {time.time()-t0:.1f}s", flush=True)


def encode_word_tensor_b(words: list[str], w2i_cache, slot_ids_list, slot_wts_list, wb: int, sb: int):
    ids = []
    for w in words:
        wid = w2i_cache.get(w)
        if wid is None:
            wid = len(slot_ids_list)
            w2i_cache[w] = wid
            sid = [0] * MAX_SLOTS
            swt = [0.0] * MAX_SLOTS
            wi1, ws1, wi2, ws2 = word_signed_slots_b(w, wb)
            sid[0] = wi1; swt[0] = 0.5 * ws1
            sid[1] = wi2; swt[1] = 0.5 * ws2
            shs = subword_hashes(w)
            if shs:
                sw = 0.5 / len(shs)
                p = 2
                for h in shs:
                    si1, ss1, si2, ss2 = hash_to_signed_pair(h, sb - 1)
                    sid[p] = wb + si1; swt[p] = sw * ss1
                    sid[p + 1] = wb + si2; swt[p + 1] = sw * ss2
                    p += 2
            slot_ids_list.append(sid)
            slot_wts_list.append(swt)
        ids.append(wid)
    return ids


def finetune_student_v2(base_pt: Path, teacher_jsonl: Path, out_bin: Path, epochs: int = 3, temp: float = 2.0, lr: float = 4.5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(base_pt, map_location="cpu", weights_only=False)
    ad = ck["args"]
    wb = ad["word_buckets"]
    sb = ad["sub_buckets"]
    model = S3ModelV2(
        dim=ad["dim"], hid=ad["hid"], right_hid=ad["right_hid"],
        word_buckets=wb, sub_buckets=sb,
    ).to(device)
    model.load_state_dict(ck["state_dict"])

    w2i_c: dict[str, int] = {"<PAD>": PAD_ID, "<BOS>": BOS_ID, "<EOS>": EOS_ID}
    slot_ids_list = [[0] * MAX_SLOTS for _ in range(SPECIAL_N)]
    slot_wts_list = [[0.0] * MAX_SLOTS for _ in range(SPECIAL_N)]

    def enc_w(ws):
        return encode_word_tensor_b(ws, w2i_c, slot_ids_list, slot_wts_list, wb, sb)

    rows = []
    with teacher_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            tw = obj["tw"]
            tl = obj["tl"]
            if not tw:
                continue
            l_toks = obj["l"][-CTX_LEFT:]
            l_ids = [PAD_ID] * CTX_LEFT
            for i, w in enumerate(l_toks):
                l_ids[CTX_LEFT - len(l_toks) + i] = enc_w([w])[0]
            if not l_toks:
                l_ids[CTX_LEFT - 1] = BOS_ID
            r_id = enc_w([obj["r"]])[0] if obj["r"] else EOS_ID
            t_id = enc_w([obj["t"]])[0]
            tw_ids = enc_w(tw)
            rows.append((l_ids, r_id, t_id, tw_ids, tl))

    # Also load 36k English anchor rows so EN never degrades during RU distillation!
    en_rows = []
    rng = random.Random(99)
    with (CACHE / "train_en.txt").open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            _, text = line.rstrip("\n").split("\t", 1)
            toks = [norm_word(t) for t in text.split()]
            if len(toks) < 4:
                continue
            p = rng.randrange(1, len(toks) - 1)
            l_toks = toks[max(0, p - CTX_LEFT):p]
            l_ids = [PAD_ID] * CTX_LEFT
            for i, w in enumerate(l_toks):
                l_ids[CTX_LEFT - len(l_toks) + i] = enc_w([w])[0]
            r_id = enc_w([toks[p + 1]])[0]
            t_id = enc_w([toks[p]])[0]
            en_rows.append((l_ids, r_id, t_id))
            if len(en_rows) >= 36_000:
                break

    print(f"Distill RU rows: {len(rows)} | EN anchor rows: {len(en_rows)} | unique words: {len(slot_ids_list)}", flush=True)
    slot_ids = torch.tensor(slot_ids_list, dtype=torch.int32, device=device)
    slot_wts = torch.tensor(slot_wts_list, dtype=torch.float16, device=device)

    L_arr = np.array([x[0] for x in rows], dtype=np.int32)
    R_arr = np.array([x[1] for x in rows], dtype=np.int32)
    T_arr = np.array([x[2] for x in rows], dtype=np.int32)
    TW_arr = np.array([x[3] for x in rows], dtype=np.int32)
    TL_arr = np.array([x[4] for x in rows], dtype=np.float32)

    EL_arr = np.array([x[0] for x in en_rows], dtype=np.int32)
    ER_arr = np.array([x[1] for x in en_rows], dtype=np.int32)
    ET_arr = np.array([x[2] for x in en_rows], dtype=np.int32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    B = 512
    steps = len(rows) // B
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps), eta_min=lr * 0.1)

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(rows))
        loss_sum = 0.0
        t0 = time.time()
        for step in range(steps):
            idx = perm[step * B:(step + 1) * B]
            bl = torch.from_numpy(L_arr[idx]).to(device)
            br = torch.from_numpy(R_arr[idx]).to(device)
            bt = torch.from_numpy(T_arr[idx]).to(device)
            btw = torch.from_numpy(TW_arr[idx]).to(device)
            btl = torch.from_numpy(TL_arr[idx]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_l = model.embed_ids(bl, slot_ids, slot_wts, qat=True)
                x_r = model.embed_ids(br, slot_ids, slot_wts, qat=True)
                x_tw = model.embed_ids(btw, slot_ids, slot_wts, qat=True)
                x_t = model.embed_ids(bt, slot_ids, slot_wts, qat=True)
                q_l, q_bi = model.encode_context(x_l, x_r, bl != PAD_ID, qat=True)
                e_tw = model.encode_target(x_tw, qat=True)
                e_t = model.encode_target(x_t, qat=True)
                sc_l = model.log_scale_l.exp().clamp(2.0, 40.0)
                sc_bi = model.log_scale_bi.exp().clamp(2.0, 40.0)

                s_bi = (q_bi.unsqueeze(1) * e_tw).sum(dim=-1).float() * sc_bi.float()
                s_l = (q_l.unsqueeze(1) * e_tw).sum(dim=-1).float() * sc_l.float()

                p_teacher = F.softmax(btl / temp, dim=-1)
                kl_bi = F.kl_div(F.log_softmax(s_bi / temp, dim=-1), p_teacher, reduction="batchmean") * (temp * temp)
                kl_l = F.kl_div(F.log_softmax(s_l / temp, dim=-1), p_teacher, reduction="batchmean") * (temp * temp)

                ib_bi = (q_bi @ e_t.t()).float() * sc_bi.float()
                same = (bt.unsqueeze(1) == bt.unsqueeze(0)); same.fill_diagonal_(False)
                ib_bi = ib_bi.masked_fill(same, -1e4)
                ce = F.cross_entropy(ib_bi, torch.arange(B, device=device))
                loss = 0.45 * kl_bi + 0.30 * kl_l + 0.25 * ce

                # Every 5th step add English anchor CE so EN stays crisp
                if step % 5 == 0:
                    eidx = np.random.randint(0, len(en_rows), size=256)
                    ebl = torch.from_numpy(EL_arr[eidx]).to(device)
                    ebr = torch.from_numpy(ER_arr[eidx]).to(device)
                    ebt = torch.from_numpy(ET_arr[eidx]).to(device)
                    ex_l = model.embed_ids(ebl, slot_ids, slot_wts, qat=True)
                    ex_r = model.embed_ids(ebr, slot_ids, slot_wts, qat=True)
                    ex_t = model.embed_ids(ebt, slot_ids, slot_wts, qat=True)
                    eq_l, eq_bi = model.encode_context(ex_l, ex_r, ebl != PAD_ID, qat=True)
                    ee_t = model.encode_target(ex_t, qat=True)
                    e_ib = (eq_bi @ ee_t.t()).float() * sc_bi.float()
                    esame = (ebt.unsqueeze(1) == ebt.unsqueeze(0)); esame.fill_diagonal_(False)
                    e_ib = e_ib.masked_fill(esame, -1e4)
                    loss = loss + 0.20 * F.cross_entropy(e_ib, torch.arange(256, device=device))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
        print(f"Distill ep {ep}/{epochs}: loss={loss_sum/max(steps,1):.4f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "args": ad}, out_bin.with_suffix(".pt"))
    nb = export_st9n_v2(model, out_bin)
    print(f"Exported distilled S3-v2 to {out_bin}: {nb:,} bytes ({nb/(1024*1024):.3f} MiB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=str(CACHE / "rubert-base"))
    ap.add_argument("--n-samples", type=int, default=240_000)
    ap.add_argument("--cache-jsonl", default=str(CACHE / "rubert_teacher_v2.jsonl"))
    ap.add_argument("--base-pt", default=str(CKPT / "s3_v2.pt"))
    ap.add_argument("--out-bin", default=str(CKPT / "s3_v2_distilled.bin"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()

    cache_p = Path(args.cache_jsonl)
    if not args.skip_extract or not cache_p.exists():
        samples = sample_hard_contexts_v2(CACHE / "train_ru.txt", args.n_samples)
        print(f"Sampled {len(samples)} full-sentence RU contexts for RuBERT teacher v2", flush=True)
        extract_teacher_v2(args.teacher, samples, cache_p)
    finetune_student_v2(Path(args.base_pt), cache_p, Path(args.out_bin), epochs=args.epochs)


if __name__ == "__main__":
    main()
