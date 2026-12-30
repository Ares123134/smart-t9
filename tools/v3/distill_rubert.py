"""Cross-Architecture Teacher Distillation: extract soft `[MASK]` top-K distributions from
`DeepPavlov/rubert-base-cased` (or `ai-forever/ruBert-base`) on hard TRAIN-only contexts,
then fine-tune our 3.6 MB `S3` student with KL + contrastive InfoNCE (zero extra runtime bytes!).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import sys, types
import numpy as np
import torch
import torch.nn.functional as F
import transformers.utils.import_utils as _iu
_iu.is_torchaudio_available = lambda: False
sys.modules["torchaudio"] = types.ModuleType("torchaudio")
from transformers import AutoModelForMaskedLM, AutoTokenizer

from s3_features import norm_word, subword_hashes, hash_to_signed_pair, word_signed_slots, SUB_BUCKETS, WORD_BUCKETS
from train_s3 import S3Model, MAX_SLOTS, PAD_ID, BOS_ID, EOS_ID, SPECIAL_N, export_st9n

CACHE = Path(__file__).resolve().parent / "cache"
CKPT = Path(__file__).resolve().parent / "ckpt"


def is_clean_ru_word(w: str) -> bool:
    return 1 <= len(w) <= 22 and all("а" <= c <= "я" or c == "ё" for c in w)


def sample_hard_contexts(train_path: Path, n_target: int = 60_000, seed: int = 123) -> list[tuple[list[str], str, str]]:
    """Sample informative Russian contexts (short particles, prepositions, -тся/-ться, verbs, nouns)."""
    rng = random.Random(seed)
    out = []
    priority_words = {
        "не", "ни", "на", "но", "то", "да", "за", "по", "до", "от", "из", "в", "во", "с", "со",
        "к", "ко", "о", "об", "у", "и", "а", "я", "ты", "он", "она", "мы", "вы", "они", "бы", "же", "ли",
        "течение", "течении", "тоже", "также", "что", "чтобы", "потому", "как", "если", "когда",
    }
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            _, text = line.rstrip("\n").split("\t", 1)
            toks = [norm_word(t) for t in text.split()]
            if len(toks) < 4:
                continue
            # Pick 1 target position per sentence (favor hard grammar/short words!)
            cands = []
            for p in range(1, len(toks) - 1):
                w = toks[p]
                if not is_clean_ru_word(w):
                    continue
                if w in priority_words or w.endswith("тся") or w.endswith("ться") or len(w) <= 3:
                    cands.append((p, 3))
                elif len(w) >= 4:
                    cands.append((p, 1))
            if not cands:
                continue
            if rng.random() > 0.12:
                continue
            # Weighted choice
            p_hard = [x[0] for x in cands if x[1] == 3]
            if p_hard and rng.random() < 0.65:
                pos = rng.choice(p_hard)
            else:
                pos = rng.choice([x[0] for x in cands])
            left = toks[max(0, pos - 4):pos]
            tgt = toks[pos]
            right = toks[pos + 1] if pos + 1 < len(toks) else ""
            out.append((left, tgt, right))
            if len(out) >= n_target:
                break
    return out


def extract_teacher(model_name: str, samples: list[tuple[list[str], str, str]], out_json: Path, batch_size: int = 128, top_k: int = 12):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading teacher {model_name} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    mlm = AutoModelForMaskedLM.from_pretrained(model_name, dtype=torch.float16, local_files_only=True).to(device).eval()
    mask_id = tok.mask_token_id
    mask_tok = tok.mask_token

    # Filter vocab tokens that are clean single Russian words (no ## subwords, no punct)
    id2word = {}
    for tid in range(len(tok)):
        piece = tok.convert_ids_to_tokens(tid)
        if not piece or piece.startswith("##") or piece.startswith("["):
            continue
        pw = norm_word(piece)
        if is_clean_ru_word(pw):
            id2word[tid] = pw
    valid_ids_t = torch.tensor(sorted(id2word.keys()), device=device, dtype=torch.long)
    print(f"Valid clean single-word teacher tokens: {len(id2word)}", flush=True)

    t0 = time.time()
    written = 0
    with out_json.open("w", encoding="utf-8") as fw:
        for s in range(0, len(samples), batch_size):
            chunk = samples[s:s + batch_size]
            texts = [
                (" ".join(l) + f" {mask_tok} " + r).strip()
                for l, _, r in chunk
            ]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
            with torch.no_grad():
                logits = mlm(**enc).logits  # [B, L, V]
            input_ids = enc["input_ids"]
            for bi, (left, tgt, right) in enumerate(chunk):
                mpos = (input_ids[bi] == mask_id).nonzero(as_tuple=False)
                if mpos.numel() == 0:
                    continue
                pos = int(mpos[0, 0].item())
                row = logits[bi, pos, valid_ids_t]
                vals, idxs = torch.topk(row.float(), k=top_k)
                words = [id2word[int(valid_ids_t[j].item())] for j in idxs.tolist()]
                # Ensure true target is always included at index 0 if missing? Store separately.
                fw.write(json.dumps({
                    "l": left, "t": tgt, "r": right,
                    "tw": words, "tl": [round(float(v), 3) for v in vals.tolist()],
                }, ensure_ascii=False) + "\n")
                written += 1
            if (s // batch_size) % 100 == 0:
                print(f"  teacher {s}/{len(samples)} written={written} ({time.time()-t0:.1f}s)", flush=True)
    print(f"Saved {written} teacher samples to {out_json} in {time.time()-t0:.1f}s", flush=True)


def encode_word_tensor(words: list[str], w2i_cache: dict[str, int], slot_ids_list: list, slot_wts_list: list):
    ids = []
    for w in words:
        wid = w2i_cache.get(w)
        if wid is None:
            wid = len(slot_ids_list)
            w2i_cache[w] = wid
            sid = [0] * MAX_SLOTS
            swt = [0.0] * MAX_SLOTS
            wi1, ws1, wi2, ws2 = word_signed_slots(w)
            sid[0] = wi1; swt[0] = 0.5 * ws1
            sid[1] = wi2; swt[1] = 0.5 * ws2
            shs = subword_hashes(w)
            if shs:
                sw = 0.5 / len(shs)
                p = 2
                for h in shs:
                    si1, ss1, si2, ss2 = hash_to_signed_pair(h, SUB_BUCKETS - 1)
                    sid[p] = WORD_BUCKETS + si1; swt[p] = sw * ss1
                    sid[p + 1] = WORD_BUCKETS + si2; swt[p + 1] = sw * ss2
                    p += 2
            slot_ids_list.append(sid)
            slot_wts_list.append(swt)
        ids.append(wid)
    return ids


def finetune_student(base_pt: Path, teacher_jsonl: Path, out_bin: Path, epochs: int = 3, temp: float = 2.0, lr: float = 5e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(base_pt, map_location="cpu", weights_only=False)
    args_d = ck["args"]
    model = S3Model(dim=args_d["dim"], hid=args_d["hid"], right_hid=args_d["right_hid"]).to(device)
    model.load_state_dict(ck["state_dict"])

    w2i_c: dict[str, int] = {"<PAD>": PAD_ID, "<BOS>": BOS_ID, "<EOS>": EOS_ID}
    slot_ids_list = [[0] * MAX_SLOTS for _ in range(SPECIAL_N)]
    slot_wts_list = [[0.0] * MAX_SLOTS for _ in range(SPECIAL_N)]

    rows = []
    with teacher_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            tw = obj["tw"]
            tl = obj["tl"]
            if not tw:
                continue
            l_toks = obj["l"][-4:]
            l_ids = [PAD_ID] * 4
            for i, w in enumerate(l_toks):
                l_ids[4 - len(l_toks) + i] = encode_word_tensor([w], w2i_c, slot_ids_list, slot_wts_list)[0]
            if not l_toks:
                l_ids[3] = BOS_ID
            r_id = encode_word_tensor([obj["r"]], w2i_c, slot_ids_list, slot_wts_list)[0] if obj["r"] else EOS_ID
            t_id = encode_word_tensor([obj["t"]], w2i_c, slot_ids_list, slot_wts_list)[0]
            tw_ids = encode_word_tensor(tw, w2i_c, slot_ids_list, slot_wts_list)
            rows.append((l_ids, r_id, t_id, tw_ids, tl))

    print(f"Distill rows: {len(rows)} | unique words encoded: {len(slot_ids_list)}", flush=True)
    slot_ids = torch.tensor(slot_ids_list, dtype=torch.int32, device=device)
    slot_wts = torch.tensor(slot_wts_list, dtype=torch.float16, device=device)

    K = len(rows[0][3])
    L_arr = np.array([x[0] for x in rows], dtype=np.int32)
    R_arr = np.array([x[1] for x in rows], dtype=np.int32)
    T_arr = np.array([x[2] for x in rows], dtype=np.int32)
    TW_arr = np.array([x[3] for x in rows], dtype=np.int32)
    TL_arr = np.array([x[4] for x in rows], dtype=np.float32)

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
            btw = torch.from_numpy(TW_arr[idx]).to(device)   # [B, K]
            btl = torch.from_numpy(TL_arr[idx]).to(device)   # [B, K]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # Use QAT on all distill epochs so INT4 bank stays crystal sharp!
                x_l = model.embed_ids(bl, slot_ids, slot_wts, qat=True)
                x_r = model.embed_ids(br, slot_ids, slot_wts, qat=True)
                x_tw = model.embed_ids(btw, slot_ids, slot_wts, qat=True)
                x_t = model.embed_ids(bt, slot_ids, slot_wts, qat=True)
                q_l, q_bi = model.encode_context(x_l, x_r, bl != PAD_ID, qat=True)
                e_tw = model.encode_target(x_tw, qat=True)  # [B, K, D]
                e_t = model.encode_target(x_t, qat=True)    # [B, D]
                sc_l = model.log_scale_l.exp().clamp(2.0, 40.0)
                sc_bi = model.log_scale_bi.exp().clamp(2.0, 40.0)

                s_bi = (q_bi.unsqueeze(1) * e_tw).sum(dim=-1).float() * sc_bi.float()  # [B, K]
                s_l = (q_l.unsqueeze(1) * e_tw).sum(dim=-1).float() * sc_l.float()    # [B, K]

                # KL distillation against RuBERT-base soft distribution
                p_teacher = F.softmax(btl / temp, dim=-1)
                kl_bi = F.kl_div(F.log_softmax(s_bi / temp, dim=-1), p_teacher, reduction="batchmean") * (temp * temp)
                kl_l = F.kl_div(F.log_softmax(s_l / temp, dim=-1), p_teacher, reduction="batchmean") * (temp * temp)

                # Anchor true target against in-batch negatives so true live words stay sharp!
                ib_bi = (q_bi @ e_t.t()).float() * sc_bi.float()
                same = (bt.unsqueeze(1) == bt.unsqueeze(0)); same.fill_diagonal_(False)
                ib_bi = ib_bi.masked_fill(same, -1e4)
                ce = F.cross_entropy(ib_bi, torch.arange(B, device=device))

                loss = 0.45 * kl_bi + 0.30 * kl_l + 0.25 * ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
        print(f"Distill ep {ep}/{epochs} ({time.time()-t0:.1f}s) loss={loss_sum/max(steps,1):.4f}", flush=True)

    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "args": args_d}, out_bin.with_suffix(".pt"))
    nb = export_st9n(model, out_bin)
    print(f"Exported distilled {out_bin} ({nb/1e6:.3f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["extract", "finetune"], required=True)
    ap.add_argument("--teacher", default="ai-forever/ruBert-base")
    ap.add_argument("--samples", type=int, default=60_000)
    ap.add_argument("--teacher-file", default=str(CACHE / "rubert_teacher.jsonl"))
    ap.add_argument("--base-pt", default=str(CKPT / "s3_neural.pt"))
    ap.add_argument("--out-bin", default=str(CKPT / "s3_neural_distilled.bin"))
    args = ap.parse_args()

    if args.mode == "extract":
        samples = sample_hard_contexts(CACHE / "train_ru.txt", n_target=args.samples)
        print(f"Sampled {len(samples)} hard contexts", flush=True)
        extract_teacher(args.teacher, samples, Path(args.teacher_file))
    else:
        finetune_student(Path(args.base_pt), Path(args.teacher_file), Path(args.out_bin))


if __name__ == "__main__":
    main()
