"""Build strictly held-out blind eval set `data/eval/suite/ru_split_merge_hyphen.jsonl`.

Covers:
1. Real split / missing-hyphen / merge examples from RuSpellGold (never in train/dev).
2. Held-out chat split & hyphen cases from `test_ru.txt` (merging two adjacent tokens, or stripping `-`).
3. Hard clean negatives from `test_ru.txt` (real compound words that must NOT be split, and real
   2-word pairs that must NOT be merged).
"""
from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUSPELL = ROOT / "data" / "eval" / "ruspellgold" / "test.json"
TEST_RU = ROOT / "tools" / "v3" / "cache" / "test_ru.txt"
OUT = ROOT / "data" / "eval" / "suite" / "ru_split_merge_hyphen.jsonl"

RE_HYPH_TOK = re.compile(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*")


def norm_yo(s: str) -> str:
    return s.lower().replace("ё", "е")


def is_cyr(s: str) -> bool:
    return bool(s) and all(("а" <= c <= "я") or c == "ё" or c == "-" for c in s.lower())


def main() -> None:
    rng = random.Random(2026123104)
    rows: list[dict] = []

    # 1. Extract genuine split / missing-hyphen / merge cases directly from RuSpellGold
    rs_counts = {"rsg_split": 0, "rsg_hyphen": 0, "rsg_merge": 0}
    with RUSPELL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            domain = obj.get("domain", "unk")
            st = RE_HYPH_TOK.findall(obj["source"].lower())
            ct = RE_HYPH_TOK.findall(obj["correction"].lower())
            sm = difflib.SequenceMatcher(a=st, b=ct)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag != "replace":
                    continue
                if (i2 - i1) == 1 and (j2 - j1) == 2:
                    src_w = st[i1]
                    c1, c2 = ct[j1], ct[j1 + 1]
                    if norm_yo(src_w) == norm_yo(c1 + c2) and "-" not in src_w and is_cyr(src_w):
                        rows.append({
                            "domain": domain, "kind": "rsg_split",
                            "left": st[max(0, i1 - 4):i1],
                            "typed": src_w,
                            "right": st[i1 + 1:i1 + 2],
                            "expected": f"{c1} {c2}",
                            "gap_ms": 160,
                        })
                        rs_counts["rsg_split"] += 1
                elif (i2 - i1) == 1 and (j2 - j1) == 1:
                    src_w, cor_w = st[i1], ct[j1]
                    if "-" in cor_w and "-" not in src_w and norm_yo(cor_w.replace("-", "")) == norm_yo(src_w):
                        rows.append({
                            "domain": domain, "kind": "rsg_hyphen",
                            "left": st[max(0, i1 - 4):i1],
                            "typed": src_w,
                            "right": st[i1 + 1:i1 + 2],
                            "expected": cor_w,
                            "gap_ms": 160,
                        })
                        rs_counts["rsg_hyphen"] += 1
                elif (i2 - i1) == 2 and (j2 - j1) == 1:
                    s1, s2 = st[i1], st[i1 + 1]
                    cor_w = ct[j1]
                    if norm_yo(s1 + s2) == norm_yo(cor_w.replace("-", "")) and is_cyr(cor_w):
                        # Look-back merge case: prev=s1, curr=s2 -> expected=cor_w (no space!)
                        rows.append({
                            "domain": domain, "kind": "rsg_merge",
                            "left": st[max(0, i1 - 4):i1] + [s1],
                            "typed": s2,
                            "right": st[i2:i2 + 1],
                            "expected": cor_w,
                            "merge_prev": s1,
                            "gap_ms": 160,
                        })
                        rs_counts["rsg_merge"] += 1
    print("RuSpellGold split/hyphen/merge:", rs_counts)

    # 2. Load known vocab to build held-out chat split/hyphen cases + hard clean negatives
    known = set()
    hyphen_known = set()
    with (ROOT / "data" / "raw" / "ru_full.txt").open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ps = line.split()
            if len(ps) >= 2 and ps[1].isdigit() and int(ps[1]) >= 40:
                w = norm_yo(ps[0])
                if "-" in w:
                    if not w.startswith("-") and not w.endswith("-") and all(c == "-" or ("а" <= c <= "я") for c in w):
                        hyphen_known.add(w)
                elif w.isalpha():
                    known.add(w)

    sents = []
    with TEST_RU.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            src, text = line.rstrip("\n").split("\t", 1)
            toks = text.split()
            if len(toks) >= 4:
                sents.append((src, toks))
    rng.shuffle(sents)

    # Synthetic chat split (2 adjacent valid words glued together, glued form NOT in known!)
    chat_splits = 0
    chat_clean_long = 0
    chat_hyphen = 0
    for src, toks in sents:
        if chat_splits < 1500:
            for i in range(len(toks) - 1):
                w1, w2 = norm_yo(toks[i]), norm_yo(toks[i + 1])
                if not (w1.isalpha() and w2.isalpha()):
                    continue
                if len(w1) < 2 or len(w2) < 2 or len(w1) + len(w2) < 5 or len(w1) + len(w2) > 16:
                    continue
                glued = w1 + w2
                if w1 in known and w2 in known and glued not in known:
                    if rng.random() < 0.04:
                        rows.append({
                            "domain": src, "kind": "chat_split",
                            "left": toks[max(0, i - 4):i],
                            "typed": glued,
                            "right": toks[i + 2:i + 3],
                            "expected": f"{w1} {w2}",
                            "gap_ms": 160,
                        })
                        chat_splits += 1
                        break
        # Hard clean negatives: real long Russian words (len >= 6) that can be partitioned into 2 known words
        # e.g. `паровоз` (`пар` + `овоз`), `потому` (`по` + `тому`), `нельзя`, `никогда` -> MUST NOT SPLIT!
        if chat_clean_long < 2000:
            for i, raw_w in enumerate(toks):
                w = norm_yo(raw_w)
                if len(w) >= 6 and len(w) <= 14 and w.isalpha() and w in known:
                    can_part = any((w[:k] in known and w[k:] in known) for k in range(2, len(w) - 1))
                    if can_part and rng.random() < 0.08:
                        rows.append({
                            "domain": src, "kind": "clean_nosplit",
                            "left": toks[max(0, i - 4):i],
                            "typed": w,
                            "right": toks[i + 1:i + 2],
                            "expected": w,
                            "gap_ms": 160,
                        })
                        chat_clean_long += 1
                        break
        if chat_splits >= 1500 and chat_clean_long >= 2000:
            break

    # Held-out hyphen cases: find top common hyphenated words in RuSpellGold/corpora (`что-то`, `кто-то`, `из-за`, `какой-то`, `все-таки`, `по-моему`, etc.)
    # Actually extract real sentences containing hyphenated words from raw `test_ru`? Wait: `test_ru.txt` stripped hyphens,
    # so pull clean hyphen contexts from RuSpellGold equal tokens (ZERO leak: RuSpellGold is eval-only!).
    with RUSPELL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            domain = obj.get("domain", "unk")
            st = RE_HYPH_TOK.findall(obj["correction"].lower())
            for i, tok in enumerate(st):
                if "-" in tok and tok.count("-") == 1:
                    bare = norm_yo(tok.replace("-", ""))
                    if norm_yo(tok) in hyphen_known and bare not in known and len(bare) >= 4:
                        rows.append({
                            "domain": domain, "kind": "rsg_synth_hyphen",
                            "left": st[max(0, i - 4):i],
                            "typed": bare,
                            "right": st[i + 1:i + 2],
                            "expected": tok,
                            "gap_ms": 160,
                        })
                        chat_hyphen += 1

    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {OUT} (chat_split={chat_splits}, clean_nosplit={chat_clean_long}, rsg_synth_hyphen={chat_hyphen})")


if __name__ == "__main__":
    main()
