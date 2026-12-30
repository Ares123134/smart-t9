"""Clean open Russian/English dialogue corpora into strict train/dev/test splits.

Leak-free guarantees:
- RuSpellGold (all 1,711 sentences) is NEVER included in train/dev/test; any normalized
  matching sentence is explicitly dropped.
- Threads (2ch_2024), episodes (Taiga Subtitles), and official DailyDialog splits are
  grouped as units before hashing into train (90%) / dev (5%) / test (5%).
- Outputs live word frequencies & doc frequencies strictly from TRAIN ONLY.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CORPORA = ROOT / "data" / "corpora"
RUSPELL = ROOT / "data" / "eval" / "ruspellgold" / "test.json"
OUT = ROOT / "tools" / "v3" / "cache"
OUT.mkdir(parents=True, exist_ok=True)

RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_POST_REF = re.compile(r">>\d+(?:\s*\(OP\))?")
RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")
RE_TOKEN_RU = re.compile(r"[а-яёА-ЯЁ]+")
RE_TOKEN_ANY = re.compile(r"[а-яёА-ЯЁa-zA-Z]+")
RE_NORM_KEY = re.compile(r"[^а-яa-z0-9]+")


def norm_dedup_key(s: str) -> str:
    return RE_NORM_KEY.sub(" ", s.lower().replace("ё", "е")).strip()


def bucket_100(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8", "ignore"), digest_size=8).digest()
    return int.from_bytes(h, "little") % 100


def split_name(key: str) -> str:
    b = bucket_100(key)
    if b < 90:
        return "train"
    if b < 95:
        return "dev"
    return "test"


def load_ruspell_blacklist() -> set[str]:
    bl: set[str] = set()
    if not RUSPELL.exists():
        return bl
    with RUSPELL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for k in ("source", "correction"):
                nk = norm_dedup_key(obj.get(k, ""))
                if nk:
                    bl.add(nk)
                # Also blacklist individual sentences inside multi-sentence RuSpellGold entries
                for part in RE_SENT_SPLIT.split(obj.get(k, "")):
                    pk = norm_dedup_key(part)
                    if len(pk) >= 16:
                        bl.add(pk)
    return bl


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(raw)
    s = RE_HTML_TAG.sub(" ", s)
    s = RE_URL.sub(" ", s)
    s = RE_POST_REF.sub(" ", s)
    s = s.replace("\\-", " ").replace("→", " ").replace(">", " ")
    s = s.replace("\u00a0", " ").replace("\r", "\n")
    return s


def extract_clean_tokens(sent: str, lang: str) -> list[str] | None:
    """Keep natural conversational token sequences (no spam, URLs, junk markup)."""
    toks = RE_TOKEN_ANY.findall(sent.lower())
    n = len(toks)
    if n < 3 or n > 42:
        return None
    # Drop lines with very long junk tokens or too many 1-letter fragments
    if any(len(t) > 28 for t in toks):
        return None
    if lang == "ru":
        cyr_toks = sum(1 for t in toks if any("а" <= c <= "я" or c == "ё" for c in t))
        if cyr_toks * 10 < n * 7:
            return None
        # Reject pure mixed-script tokens inside sentences (code/homoglyph noise)
        cleaned = []
        for t in toks:
            has_c = any("а" <= c <= "я" or c == "ё" for c in t)
            has_l = any("a" <= c <= "z" for c in t)
            if has_c and has_l:
                return None
            cleaned.append(t)
        return cleaned
    else:
        lat_toks = sum(1 for t in toks if t.isascii() and t.isalpha())
        if lat_toks != n:
            return None
        return toks


def main() -> None:
    t0 = time.time()
    blacklist = load_ruspell_blacklist()
    print(f"RuSpellGold blacklist keys: {len(blacklist)}", flush=True)

    seen_ru: set[int] = set()
    seen_en: set[int] = set()

    files_ru = {
        "train": (OUT / "train_ru.txt").open("w", encoding="utf-8"),
        "dev": (OUT / "dev_ru.txt").open("w", encoding="utf-8"),
        "test": (OUT / "test_ru.txt").open("w", encoding="utf-8"),
    }
    files_en = {
        "train": (OUT / "train_en.txt").open("w", encoding="utf-8"),
        "dev": (OUT / "dev_en.txt").open("w", encoding="utf-8"),
        "test": (OUT / "test_en.txt").open("w", encoding="utf-8"),
    }

    counts_ru = Counter()
    counts_en = Counter()
    src_stats = Counter()
    live_ru_word = Counter()
    live_ru_docs = Counter()
    live_en_word = Counter()

    def emit_ru(raw_text: str, sp: str, src: str, max_sents: int = 10000000) -> int:
        if src_stats[src] >= max_sents:
            return 0
        txt = clean_text(raw_text)
        added = 0
        for part in RE_SENT_SPLIT.split(txt):
            part = part.strip(" \t—–-•*\"'«»()[]")
            if len(part) < 10 or len(part) > 360:
                continue
            toks = extract_clean_tokens(part, "ru")
            if not toks:
                continue
            # Require at least one normal-length word (>= 3 chars)
            if not any(len(t) >= 3 for t in toks):
                continue
            dk = norm_dedup_key(" ".join(toks))
            if not dk or dk in blacklist:
                continue
            dh = int.from_bytes(hashlib.blake2b(dk.encode("utf-8"), digest_size=8).digest(), "little")
            if dh in seen_ru:
                continue
            seen_ru.add(dh)
            # Store normalized yo-preserved lowercase tokens separated by single space
            line = " ".join(toks)
            files_ru[sp].write(f"{src}\t{line}\n")
            counts_ru[sp] += 1
            src_stats[src] += 1
            added += 1
            if sp == "train":
                uniq = set()
                for t in toks:
                    nt = t.replace("ё", "е")
                    live_ru_word[nt] += 1
                    uniq.add(nt)
                for nt in uniq:
                    live_ru_docs[nt] += 1
            if src_stats[src] >= max_sents:
                break
        return added

    def emit_en(raw_text: str, sp: str, src: str) -> None:
        txt = clean_text(raw_text)
        for part in RE_SENT_SPLIT.split(txt):
            part = part.strip(" \t—–-•*\"'()[]")
            if len(part) < 8 or len(part) > 320:
                continue
            toks = extract_clean_tokens(part, "en")
            if not toks:
                continue
            dk = " ".join(toks)
            dh = int.from_bytes(hashlib.blake2b(dk.encode("utf-8"), digest_size=8).digest(), "little")
            if dh in seen_en:
                continue
            seen_en.add(dh)
            files_en[sp].write(f"{src}\t{dk}\n")
            counts_en[sp] += 1
            src_stats[src] += 1
            if sp == "train":
                for t in toks:
                    live_en_word[t] += 1

    # 1. Toxic_Russian_Comments (Pikabu / OK / 2ch — uncensored everyday RU + profanity/slang)
    for fn in ("toxic_ru_train.jsonl", "toxic_ru_test.jsonl"):
        p = CORPORA / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = obj.get("text", "")
                sp = split_name(norm_dedup_key(txt))
                emit_ru(txt, sp, "toxic")
    print(f"[toxic] total={src_stats['toxic']} elapsed={time.time()-t0:.1f}s", flush=True)

    # 2. 2ch_2024_0.parquet (grouped by thread!)
    p24 = CORPORA / "2ch_2024_0.parquet"
    if p24.exists():
        pf = pq.ParquetFile(p24)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["timestamp", "board_name", "conversation"])
            ts_col = tbl["timestamp"].to_pylist()
            conv_col = tbl["conversation"].to_pylist()
            for ts, conv in zip(ts_col, conv_col):
                if not conv:
                    continue
                sp = split_name(f"2ch24:{ts}:{len(conv)}")
                for msg in conv:
                    content = msg.get("content", "") if isinstance(msg, dict) else ""
                    if content:
                        emit_ru(content, sp, "2ch24", max_sents=900_000)
    print(f"[2ch24] total={src_stats['2ch24']} elapsed={time.time()-t0:.1f}s", flush=True)

    # 3. 2ch_b_dialogues.zip (skip heavy RP narration, keep concise replies)
    p2b = CORPORA / "2ch_b_dialogues.zip"
    if p2b.exists():
        with zipfile.ZipFile(p2b) as z:
            name = z.namelist()[0]
            with z.open(name) as f:
                for raw in f:
                    obj = json.loads(raw.decode("utf-8", "ignore"))
                    tid = obj.get("id", "")
                    sp = split_name(f"2chb:{tid}")
                    for turn in obj.get("dialogue", []):
                        # Skip long fanfic/RP paragraphs
                        if len(turn) > 220 or "—" in turn[:3]:
                            continue
                        emit_ru(turn, sp, "2chb", max_sents=250_000)
    print(f"[2chb] total={src_stats['2chb']} elapsed={time.time()-t0:.1f}s", flush=True)

    # 4. Taiga Subtitles (grouped by episode file — crisp spoken colloquial Russian!)
    psub = CORPORA / "taiga_subtitles.parquet"
    if psub.exists():
        pf = pq.ParquetFile(psub)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text", "file"])
            for txt, fn in zip(tbl["text"].to_pylist(), tbl["file"].to_pylist()):
                if not txt:
                    continue
                sp = split_name(f"sub:{fn}")
                emit_ru(txt, sp, "sub", max_sents=700_000)
                if src_stats["sub"] >= 700_000:
                    break
            if src_stats["sub"] >= 700_000:
                break
    print(f"[sub] total={src_stats['sub']} elapsed={time.time()-t0:.1f}s", flush=True)

    # 5. Taiga social-0 (VK/FB/social posts)
    psoc = CORPORA / "taiga_social0.parquet"
    if psoc.exists():
        pf = pq.ParquetFile(psoc)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["text", "file"])
            for txt, fn in zip(tbl["text"].to_pylist(), tbl["file"].to_pylist()):
                if not txt:
                    continue
                sp = split_name(f"soc:{fn or norm_dedup_key(txt[:60])}")
                emit_ru(txt, sp, "soc", max_sents=450_000)
                if src_stats["soc"] >= 450_000:
                    break
            if src_stats["soc"] >= 450_000:
                break
    print(f"[soc] total={src_stats['soc']} elapsed={time.time()-t0:.1f}s", flush=True)

    # 6. DailyDialog EN (preserve official train/val/test splits!)
    dd_map = [
        ("dd_train.zip", "train/dialogues_train.txt", "train"),
        ("dd_val.zip", "validation/dialogues_validation.txt", "dev"),
        ("dd_test.zip", "test/dialogues_test.txt", "test"),
    ]
    for zname, inner, sp in dd_map:
        zp = CORPORA / zname
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as z:
            with z.open(inner) as f:
                for raw in f:
                    line = raw.decode("utf-8", "ignore")
                    for utt in line.split("__eou__"):
                        emit_en(utt, sp, "dd")
    print(f"[dd_en] total={src_stats['dd']} elapsed={time.time()-t0:.1f}s", flush=True)

    for fh in files_ru.values():
        fh.close()
    for fh in files_en.values():
        fh.close()

    # Save TRAIN-only live frequencies (with doc counts to drop 1-off typos)
    with (OUT / "live_ru_freqs.tsv").open("w", encoding="utf-8") as f:
        for w, cnt in live_ru_word.most_common():
            docs = live_ru_docs[w]
            if cnt >= 2 and docs >= 2:
                f.write(f"{w}\t{cnt}\t{docs}\n")
    with (OUT / "live_en_freqs.tsv").open("w", encoding="utf-8") as f:
        for w, cnt in live_en_word.most_common():
            if cnt >= 2:
                f.write(f"{w}\t{cnt}\n")

    print("\n=== SUMMARY ===")
    print("RU splits:", dict(counts_ru), "total:", sum(counts_ru.values()))
    print("EN splits:", dict(counts_en), "total:", sum(counts_en.values()))
    print("By source:", dict(src_stats))
    print(f"Live RU vocab (cnt>=2,docs>=2): {sum(1 for w,c in live_ru_word.items() if c>=2 and live_ru_docs[w]>=2)}")
    print(f"Live EN vocab (cnt>=2): {sum(1 for c in live_en_word.values() if c>=2)}")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
