"""Extract clean live word counts, script-isolated bigram PMI TSV, and compact sentence context vocab
strictly from `tools/v3/cache/train_ru.txt` and `train_en.txt` (NO dev/test/RuSpellGold leakage).
"""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "cache"
OUT_BIGRAMS = CACHE / "bigrams_pmi.tsv"
OUT_RU_EXTRA = CACHE / "live_ru_clean.tsv"
OUT_EN_EXTRA = CACHE / "live_en_clean.tsv"


def is_cyr(w: str) -> bool:
    return all("а" <= c <= "я" or c == "ё" for c in w)


def is_lat(w: str) -> bool:
    return all("a" <= c <= "z" for c in w)


def norm_yo(w: str) -> str:
    return w.lower().replace("ё", "е")


def process_lang(path: Path, lang_tag: str, min_bg_cnt: int, max_bigrams: int, bg_out, extra_out):
    t0 = time.time()
    uni = Counter()
    uni_docs = Counter()
    bg = Counter()
    total_toks = 0
    total_bgs = 0
    sents = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if "\t" not in line:
                continue
            _, text = line.rstrip("\n").split("\t", 1)
            toks = [norm_yo(t) for t in text.split()]
            if len(toks) < 2:
                continue
            sents += 1
            check = is_cyr if lang_tag == "ru" else is_lat
            valid = [t if (len(t) <= 24 and check(t)) else None for t in toks]
            seen_u = set()
            for t in valid:
                if t is not None:
                    uni[t] += 1
                    total_toks += 1
                    seen_u.add(t)
            for t in seen_u:
                uni_docs[t] += 1

            # Sentence boundary `<BOS>` represented as `^`
            prev = "^"
            for t in valid:
                if t is None:
                    prev = ""
                    continue
                if prev:
                    bg[(prev, t)] += 1
                    total_bgs += 1
                prev = t
            if prev:
                bg[(prev, "$")] += 1
                total_bgs += 1

    print(f"[{lang_tag}] sents={sents} toks={total_toks} uniq={len(uni)} raw_bg={len(bg)} ({time.time()-t0:.1f}s)", flush=True)

    # Extra clean live word frequencies (for supplementing word_table with modern slang/profanity)
    # Require >= 8 docs and >= 12 occurrences so typos don't pollute word_table.
    kept_u = 0
    with extra_out.open("w", encoding="utf-8") as f:
        for w, cnt in uni.most_common():
            docs = uni_docs[w]
            if cnt >= 12 and docs >= 8:
                f.write(f"{w}\t{cnt}\n")
                kept_u += 1
    print(f"[{lang_tag}] kept live clean words: {kept_u}", flush=True)

    # Compute smoothed PMI + relevance score to keep the highest-utility bigrams in ~2.8 MB.
    # Score = log1p(cnt) * (max(pmi, 0) + 0.5) * bonus for common short words (`не`, `на`, `я`, `в`, etc.)
    uni["^"] = sents
    uni["$"] = sents
    N = max(total_toks + sents, 1)
    scored = []
    for (a, b), c in bg.items():
        if c < min_bg_cnt:
            continue
        ca = uni.get(a, 1)
        cb = uni.get(b, 1)
        # Smoothed log( P(b|a) / P(b) ) = log( c * N / (ca * cb) )
        # With slight additive smoothing on denominator to avoid rare-word PMI explosion.
        pmi = math.log((c * N) / ((ca + 10.0) * (cb + 10.0)))
        if pmi < -2.0:
            continue
        # Rank by mutual information mass (c * (pmi + 2.5)) — naturally prioritizes
        # high-impact collocations AND common particle bigrams (`я не`, `не знаю`, `в этом`, `на самом`, `пошел нахуй`)!
        mass = math.log1p(c) * (pmi + 2.5)
        scored.append((mass, a, b, pmi, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    kept_bg = scored[:max_bigrams]
    for _, a, b, pmi, c in kept_bg:
        pmi_clamped = max(-4.0, min(10.0, pmi))
        bg_out.write(f"{lang_tag}\t{a}\t{b}\t{pmi_clamped:.3f}\t{c}\n")
    print(f"[{lang_tag}] kept bigrams: {len(kept_bg)} (min_c={kept_bg[-1][4] if kept_bg else 0}, top={kept_bg[:5]})", flush=True)


def main() -> None:
    with OUT_BIGRAMS.open("w", encoding="utf-8") as bg_out:
        process_lang(CACHE / "train_ru.txt", "ru", min_bg_cnt=4, max_bigrams=420_000, bg_out=bg_out, extra_out=OUT_RU_EXTRA)
        process_lang(CACHE / "train_en.txt", "en", min_bg_cnt=3, max_bigrams=55_000, bg_out=bg_out, extra_out=OUT_EN_EXTRA)
    print(f"Wrote {OUT_BIGRAMS} ({OUT_BIGRAMS.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
