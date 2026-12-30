"""Freeze leak-free blind evaluation suite in `data/eval/suite/`.

Sets produced:
- ruspellgold.jsonl: All 1,711 RuSpellGold sentences with aligned 1-to-1 typo ops & clean tokens
  (yo/e folded, punctuation diffs ignored; splits nonword vs realword, domains tagged).
- ru_chat_typo.jsonl: 6,000 realistic synthetic typos in full held-out sentence context (test_ru.txt).
- ru_chat_clean.jsonl: 25,000 clean words in full held-out sentence context (FP stress test).
- ru_slang_profanity.jsonl: Held-out slang/profanity words (clean FP + synthetic typos).
- ru_lookback.jsonl: Held-out real sentences with corrupted short/real-word/drop-1 target
  strictly between left context and right context (plus clean short-word negatives for FP).
- en_chat_typo.jsonl / en_chat_clean.jsonl: Held-out DailyDialog EN test split.
"""

from __future__ import annotations

import difflib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUSPELL = ROOT / "data" / "eval" / "ruspellgold" / "test.json"
CACHE = ROOT / "tools" / "v3" / "cache"
SUITE = ROOT / "data" / "eval" / "suite"
SUITE.mkdir(parents=True, exist_ok=True)

RE_TOK = re.compile(r"[а-яёА-ЯЁa-zA-Z]+")

JCUKEN_ROWS = [
    "йцукенгшщзхъ",
    "фывапролджэ",
    "ячсмитьбю",
]
QWERTY_ROWS = [
    "qwertyuiop",
    "asdfghjkl",
    "zxcvbnm",
]


def build_adj(rows: list[str]) -> dict[str, list[str]]:
    pos: dict[str, tuple[float, float]] = {}
    offsets = [0.0, 0.25, 0.75]
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            pos[ch] = (float(r), float(c) + offsets[r])
    adj: dict[str, list[str]] = {}
    for a, (ra, ca) in pos.items():
        nbs = []
        for b, (rb, cb) in pos.items():
            if a == b:
                continue
            d = ((ra - rb) ** 2 + (ca - cb) ** 2) ** 0.5
            if d <= 1.45:
                nbs.append(b)
        adj[a] = nbs
    return adj


ADJ_RU = build_adj(JCUKEN_ROWS)
ADJ_EN = build_adj(QWERTY_ROWS)

PHON_RU = {
    "о": ["а"], "а": ["о"], "и": ["е", "ы"], "е": ["и", "я"], "я": ["е", "и"],
    "ы": ["и"], "т": ["д"], "д": ["т"], "п": ["б"], "б": ["п"], "к": ["г"],
    "г": ["к"], "с": ["з"], "з": ["с"], "в": ["ф"], "ф": ["в"], "ш": ["ж", "щ"],
    "щ": ["ш"], "ж": ["ш"],
}
PHON_EN = {"e": ["a", "i"], "a": ["e"], "i": ["e", "y"], "o": ["u"], "u": ["o"]}

SLANG_STEMS = (
    "хуй", "хуе", "хуя", "пизд", "еба", "ебл", "ебн", "ебу", "бля", "сук", "суч",
    "наху", "поху", "заеб", "ахуе", "ахуи", "охуе", "кринж", "вайб", "рофл", "чел",
    "краш", "фикс", "дебаг", "пуш", "мерж", "билд", "тикет", "скил", "дроп", "форк",
    "аватар", "коммит", "саппорт", "сетбек", "пидор", "пидар", "долба", "афиг",
)
SHORT_SLANG_EXACT = {"тг", "пж", "хз", "чот", "мб", "кста", "спс", "норм", "ок", "ща", "щас", "дм", "зп", "тз", "акк", "прод"}


def norm_yo(s: str) -> str:
    return s.lower().replace("ё", "е")


def load_known_vocab() -> set[str]:
    v: set[str] = set()
    for p, min_c in [
        (ROOT / "data" / "raw" / "ru_full.txt", 35),
        (ROOT / "data" / "raw" / "en_full_check.txt", 150),
    ]:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                ps = line.split()
                if len(ps) >= 2 and ps[1].isdigit() and int(ps[1]) >= min_c:
                    v.add(norm_yo(ps[0]))
    morph = ROOT / "data" / "raw" / "ru_morph_utf8.txt"
    if morph.exists():
        with morph.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip()
                if len(w) >= 3 and w.isalpha():
                    v.add(norm_yo(w))
    return v


def load_sentences(path: Path) -> list[tuple[str, list[str]]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" not in line:
                continue
            src, text = line.split("\t", 1)
            toks = text.split()
            if len(toks) >= 3:
                out.append((src, toks))
    return out


def make_typo(word: str, rng: random.Random, lang: str, known: set[str], allow_kind: str | None = None) -> tuple[str, str, int] | None:
    """Returns (corrupted_word, kind, dup_gap_ms)."""
    w = norm_yo(word)
    n = len(w)
    adj = ADJ_RU if lang == "ru" else ADJ_EN
    phon = PHON_RU if lang == "ru" else PHON_EN

    kinds = [allow_kind] if allow_kind else [
        "chatter_double", "chatter_double", "manual_double",
        "transpose", "transpose", "delete", "delete",
        "adjacent_sub", "adjacent_sub", "phonetic_sub", "insert",
    ]
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "chatter_double" and n >= 3:
            i = rng.randrange(0, n)
            cand = w[:i + 1] + w[i] + w[i + 1:]
            gap = rng.choice([45, 50, 55, 60, 68])
            if cand != w and cand not in known:
                return cand, kind, gap
        elif kind == "manual_double" and n >= 4:
            i = rng.randrange(0, n)
            cand = w[:i + 1] + w[i] + w[i + 1:]
            if cand != w and cand not in known:
                return cand, kind, 160
        elif kind == "transpose" and n >= 4:
            pos = [i for i in range(n - 1) if w[i] != w[i + 1]]
            if pos:
                i = rng.choice(pos)
                cand = w[:i] + w[i + 1] + w[i] + w[i + 2:]
                if cand != w and cand not in known:
                    return cand, kind, 160
        elif kind == "delete" and n >= 4:
            i = rng.randrange(1, n - 1) if n >= 5 else rng.randrange(0, n)
            cand = w[:i] + w[i + 1:]
            if cand != w and len(cand) >= 3 and cand not in known:
                return cand, kind, 160
        elif kind == "adjacent_sub" and n >= 4:
            i = rng.randrange(1, n)
            nbs = adj.get(w[i], [])
            if nbs:
                cand = w[:i] + rng.choice(nbs) + w[i + 1:]
                if cand != w and cand not in known:
                    return cand, kind, 160
        elif kind == "phonetic_sub" and n >= 4:
            pos = [i for i in range(1, n) if w[i] in phon]
            if pos:
                i = rng.choice(pos)
                cand = w[:i] + rng.choice(phon[w[i]]) + w[i + 1:]
                if cand != w and cand not in known:
                    return cand, kind, 160
        elif kind == "insert" and n >= 4:
            i = rng.randrange(1, n)
            # Duplicate adjacent or insert nearby letter
            nbs = adj.get(w[i], [])
            if nbs:
                ch = rng.choice(nbs)
                if ch != w[i] and ch != w[i - 1]:
                    cand = w[:i] + ch + w[i:]
                    if cand != w and cand not in known:
                        return cand, kind, 160
        elif kind == "missing_double" and n >= 4:
            pos = [i for i in range(n - 1) if w[i] == w[i + 1]]
            if pos:
                i = rng.choice(pos)
                cand = w[:i] + w[i + 1:]
                if cand != w and cand not in known:
                    return cand, kind, 160
    return None


def main() -> None:
    rng = random.Random(20261231)
    known = load_known_vocab()
    print(f"Known ref vocab size: {len(known)}")

    # 1. RuSpellGold (exact word-level alignment, yo folded, punctuation ignored)
    rs_cases = []
    rs_meta = {"sents": 0, "typos": 0, "realword": 0, "nonword": 0, "clean": 0}
    with RUSPELL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            domain = obj.get("domain", "unk")
            st = RE_TOK.findall(obj["source"].lower())
            ct = RE_TOK.findall(obj["correction"].lower())
            rs_meta["sents"] += 1
            sm = difflib.SequenceMatcher(a=st, b=ct)
            # Map aligned 1-to-1 replacements & equal tokens
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        pos = i1 + k
                        tok = st[pos]
                        if not tok.isalpha() or len(tok) < 2 or not any("а" <= c <= "я" or c == "ё" for c in tok):
                            continue
                        left = st[max(0, pos - 4):pos]
                        right = st[pos + 1:pos + 2]
                        rs_cases.append({
                            "domain": domain, "kind": "clean",
                            "left": left, "typed": tok, "right": right, "expected": tok,
                            "gap_ms": 160,
                        })
                        rs_meta["clean"] += 1
                elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
                    src_w = st[i1]
                    cor_w = ct[j1]
                    if norm_yo(src_w) == norm_yo(cor_w):
                        continue
                    if not any("а" <= c <= "я" or c == "ё" for c in src_w):
                        continue
                    left = st[max(0, i1 - 4):i1]
                    right = st[i1 + 1:i1 + 2]
                    is_rw = norm_yo(src_w) in known
                    kind = "realword" if is_rw else "nonword"
                    rs_cases.append({
                        "domain": domain, "kind": kind,
                        "left": left, "typed": src_w, "right": right, "expected": cor_w,
                        "gap_ms": 160,
                    })
                    rs_meta["typos"] += 1
                    rs_meta[kind] += 1
    with (SUITE / "ruspellgold.jsonl").open("w", encoding="utf-8") as f:
        for row in rs_cases:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("RuSpellGold:", rs_meta)

    # 2. Held-out RU chat/2ch/sub/social
    ru_test = load_sentences(CACHE / "test_ru.txt")
    rng.shuffle(ru_test)

    ru_typos = []
    ru_clean = []
    ru_slang = []
    ru_lookback = []

    seen_slang_clean = 0
    seen_slang_typo = 0

    for src, toks in ru_test:
        for pos in range(len(toks)):
            w = toks[pos]
            nw = norm_yo(w)
            left = toks[max(0, pos - 4):pos]
            right = toks[pos + 1:pos + 2]

            is_slang = nw in SHORT_SLANG_EXACT or any(st in nw for st in SLANG_STEMS)

            # Slang/profanity clean & typo set
            if is_slang and len(w) >= 2:
                if seen_slang_clean < 2500 and rng.random() < 0.25:
                    ru_slang.append({
                        "src": src, "kind": "clean_slang",
                        "left": left, "typed": w, "right": right, "expected": w, "gap_ms": 160,
                    })
                    seen_slang_clean += 1
                if seen_slang_typo < 1500 and len(w) >= 4 and nw in known and rng.random() < 0.3:
                    t = make_typo(w, rng, "ru", known)
                    if t:
                        bad, tk, gap = t
                        ru_slang.append({
                            "src": src, "kind": f"typo_slang_{tk}",
                            "left": left, "typed": bad, "right": right, "expected": w, "gap_ms": gap,
                        })
                        seen_slang_typo += 1

            # General clean FP stress set (only words that are in clean vocab or slang)
            if len(ru_clean) < 25000 and len(w) >= 2 and (nw in known or is_slang) and rng.random() < 0.08:
                gap = rng.choice([70, 75, 90, 120, 160, 160]) if any(nw[i] == nw[i + 1] for i in range(len(nw) - 1)) else 160
                ru_clean.append({
                    "src": src, "kind": "clean",
                    "left": left, "typed": w, "right": right, "expected": w, "gap_ms": gap,
                })

            # General typo set (with context)
            if len(ru_typos) < 6000 and len(w) >= 3 and nw in known and rng.random() < 0.04:
                # Favor missing_double if the word actually has double letters
                has_dbl = any(nw[i] == nw[i + 1] for i in range(len(nw) - 1))
                ak = "missing_double" if (has_dbl and rng.random() < 0.45) else None
                t = make_typo(w, rng, "ru", known, ak)
                if t:
                    bad, tk, gap = t
                    ru_typos.append({
                        "src": src, "kind": tk,
                        "left": left, "typed": bad, "right": right, "expected": w, "gap_ms": gap,
                    })

            # Look-back set: requires left >= 1 AND right >= 1
            if left and right:
                # Positive 1: dropped 1 letter on short high-freq real word (e.g. не -> е, на -> а, то -> т, но -> н, да -> д, как -> ка)
                if len(ru_lookback) < 15000:
                    if nw in ("не", "на", "но", "то", "да", "за", "из", "от", "по", "до", "мы", "вы", "ты", "он", "ли", "же", "бы", "ни") and rng.random() < 0.03:
                        drop_idx = 0 if rng.random() < 0.7 else 1
                        bad = nw[:drop_idx] + nw[drop_idx + 1:]
                        ru_lookback.append({
                            "src": src, "kind": "lb_short_drop",
                            "left": left, "typed": bad, "right": right, "expected": nw, "gap_ms": 160,
                        })
                    elif (nw.endswith("ться") or nw.endswith("тся")) and len(nw) >= 5 and rng.random() < 0.25:
                        bad = nw[:-4] + "тся" if nw.endswith("ться") else nw[:-3] + "ться"
                        ru_lookback.append({
                            "src": src, "kind": "lb_tsya",
                            "left": left, "typed": bad, "right": right, "expected": nw, "gap_ms": 160,
                        })
                    elif len(nw) <= 3 and nw in known and rng.random() < 0.015:
                        ru_lookback.append({
                            "src": src, "kind": "lb_clean",
                            "left": left, "typed": nw, "right": right, "expected": nw, "gap_ms": 160,
                        })
                    elif (nw.endswith("ться") or nw.endswith("тся")) and len(nw) >= 5 and rng.random() < 0.25:
                        ru_lookback.append({
                            "src": src, "kind": "lb_clean_tsya",
                            "left": left, "typed": nw, "right": right, "expected": nw, "gap_ms": 160,
                        })

    # Write RU suites
    for name, rows in [
        ("ru_chat_typo.jsonl", ru_typos),
        ("ru_chat_clean.jsonl", ru_clean),
        ("ru_slang_profanity.jsonl", ru_slang),
        ("ru_lookback.jsonl", ru_lookback),
    ]:
        with (SUITE / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows")

    # 3. Held-out EN DailyDialog test
    en_test = load_sentences(CACHE / "test_en.txt")
    rng.shuffle(en_test)
    en_typos = []
    en_clean = []
    for src, toks in en_test:
        for pos, w in enumerate(toks):
            left = toks[max(0, pos - 4):pos]
            right = toks[pos + 1:pos + 2]
            if len(en_clean) < 10000 and len(w) >= 2 and w in known and rng.random() < 0.65:
                en_clean.append({
                    "src": src, "kind": "clean",
                    "left": left, "typed": w, "right": right, "expected": w, "gap_ms": 160,
                })
            if len(en_typos) < 3000 and len(w) >= 3 and w in known and rng.random() < 0.35:
                t = make_typo(w, rng, "en", known)
                if t:
                    bad, tk, gap = t
                    en_typos.append({
                        "src": src, "kind": tk,
                        "left": left, "typed": bad, "right": right, "expected": w, "gap_ms": gap,
                    })
    for name, rows in [("en_chat_typo.jsonl", en_typos), ("en_chat_clean.jsonl", en_clean)]:
        with (SUITE / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
