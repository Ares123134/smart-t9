<p align="center">
  <img src="assets/banner.png" alt="smart-t9 — Adaptive anti-chatter & Bayesian typo fixer for Windows" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml"><img src="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/Ares123134/smart-t9/releases/latest"><img src="https://img.shields.io/github/v/release/Ares123134/smart-t9?color=2ecc71&label=release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/platform-Windows-0078d4" alt="Windows" />
  <img src="https://img.shields.io/badge/rust-stable-orange" alt="Rust" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="README.md">Русский</a> · <b>English</b>
</p>

**smart-t9** is a tiny Windows tray utility written in pure Rust (`std` + `windows-sys`) that fixes **mechanical switch chatter** (`helloo`, `приветт`) and **common RU/EN typos** (`teh`, `becuase`, `пирвет`, `превет`, `спасиба`, `харашо`) without eating RAM, without LLMs, without hardcoded word lists, and **without ever logging what you type**.

---

## Why not a fixed debounce timer?

| Approach | Dying switch (`38 ms` bounce) | Healthy keys (`30 ms` fast tap) | Slow chatter (`65 ms`) | Intentional doubles (`address`, `оттуда`) | RAM |
| --- | :---: | :---: | :---: | :---: | :---: |
| Fixed global debounce (`50 ms`) | Blocks | Eats real taps | Misses | Can eat them | ~1 MB |
| Full spellchecker / LLM | Misses | OK | Only after Space | Sometimes mangles slang | 100 MB – 2 GB |
| **smart-t9** | **Learns per key** | **Stays untouched** | **Bayesian timing + LM** | **Protected** | **~12 MB** |

## How it works

```mermaid
flowchart LR
    K["WH_KEYBOARD_LL\n(kb.time, ms)"] --> G{"Game / Fullscreen\nor Excluded EXE?"}
    G -->|yes| P["Pass through"]
    G -->|no| D["Per-key adaptive debounce\n(sliding histogram + decay)"]
    D -->|bounce| B["Block duplicate\nbefore it appears"]
    D -->|pass| W["Stack buffer [char; 40]\n(gaps in ms)"]
    W -->|"Space / Enter / punct"| E["Bayesian Noisy-Channel Engine\n(char 6-gram + unigram + Bloom)"]
    E -->|high posterior gain| S["Atomic SendInput\n(sync, tagged dwExtraInfo)"]
    E -->|keep| U["Unknown-word hash\n(accept counter)"]
    S -.->|"1x Backspace\n(except Enter)"| R["Restore original +\nforever undo-protect hash"]
```

### Key features

- **Per-key hardware chatter detector (`keys_state.bin`, `ST9K` v1)**
  - Measures true physical `WM_KEYUP → WM_KEYDOWN` gaps using kernel `kb.time` (wraparound-safe across `u32::MAX`, immune to thread stalls).
  - Ignores Windows OS auto-repeat when a key is held down.
  - Maintains a sliding 24-bin histogram per `vkCode` with exponential decay every 256 taps and a `>= 1.5%` bounce-rate gate.
  - Automatically backs off when you immediately re-press the blocked key or hit `Backspace`.
- **Compact zero-hardcode statistical model (`data/model.bin`, `ST9M` v2 — 10 MB)**
  - **241,033** character n-grams (order 1..6, Stupid Backoff, script-isolated word boundaries).
  - **198,627** 48-bit hashed RU/EN word unigrams (zero plaintext stored).
  - **2.0 MB** morphological Bloom filter (~1.53M Russian wordforms).
  - Trained from open corpora (`FrequencyWords` OpenSubtitles, Leeds web top-50k, `danakt/russian-words`).
- **Smart Noisy-Channel correction (`engine.rs`)**
  - Stack-allocated `[char; 40]` hot path — **~7.5 µs** per word.
  - `channel_prior` applied *before* threshold gating, heavy boundary penalties on `Delete`/`Insert`, and a short-word guard (`<= 4` chars).
  - Recovers transpositions (`пирвет → привет`, `becuase → because`), missing doubles (`отуда → оттуда`, `група → группа`), adjacent-key slips (`пртвет → привет`), unstressed vowels & phonetics (`превет → привет`, `спасиба → спасибо`, `харашо → хорошо`, `зделал → сделал`), and fast/triple switch bounces (`приветтт → привет`).
  - Protects intentional doubles (`оттуда`, `класс`, `группа`, `оффлайн`, `address`, `committee`), expressive elongations (`даааа`, `привееет`), `ё`, mixed-script tokens, code identifiers, URLs, filenames, and short acronyms.
- **Privacy & game safety**
  - **Zero network access. Zero telemetry. Zero plaintext logs.**
  - `user_state.bin` (`ST9U` v2) holds only irreversible 48-bit salted hashes split into a dedicated non-evictable 16 KB `undo_protect` table and a 64 KB unknown-word acceptance table.
  - Auto-bypasses fullscreen games via `SHQueryUserNotificationState`.
  - `WH_MOUSE_LL` is disabled by default so 1000–8000 Hz gaming mice see zero hook overhead.
  - Zero `fsync` under hook locks; synchronous `SendInput` batching tagged with `dwExtraInfo`; `Undo` disabled on `Enter`.

## Quick benchmarks

| Metric | Value |
| --- | --- |
| Standalone binary (`smart-t9.exe`, model + icon embedded) | **10.52 MB** |
| Private RAM (daemon idle) | **~12 MB** |
| Idle CPU | **~0%** |
| Model load time | **~3 ms** |
| Average `analyze_word` latency (3,600 calls) | **7.54 µs** |
| Regression & adversarial suite | **149 / 151** (`помошник`, `чот` are honest corpus trade-offs; 1× Backspace protects forever) |
| Hardware & stateful checks (`undo-iso`, `healthy-aging`, `wrap`, `chatter-adapt`, `persist`) | **5 / 5 pass** |

## Install

Download `smart-t9.exe` from the [latest Release](https://github.com/Ares123134/smart-t9/releases/latest) and run it (copies to `%LOCALAPPDATA%\smart-t9\smart-t9.exe`, registers per-user autostart, no admin needed). Click **More info → Run anyway** on SmartScreen since the binary is unsigned, or build locally with `cargo build --release`.

## Controls

| Action | How |
| --- | --- |
| Pause / Resume | `Ctrl + Alt + P` (or tray menu) |
| Undo last fix & protect word forever | `Backspace` right after Space/punctuation (disabled on `Enter`) |
| Tune thresholds / excluded apps | Tray → **Open `config.ini`** → **Reload `config.ini`** |
| Toggle autostart | Tray → **Автозапуск с Windows** |
| Full uninstall | Tray → **Удалить с ПК...** or `smart-t9.exe --uninstall` |
| Portable mode | `smart-t9.exe --no-install` |

## Build & CLI

```powershell
cargo build --release
.\target\release\smart-t9-cli.exe test --model data\model.bin
.\target\release\smart-t9-cli.exe bench --model data\model.bin
.\target\release\smart-t9-cli.exe check "приветт" --gap-ms 65 --model data\model.bin
.\target\release\smart-t9-cli.exe run --model data\model.bin
```

## License

[MIT](LICENSE)
