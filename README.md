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
  <b>English</b> · <a href="README.ru.md">Русский</a>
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
  - Measures true physical `WM_KEYUP → WM_KEYDOWN` gaps using the kernel event timestamp (`kb.time`), wraparound-safe across `u32::MAX` (49.7 days) and immune to thread scheduling stalls.
  - Ignores Windows OS auto-repeat when a key is held down.
  - Maintains a sliding 24-bin histogram per `vkCode` with exponential decay every 256 taps and a `>= 1.5%` bounce-rate gate — stray fast taps never permanently raise a healthy switch's threshold.
  - Automatically backs off when you immediately re-press the blocked key or hit `Backspace`.
- **Compact zero-hardcode statistical model (`data/model.bin`, `ST9M` v2 — 10 MB)**
  - **241,033** character n-grams (order 1..6, Stupid Backoff, script-isolated word boundaries).
  - **198,627** 48-bit hashed RU/EN word unigrams (zero plaintext stored).
  - **2.0 MB** morphological Bloom filter (~1.53M Russian wordforms) so rare valid inflections are never mangled.
  - Trained from open corpora (`FrequencyWords` OpenSubtitles, Leeds web top-50k, `danakt/russian-words`).
- **Smart Noisy-Channel correction (`engine.rs`)**
  - Stack-allocated `[char; 40]` hot path — **~7.5 µs** per word.
  - `channel_prior` applied *before* threshold gating, heavy boundary penalties on `Delete`/`Insert`, and a short-word guard (`<= 4` chars) to protect slang and tech abbreviations.
  - Recovers transpositions (`пирвет → привет`, `becuase → because`), missing doubles (`отуда → оттуда`, `група → группа`), adjacent-key slips (`пртвет → привет`), unstressed vowels & phonetics (`превет → привет`, `спасиба → спасибо`, `харашо → хорошо`, `зделал → сделал`), and fast/triple switch bounces (`приветтт → привет`).
  - Leaves intentional doubles (`оттуда`, `класс`, `группа`, `оффлайн`, `address`, `committee`), expressive elongations (`даааа`, `привееет`), `ё`, mixed-script tokens, code identifiers, URLs, filenames, and short acronyms untouched.
- **Privacy & game safety**
  - **Zero network access. Zero telemetry. Zero plaintext logs.**
  - `user_state.bin` (`ST9U` v2) holds only irreversible 48-bit salted hashes split into a dedicated non-evictable 16 KB `undo_protect` table and a 64 KB unknown-word acceptance table.
  - Auto-bypasses fullscreen games via `SHQueryUserNotificationState`.
  - Default exclusion list includes popular games and password managers (`config.ini`).
  - `WH_MOUSE_LL` is disabled by default so 1000–8000 Hz gaming mice see zero hook overhead.
  - Zero `fsync` under hook locks (off-lock atomic snapshots every 30 s).
  - Synchronous `SendInput` batching tagged with `dwExtraInfo` eliminates cross-thread keystroke races, and `Undo` is disabled on `Enter` so chat apps never resend messages.

## Quick benchmarks (real measurements)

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

Download `smart-t9.exe` from the [latest Release](https://github.com/Ares123134/smart-t9/releases/latest) and run it:

1. On first run, it copies itself to `%LOCALAPPDATA%\smart-t9\smart-t9.exe` (no admin required), enables per-user autostart (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run\SmartT9`), and starts in the system tray.
2. You can delete the downloaded copy afterwards.
3. Running a newer `smart-t9.exe` gracefully closes the old instance via `WM_CLOSE` and updates in place.

> **Windows SmartScreen:** this executable is not signed with a paid EV certificate, so Windows Defender SmartScreen may show *"Windows protected your PC"* on first launch. Click **More info → Run anyway** (or build it yourself in one command below).

## Controls

| Action | How |
| --- | --- |
| Pause / Resume | `Ctrl + Alt + P` (or tray menu) |
| Undo last fix & protect word forever | `Backspace` immediately after Space/punctuation (disabled on `Enter`) |
| Tune thresholds / excluded apps | Tray → **Open `config.ini`** → **Reload `config.ini`** |
| Toggle Windows autostart | Tray → **Автозапуск с Windows** |
| Full uninstall | Tray → **Удалить с ПК...** or `smart-t9.exe --uninstall` |
| Run portable (no install / no registry) | `smart-t9.exe --no-install` |

## Build from source

Requires Rust (`x86_64-pc-windows-msvc`). `data/model.bin` and `assets/smart-t9.ico` are included in the repo and embedded automatically via the default `embed-model` feature:

```powershell
cargo build --release
```

Outputs:
- `target/release/smart-t9.exe` — standalone tray app with embedded model and icon.
- `target/release/smart-t9-cli.exe` — trainer, word inspector, benchmark, tests, and console debug runner.

Without embedding the model:

```powershell
cargo build --release --no-default-features
```

### CLI commands

```powershell
# Inspect a single word (simulate duplicate key gap in ms)
.\target\release\smart-t9-cli.exe check "приветт" --gap-ms 65 --model data\model.bin

# Run accuracy + hardware chatter simulation + persistence tests
.\target\release\smart-t9-cli.exe test --model data\model.bin

# Run latency benchmark
.\target\release\smart-t9-cli.exe bench --model data\model.bin

# Foreground daemon with live BLOCK / FIX / UNDO / SKIP log
.\target\release\smart-t9-cli.exe run --model data\model.bin

# Train a custom model from your own UTF-8 text corpus
.\target\release\smart-t9-cli.exe train --out data\model.bin --text my_corpus.txt
```

## Training corpora

The bundled `data/model.bin` was trained from open-license/public corpora:
- [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (OpenSubtitles 2018 RU/EN frequency lists)
- [hingston/russian](https://github.com/hingston/russian) (Leeds Russian top-50k web/news words)
- [danakt/russian-words](https://github.com/danakt/russian-words) (~1.53M Russian wordforms compiled into a 2 MB Bloom filter)

## License

[MIT](LICENSE) — star the repo if it saved your dying switches!
