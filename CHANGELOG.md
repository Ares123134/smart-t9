# Changelog

## v0.2.0 — 2026-12-27

### Added
- Self-contained standalone `smart-t9.exe` (~10.52 MB) with embedded statistical model (`ST9M` v2) and multi-size PE/tray icon (`16..256`).
- Zero-admin first-run self-installer into `%LOCALAPPDATA%\smart-t9\` with `HKCU\...\Run\SmartT9` autostart, graceful `WM_CLOSE` in-place upgrades, `--no-install`, `--install-silent`, and `--uninstall`.
- Tray toggles for Windows autostart and full uninstall (`Remove from PC...`), persisted to `config.ini`.
- Morphological Bloom filter (2.0 MB, ~1.53M Russian wordforms) inside `ST9M` v2 to protect rare valid inflections.
- Phonetic/unstressed-vowel correction (`PhoneticSub`) and bounded 2-vowel reduction recovery (`Vowel2`).
- Kernel-timestamp (`kb.time`) chatter detector with `u32::MAX` wraparound safety, sliding-window decay every 256 taps, bounce-rate gating (>= 1.5%), and persistence in `keys_state.bin` (`ST9K` v1).
- Dedicated non-evictable 16 KB undo-protection table separated from 64 KB unknown-word acceptance table (`ST9U` v2).
- Automatic fullscreen game bypass (`SHQueryUserNotificationState`).
- Optional `WH_MOUSE_LL` (disabled by default to avoid polling overhead on high-Hz gaming mice).

### Fixed
- Applied `channel_prior` before threshold comparison (`posterior_gain >= threshold`) and added strong boundary penalties on `Delete`/`Insert` to stop false edits on short/slang words.
- Eliminated cross-thread `SendInput` race by dispatching compact replacements synchronously with `OUR_EXTRA_INFO` magic.
- Eliminated `fsync` stalls under hook locks via off-lock snapshot writes.
- Disabled `Undo` recording on `Enter` to prevent duplicate messages in chat apps.
- Zero-allocation stack buffers (`[char; 40]`) in `engine.rs` (~19.8 µs -> ~7.9 µs per word).
- Aligned `char 6-gram` and `word_unigrams` frequency weighting scales.
- Never collapse `unknown -> unknown` double letters without fast hardware timing.

## v0.1.0 — 2026-12-27
- Initial Rust prototype with `WH_KEYBOARD_LL` hook, adaptive timing tracker, char 6-gram + hashed unigram model (`ST9M` v1), and native Win32 tray icon.
