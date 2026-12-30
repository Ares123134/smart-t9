<p align="center">
  <img src="assets/banner.png" alt="smart-t9" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/AresW-dev/smart-t9/releases/latest"><img src="https://img.shields.io/github/v/release/AresW-dev/smart-t9?color=2ecc71&style=for-the-badge&labelColor=1b222c&label=%D0%A1%D0%9A%D0%90%D0%A7%D0%90%D0%A2%D0%AC%20EXE" alt="Скачать" /></a>
  <a href="https://github.com/AresW-dev/smart-t9/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AresW-dev/smart-t9/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=1b222c" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3498db?style=for-the-badge&labelColor=1b222c" alt="MIT" /></a>
</p>

<p align="center">
  <b>~2–4 МБ Private RAM</b> &nbsp;·&nbsp; <b>0% CPU</b> &nbsp;·&nbsp; <b>14.4 МБ .exe</b> &nbsp;·&nbsp; <b>без DLL, GPU и телеметрии</b><br/>
  <sub>один автономный файл на чистом Rust со встроенной контекстной нейросетью</sub>
</p>

---

Маленькая прога в трей для Windows. Начала двоить кнопка на клаве (`приветт`, `helloo`), промахиваешься по буквам (`пирвет`, `превет`, `делему`, `радовацца`), слил слова (`незнаю`, `ктото`, `потомучто`), случайно оторвал предлог (`по этому`), пропустил букву в коротком слове (`я е знаю → не`) или перепутал `-тся/-ться` (`мне нравиться очень → нравится`) — она тихо правит это прямо пока печатаешь.

Сама понимает, какая именно клавиша глючит, и трогает только её. Нормальные двойные (`оттуда`, `класс`, `группа`, `address`), смех и быстрый спам (`ахахаха`, `а-ха-ха-ха`, `hahaha`), растянутые слова (`даааа`, `привееет`, `еблааан`), сленг, мат, ссылки и код не ломает. В полноэкранных играх по умолчанию спит, а игры с жёсткими античитами всегда в исключениях (для обычных игр и оверлеев есть экспериментальный умный режим в **Ещё ▸ → Чат в играх**). Текст нигде не сохраняет и никакую телеметрию не шлёт; умеет только тихо проверять новые версии на GitHub Releases и предлагать обновиться в один клик (отключается строкой `check_updates = false` в `config.ini`).

### Как поставить

1. Скачай один файл **[smart-t9.exe](https://github.com/AresW-dev/smart-t9/releases/latest)** и запусти.
2. Всё — сама скопируется к себе, встанет в автозапуск и сядет у часов. Права админа не нужны.

> Если вылезет окно Windows «Система защитила ваш компьютер» — нажми **Подробнее → Выполнить в любом случае**. Подписи нет, потому что прога бесплатная; весь код открыт здесь.

### Управление

- **`Ctrl + Alt + P`** — пауза / включить обратно.
- **`Backspace` сразу после правки** — вернуть как написал (запомнит слово и больше не тронет; после `Enter` в чатах не откатывает).
- **ПКМ по иконке у часов** — минимальное меню (пауза, автозапуск, выход), всё остальное спрятано в **Ещё ▸** (настройки, статистика, проверка обновлений, экспериментальный чат в играх, автоисправление раскладки и удаление).
- **Обновления** — когда выйдет новая версия, придёт тихое уведомление у часов. Клик по нему скачает новый `.exe`, строго проверит `SHA-256` (по `digest` GitHub API; без хэша ничего не запускает) и сам перезапустит прогу.
- **Без установки** — `smart-t9.exe --no-install` (запустится прямо из папки, без копирования и автозапуска).

---

<details>
<summary><b>Для разрабов: архитектура v0.5.0 и как собрать</b></summary>

Чистый Rust (`std` + `windows-sys`, zero external ML/ONNX/DLL/GPU deps), без захардкоженных списков слов.

- **Адаптивный аппаратный антидребезг (`src/adaptive.rs`)**: ловит повторные нажатия через `WH_KEYBOARD_LL` по системному `kb.time` (автоповтор игнорируется), подстраивает порог отдельно под каждую клавишу (`keys_state.bin`).
- **Zero-copy модель `data/model.bin` (`ST9M` v3, `13.72 MiB` прямо в `.rdata`, ~`2–4 МБ` Private RAM)**:
  - компактные fastrange Robin Hood таблицы слов (`192k`) и символьных 6-грамм (`328k`),
  - морфологический фильтр **Binary Fuse8** (`1.45M` русских форм в `1.58 МБ`, `1.136 B/key`),
  - таблица биграммных PMI (`457k` пар в `2.66 МБ`),
  - кастомная контекстная нейросеть **`S³-v2` (`5.68 МБ`, `11.06M` параметров)** — signed 2-hash word+subword INT4 банки (`32k+32k`, без `UNK`), рекуррентный гейтированный стейт на **12 слов слева + 1 слово справа**, AVX2 INT8-кернел (`src/neural.rs`), дистиллированная из `ai-forever/ruBert-base` на живых русских диалогах,
  - обученные микро-MLP **`chooser`** (`36 КБ`) и **`lookback`** (`39 КБ`) для решений на лету и ретроактивных правок по следующему слову (`я е знаю → не`, `-тся/-ться`, `по этому → поэтому`).
- **Каскад скоростей**: ~84% уверенных слов проходят **Fast Path за `1.4 µs` (p50)** без пробуждения нейросети; спорные слова идут через **Neural Path за `~0.38 ms` p50** (`p99 1.5 ms`), **Look-Back — `~0.13 ms` p50**.
- **Поддерживаемые правки**: дребезг и даблы, edit-1, ограниченный edit-2 (`делему → дилемму`, `радовацца → радоваться`), вставка дефисов (`ктото → кто-то`, `чтото → что-то`), разделение слитых слов (`незнаю → не знаю`, `потомучто → потому что`), обратное слияние (`по этому → поэтому`), look-back (`я е знаю → не`, `-тся/-ться`) и двусторонний layout auto-fix (`ghbdtn → привет`, `вщтэе → don't`).
- `user_state.bin` хранит только необратимые хэши (отдельный блок под откаты и принятые слова).
- Удаление: меню в трее → `Удалить с ПК...` или `smart-t9.exe --uninstall`. Без установки: `smart-t9.exe --no-install`.

```powershell
cargo build --release                                     # сборка (модель и иконка встраиваются сами)
.\target\release\smart-t9-cli.exe test --model data\model.bin
.\target\release\smart-t9-cli.exe bench --model data\model.bin
.\target\release\smart-t9-cli.exe eval --model data\model.bin
.\target\release\smart-t9-cli.exe run --model data\model.bin
```

Открытые корпуса и учитель для обучения: [FrequencyWords](https://github.com/hermitdave/FrequencyWords), [hingston/russian](https://github.com/hingston/russian), [danakt/russian-words](https://github.com/danakt/russian-words), [Taiga](https://tatianashavrina.github.io/taiga_site/), DailyDialog, [RuSpellGold](https://huggingface.co/datasets/RussianNLP/RuSpellGold) (строго held-out eval), учитель [ai-forever/ruBert-base](https://huggingface.co/ai-forever/ruBert-base).

</details>

<details>
<summary><b>English</b></summary>

- **smart-t9** is a standalone Windows tray app in pure Rust (**~2–4 MB Private RAM**, **0% idle CPU**, **14.4 MB single exe**, **no DLL/ONNX/GPU deps, no telemetry / no text logging**) that fixes switch chatter (`helloo → hello`, `приветт → привет`), RU/EN typos, missing spaces/hyphens (`незнаю → не знаю`, `ктото → кто-то`), wrong splits (`по этому → поэтому`), and retroactive look-back grammar/dropped letters (`я е знаю → я не знаю`, Russian `-тся/-ться`).
- Powered by a zero-copy `13.7 MB` binary model (`BinaryFuse8` 1.45M morph filter + 457k bigram PMI + custom `S³-v2` 12-word INT4 subword-state neural encoder distilled from `ruBert-base` + `chooser`/`lookback` MLPs with AVX2 kernels). Fast path: **1.4 µs p50**; neural path: **0.38 ms p50**.
- Download **[smart-t9.exe](https://github.com/AresW-dev/smart-t9/releases/latest)** and run it (installs per-user with autostart; click **More info → Run anyway** on SmartScreen since it's unsigned).
- Auto-pauses in fullscreen games. `Ctrl+Alt+P` to toggle, `Backspace` right after a fix to undo and remember the word. Compact tray menu (extra tools live under **Ещё ▸**).
- Optional anonymous GitHub Releases update checker with fail-closed SHA-256 verification and 1-click self-update (disable with `check_updates = false` in `config.ini`).
- Build from source: `cargo build --release` (MIT license).

</details>
