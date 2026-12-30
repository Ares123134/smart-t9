<p align="center">
  <img src="assets/banner.png" alt="smart-t9" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/AresW-dev/smart-t9/releases/latest"><img src="https://img.shields.io/github/v/release/AresW-dev/smart-t9?color=2ecc71&style=for-the-badge&labelColor=1b222c&label=%D0%A1%D0%9A%D0%90%D0%A7%D0%90%D0%A2%D0%AC%20EXE" alt="Скачать" /></a>
  <a href="https://github.com/AresW-dev/smart-t9/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/AresW-dev/smart-t9/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=1b222c" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3498db?style=for-the-badge&labelColor=1b222c" alt="MIT" /></a>
</p>

<p align="center">
  <b>~12 МБ RAM</b> &nbsp;·&nbsp; <b>0% CPU</b> &nbsp;·&nbsp; <b>10.5 МБ .exe</b> &nbsp;·&nbsp; <b>без логов и телеметрии</b><br/>
  <sub>легче, чем одна открытая вкладка в браузере</sub>
</p>

---

Маленькая прога в трей для Windows. Начала двоить кнопка на клаве (`приветт`, `helloo`) или промахиваешься по буквам (`пирвет`, `превет`, `спасиба`) — она тихо правит это прямо пока печатаешь.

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

<sub>С наступающим, пусть в новом году кнопки не даблят.</sub>

---

<details>
<summary><b>Для разрабов: как устроено и как собрать</b></summary>

Чистый Rust (`std` + `windows-sys`), без нейросетей и без захардкоженных списков слов.

- Ловит повторные нажатия через `WH_KEYBOARD_LL` по системному `kb.time` (автоповтор при зажатии игнорируется), подстраивает порог отдельно под каждую клавишу и сохраняет его в `keys_state.bin`.
- Медленные дубли и опечатки проверяет встроенная статистическая модель `data/model.bin` (10 МБ: символьные n-граммы + хэшированные RU/EN слова + Bloom-фильтр русских форм). ~7.5 µs на слово, ~12 МБ Private RAM (~22–32 МБ Working Set вместе с системными DLL Windows и смаппленной моделью).
- `user_state.bin` хранит только необратимые хэши (отдельный блок под откаты и принятые слова).
- Повторный запуск нового `.exe` аккуратно обновляет копию в `%LOCALAPPDATA%\smart-t9\` и автозапуск в `HKCU\...\Run`.
- Удаление: меню в трее → `Удалить с ПК...` или `smart-t9.exe --uninstall`. Без установки: `smart-t9.exe --no-install`.

```powershell
cargo build --release                                  # сборка (модель и иконка встраиваются сами)
.\target\release\smart-t9-cli.exe test --model data\model.bin
.\target\release\smart-t9-cli.exe bench --model data\model.bin
.\target\release\smart-t9-cli.exe run --model data\model.bin
```

Открытые корпуса для `data/model.bin`: [FrequencyWords](https://github.com/hermitdave/FrequencyWords), [hingston/russian](https://github.com/hingston/russian), [danakt/russian-words](https://github.com/danakt/russian-words).

</details>

<details>
<summary><b>English</b></summary>

- **smart-t9** is a tiny Windows tray app in pure Rust (**~12 MB RAM**, **0% idle CPU**, **10.5 MB single exe**, **no telemetry / no text logging**) that stops keys from double-typing (`helloo → hello`, `приветт → привет`) and fixes common RU/EN typos (`becuase → because`, `teh → the`).
- Download **[smart-t9.exe](https://github.com/AresW-dev/smart-t9/releases/latest)** and run it (installs per-user with autostart; click **More info → Run anyway** on SmartScreen since it's unsigned).
- Learns a separate timing threshold per failing key while leaving healthy keys, rapid laughter/alternating bursts (`hahaha`, `ахахаха`), expressive stretching (`даааа`), and intentional doubles (`address`, `оттуда`) alone.
- Auto-pauses in fullscreen games. `Ctrl+Alt+P` to toggle, `Backspace` right after a fix to undo and remember the word. Compact tray menu (extra tools live under **Ещё ▸**).
- Optional anonymous GitHub Releases update checker with SHA-256 verification and 1-click self-update (disable with `check_updates = false` in `config.ini`).
- Build from source: `cargo build --release` (MIT license).

</details>
