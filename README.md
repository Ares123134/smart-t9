<p align="center">
  <img src="assets/banner.png" alt="smart-t9" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Ares123134/smart-t9/releases/latest"><img src="https://img.shields.io/github/v/release/Ares123134/smart-t9?color=2ecc71&label=скачать" alt="Release" /></a>
  <a href="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml"><img src="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT" /></a>
</p>

**smart-t9** — маленькая фоновая прога для Windows. Если на клавиатуре кнопка сама печатается по два раза (`приветт`, `helloo`) или ты случайно промахнулся по буквам (`пирвет`, `превет`, `спасиба`) — она тихо чинит это прямо во время ввода.

**Запуск за 5 секунд:** качаешь один файл **[smart-t9.exe](https://github.com/Ares123134/smart-t9/releases/latest)** → запускаешь → готово, висит у часов и работает.

> Если Windows покажет окно «Система защитила ваш компьютер» — просто нажми **Подробнее → Выполнить в любом случае** (так бывает у любой бесплатной программы без платной подписи; весь код открыт здесь).

---

## Что делает

- **Убирает лишние двойные буквы** — сама замечает, какая кнопка на клавиатуре глючит, и режет только её. Остальные клавиши не трогает.
- **Чинит частые опечатки (RU и EN)** — переставленные буквы (`пирвет → привет`, `becuase → because`), пропущенные (`првет → привет`, `отуда → оттуда`) и обычные промахи (`превет → привет`, `спасиба → спасибо`, `харашо → хорошо`).
- **Не портит нормальную речь** — оставляет как есть `оттуда`, `класс`, `группа`, `оффлайн`, `address`, растягивания типа `даааа` и `привееет`, сленг, мат, ссылки и код.
- **Не мешает в играх** — сама отключается в полноэкранных играх, плюс популярные игры и менеджеры паролей уже в исключениях.
- **Почти ничего не ест** — около **12 МБ** памяти и **0%** нагрузки на проц.
- **Ничего не сохраняет** — не лезет в интернет и не записывает, что ты печатаешь.

## Управление

- **`Ctrl + Alt + P`** — поставить на паузу / включить обратно.
- **`Backspace` сразу после правки** — вернуть слово как было (прога запомнит и больше его не тронет; в чатах после `Enter` не срабатывает, чтобы не слать второе сообщение).
- **Правый клик по иконке у часов** — статистика, настройки, автозапуск и полное удаление с ПК.

---

<details>
<summary><b>Для разрабов: как устроено и как собрать</b></summary>

Чистый Rust (`std` + `windows-sys`), без нейросетей и без захардкоженных списков слов.

- Ловит повторные нажатия через `WH_KEYBOARD_LL` по системному `kb.time` (автоповтор при зажатии игнорируется), подстраивает порог отдельно под каждую клавишу и сохраняет его в `keys_state.bin`.
- Медленные дубли и опечатки проверяет встроенная статистическая модель `data/model.bin` (10 МБ: символьные n-граммы + хэшированные RU/EN слова + Bloom-фильтр русских форм). ~7.5 µs на слово.
- `user_state.bin` хранит только необратимые хэши (отдельный блок под откаты и принятые слова).
- Повторный запуск нового `.exe` аккуратно обновляет копию в `%LOCALAPPDATA%\smart-t9\` и автозапуск в `HKCU\...\Run`.
- Удаление: меню в трее → `Удалить с ПК...` или `smart-t9.exe --uninstall`. Без установки: `smart-t9.exe --no-install`.

Сборка (`data/model.bin` и иконка встраиваются автоматически):

```powershell
cargo build --release
```

Тесты, замер скорости и запуск с логом в консоли:

```powershell
.\target\release\smart-t9-cli.exe test --model data\model.bin
.\target\release\smart-t9-cli.exe bench --model data\model.bin
.\target\release\smart-t9-cli.exe run --model data\model.bin
```

Открытые корпуса для `data/model.bin`: [FrequencyWords](https://github.com/hermitdave/FrequencyWords), [hingston/russian](https://github.com/hingston/russian), [danakt/russian-words](https://github.com/danakt/russian-words).

</details>

<details>
<summary><b>English</b></summary>

**smart-t9** is a tiny Windows tray app in pure Rust that stops keys from double-typing (`helloo → hello`, `приветт → привет`) and fixes common RU/EN typos (`becuase → because`, `teh → the`) without eating RAM (~12 MB), without internet access, and without logging what you type.

- Download **[smart-t9.exe](https://github.com/Ares123134/smart-t9/releases/latest)** and run it (installs per-user with autostart; click **More info → Run anyway** on SmartScreen since it's unsigned).
- Learns a separate timing threshold per failing key while leaving healthy keys and intentional doubles (`address`, `оттуда`) alone.
- Auto-pauses in fullscreen games. `Ctrl+Alt+P` to toggle, `Backspace` right after a fix to undo and remember the word, or tray → **Удалить с ПК...** / `--uninstall` to remove.
- Build from source: `cargo build --release` (MIT license).

</details>
