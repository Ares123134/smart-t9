<p align="center">
  <img src="assets/banner.png" alt="smart-t9" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Ares123134/smart-t9/releases/latest"><img src="https://img.shields.io/github/v/release/Ares123134/smart-t9?color=2ecc71&style=for-the-badge&label=%D0%A1%D0%9A%D0%90%D0%A7%D0%90%D0%A2%D0%AC%20EXE" alt="Скачать" /></a>
  <a href="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml"><img src="https://github.com/Ares123134/smart-t9/actions/workflows/ci.yml/badge.svg?style=for-the-badge" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3498db?style=for-the-badge" alt="MIT" /></a>
</p>

<p align="center">
  <b>Маленькая фоновая прога для Windows.</b><br/>
  Если кнопка сама нажимается два раза (<code>приветт</code>, <code>helloo</code>)<br/>
  или ты промахнулся по буквам (<code>пирвет</code>, <code>превет</code>, <code>спасиба</code>) — тихо чинит прямо во время ввода.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/RAM-~12%20%D0%9C%D0%91-2ecc71?style=for-the-badge&labelColor=1b222c" alt="RAM ~12 МБ" />
  <img src="https://img.shields.io/badge/CPU-0%25%20%D0%B2%20%D0%BF%D1%80%D0%BE%D1%81%D1%82%D0%BE%D0%B5-2ecc71?style=for-the-badge&labelColor=1b222c" alt="CPU 0%" />
  <img src="https://img.shields.io/badge/EXE-10.5%20%D0%9C%D0%91-2d3748?style=for-the-badge&labelColor=1b222c" alt="EXE 10.5 МБ" />
  <img src="https://img.shields.io/badge/%D0%9B%D0%BE%D0%B3%D0%B8%20%D0%B8%20%D1%81%D0%B5%D1%82%D1%8C-%D0%9D%D0%95%D0%A2-2d3748?style=for-the-badge&labelColor=1b222c" alt="Без логов и сети" />
</p>

<p align="center">
  <sub>Для понимания: одна вкладка браузера или Discord обычно едят в десятки раз больше.<br/>Написано на чистом Rust — запускается мгновенно и вообще не ощущается на ПК.</sub>
</p>

---

### Запуск за 5 секунд

1. Качаешь один файл **[smart-t9.exe](https://github.com/Ares123134/smart-t9/releases/latest)** и запускаешь.
2. Всё — прога сама ставится, добавляется в автозапуск и тихо висит у часов. Права админа не нужны.

> Если вылезет окно Windows «Система защитила ваш компьютер» — нажми **Подробнее → Выполнить в любом случае** (так бывает у бесплатных программ без платной подписи, весь код открыт здесь).

### Что делает

- **Убирает лишние двойные буквы** — сама понимает, какая именно кнопка на клавиатуре глючит, и режет только её. Остальные клавиши не трогает.
- **Чинит частые опечатки (RU и EN)** — переставленные буквы (`пирвет → привет`, `becuase → because`), пропущенные (`првет → привет`, `отуда → оттуда`) и промахи (`превет → привет`, `спасиба → спасибо`, `харашо → хорошо`).
- **Не портит нормальную речь** — оставляет `оттуда`, `класс`, `группа`, `оффлайн`, `address`, растягивания вроде `даааа` и `привееет`, сленг, мат, ссылки и код.
- **Не мешает в играх** — сама отключается в полноэкранном режиме, популярные игры и менеджеры паролей уже в исключениях.
- **Ничего не сохраняет** — не лезет в интернет и не записывает, что ты печатаешь.

### Управление

| Действие | Как сделать |
| --- | --- |
| Пауза / включить обратно | **`Ctrl + Alt + P`** |
| Вернуть слово как было | **`Backspace`** сразу после правки (прога запомнит и больше не тронет) |
| Настройки, автозапуск, удаление | **Правый клик по иконке у часов** |

<sub>В чатах после <code>Enter</code> откат не срабатывает, чтобы случайно не отправить второе сообщение.</sub>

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

**smart-t9** is a tiny Windows tray app in pure Rust (**~12 MB RAM**, **0% idle CPU**, **10.5 MB single exe**, **no internet / no logging**) that stops keys from double-typing (`helloo → hello`, `приветт → привет`) and fixes common RU/EN typos (`becuase → because`, `teh → the`).

- Download **[smart-t9.exe](https://github.com/Ares123134/smart-t9/releases/latest)** and run it (installs per-user with autostart; click **More info → Run anyway** on SmartScreen since it's unsigned).
- Learns a separate timing threshold per failing key while leaving healthy keys and intentional doubles (`address`, `оттуда`) alone.
- Auto-pauses in fullscreen games. `Ctrl+Alt+P` to toggle, `Backspace` right after a fix to undo and remember the word, or tray → **Удалить с ПК...** / `--uninstall` to remove.
- Build from source: `cargo build --release` (MIT license).

</details>
