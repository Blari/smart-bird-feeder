# 🐦 Smart Bird Feeder — Умная кормушка за окном

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-5C3EE8?logo=opencv&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26x-Intel%20OpenVINO-0071C5?logo=intel&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-WAL-003B57?logo=sqlite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E)

Автономная система компьютерного зрения для круглосуточного наблюдения за зимующими птицами на оконной кормушке: **живое видео с пометками ИИ**, **автоматический учёт визитов и видов**, **визуальный датчик уровня семечек**, **аналитика по солнцу и погоде** и **публичная онлайн-трансляция через VPS**.

> 🌐 **Публичная онлайн-витрина:** https://alexvm-de6b.dev.appwizzy.dev/birds/

---

## 📸 Как это выглядит вживую

| Распознавание вида (`Синица 100%`) и уровня корма (`SEED 89%`) | Синица забирает семечку в реальном времени |
| :---: | :---: |
| ![Большая синица на кормушке с разметкой ИИ](docs/screenshots/02_tit_profile_150123.jpg) | ![Синица с семечкой в клюве](docs/screenshots/03_tit_with_seed_150140.jpg) |

На каждом кадре отображаются:
- 🟩 **Зелёная рамка и подпись** — распознанная птица и её вид (собственная обученная модель: *Синица*, *Поползень*, *Воробей* и др.).
- 🟨 **Янтарная рамка** — зона движения OpenCV.
- 🌻 **Золотистый слой `SEED XX%`** — оптический датчик наполненности прозрачного лотка семечками.
- 📊 **Верхняя и нижняя телеметрия** — время отклика нейросети, процент экономии кадров, счётчик визитов за день.

---

## ✨ Основные возможности

- **Гибридный пайплайн OpenCV + YOLO26x (Intel OpenVINO):**
  - Лёгкий детектор движения (`MOG2`) отсекает ~85–95% пустых кадров, когда на кормушке тихо.
  - Флагманская нейросеть **YOLO26x** работает в отдельном фоновом потоке на встроенной графике **Intel Arc GPU (`OpenVINO XPU`)**, оставляя видеопоток плавным (10–20 FPS).
- **Интерактивное обучение на своих фото (Human-in-the-Loop):**
  - Камера сама вырезает портреты гостей в очередь разметки.
  - Пакетная и поштучная разметка прямо в браузере + обучение собственного классификатора `YOLO26n-cls` за 1–2 минуты.
- **Оптический датчик уровня корма (`src/food_meter.py`):**
  - Измеряет высоту слоя семечек по контрастно-нормированному вертикальному профилю текстуры и темноты (устойчив к смене освещённости).
  - Удобная калибровка «0% / 100%» в один клик прямо из веб-интерфейса.
- **Надёжное хранилище SQLite (`WAL`-режим):**
  - Единая база `data/birdfeeder.db` для визитов, замеров корма и погоды с индексами по дате и видам.
  - Устойчива к внезапным перезагрузкам; выгрузка любой выборки в Excel/CSV в один клик.
- **Аналитика и ритмы птиц:**
  - Точный офлайн-расчёт рассвета, восхода, заката и сумерек через `astral` для любого населённого пункта (встроен живой автокомплит городов и деревень).
  - Автоматическая подгрузка архива погоды через Open-Meteo (температура, осадки) и графики зависимости активности от мороза и яркости неба.
- **Публичный веб-дашборд 24/7 (для 20–30+ зрителей):**
  - Ноутбук отправляет **один** WebSocket-поток (`960×540`, ~10–12 FPS, ~55 КБ/кадр) и инкрементально досылает новые строки SQLite по HTTPS с 256-битным Bearer-токеном.
  - На сервере работает ретранслятор и read-only дашборд с 5-секундным кэшем в RAM и адаптивной мобильной вёрсткой.

---

## 🏗 Архитектура

```mermaid
flowchart LR
    subgraph Home["💻 Домашняя станция (ноутбук + USB-камера)"]
        CAM["USB-камера 720p"] --> MON["monitor.py<br/>OpenCV MOG2 → YOLO26x OpenVINO<br/>→ Custom Classifier + Food Meter"]
        MON --> DB[("SQLite WAL<br/>data/birdfeeder.db")]
        MON --> MJPEG["Локальный MJPEG :8502"]
        DB --> LOCAL_UI["Локальный дашборд :8501<br/>(управление + обучение)"]
        DB --> SYNC["cloud_sync.py"]
        MJPEG --> SYNC
    end

    subgraph VPS["☁️ Публичный сервер (VPS + Nginx + HTTPS)"]
        SYNC -- "WSS 960×540 ~12 FPS<br/>+ HTTPS JSON (Bearer)" --> RELAY["stream_relay.py<br/>MJPEG Fan-out + Ingest"]
        RELAY --> VPS_DB[("SQLite WAL<br/>реплика на VPS")]
        VPS_DB --> PUB_UI["Публичный дашборд<br/>BIRD_PUBLIC_MODE=1"]
        RELAY -- "/birds-stream/stream" --> USERS["📱 Зрители (ПК и телефоны)"]
        PUB_UI -- "/birds/" --> USERS
    end
```

---

## 🚀 Быстрый старт (локальная станция)

### 1. Клонирование и окружение (Python 3.11+)

```bash
git clone https://github.com/Blari/smart-bird-feeder.git
cd smart-bird-feeder
python -m venv .venv
```

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
# Сначала CPU PyTorch (экономит место на ноутбуках с Intel Arc / OpenVINO):
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Запуск дашборда

```bash
streamlit run src/dashboard.py --server.port 8501
```

Или на Windows просто запустите **`run_dashboard.bat`** и откройте **http://localhost:8501**.

Внутри веб-интерфейса всё настраивается без консоли:
1. В **«⚙️ Настройки и журнал»** выберите номер USB-камеры, рамку кормушки (`ROI`), зону лотка с семечками и ваш город.
2. Нажмите **«▶ Запустить»** в шапке — пойдёт прямой эфир и автоматическая запись визитов в SQLite.
3. Когда соберутся первые портреты птиц, обучите распознавание видов во вкладке **«🎓 Обучить ИИ»**.

---

## ☁️ Развёртывание публичной витрины на VPS

На сервере не нужны PyTorch, Ultralytics и OpenVINO — достаточно лёгкого окружения:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-vps.txt
```

1. Задайте секретный токен в `.ingest.env` (`BIRD_INGEST_TOKEN=<случайный_токен>`).
2. Запустите `src/stream_relay.py` (публичный ретранслятор `:8502`, HTTP-приёмник `:18503`, WebSocket-приёмник `:18504`).
3. Запустите дашборд в публичном режиме:
   ```bash
   TZ=Europe/Minsk \
   BIRD_PUBLIC_MODE=1 \
   BIRD_PUBLIC_STREAM_URL=/birds-stream/stream \
   .venv/bin/streamlit run src/dashboard.py \
     --server.port 8501 --server.address 127.0.0.1 \
     --server.baseUrlPath /birds --server.headless true
   ```
4. Проксируйте через Nginx `/birds/` → `:8501`, `/birds-stream/` → `:8502`, `/birds-ingest/ws` → `:18504`, `/birds-ingest/` → `:18503`.
5. На домашнем ноутбуке сохраните тот же токен в `.ssh/ingest_token` (или переменную `BIRD_INGEST_TOKEN`), укажите `BIRD_PUBLIC_URL`, `BIRD_INGEST_URL`, `BIRD_WS_INGEST_URL` и включите трансляцию в настройках дашборда (или через `run_cloud_sync.bat`).

---

## 📁 Структура проекта

| Файл | Назначение |
|---|---|
| `src/monitor.py` | Основной видеопайплайн: OpenCV `MOG2` + асинхронный `YOLO26x OpenVINO` + классификатор видов + локальный MJPEG |
| `src/dashboard.py` | Веб-дашборд на Streamlit (локальный и публичный режимы, светлая/тёмная тема, мобильная адаптация) |
| `src/db.py` | Единая БД SQLite (`WAL`), схемы `visits` / `food_log` / `weather`, инкрементальные выборки и миграция из CSV |
| `src/analytics.py` | Расчёт восхода/заката (`astral`), архив и геокодинг Open-Meteo, дневные сводки |
| `src/food_meter.py` | Визуальный OpenCV-датчик наполненности кормушки семечками и превью калибровки |
| `src/trainer.py` | Интерактивная разметка портретов и дообучение `YOLO26n-cls` на видах птиц |
| `src/controller.py` | Управление фоновыми процессами камеры, сканер камер и запись тестовых роликов |
| `src/stream_relay.py` | Сервер-ретранслятор MJPEG (fan-out на 30+ зрителей) и защищённый WebSocket/HTTP-приёмник для VPS |
| `src/cloud_sync.py` | Односторонняя синхронизация ноутбук → VPS: WebSocket-видео (`960×540`) + инкрементальная досылка SQLite |
| `src/benchmark.py` | Сравнительные замеры скорости алгоритмов (OpenCV / YOLO / Гибрид CPU & Intel Arc GPU) |
| `run_*.bat` | Ярлыки быстрого запуска на Windows |

---

## 📄 Лицензия

Проект распространяется под лицензией [MIT](LICENSE).
