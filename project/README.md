# You Are Bot — определение бота в диалоге

Соревнование: <https://stackmorelayers.ai/competitions/you-are-bot>. Для каждого участника диалога
предсказывается вероятность того, что он бот; метрика — LogLoss.
Модель v5: **0,0990** LogLoss на пяти валидационных фолдах и **0,0811** на публичном
лидерборде StackMoreLayers по историческому логу MLflow. [Публичный рейтинг](https://stackmorelayers.ai/competitions/you-are-bot/leaderboard)

## Демонстрация сервиса

На Linux amd64 с Docker Engine и Compose v2 запустите стек из каталога `project`.
Демомодель обучается на синтетических диалогах и работает на CPU в отдельном сервисе NVIDIA Triton.
Подготовьте `release/demo` экспортом из раздела «Тесты и CI/CD» или распакуйте в него демоархив релиза.

```bash
docker compose up -d --build
python3 tools/smoke.py --drift
```

- [FastAPI](http://127.0.0.1:8080/docs) принимает диалог через `POST /v1/predict`.
- [Grafana](http://127.0.0.1:3000/d/you-are-bot) показывает запросы, 5xx, p95, кеш, Triton и PSI. Для локального запуска пароль `youarebot-local` пользователя `admin` можно заменить переменной `GRAFANA_ADMIN_PASSWORD`.
- [Prometheus](http://127.0.0.1:9090/targets) отслеживает доступность сервисов.
- [Alertmanager](http://127.0.0.1:9093/#/alerts) показывает активные алерты. Факт доставки в webhook виден в `docker compose logs monitor`.

```bash
curl -fsS http://127.0.0.1:8080/v1/predict -H 'Content-Type: application/json' \
  -d '{"messages":[{"participant_index":0,"text":"Как дела?"},{"participant_index":1,"text":"Здравствуйте!"}]}'
```

Ответ содержит вероятности для участников 0 и 1, версию модели, режим `demo` или `competition` и состояние кеша.
Кеш Redis имеет TTL 300 с и версионируется по модели. Монитор сравнивает шесть числовых признаков с
обучающим профилем каждые 30 с. Окно охватывает последние 24 часа и максимум 10 000 запросов. При выборке
от 100 строк участников и PSI > 0,25 в течение 30 с срабатывает `DataDrift`. Есть правила для 5xx,
p95, недоступности сервисов и устаревания расчёта дрейфа.

## Архитектура

```mermaid
flowchart TB
  subgraph Training["Обучение"]
    Data["Диалоги, метки и конфиг"] --> Train["Python: признаки, CV и стек v5"]
    Train --> MLflow["MLflow, OOF и сабмит"]
    Train --> Export["ONNX и проверка паритета"]
    Export --> Release["Версионная папка релиза"]
  end
  subgraph Online["Скоринг"]
    Client["Клиент"] <--> API["FastAPI: валидация и признаки"]
    API <-->|"Кеш и поток признаков"| Redis["Redis"]
    API <-->|"Инференс при промахе"| Triton["NVIDIA Triton: ONNX на CPU"]
  end
  subgraph Obs["Мониторинг"]
    Drift["Расчёт PSI каждые 30 секунд"] --> Prom["Prometheus и правила"]
    Prom --> Alertmanager --> Webhook["Webhook монитора и журнал"]
    Prom --> Grafana
  end
  Release -->|"Состояние признаков"| API
  Release -->|"Граф"| Triton
  Release -->|"Эталонный профиль"| Drift
  Redis --> Drift
  API --> Prom
  Triton --> Prom
  CI["GitHub Actions"] -->|"Тесты и запуск Compose"| Online
  CI -->|"Версионный тег"| Registry["GHCR и GitHub Releases"]
```

## Релиз соревновательной v5

Поместите файлы конкурса в `data/raw/`. Новый эксперимент пишется в `mlflow-production.db`. Исторические
прогоны хранятся локально в `mlflow.db` из исходной версии проекта.

```bash
python3.12 -m venv .venv-prod
source .venv-prod/bin/activate
pip install -r deploy/requirements-competition.lock
tools/export_onnx.sh --competition --serving-dir release/competition --set resources.embed_device=cpu
RELEASE_DIR=./release/competition IMAGE_TARGET=competition docker compose up -d --build --force-recreate
python3 tools/smoke.py
```

При первом обучении и запуске скоринга веса загружаются из Hugging Face.
Для исходных соревновательных диалогов передавайте реплики в порядке JSON,
с полями `text` и `participant_index`. Поле `rel_pos` равно `(i + 0.5) / n` в выборке из `n` диалогов,
где `i` — индекс диалога с нуля. Сервис принимает `rel_pos=0.5` по умолчанию.
ONNX содержит деревья LightGBM, усреднение, бленд и температуру. Скрипт публикует релиз
после сравнения вероятностей в ONNX Runtime с исходным стеком при абсолютной погрешности ≤ 0,0001.
Релиз соревнования содержит состояние kNN с эталонными репликами из обучающей выборки и предназначен для приватного использования.

Для оценки расхождения между API и сабмитом того же релиза запустите сверку всех тестовых диалогов.

```bash
python3 tools/verify_competition.py --test data/raw/test.json \
  --ytest data/raw/ytest.csv --submission results/submission_v5.csv --report competition-check.json
```


## Тесты и CI/CD

```bash
python3.12 -m venv .venv-test
source .venv-test/bin/activate
pip install -r deploy/requirements-export.lock
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest --cov=youarebot --cov-fail-under=75
tools/export_onnx.sh --demo --output release/demo
```

В `deploy/` зафиксированы зависимости исполнения, экспорта и обучения на CPU для Python 3.12.
Версии образов перечислены в `compose.yaml` и `Dockerfile`. GitHub Actions запускает тесты,
экспортирует ONNX, проверяет конфигурацию и запускает стек с тестовым трафиком до доставки уведомления.
Успешная проверка тега формата `v1.0.0` запускает публикацию образа в GHCR и архива с демомоделью, прошедшей проверку Compose, в GitHub Releases.

## Запуск end-to-end

```bash
# данные соревнования: train.json, ytrain.csv, test.json, ytest.csv, sample_submission.csv -> data/raw/
./run.sh
```

`run.sh` создаёт `.venv`, ставит зависимости из `requirements.txt`, проверяет данные и запускает
эксперимент: признаки → кросс-валидация → обучение на всём train → сабмит `results/submission_v5.csv`.
Всё логируется в MLflow.

- без CV (только обучение и сабмит): `./run.sh --no-cv`;
- переопределить любой параметр: `./run.sh --set level2.n_seeds=3 cv.seeds=[0,1,2]`.

Нужен Python 3.14 (другой интерпретатор: `PYTHON=python3.14 ./run.sh`). Полный прогон на MacBook Air M2 —
~15 минут (`resources.threads: 4`).
При первом запуске с Hugging Face скачиваются модели эмбеддингов rubert-tiny2 и multilingual-e5-base.

## Трекинг (MLflow)

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db   # запускать из этой папки
```

Эксперимент `you-are-bot`, прогоны версий решения v2–v5:

| Прогон | CV LogLoss | LB LogLoss |
|---|---|---|
| v2_lgb_stack | 0.1143 | 0.0926 |
| v3_et_msglr | 0.1083 | 0.0834 |
| v4_blend_dialog | 0.1027 | 0.0811 |
| v5_bag_temp | 0.0990 | 0.0811 |

В каждом прогоне:
- **параметры** — все ключи `configs/config.yaml`;
- **метрики** — LogLoss каждого фолда, итоговый CV, время; `lb_logloss` — скор публичного лидерборда,
  дописан в прогон после отправки сабмита;
- **артефакты** — сабмит, OOF-предсказания, важность признаков, итоговый конфиг, `requirements.txt`;
- **теги** — MD5 файлов данных, версия Python, архитектура.

## Код

```
project/
├── run.sh               # точка входа
├── requirements.txt     # все зависимости с точными версиями
├── configs/config.yaml  # все параметры эксперимента
├── deploy/             # зависимости и конфигурация мониторинга
└── src/youarebot/
    ├── data.py          # загрузка данных, таблица «один участник — одна строка», базовые признаки
    ├── features.py      # позиция во времени, стиль, эмбеддинги, kNN по репликам, таблица сообщений
    ├── models.py        # 1-й уровень (OOF), 2-й уровень (LightGBM), бленд, бэггинг, температура
    ├── pipeline.py      # CV → обучение → сабмит, логирование в MLflow
    └── config.py        # загрузка конфига, ограничение потоков
```
