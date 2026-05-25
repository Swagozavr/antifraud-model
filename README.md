# Сервис скоринга мошеннических транзакций

Сервис бинарной классификации для обнаружения фрода.  
Принимает файл `test.csv`, выдаёт предсказания, топ-5 важных признаков и график распределения скоров.

## Структура проекта

```
fraud-scoring-service/
├── Dockerfile
├── requirements.txt
├── pipeline.py              # оркестратор пайплайна
├── train_save_model.py      # запускается один раз локально для обучения модели
├── models/                  # артефакты обученной модели (включены в репозиторий)
│   ├── model.json           # модель XGBoost
│   ├── aggregations.pkl     # статистики по обучающей выборке для признаков
│   ├── label_encoders.pkl   # обученные энкодеры категориальных признаков
│   └── metadata.json        # порог классификации, названия признаков, важности
├── scripts/
│   ├── load_data.py         # шаг 1 — чтение и валидация входных данных
│   ├── preprocess.py        # шаг 2 — конструирование признаков
│   ├── score.py             # шаг 3 — инференс модели
│   └── save_output.py       # шаг 4 — сохранение результатов
├── input/                   # точка монтирования входных данных
└── output/                  # точка монтирования результатов
```

## Предварительные требования

- Docker Desktop

---

## Шаг 1 — Сборка Docker-образа

```bash
docker build -t fraud-scoring-service .
```

В образ уже включена обученная модель из папки `models/`.

---

## Шаг 2 — Подготовка входных данных

Поместите файл `test.csv` в папку `input/`:

```bash
# Linux / macOS
cp /path/to/test.csv input/test.csv

# Windows (PowerShell)
Copy-Item C:\path\to\test.csv .\input\test.csv
```

Файл должен содержать следующие колонки:  
`transaction_time, merch, cat_id, amount, name_1, name_2, gender, street, one_city, us_state, post_code, lat, lon, population_city, jobs, merchant_lat, merchant_lon`

---

## Шаг 3 — Запуск контейнера

**Linux / macOS:**
```bash
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  fraud-scoring-service
```

**Windows (PowerShell):**
```powershell
docker run --rm `
  -v "${PWD}\input:/app/input" `
  -v "${PWD}\output:/app/output" `
  fraud-scoring-service
```

---

## Шаг 4 — Проверка результатов

После завершения работы контейнера в папке `output/` появятся три файла:

| Файл | Описание |
|------|----------|
| `submission.csv` | `index, prediction` — бинарная метка фрода (0 / 1) |
| `feature_importance.json` | Топ-5 признаков по метрике gain (XGBoost) |
| `scores_distribution.png` | График плотности распределения предсказанных вероятностей |

### Пример вывода

`submission.csv`:
```
index,prediction
0,0
1,0
2,1
...
```

`feature_importance.json`:
```json
{
  "amount_z_cat": 5090.79,
  "log_amount": 1255.63,
  "amount_z_merch": 1116.46,
  "cust_unique_cat": 1080.92,
  "cat_avg_amount": 707.14
}
```

---

## Шаги пайплайна внутри контейнера

Контейнер запускает `pipeline.py`, который последовательно вызывает каждый скрипт:

| Скрипт | Входные данные | Выходные данные |
|--------|---------------|-----------------|
| `scripts/load_data.py` | `input/test.csv` | `tmp/raw_data.pkl` |
| `scripts/preprocess.py` | `tmp/raw_data.pkl` + `models/*` | `tmp/processed_data.pkl` |
| `scripts/score.py` | `tmp/processed_data.pkl` + `models/model.json` | `tmp/scores.pkl` |
| `scripts/save_output.py` | `tmp/scores.pkl` | `output/*` |

Каждый скрипт можно запустить отдельно для отладки:

```bash
docker run --rm \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  --entrypoint python \
  fraud-scoring-service scripts/load_data.py
```

---

## Детали модели

- **Алгоритм:** XGBoost (`binary:logistic`)
- **Признаки:** 50+ инженерных признаков: компоненты даты/времени, расстояние Haversine между клиентом и мерчантом, агрегаты по мерчанту / категории / клиенту, относительные признаки суммы транзакции
- **Порог классификации:** подобран на OOF-предсказаниях для максимизации F1-score (OOF F1 = 0.8938)
- **Инференс:** только CPU (`tree_method=hist`)

---

## Переобучение модели (опционально)

Если нужно переобучить модель на новых данных:

```bash
# Установить зависимости
pip install -r requirements.txt

# Обучить и сохранить артефакты
python train_save_model.py --train path/to/train.csv

# Пересобрать образ
docker build -t fraud-scoring-service .
```
