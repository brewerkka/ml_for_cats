# Распознавание режима движения по данным IMU

ML-модуль для классификации активности по данным инерциальных датчиков: три класса — **покой**, **ходьба**, **бег** (rest, walk, run). Реализованы пайплайн (окна → признаки → обучение → валидация), временное разбиение с gap, метрики классификации и онлайн-метрики (time-to-detect, частота ложных переключений).

---

## Воспроизведение результатов

Из корня репозитория:

```bash
pip install -e .
export PYTHONPATH="${PWD}:${PYTHONPATH}"
python scripts/run_pipeline.py --model rf --augment --balance
```

Метрики: `artifacts/model/metrics.json` (accuracy, macro_f1, balanced_accuracy). По классам и матрица ошибок: `artifacts/model/report.json`, `artifacts/model/split_info.json`. Фигуры: `artifacts/figures/`. Для воспроизводимости в обучении используется `random_seed=42` (задаётся в `train_model.py`).

Без CatBoost достаточно `--model rf`; при установленном CatBoost можно опустить `--model rf`. Опции `--augment` и `--balance` соответствуют конфигурации, при которой получены приведённые в статье метрики.

---

## Данные

- **data/data_10ms.csv** — запись ~100 Гц (колонки Time, Activity, Raw/Filtered Ax…Gz).
- **data/data_500ms.csv** — запись ~1 Гц, разделитель `;`.

Обе записи преобразуются в оконные датасеты (параметры T, S, fs в скриптах), объединяются; обучение выполняется на объединённом наборе.

---

## Запуск пайплайна

Полный проход (окна по двум CSV → объединение → обучение → фигуры):

```bash
python scripts/run_pipeline.py --model rf --augment --balance
```

---

## Валидация и метрики

- **Разбиение:** по умолчанию temporal (blocked + gap). Доступны `temporal_cv`, `stratified`; при наличии колонки animal_id — `--group-by animal_id`
- **Классификация:** accuracy, macro-F1, balanced accuracy, confusion matrix — в `artifacts/model/metrics.json` и `report.json`
- **Онлайн:** time-to-detect (с), частота ложных переключений (1/мин) — в `artifacts/figures/online_metrics.json`

Ограничение при отсутствии animal_id: *«Оценка проведена по временному разбиению (blocked+gap), что снижает утечку между соседними окнами, но не заменяет проверку обобщения по животным»*

---

## Ограничения и расширения

Объем данных ограничен; animal_id и метки поверхности в текущих данных могут отсутствовать. Расширение: калибровка вероятностей, обучение представлений, валидация по животным при появлении идентификаторов. Варианты настройки (больше окон, CatBoost, temporal_cv) — через опции `run_pipeline.py` (`--S10`, `--augment`, `--balance`, `--split`, `--model`).

---

## Структура репозитория

| Каталог/файл | Назначение |
|--------------|-------------|
| **data/** | Исходные CSV (data_10ms.csv, data_500ms.csv) |
| **imu_ml/** | Библиотека: загрузка, окна, признаки, обучение, визуализация |
| **scripts/run_pipeline.py** | Полный пайплайн (рекомендуемый запуск) |
| **scripts/make_dataset.py** | Построение окон по одному CSV |
| **scripts/merge_window_datasets.py** | Объединение оконных датасетов |
| **scripts/train_model.py** | Обучение и сохранение модели и метрик |
| **scripts/make_figures.py** | Построение фигур для отчёта |
| **scripts/data_quality_report.py** | Отчет по качеству данных |
| **scripts/online_inference_demo.py** | Демо онлайн-инференса и стабилизации |