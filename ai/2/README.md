# FishGrow · Лабораторная работа № 2

Прогнозирование массы рыбы по геометрическим размерам и виду. Работа включает сравнение регрессионных моделей, групповую перекрёстную проверку, отслеживание экспериментов в MLflow и анализ ошибок.

[Методичка](docs/lab02-assignment.pdf) · [Блокнот](notebooks/02-regression.ipynb) · [Отчёт](reports/lab02-report.md) · [Паспорт модели](models/model-card.md)

## Результат

Для обучения использованы 88 наблюдений, для независимой тестовой оценки — 23. Итоговая модель E2 представляет собой Ridge-регрессию с параметром `alpha = 0.1`, логарифмированием размеров и массы, стандартизацией числовых признаков и One-Hot Encoding вида рыбы.

| Метрика | Среднее по пяти блокам CV | Тестовая выборка |
|---|---:|---:|
| MSE, г² | 3649,27 | 802,15 |
| MAE, г | 34,32 | 16,89 |
| R² | 0,9695 | 0,9896 |

E2 выбрана по результатам перекрёстной проверки до тестовой оценки. Все шесть конфигураций сравнены на одном разбиении. Дополнительное задание выполнено методом группового Bootstrap с 10 000 повторений.

## Структура проекта

| Путь | Назначение |
|---|---|
| [data/fish_participant.csv](data/fish_participant.csv) | Исходные данные лабораторной |
| [data/split.csv](data/split.csv) | Зафиксированные индексы и группы Train/Test |
| [configs/config.json](configs/config.json) | Параметры перекрёстной проверки и сетки гиперпараметров |
| [src/train.py](src/train.py) | Обучение и регистрация экспериментов |
| [src/evaluate.py](src/evaluate.py) | Оценивание сохранённых моделей на Test |
| [src/features.py](src/features.py) | Расчёт производного признака Volume |
| [notebooks/02-regression.ipynb](notebooks/02-regression.ipynb) | Анализ, графики и Bootstrap |
| [models/best_model.joblib](models/best_model.joblib) | Обученная итоговая цепочка обработки E2 |
| [models/best_model.run_id](models/best_model.run_id) | Идентификатор запуска E2 в MLflow |
| [reports/test_metrics.csv](reports/test_metrics.csv) | Итоговая таблица тестовых метрик |
| [reports/predictions/](reports/predictions/) | Прогнозы и остатки CV и Test |
| [reports/figures/](reports/figures/) | Графики прогнозов и остатков |
| [reports/grid_search/](reports/grid_search/) | Результаты подбора гиперпараметров |
| [mlflow.db](mlflow.db) | Локальная база метаданных экспериментов |
| [tests/test_model.py](tests/test_model.py) | Пять проверок разбиения, модели и метрик |
| [tests/test_experiments.py](tests/test_experiments.py) | Сверка шести запусков с исходной таблицей, прогнозами, Run ID и тестовыми метриками |
| [requirements.txt](requirements.txt) | Версии основных библиотек |

Артефакты MLflow располагаются в каталоге `mlruns/` в корне репозитория. Вместе с базой `ai/2/mlflow.db` они образуют локальный журнал экспериментов.

## Проверка сохранённых результатов

До запуска нового обучения проверьте результаты из корня репозитория в окружении `fishgrow-ml`.

```powershell
python -B -m unittest discover -s ai/2/tests -v
```

Тесты сверяют все шесть конфигураций с сохранённым разбиением и пересчитывают MSE, MAE и R² по прогнозам. Сервер MLflow для этой проверки не нужен. При повторном обучении меняются идентификаторы запусков, поэтому перед новой сверкой обновите итоговую таблицу через `evaluate.py`.

Git выдаёт `data/fish_participant.csv` с окончаниями строк CRLF, чтобы SHA-256 соответствовал файлу в отчёте. Хеш объекта Git и хеш файла в рабочем каталоге вычисляются по разным правилам.

## Окружение

Работа выполнена в Conda-окружении `fishgrow-ml` с Python 3.11.18, scikit-learn 1.9.1 и MLflow 3.19.0. Все команды ниже рассчитаны на PowerShell и выполняются из корня репозитория. Для обучения также требуется Git, поскольку его идентификатор коммита сохраняется в MLflow.

При первой установке создайте окружение.

```powershell
conda create -n fishgrow-ml -c conda-forge python=3.11.18 pip
conda activate fishgrow-ml
python -m pip install -r ai/2/requirements.txt
```

Для существующего окружения достаточно команды `conda activate fishgrow-ml`. Если PowerShell не распознаёт Conda, используйте терминал Anaconda Prompt или инициализируйте Conda для PowerShell.

## Воспроизведение экспериментов

Обучение использует сохранённое разбиение `data/split.csv` и настройки из `configs/config.json`. Параметры разбиения в конфигурации фиксируют условия получения этого файла. Само разбиение воспроизводится в первых ячейках блокнота.

```powershell
foreach ($experiment in @("E0", "E1", "E1_log1p", "E2", "E3", "E4")) {
    python ai/2/src/train.py $experiment
    if ($LASTEXITCODE -ne 0) { throw "Ошибка обучения $experiment" }
}
python ai/2/src/evaluate.py
python -m unittest discover -s ai/2/tests -v
```

Каждое обучение создаёт новый запуск MLflow, сохраняет модель, её идентификатор, CV-прогнозы и график остатков. Скрипт оценки обновляет тестовые прогнозы, диаграммы и тестовые метрики шести соответствующих запусков. Ожидаемый результат автоматических тестов — пять успешно выполненных проверок.

На другом компьютере для полного воспроизведения используйте рабочую копию с новой базой MLflow, предварительно сохранив исходную базу и артефакты отдельно. В существующей базе находятся абсолютные пути к локальному хранилищу артефактов. При запуске обучения в рабочей копии без прежней базы MLflow создаст новое хранилище по текущему пути.

## Просмотр MLflow и блокнота

Для текущего локального журнала выполните из корня репозитория

```powershell
python -m mlflow ui --backend-store-uri "sqlite:///ai/2/mlflow.db" --host 127.0.0.1 --port 5000
```

Откройте в браузере `http://127.0.0.1:5000`, выберите **Model training → FishGrow → Runs**. Параметры, метрики, модели и графики находятся внутри соответствующих запусков. Их актуальные идентификаторы указаны в файлах `models/*.run_id` и `reports/test_metrics.csv`.

Для анализа откройте `ai/2/notebooks/02-regression.ipynb` в VS Code с расширениями Python и Jupyter. Выберите ядро `fishgrow-ml` и выполните **Restart Kernel → Run All**. Рабочий каталог ядра должен быть `ai/2` или `ai/2/notebooks`. При выполнении блокнот воспроизводит исходное разбиение и читает сохранённые результаты обучения. Для графика устойчивости коэффициентов требуется доступ к артефактам MLflow.

Паспорт модели можно прикрепить к актуальному запуску E2 после воспроизведения результатов.

```powershell
@'
from pathlib import Path
from mlflow.tracking import MlflowClient

root = Path("ai/2").resolve()
client = MlflowClient(tracking_uri="sqlite:///" + (root / "mlflow.db").as_posix())
run_id = (root / "models/best_model.run_id").read_text().strip()
client.log_artifact(run_id, str(root / "models/model-card.md"))
'@ | python -
```

При новых запусках `train.py` автоматически сохраняет конфигурацию. Значения отчёта и паспорта соответствуют проведённым экспериментам. После изменения данных или параметров обучения итоговые показатели и паспорт требуется актуализировать.

## Источник данных

Использован файл `fish_participant.csv` из исходного проекта регрессии массы рыбы. Версия источника закреплена коммитом [c948d7fa6e6e79f511ac1773fa2d2b11c431e8a9](https://github.com/esharma3/fish_weight_prediction_machine_learning/tree/c948d7fa6e6e79f511ac1773fa2d2b11c431e8a9). Контрольная сумма SHA-256 исходного CSV записана в отчёте и параметрах MLflow.
