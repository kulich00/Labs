# Лабораторная работа № 1. FishGrow. Исследовательский анализ данных

## 1. Воспроизведение исходного проекта

Исходный репозиторий: [Fish Dimensions Regression Analysis](https://github.com/tylerrussin/Fish-Dimensions-Regression-Analysis).

| Параметр | Значение |
|---|---|
| Исходный коммит | `1f65547b63c3043e2dcfff0c6435afa993331d4e` |
| Рабочая ветка | `lab/01-eda` |
| Окружение | Windows PowerShell, Conda `fishgrow-lab1`, Python `3.7.12` |
| Команда запуска | `python run.py` |

До начала работы локальных изменений не было. В корне репозитория присутствовали `run.py`, `app.py`, `pages/`, `assets/`, `Pipfile` и `Pipfile.lock`.

### Диагностика и установка зависимостей

При первой попытке запуска Python завершил работу с ошибкой `ModuleNotFoundError: No module named 'dash'`. Команда `python -m pip --version` также завершилась ошибкой `No module named pip`.

В окружении Conda восстановили `pip` и установили пакеты по `Pipfile.lock`, сохранив закреплённые версии, условия установки и контрольные суммы. В lock-файле указаны Dash 2.1.0, Dash Bootstrap Components 1.0.3, pandas 1.3.5 и statsmodels 0.13.2.

### Проверка запуска

При повторном запуске Dash открыл локальный сервер по адресу `http://127.0.0.1:8050/`. При ручной проверке работали главная страница и страница прогнозирования `/predictions`.

## 2. Источник данных

Команда `git ls-files '*.csv'` показала путь `assets/data/Fish.csv`. Оба модуля приложения читают этот файл через `pd.read_csv`: `pages/index.py` (строка 24) и `pages/predictions.py` (строка 13). Этот CSV выбран источником для паспорта данных.
