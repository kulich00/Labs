# Лабораторная №3 · Обнаружение СИЗ

[Отчёт](reports/lab03-report.md) · [Блокнот](notebooks/03-ppe.ipynb) · [Паспорт данных](data/README.md) · [Методичка](docs/lab03-assignment.pdf) · [Исходный README](README.upstream.md) · [Черновик запроса на слияние](reports/merge-request.md)

Выбранная E1 показывает mAP50 0,2575 на Test. При индивидуальных порогах найдено 27 из 146 нарушений. Проверять решения должен человек.

[Подготовка к защите](reports/defense.md) · [Измерения ONNX](reports/onnx/comparison.csv)

## Запуск

Команды PowerShell из каталога `ai/3`. Проверено на Windows, Python 3.11.18, Intel Core i5-12500H, RTX 4060 Laptop 8 ГиБ и PyTorch CUDA 12.8. Для готового окружения достаточно активировать `ppe-yolo`. При создании нового окружения выполнить следующие команды.

```powershell
conda create -n ppe-yolo python=3.11 -y
conda activate ppe-yolo
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ppe-yolo
```

Готовые кадры лежат в `data/prepared`, веса в `runs/ppe/E1/weights/best.pt` и аналогичном каталоге E2. Для просмотра результатов обучение не требуется. Для демонстрации на CPU и проверки из сохранённых данных:

```powershell
python src/inspect_ppe.py
python -m unittest discover -s tests -v
```

Первая команда выводит JSON контрольного кадра и рисует FP красным, FN оранжевым в `reports/errors` по сохранённой оценке. Для другого файла используйте `--image=имя.jpg`. Шесть галерей формируются разделом 12 блокнота. Тест ONNX требует файла модели и CSV. Если они отсутствуют, сначала выполните экспорт.

```powershell
$env:YOLO_CONFIG_DIR = "$PWD/output/yolo"
python src/export_onnx.py
```

Для повторения обучения и оценки используйте отдельную копию проекта с GPU. При наличии каталогов старых запусков Ultralytics может добавить суффикс, а скрипт оценки читает строго E1 и E2. Сохраните исходные результаты отдельно. Команды оценки обновляют отчётные CSV.

```powershell
python src/predict.py
python src/train.py E1
python src/train.py E2
python src/evaluate.py val
```

Первая команда выполняет E0. Параметры обучения заданы в `configs/e1.yaml` и `configs/e2.yaml`. В блокноте выберите ядро ppe-yolo. Для пересборки с нуля нужны оригинальные train, valid и test из [v28](data/README.md) в `data/raw/css-data`. Разделы подготовки могут перезаписать разбиение. В разделе 9 пороги формируются по Validation. После фиксации модели и порогов запускается итоговая оценка.

```powershell
python src/evaluate.py test
```

Разделы 11–14 используют полученные артефакты. Системный замер в разделе 13 выполняется на GPU при batch 1. Сравнение ONNX в разделе 14 выполняется на CPU до NMS. Числа в отчёте относятся к сохранённому запуску.

Основа проекта — [Construction Site Safety PPE Detection](https://github.com/snehilsanyal/Construction-Site-Safety-PPE-Detection). Условия использования данных приведены в паспорте.
