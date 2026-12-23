# Лабораторная №4 · Обезличивание медицинских текстов

[Блокнот с результатами](notebooks/04-ner.ipynb) · [Отчёт](reports/lab04-report.md) · [Методичка](docs/lab04-assignment.pdf) · [Защита](docs/defense.md)

На основном тесте micro-F1 RuBERT составил 0,9962. На отдельных сложных случаях результат упал до 0,5000. Гибрид с правилами достиг 0,5600. Для практической публикации документов такой проверки недостаточно.

[Данные](data/README.md) · [Модели](docs/model-card.md) · [Угрозы](docs/threats.md) · [Галерея](reports/gallery.csv) · [Черновик запроса на слияние](reports/merge-request.md)

## Запуск в PowerShell

Рабочий каталог — `ai/4`. Блокнот с сохранёнными таблицами и графиками можно просмотреть без установки зависимостей. На рабочем компьютере готова локальная .venv с доступом к PyTorch из ppe-yolo. В VS Code выбрать интерпретатор `.venv/Scripts/python.exe` или ядро Lab 04 NER.

На чистом компьютере с Python 3.11 и совместимым драйвером NVIDIA выполнить:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name lab04-ner --display-name "Lab 04 NER"
```

Команды полного воспроизведения приведены в порядке выполнения. Только загрузчику публичных весов нужен доступ к Hugging Face. Запуск обновляет локальные результаты. Для проверки предоставленного запуска достаточно готовых CSV, двух базовых токенизаторов и тестов.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py src/download.py
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
& $py src/corpus.py
& $py src/train.py SciBERT
& $py src/train.py RuBERT
& $py src/evaluate.py
& $py src/mask_demo.py --id S0000
& $py -m unittest discover -s tests -v
```

Затем выполнить блокнот сверху вниз для обновления графиков. Скрипты читают конфигурацию из [models.json](configs/models.json). Чекпойнты хранятся локально в models/base и models/best, в Git не входят. Для запуска на CPU нужна соответствующая сборка PyTorch. Обучение выполнено на RTX 4060 Laptop GPU, 8 ГиБ. Таблицы в отчёте относятся к сохранённому запуску.

## Ограничения

Используются только вымышленные строки. Запрещены реальные медицинские записи и отправка текстов внешним службам. За пределами синтетического эксперимента качество не установлено. Набор сложных примеров служит диагностике и не используется для настройки по Test.
