"""Synthetic, group-disjoint Russian notes and character-span annotations."""
from pathlib import Path
import json
import random
import re

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/models.json").read_text())
CLASSES = "ИМЯ ДАТА ТЕЛЕФОН ПОЧТА ИДЕНТИФИКАТОР МЕСТО ОРГАНИЗАЦИЯ ВОЗРАСТ".split()
LABELS = ["O"] + [f"{p}-{c}" for c in CLASSES for p in ("B", "I")]
DATA = ROOT / "data"
OUT = ROOT / "reports"
TOKEN = re.compile(r"\w+|[^\w\s]")
# One family per line. Fields are substituted with a tracked cursor.
PATTERNS = """На осмотр пришёл {0}, {7}. Приём {1}. Телефон {2}. Карта {4}.
Запись {1} в {6}. Адрес: {5}. Почта {3}. Код {4}.
Жалобы пациента {0} на слабость. Возраст {7}. Контакты: {2}, {3}.
Из {5} направлен {0}. Дата: {1}. Учреждение {6}, полис {4}.
Связаться {2} или {3}. Направление {4} от {1}. Возраст {7}.
{6}. Получатель {0}, {5}. Уведомить по адресу {3}.
Дневник {1}. Пациент {0} ({7}); номер {2}. Лечение продолжить.
Регистратура {6} выдала карту {4}. Адрес {5}. Связь {2}, {3}.
На контроль {1} приглашён {0}. Проживает: {5}. Номер дела {4}.
У {0} кашель. Место наблюдения {6}. Контакт {3}. Возраст {7}.
Анкета: {0} / {7} / {2} / {3} / {4}.
Выезд {1}, населённый пункт {5}. Врач из {6}. Тел. {2}.
Выписка для {0}. Дата {1}, код {4}. Для связи {3}.
В {6} осмотрен {0}, возраст {7}. Приехал из {5}. Связь {2}.
Карта {4} закрыта {1}. Письмо отправить на {3}. Город: {5}.
Рекомендации: покой. Абонент {0}, {2}. Учреждение: {6}. Возраст: {7}.
Запрос из {6} от {1}. Документ {4}. Заявитель {0}. Email {3}.
Пациент {7}, {5}. Обратная связь: {2}. Дата визита {1}.
{0} лечится в {6}. Идентификатор {4}, город {5}, почта {3}.
Данные на {1}: {0}, {7}. Полис {4}, контактный номер {2}.
Перевод в {6} из {5}. Карта {4}. Сообщить {3} либо {2}.
Талон {4} на {1}. ФИО {0}. Отделение {6}. Контакт {3}.
Возраст при обращении {7}. Адрес {5}. Набрать {2}. Осмотр {1}.
Для {0} назначено обследование. Центр {6}, {5}. Результаты на {3}.
Вызов {1} по номеру {2}. Обратившийся {0}, возраст {7}. Номер карты {4}.
В журнале {6} указаны {0}, {7} и код {4}. Территория {5}.
Письмо от {1}. Связь с пациентом {0}: {3} / {2}. Жалоб нет.
Домашний визит: {5}, {1}. Возраст {7}. Основание {4}. Бригада {6}.
Измерить давление. Контакты для ответа — {2}, {3}. Пациент {0}, {7}.
Заключение {6} для {0} от {1}. Дело {4}. Проживание: {5}.
Направлен на ЭКГ: {0}, {7}. Почта для записи {3}. Клиника {6}.
Контроль через неделю. На связи {2}. Полис {4}. Пункт {5}, дата {1}.""".splitlines()
NEG = ["Жалоб нет", "Контроль гемоглобина", "Назначено наблюдение", "Состояние стабильное",
       "Приём жидкости", "Сон восстановлен", "Оценка боли", "Дыхание ровное"]
SYMPTOMS = ["кашель", "отмечена слабость", "отёков нет", "пульс ритмичный"]


def annotate(text, spans):
    tokens = [(m.start(), m.end()) for m in TOKEN.finditer(text)]
    tags = ["O"] * len(tokens)
    last = 0
    for start, end, kind in spans:
        assert last <= start < end <= len(text) and kind in CLASSES
        ids = [i for i, (a, b) in enumerate(tokens) if start <= a and b <= end]
        assert ids and tokens[ids[0]][0] == start and tokens[ids[-1]][1] == end
        for i in ids:
            tags[i] = ("B-" if i == ids[0] else "I-") + kind
        last = end
    return tokens, tags


def values(i, j, rng):
    n = 10000 + i
    root = rng.choice(["Тестолун", "Синтограйн", "Примероид", "Макетор", "Фиктозн"])
    surname = root + ("ов" if j % 3 else "ов-Демов")
    person = [surname + " Миротест", surname + " М. У.", "М.\nУ. " + surname,
              surname + "а Миротеста"][j % 4]
    date = [f"{1+i%27:02}.0{1+i%9}.2025", f"{1+i%27} мая 2025 г.",
            f"2025-11-{1+i%27:02}"][j % 3]
    phone = [f"+7 (000) 00{i//100}-{i%100:02}-00", f"8 000 000 {i//100:02} {i%100:02}",
             f"+7000000{i:04}", f"+7 000\n000-{i//100:02}-{i%100:02}"][j % 4]
    code = [f"УЧ-{n}", f"УЧ-{n}", f"ДЕМО/{n}", f"УЧ {n}"][j % 4]
    city = rng.choice(["г. Примероград", "пос. Тестовый-Ноль", "Синтоград", "Учебнолесье"])
    org = rng.choice(["ГБУЗ «Клиника Демо»", "Центр «Тест-Мед»", "АНО «Синтез-Учебный»"])
    return [person, date, phone, f"case.{n}@example.org", code, city, org,
            rng.choice(["37 лет", "61 год", "84 года", "9 лет", "53 года"])]


def generate():
    rng = random.Random(CONFIG["seed"])
    order = list(range(len(PATTERNS)))
    rng.shuffle(order)
    records = []
    for pos, group in enumerate(order):
        split = "train" if pos < 22 else "valid" if pos < 27 else "test"
        for j in range(14):
            i = group * 14 + j
            fields = values(i, j, rng)
            template = PATTERNS[group]
            spans, text = [], ""
            if j < 12:
                if j == 11:
                    text = "Состояние без перемен. Назначен повторный осмотр. " * 13
                if j % 3 == 0:
                    text += f"Глюкоза 5,6. Пульс {60+i%30}. "
                cursor = 0
                for m in re.finditer(r"\{(\d)\}", template):
                    k = int(m[1])
                    text += template[cursor:m.start()]
                    spans.append((len(text), len(text) + len(fields[k]), CLASSES[k]))
                    text += fields[k]
                    cursor = m.end()
                text += template[cursor:] + f" АД {100+i%31}/{65+i%17}."
            else:
                text = (f"{NEG[group//4]}, {SYMPTOMS[group%4]}. "
                        f"Пульс {60+i%30}, АД {100+i%31}/{65+i%17}. "
                        + ("Глюкоза 5,4 ммоль/л." if j == 12 else "ЭКГ без изменений. Доза 25 мг."))
            tokens, tags = annotate(text, spans)
            records.append(dict(id=f"S{i:04}", group=group, split=split, text=text,
                                spans=spans, tokens=tokens, tags=tags))
    assert len({r["text"] for r in records}) == len(records)
    return records


def load(split):
    return [json.loads(line) for line in (DATA / f"{split}.jsonl").read_text("utf8").splitlines()]


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    records = generate()
    for split in ("train", "valid", "test"):
        part = [r for r in records if r["split"] == split]
        (DATA / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), "utf8")
        print(split, len(part), [sum(s[2] == k for r in part for s in r["spans"]) for k in CLASSES])
