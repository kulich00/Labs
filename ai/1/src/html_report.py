"""Автоматический профиль исходного Fish.csv. Запуск из ai/1: python -m src.html_report."""

from html import escape
from pathlib import Path

import pandas as pd

from .data_checks import (
    DATA_PATH, NUMERIC_SCHEMA, check_near_duplicates, check_species,
    check_structure, schema_violations,
)


REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "data-profile.html"


def table(frame, index=True):
    return frame.to_html(index=index, border=0, na_rep="—", escape=True)


def build_report(fish):
    errors = schema_violations(fish)
    invalid = errors.any(axis=1)
    clean = fish.loc[~invalid]
    pairs = check_near_duplicates(fish)
    profile = check_structure(fish)
    profile["Нарушения схемы"] = errors[fish.columns].sum()
    profile["Правило"] = "Один из семи видов"
    for field, (unit, low, high) in NUMERIC_SCHEMA.items():
        profile.loc[field, "Правило"] = f"{low}–{high} {unit}"

    flagged = fish.loc[invalid].copy()
    flagged["Нарушения"] = [
        ", ".join(row.index[row]) for _, row in errors.loc[invalid].iterrows()
    ]
    flagged.index.name = "Строка"
    counts = check_species(fish)
    bars = "".join(
        f'<div class="bar"><span>{escape(str(name))}</span>'
        f'<i style="width:{100 * count / counts.max():.2f}%"></i>'
        f'<b>{count}</b></div>'
        for name, count in counts.items()
    )
    weights = clean.groupby("Species")["Weight"].agg(["count", "min", "median", "max"])
    weights.columns = ["Рыб", "Минимум, г", "Медиана, г", "Максимум, г"]
    weights.index.name = "Вид"
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FishGrow · Проверка данных</title>
<style>
body {{margin:auto;max-width:980px;padding:24px;color:#183346;background:#f4f8fa;
       font:16px/1.5 system-ui,sans-serif}}
h1,h2 {{line-height:1.2}} h2 {{font-size:1.25rem;margin-top:2rem}}
section {{overflow:auto;background:white;border:1px solid #d5e1e6;border-radius:10px}}
table {{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
td,th {{padding:9px 13px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1eaee}}
th:first-child,td:first-child {{text-align:left}} thead {{background:#deedf1}}
.bar {{display:grid;grid-template-columns:6em 1fr 3em;align-items:center;margin:8px 16px}}
.bar i {{background:#08776e;height:14px;border-radius:3px}} b {{text-align:right}}
.summary {{background:#14374c;color:white;padding:16px;border-radius:10px}}
@media print {{body {{padding:0;font-size:10pt}} td,th {{padding:4px}}
section {{break-inside:avoid}} h2 {{break-after:avoid}} }}
</style></head><body>
<header>FishGrow · Лабораторная работа № 1 · Fish.csv</header>
<h1>Проверка данных</h1>
<p class="summary">Строк в CSV — {len(fish)} · Столбцов — {len(fish.columns)} ·
Прошли проверку — {len(clean)} · С нарушениями — {int(invalid.sum())}</p>
<h2>Поля и контрольные диапазоны</h2>
<p>Границы включены и относятся к закреплённой версии CSV. Все поля обязательны.
Дополнительно проверяются полные дубликаты и порядок Length1 ≤ Length2 ≤ Length3.</p>
<section>{table(profile)}</section>
<h2>Строки с нарушениями</h2>
<section>{table(flagged) if len(flagged) else '<p>Нарушений нет.</p>'}</section>
<h2>Число рыб каждого вида в исходном CSV</h2>
<section>{bars}</section>
<h2>Масса рыб, прошедших проверку</h2>
<section>{table(weights)}</section>
<h2>Похожие наблюдения · {len(pairs)} пар</h2>
<p>Сравниваются рыбы одного вида с положительными конечными размерами.
Максимальное относительное различие по пяти размерам — до 2 % включительно.
Для подтверждения повторного измерения нужны идентификаторы рыб.</p>
<section>{table(pairs, index=False) if len(pairs) else '<p>Совпадений нет.</p>'}</section>
</body></html>"""


if __name__ == "__main__":
    report = build_report(pd.read_csv(DATA_PATH))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(REPORT_PATH)
