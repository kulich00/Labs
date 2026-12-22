from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).resolve().parents[1] / "assets/data/Fish.csv"

DIMENSIONS = ["Length1", "Length2", "Length3", "Height", "Width"]
SPECIES = {"Bream", "Parkki", "Perch", "Pike", "Roach", "Smelt", "Whitefish"}

# Контрольные интервалы закреплённой версии Fish.csv, включая границы.
# Для массы использован диапазон положительных измерений.
NUMERIC_SCHEMA = {
    # поле: (единица, минимум, максимум)
    "Weight": ("г", 5.9, 1650.0),
    "Length1": ("см", 7.5, 59.0),
    "Length2": ("см", 8.4, 63.4),
    "Length3": ("см", 8.8, 68.0),
    "Height": ("см", 1.7284, 18.957),
    "Width": ("см", 1.0476, 8.142),
}


def schema_violations(df):
    """Проверить структуру и вернуть нарушения по строкам исходной таблицы."""
    expected = {"Species", *NUMERIC_SCHEMA}
    if df.empty or not df.columns.is_unique or set(df.columns) != expected:
        raise ValueError(f"Ожидается непустая таблица с полями {sorted(expected)}")

    errors = ~df["Species"].isin(SPECIES)
    violations = {"Species": errors}
    for field, (_, low, high) in NUMERIC_SCHEMA.items():
        values = df[field]
        if values.dtype.kind not in "iuf":
            raise TypeError(f"{field}: требуется числовой столбец")
        violations[field] = ~values.between(low, high).fillna(False)

    violations["Порядок длин"] = (
        (df["Length1"] > df["Length2"]) | (df["Length2"] > df["Length3"])
    ).fillna(False)
    violations["Дубликат"] = df.duplicated(keep=False)
    return pd.DataFrame(violations, index=df.index)


def check_structure(df):
    return pd.DataFrame({
        "Тип данных": df.dtypes,
        "Пропуски": df.isna().sum(),
        "Уникальные значения": df.nunique()
    })


def check_quality(df):
    sizes = df[DIMENSIONS]

    bad_weight = (df["Weight"] <= 0) | (~np.isfinite(df["Weight"]))
    bad_sizes = (sizes <= 0) | (~np.isfinite(sizes))

    bad_lengths = (
        (df["Length1"] > df["Length2"]) |
        (df["Length2"] > df["Length3"])
    )

    return pd.Series({
        "Дубликаты": df.duplicated(keep=False).sum(),
        "Некорректная масса": bad_weight.sum(),
        "Некорректные размеры": bad_sizes.any(axis=1).sum(),
        "Нарушения порядка длин": bad_lengths.sum()
    })


def check_species(df):
    return df["Species"].value_counts()


def check_near_duplicates(df, threshold=0.02):
    pairs = []
    sizes = df[DIMENSIONS]
    valid = (np.isfinite(sizes) & (sizes > 0)).fillna(False).all(axis=1)
    for species, group in df.loc[valid].groupby("Species"):
        for i, j in combinations(group.index, 2):
            a = sizes.loc[i]
            b = sizes.loc[j]

            difference = (a - b).abs() / np.maximum(a, b)

            if difference.max() <= threshold:
                pairs.append({
                    "Строка 1": i,
                    "Строка 2": j,
                    "Вид": species,
                    "Различие, %": round(difference.max() * 100, 2)
                })

    return pd.DataFrame(pairs, columns=["Строка 1", "Строка 2", "Вид", "Различие, %"])


if __name__ == "__main__":
    fish = pd.read_csv(DATA_PATH)
    violations = schema_violations(fish)
    print("Нарушения схемы по строкам")
    for field in violations:
        if violations[field].any():
            print(field, fish.index[violations[field]].tolist())
    print("\nРаспределение видов")
    print(check_species(fish))

    print("\nБлизкие дубликаты")
    print(check_near_duplicates(fish))
    print("\nСтруктура и качество")
    print(check_structure(fish))
    print(check_quality(fish))
