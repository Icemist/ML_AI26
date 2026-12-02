"""Подготовка исходных признаков для сохранённой модели."""

import pandas as pd


NUMERIC_FEATURES = ["year", "km_driven", "mileage", "engine", "max_power"]
CATEGORICAL_FEATURES = ["fuel", "seller_type", "transmission", "owner", "seats"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def normalize_features(frame):
    """Удалить единицы измерения, сохранив пропуски для обученного imputer."""
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing))
    result = frame.loc[:, FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES + ["seats"]:
        values = result[column].astype("string")
        if column in ["mileage", "engine", "max_power"]:
            values = values.str.extract(r"([-+]?\d*\.?\d+)", expand=False)
        result[column] = pd.to_numeric(values, errors="coerce").astype(float)
    return result
