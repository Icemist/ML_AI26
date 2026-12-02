"""Прогноз стоимости автомобиля и результаты анализа HW1."""

from pathlib import Path
from threading import RLock
import pickle

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
import streamlit as st

from features import FEATURE_COLUMNS, NUMERIC_FEATURES, normalize_features


BASE_DIR = Path(__file__).resolve().parent
LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Экономичность, kmpl или km/kg",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp",
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Владелец",
    "seats": "Число мест",
}


@st.cache_resource
def get_plot_lock():
    return RLock()


@st.cache_resource
def load_artifact():
    with (BASE_DIR / "model_done.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    raw = pd.read_csv(BASE_DIR / "data" / "cars_train.csv")
    raw = raw.drop_duplicates(subset=raw.columns.drop("selling_price"))
    result = normalize_features(raw)
    result["selling_price"] = raw["selling_price"]
    return result


def validate_input(frame):
    """Проверить структуру CSV и значения перед прогнозом."""
    missing = [column for column in FEATURE_COLUMNS if column not in frame]
    if missing:
        raise ValueError("Не хватает колонок: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("В файле нет строк с автомобилями.")
    clean = normalize_features(frame)
    for column in [*NUMERIC_FEATURES, "seats"]:
        raw = frame[column]
        text = raw.astype("string").str.strip().str.lower()
        units = {"mileage": r"\s*(?:kmpl|km/kg)$", "engine": r"\s*cc$", "max_power": r"\s*bhp$"}
        if column in units:
            text = text.str.replace(units[column], "", regex=True).str.strip()
        empty = raw.isna() | text.eq("")
        bad = (~empty & clean[column].isna()) | np.isinf(clean[column])
        if bad.any():
            raise ValueError(f"В колонке {column} есть некорректные числа.")
        values = clean[column].dropna()
        if (values < 0).any():
            raise ValueError(f"В колонке {column} есть отрицательные значения.")
        if column in ("year", "engine", "seats") and (values == 0).any():
            raise ValueError(f"В колонке {column} значения должны быть больше нуля.")
        if column in ("year", "seats") and (values % 1 != 0).any():
            raise ValueError(f"В колонке {column} нужны целые числа.")


def render_manual(artifact):
    defaults = artifact["defaults"]
    with st.form("car"):
        columns = st.columns(2)
        values = {}
        for index, name in enumerate(NUMERIC_FEATURES):
            with columns[index % 2]:
                if name in ("year", "km_driven", "engine"):
                    values[name] = st.number_input(
                        LABELS[name], min_value=1 if name != "km_driven" else 0,
                        value=int(defaults[name]), step=1,
                    )
                else:
                    values[name] = st.number_input(
                        LABELS[name], min_value=0.1,
                        value=float(defaults[name]), step=0.1,
                    )
        for index, name in enumerate(("fuel", "seller_type", "transmission", "owner", "seats")):
            with columns[(index + 1) % 2]:
                options = artifact["category_options"][name]
                default_index = options.index(defaults[name]) if defaults[name] in options else 0
                values[name] = st.selectbox(
                    LABELS[name], options, index=default_index,
                    format_func=lambda value: str(int(value)) if isinstance(value, (int, float)) else str(value),
                )
        submitted = st.form_submit_button("Рассчитать цену")
    if submitted:
        frame = pd.DataFrame([values])
        validate_input(frame)
        prediction = float(artifact["model"].predict(frame)[0])
        st.metric("Расчётная цена", f"{prediction:,.0f} ₹".replace(",", " "))
        if prediction < 0:
            st.warning("Модель дала отрицательную цену. Для этого автомобиля оценка ненадёжна.")


def render_csv(artifact):
    st.caption("Нужны колонки: " + ", ".join(FEATURE_COLUMNS))
    st.caption("Числа можно передать с единицами из исходных данных. Пропуски заполняются по обучающей выборке.")
    template = pd.DataFrame([artifact["defaults"]], columns=FEATURE_COLUMNS)
    st.download_button(
        "Скачать пример CSV", template.to_csv(index=False).encode("utf-8-sig"),
        file_name="cars_example.csv", mime="text/csv",
    )
    uploaded = st.file_uploader("Файл с автомобилями", type="csv")
    if uploaded is None:
        return
    try:
        frame = pd.read_csv(uploaded)
        validate_input(frame)
        predictions = artifact["model"].predict(frame)
        if not np.isfinite(predictions).all():
            raise ValueError("Для части строк не удалось получить конечную цену.")
        result = frame.copy()
        result["predicted_price"] = predictions
        st.dataframe(result, hide_index=True, width="stretch")
        st.download_button(
            "Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
            file_name="cars_predictions.csv", mime="text/csv",
        )
        if (predictions < 0).any():
            st.warning("Есть отрицательные прогнозы. Эти строки требуют отдельной проверки.")
    except (ValueError, KeyError, TypeError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(str(error))


def render_eda():
    data = load_data()
    st.caption(f"Обучающая выборка после удаления повторов: {len(data):,} автомобилей.".replace(",", " "))
    with get_plot_lock():
        figure, axes = plt.subplots(1, 2, figsize=(11, 3.6))
        price = data["selling_price"]
        bins = np.geomspace(price.min(), price.max(), 35)
        axes[0].hist(price, bins=bins, color="#3973ac", edgecolor="white")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Цена, индийские рупии (лог. шкала)")
        axes[0].set_ylabel("Число автомобилей")
        axes[0].set_title("Распределение цены")
        axes[1].scatter(data["max_power"], price, s=9, alpha=0.25, color="#3973ac")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("Мощность, bhp")
        axes[1].set_ylabel("Цена, индийские рупии (лог. шкала)")
        axes[1].set_title("Цена и мощность")
        for axis in (axes[0].xaxis, axes[1].yaxis):
            axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            axis.set_minor_formatter(NullFormatter())
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
    st.caption("Цены имеют длинный правый хвост. С ростом мощности цена в среднем увеличивается, но разброс остаётся большим.")


def render_coefficients(artifact):
    weights = artifact["coefficient_table"].copy()
    weights["abs"] = weights["coefficient"].abs()
    weights = weights.nlargest(20, "abs").sort_values("coefficient")
    with get_plot_lock():
        figure, axis = plt.subplots(figsize=(9, max(3.5, len(weights) * 0.28)))
        colors = np.where(weights["coefficient"] >= 0, "#3973ac", "#b76851")
        axis.barh(weights["feature"], weights["coefficient"], color=colors)
        axis.axvline(0, color="#777777", linewidth=0.7)
        axis.set_xlabel("Изменение прогноза, рупии")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)
    scale_text = "Числовые признаки в исходных единицах." if artifact["model_name"] == "LinearRegression" else "Числовые признаки стандартизованы."
    category_text = " Для категорий показано отличие от базовой категории." if artifact["model_name"] == "Ridge_categories_CV" else ""
    st.caption("Показаны до 20 наибольших по модулю коэффициентов. " + scale_text + category_text + " Связанные признаки могут влиять на значения весов.")


def main():
    st.set_page_config(page_title="Цена автомобиля", layout="wide")
    st.title("Цена автомобиля")
    st.caption("HW1. Оценка по данным подержанных автомобилей Индии. Валюта: индийская рупия (₹).")
    try:
        artifact = load_artifact()
    except FileNotFoundError:
        st.error("Не найден model_done.pickle. Сначала выполните ноутбук HW1.")
        st.stop()
    st.caption("Модель: " + artifact["model_name"])
    if artifact["model_name"] != "Ridge_categories_CV":
        st.caption("Выбранная модель использует только числовые признаки и число мест.")
    prediction_tab, data_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])
    with prediction_tab:
        mode = st.radio("Способ ввода", ["Один автомобиль", "CSV"], horizontal=True)
        if mode == "Один автомобиль":
            render_manual(artifact)
        else:
            render_csv(artifact)
        st.caption("Линейная модель может ошибаться на редких и дорогих автомобилях. В mileage сохранены исходные единицы kmpl и km/kg.")
    with data_tab:
        render_eda()
    with weights_tab:
        render_coefficients(artifact)


if __name__ == "__main__":
    main()
