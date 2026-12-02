"""Análisis exploratorio de datos (EDA).

Genera figuras y tablas en reports/. Este script es DESCRIPTIVO: no entrena
modelos. Las preguntas que guían el EDA son:

  P1. ¿Qué tan desbalanceada está la variable objetivo?
  P2. ¿Qué variables se comportan distinto en fallas vs. no fallas?
  P3. ¿Existe un mecanismo físico visible (diferencia de temperatura, potencia)?
  P4. ¿Hay problemas de calidad que condicionen la preparación?

Nota de transparencia: el EDA se calcula sobre el dataset completo. Como solo
describe y no ajusta parámetros, el riesgo de leakage es bajo, pero las
conclusiones de validación se obtienen después con un split independiente.

Ejecución:  python -m src.eda
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    FIGURES_DIR,
    LEAKAGE_COLS,
    RAW_NUM_COLS,
    TABLES_DIR,
    TARGET,
    DATA_RAW,
)
from src.data import load_raw, quality_report
from src.features import add_features

sns.set_theme(style="whitegrid", context="notebook")
FAIL_PALETTE = {0: "#4C72B0", 1: "#DD8452"}


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=130)
    plt.close(fig)


def target_overview(df: pd.DataFrame):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["No falla (0)", "Falla (1)"], counts.values, color=["#4C72B0", "#DD8452"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v/len(df):.1%})",
                ha="center", va="bottom")
    ax.set_title("P1. Variable objetivo: fallas de máquina")
    ax.set_ylabel("Número de observaciones")
    ax.set_ylim(0, counts.max() * 1.15)
    _save(fig, "01_target_distribution.png")


def numeric_by_class(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), RAW_NUM_COLS):
        sns.kdeplot(data=df, x=col, hue=TARGET, common_norm=False,
                    palette=FAIL_PALETTE, fill=True, alpha=0.35, ax=ax, warn_singular=False)
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.suptitle("P2. Distribución de variables numéricas según falla", y=1.0)
    _save(fig, "02_numeric_distributions_by_failure.png")


def correlation_heatmap(df: pd.DataFrame):
    cols = RAW_NUM_COLS + [TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlación de Pearson entre variables numéricas y falla")
    _save(fig, "03_correlation_heatmap.png")
    corr.round(3).to_csv(TABLES_DIR / "correlation_matrix.csv")


def failure_by_type(df: pd.DataFrame):
    rate = df.groupby("Type")[TARGET].agg(["size", "mean"]).reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=rate, x="Type", y="mean", color="#DD8452", ax=ax)
    for i, row in rate.iterrows():
        ax.text(i, row["mean"], f"{row['mean']:.1%}\n n={int(row['size'])}", ha="center", va="bottom")
    ax.set_ylabel("Tasa de falla")
    ax.set_title("P2. Tasa de falla por tipo de producto")
    ax.set_ylim(0, rate["mean"].max() * 1.35)
    _save(fig, "04_failure_rate_by_type.png")
    rate.to_csv(TABLES_DIR / "failure_rate_by_type.csv", index=False)


def failure_by_tool_wear(df: pd.DataFrame):
    bins = [0, 50, 100, 150, 200, 260]
    labels = ["0-50", "51-100", "101-150", "151-200", "201-253"]
    d = df.assign(desgaste_bin=pd.cut(df["Tool wear [min]"], bins=bins, labels=labels, include_lowest=True))
    rate = d.groupby("desgaste_bin", observed=True)[TARGET].agg(["size", "mean"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=rate, x="desgaste_bin", y="mean", color="#DD8452", ax=ax)
    for i, row in rate.iterrows():
        ax.text(i, row["mean"], f"{row['mean']:.1%}", ha="center", va="bottom")
    ax.set_xlabel("Desgaste de herramienta [min]")
    ax.set_ylabel("Tasa de falla")
    ax.set_title("P2. Tasa de falla según desgaste de la herramienta")
    _save(fig, "05_failure_rate_by_tool_wear.png")
    rate.to_csv(TABLES_DIR / "failure_rate_by_tool_wear.csv", index=False)


def physical_mechanisms(df: pd.DataFrame):
    d = add_features(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    sns.scatterplot(data=d, x="Rotational speed [rpm]", y="temp_diff_K", hue=TARGET,
                    palette=FAIL_PALETTE, s=12, alpha=0.6, ax=ax)
    ax.set_title("P3. Diferencia de temperatura vs. velocidad de rotación")
    ax.set_ylabel("Process temp. − Air temp. [K]")

    ax = axes[1]
    sns.boxplot(data=d, x=TARGET, y="power_W", hue=TARGET, palette=FAIL_PALETTE,
                legend=False, ax=ax)
    ax.set_title("P3. Potencia mecánica según falla")
    ax.set_xticks([0, 1], ["No falla", "Falla"])
    ax.set_ylabel("Potencia [W]")
    _save(fig, "06_physical_mechanisms.png")


def failure_subtypes(df: pd.DataFrame):
    counts = df[LEAKAGE_COLS].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=counts.index, y=counts.values, color="#C44E52", ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_title("Subtipos de falla (EXCLUIDOS del modelo por leakage)")
    ax.set_ylabel("Filas con el subtipo = 1")
    _save(fig, "07_failure_subtypes_leakage.png")


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in RAW_NUM_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
        rows.append({"variable": col, "q1": q1, "q3": q3, "limite_inf": lo,
                     "limite_sup": hi, "n_outliers_IQR": n_out,
                     "pct_outliers": round(100 * n_out / len(df), 2)})
    return pd.DataFrame(rows)


def summary_by_class(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(TARGET)[RAW_NUM_COLS].agg(["mean", "median"]).round(2).T


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw(DATA_RAW)

    quality_report(df).to_csv(TABLES_DIR / "quality_report.csv", index=False)
    outlier_table(df).to_csv(TABLES_DIR / "outliers_iqr.csv", index=False)
    summary_by_class(df).to_csv(TABLES_DIR / "summary_by_class.csv")

    target_overview(df)
    numeric_by_class(df)
    correlation_heatmap(df)
    failure_by_type(df)
    failure_by_tool_wear(df)
    physical_mechanisms(df)
    failure_subtypes(df)

    print("Calidad:\n", quality_report(df).to_string(index=False))
    print("\nOutliers (IQR):\n", outlier_table(df).to_string(index=False))
    print("\nResumen por clase:\n", summary_by_class(df).to_string())
    print("\nFiguras guardadas en", FIGURES_DIR)


if __name__ == "__main__":
    main()
