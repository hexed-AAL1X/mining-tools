"""Carga, control de calidad y partición de datos."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_RAW,
    ID_COLS,
    LEAKAGE_COLS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Lee el CSV original sin modificarlo."""
    return pd.read_csv(path)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Resume problemas de calidad que condicionan la preparación."""
    subtype_any = df[LEAKAGE_COLS].sum(axis=1) > 0
    failure = df[TARGET] == 1

    rows = [
        ("filas", len(df)),
        ("columnas", df.shape[1]),
        ("valores nulos (total)", int(df.isna().sum().sum())),
        ("filas duplicadas", int(df.duplicated().sum())),
        ("UDI duplicado", int(df["UDI"].duplicated().sum())),
        ("Product ID duplicado", int(df["Product ID"].duplicated().sum())),
        ("categorías de Type", ", ".join(sorted(df["Type"].unique()))),
        ("tasa de falla (%)", round(100 * failure.mean(), 2)),
        (
            "falla=1 sin ningún subtipo marcado",
            int((failure & ~subtype_any).sum()),
        ),
        (
            "falla=0 con algún subtipo marcado",
            int((~failure & subtype_any).sum()),
        ),
        (
            "filas con subtipos múltiples",
            int((df[LEAKAGE_COLS].sum(axis=1) > 1).sum()),
        ),
    ]
    return pd.DataFrame(rows, columns=["indicador", "valor"])


def split_features_target(df: pd.DataFrame):
    """Separa X e y eliminando identificadores y columnas de leakage."""
    X = df.drop(columns=[TARGET, *ID_COLS, *LEAKAGE_COLS])
    y = df[TARGET].astype(int)
    return X, y


def train_val_test_split(X: pd.DataFrame, y: pd.Series):
    """Partición estratificada 70 / 15 / 15.

    Se estratifica por la variable objetivo porque solo ~3.4 % de las filas
    son fallas; sin estratificar, los conjuntos podrían quedar con muy pocos
    casos positivos.
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    val_relative = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_relative,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )
    return (X_train, X_val, X_test), (y_train, y_val, y_test)
