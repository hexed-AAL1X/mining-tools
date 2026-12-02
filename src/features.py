"""Ingeniería de variables y preprocesamiento reproducible.

Todo el preprocesamiento vive dentro de un Pipeline de scikit-learn, de modo
que los escaladores y codificadores se ajustan solo con los datos de
entrenamiento de cada pliegue (sin data leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CAT_COLS, NUM_COLS, RAW_NUM_COLS


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Agrega variables derivadas con base física.

    - temp_diff_K: Process temperature - Air temperature. En el dataset AI4I
      la falla por disipación de calor (HDF) ocurre con diferencias pequeñas.
    - power_W: torque * velocidad angular. Potencia mecánica; la falla por
      potencia (PWF) ocurre en rangos extremos de esta magnitud.

    Es una transformación sin estado (no aprende parámetros de los datos), por
    lo que aplicarla antes del split no introduce leakage.
    """
    X = X.copy()
    X["temp_diff_K"] = X["Process temperature [K]"] - X["Air temperature [K]"]
    omega_rad_s = X["Rotational speed [rpm]"] * 2 * np.pi / 60
    X["power_W"] = X["Torque [Nm]"] * omega_rad_s
    return X


def build_preprocessor() -> ColumnTransformer:
    """Escala numéricas y codifica la categoría Type (one-hot)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(estimator) -> Pipeline:
    """Pipeline completo: features -> preprocesamiento -> modelo."""
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


INPUT_COLS = RAW_NUM_COLS + CAT_COLS
