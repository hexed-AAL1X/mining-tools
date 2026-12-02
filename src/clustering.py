"""Segmentación no supervisada de regímenes de operación (K-Means).

Técnica adicional del curso. Se justifica porque las fallas pueden concentrarse
en regímenes de operación distintos (p. ej. alta carga y bajo desgaste);
K-Means permite describir esos regímenes y analizar el error por segmento.

El clustering se ajusta SOLO con el conjunto de entrenamiento y después se
aplica a validación y prueba, para no filtrar información de esos conjuntos.
La variable objetivo NO participa en el ajuste.
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE, RAW_NUM_COLS


def select_k(X_train: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    """Compara k mediante el coeficiente de silueta (solo sobre train)."""
    scaled = StandardScaler().fit_transform(X_train[RAW_NUM_COLS])
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(scaled)
        rows.append(
            {
                "k": k,
                "silhouette": silhouette_score(scaled, labels),
                "inertia": km.inertia_,
            }
        )
    return pd.DataFrame(rows)


def fit_regime_model(X_train: pd.DataFrame, k: int):
    """Ajusta el escalador + K-Means sobre el conjunto de entrenamiento."""
    model = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE),
    )
    model.fit(X_train[RAW_NUM_COLS])
    return model


def assign_regimes(model, X: pd.DataFrame) -> pd.Series:
    """Asigna un régimen de operación a cada fila."""
    return pd.Series(model.predict(X[RAW_NUM_COLS]), index=X.index, name="regimen")


def regime_profile(X: pd.DataFrame, y: pd.Series, regimes: pd.Series) -> pd.DataFrame:
    """Tamaño, tasa de falla y medias de variables por régimen."""
    df = X[RAW_NUM_COLS].copy()
    df["falla"] = y
    df["regimen"] = regimes
    profile = df.groupby("regimen").agg(
        n=("falla", "size"),
        tasa_falla=("falla", "mean"),
        **{col: (col, "mean") for col in RAW_NUM_COLS},
    )
    profile["tasa_falla"] = profile["tasa_falla"].round(4)
    return profile.round(2)
