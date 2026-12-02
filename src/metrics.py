"""Métricas usadas en el proyecto y su justificación.

- PR-AUC (average precision): métrica principal. Con ~3.4 % de positivos, la
  ROC-AUC puede parecer alta aunque el modelo casi no detecte fallas; la
  PR-AUC refleja directamente la calidad sobre la clase minoritaria.
- Recall (sensibilidad): fracción de fallas reales detectadas. Un falso
  negativo (falla no detectada) suele ser más costoso que una falsa alarma.
- Precision: fracción de alarmas que son fallas reales (controla el costo de
  inspecciones innecesarias).
- F1: equilibrio entre precision y recall; se usa para elegir el umbral de
  decisión en validación.
- Accuracy se reporta solo como referencia: un clasificador que nunca predice
  falla obtiene ~96.6 % de accuracy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true, proba) -> float:
    """Umbral que maximiza F1. Se calcula SOLO sobre validación."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    denom = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Métricas independientes del umbral y métricas en el umbral dado."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """Convierte {modelo: métricas} en una tabla ordenada por PR-AUC."""
    df = pd.DataFrame(results).T
    return df.sort_values("pr_auc", ascending=False).round(4)
