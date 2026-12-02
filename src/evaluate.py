"""Evaluación final en el conjunto de prueba + interpretabilidad + análisis de errores.

El conjunto de prueba se usa aquí UNA sola vez, con el modelo y el umbral ya
fijados en train.py (decisiones tomadas solo con validación).

Incluye:
  - Métricas en test vs. baseline.
  - Curvas PR / ROC y matriz de confusión.
  - Importancia de variables por permutación (sobre las variables originales).
  - Análisis de errores (FP / FN) y por segmento (tipo de producto y régimen
    de operación obtenido con K-Means ajustado solo en train).

Ejecución:  python -m src.evaluate   (requiere haber corrido python -m src.train)
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from src.clustering import (
    assign_regimes,
    fit_regime_model,
    regime_profile,
    select_k,
)
from src.config import (
    DATA_RAW,
    FIGURES_DIR,
    LEAKAGE_COLS,
    METADATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RAW_NUM_COLS,
    TABLES_DIR,
)
from src.data import load_raw, split_features_target, train_val_test_split
from src.features import build_pipeline
from src.metrics import compute_metrics, metrics_table

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 1. Métricas en test vs. baseline
# --------------------------------------------------------------------------- #
def test_metrics(model, baseline, X_test, y_test, threshold):
    proba_model = model.predict_proba(X_test)[:, 1]
    proba_base = baseline.predict_proba(X_test)[:, 1]
    results = {
        "baseline_prior (test)": compute_metrics(y_test, proba_base, 0.5),
        "modelo_final (test)": compute_metrics(y_test, proba_model, threshold),
    }
    table = metrics_table(results)
    table.to_csv(TABLES_DIR / "test_metrics.csv")
    return table, proba_model


def plot_curves(model, baseline, X_test, y_test, threshold):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    PrecisionRecallDisplay.from_estimator(
        baseline, X_test, y_test, name="Baseline (prior)", ax=axes[0]
    )
    PrecisionRecallDisplay.from_estimator(
        model, X_test, y_test, name="Modelo final", ax=axes[0]
    )
    axes[0].set_title("Curva Precision-Recall (test)")

    RocCurveDisplay.from_estimator(baseline, X_test, y_test, name="Baseline", ax=axes[1])
    RocCurveDisplay.from_estimator(model, X_test, y_test, name="Modelo final", ax=axes[1])
    axes[1].set_title("Curva ROC (test)")

    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No falla", "Falla"], cmap="Blues", ax=axes[2]
    )
    axes[2].set_title(f"Matriz de confusión (umbral={threshold:.3f})")
    _save(fig, "10_test_curves_confusion.png")


def bootstrap_ci(model, X_test, y_test, threshold, n_boot=1000) -> pd.DataFrame:
    """IC 95 % por bootstrap de PR-AUC y recall en test.

    Con solo ~51 fallas en test, una métrica puntual puede variar bastante;
    el intervalo muestra cuánta incertidumbre hay realmente.
    """
    from sklearn.metrics import average_precision_score, recall_score

    rng = np.random.default_rng(RANDOM_STATE)
    proba = model.predict_proba(X_test)[:, 1]
    y = y_test.to_numpy()
    pr, rec = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        pr.append(average_precision_score(y[idx], proba[idx]))
        rec.append(recall_score(y[idx], (proba[idx] >= threshold).astype(int)))
    rows = []
    for name, vals, point in [
        ("pr_auc", pr, average_precision_score(y, proba)),
        ("recall", rec, recall_score(y, (proba >= threshold).astype(int))),
    ]:
        rows.append({
            "metrica": name,
            "valor_puntual": round(point, 4),
            "ic95_inf": round(np.percentile(vals, 2.5), 4),
            "ic95_sup": round(np.percentile(vals, 97.5), 4),
        })
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "test_bootstrap_ci.csv", index=False)
    return table


# --------------------------------------------------------------------------- #
# 2. Importancia de variables (permutación)
# --------------------------------------------------------------------------- #
def importance(model, X_test, y_test) -> pd.DataFrame:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=20,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp = pd.DataFrame(
        {
            "variable": X_test.columns,
            "caida_pr_auc_media": result.importances_mean,
            "desv_std": result.importances_std,
        }
    ).sort_values("caida_pr_auc_media", ascending=False)
    imp.round(4).to_csv(TABLES_DIR / "permutation_importance_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp["variable"][::-1], imp["caida_pr_auc_media"][::-1],
            xerr=imp["desv_std"][::-1], color="#4C72B0")
    ax.set_xlabel("Caída de PR-AUC al permutar la variable (test)")
    ax.set_title("Importancia de variables por permutación")
    _save(fig, "11_permutation_importance.png")
    return imp


# --------------------------------------------------------------------------- #
# 3. Análisis de errores
# --------------------------------------------------------------------------- #
def error_analysis(model, X_test, y_test, threshold, regimes):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    d = X_test.copy()
    d["falla_real"] = y_test.values
    d["proba"] = proba
    d["pred"] = pred
    d["regimen"] = regimes.values
    d["tipo_error"] = np.select(
        [(d.falla_real == 1) & (d.pred == 1),
         (d.falla_real == 0) & (d.pred == 0),
         (d.falla_real == 0) & (d.pred == 1),
         (d.falla_real == 1) & (d.pred == 0)],
        ["VP", "VN", "FP", "FN"],
        default="?",
    )

    # Perfil medio por tipo de resultado: ¿qué caracteriza a los FN?
    profile = d.groupby("tipo_error")[RAW_NUM_COLS].mean().round(2)
    profile.insert(0, "n", d["tipo_error"].value_counts())
    profile.to_csv(TABLES_DIR / "error_profile_by_outcome.csv")

    # Errores por segmento de producto y por régimen de operación
    seg_type = (
        d.groupby("Type")
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "fallas_reales": int(g.falla_real.sum()),
                    "recall": round(
                        (g[(g.falla_real == 1)].pred == 1).mean()
                        if g.falla_real.sum() > 0 else np.nan, 4),
                    "FP": int((g.tipo_error == "FP").sum()),
                    "FN": int((g.tipo_error == "FN").sum()),
                }
            ),
            include_groups=False,
        )
    )
    seg_type.to_csv(TABLES_DIR / "error_by_type_test.csv")

    seg_reg = (
        d.groupby("regimen")
        .apply(
            lambda g: pd.Series(
                {
                    "n": len(g),
                    "fallas_reales": int(g.falla_real.sum()),
                    "tasa_falla": round(g.falla_real.mean(), 4),
                    "FP": int((g.tipo_error == "FP").sum()),
                    "FN": int((g.tipo_error == "FN").sum()),
                    "error_total_pct": round(100 * (g.tipo_error.isin(["FP", "FN"])).mean(), 2),
                }
            ),
            include_groups=False,
        )
    )
    seg_reg.to_csv(TABLES_DIR / "error_by_regime_test.csv")

    # Casos FN para inspección cualitativa. Los subtipos de falla NO son
    # features del modelo: se cruzan aquí solo POST-HOC para explicar los
    # errores (p. ej. si un FN corresponde a una falla por desgaste o aleatoria).
    raw = load_raw(DATA_RAW)  # RangeIndex: coincide con el índice de X_test
    fn_cases = d[d.tipo_error == "FN"].sort_values("proba").copy()
    subtipos = raw.loc[fn_cases.index, LEAKAGE_COLS]
    fn_cases["subtipos_reales (post-hoc)"] = subtipos.apply(
        lambda r: ",".join(c for c in LEAKAGE_COLS if r[c] == 1) or "ninguno", axis=1
    )
    fn_cases.round(3).to_csv(TABLES_DIR / "false_negatives_test.csv")
    print("Subtipos de falla de los FN (post-hoc):")
    print(fn_cases["subtipos_reales (post-hoc)"].value_counts().to_string(), "\n")
    d.round(4).to_csv(TABLES_DIR / "test_predictions.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=d, x="tipo_error", y="Tool wear [min]",
                order=["VP", "FN", "FP", "VN"], ax=axes[0], color="#DD8452")
    axes[0].set_title("Desgaste de herramienta por tipo de resultado (test)")
    sns.boxplot(data=d, x="tipo_error", y="Torque [Nm]",
                order=["VP", "FN", "FP", "VN"], ax=axes[1], color="#DD8452")
    axes[1].set_title("Torque por tipo de resultado (test)")
    _save(fig, "12_error_analysis_boxplots.png")

    return profile, seg_type, seg_reg, fn_cases


# --------------------------------------------------------------------------- #
# 4. Segmentación no supervisada (K-Means)
# --------------------------------------------------------------------------- #
def clustering_analysis(X_train, y_train, X_test):
    sel = select_k(X_train)
    sel.round(4).to_csv(TABLES_DIR / "kmeans_k_selection.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sel["k"], sel["silhouette"], marker="o", color="#4C72B0")
    ax.set_xlabel("Número de regímenes (k)")
    ax.set_ylabel("Coeficiente de silueta")
    ax.set_title("Selección de k (K-Means, solo train)")
    _save(fig, "08_kmeans_silhouette.png")

    k = int(sel.loc[sel["silhouette"].idxmax(), "k"])
    km = fit_regime_model(X_train, k)
    reg_train = assign_regimes(km, X_train)
    profile = regime_profile(X_train, y_train, reg_train)
    profile.to_csv(TABLES_DIR / "regime_profile_train.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=profile.index.astype(str), y=profile["tasa_falla"], color="#DD8452", ax=ax)
    for i, (idx, row) in enumerate(profile.iterrows()):
        ax.text(i, row["tasa_falla"], f"{row['tasa_falla']:.1%}\n n={int(row['n'])}",
                ha="center", va="bottom")
    ax.set_xlabel("Régimen de operación (K-Means)")
    ax.set_ylabel("Tasa de falla (train)")
    ax.set_title(f"Tasa de falla por régimen de operación (k={k})")
    ax.set_ylim(0, profile["tasa_falla"].max() * 1.35)
    _save(fig, "09_regime_failure_rate.png")

    reg_test = assign_regimes(km, X_test)
    return k, reg_test, profile


# --------------------------------------------------------------------------- #
def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    meta = json.loads(METADATA_PATH.read_text())
    threshold = meta["umbral_decision"]

    df = load_raw(DATA_RAW)
    X, y = split_features_target(df)
    (X_train, X_val, X_test), (y_train, y_val, y_test) = train_val_test_split(X, y)

    baseline = build_pipeline(DummyClassifier(strategy="prior"))
    baseline.fit(X_train, y_train)

    print(f"Modelo: {meta['modelo_seleccionado']} | umbral={threshold:.4f}\n")

    table, _ = test_metrics(model, baseline, X_test, y_test, threshold)
    print("Métricas en TEST:\n", table.to_string(), "\n")

    plot_curves(model, baseline, X_test, y_test, threshold)

    ci = bootstrap_ci(model, X_test, y_test, threshold)
    print("IC 95 % (bootstrap, test):\n", ci.to_string(index=False), "\n")

    imp = importance(model, X_test, y_test)
    print("Importancia por permutación (caída de PR-AUC):\n", imp.round(4).to_string(index=False), "\n")

    k, reg_test, profile = clustering_analysis(X_train, y_train, X_test)
    print(f"K-Means elegido: k={k}\nPerfil por régimen (train):\n", profile.to_string(), "\n")

    profile_err, seg_type, seg_reg, fn = error_analysis(
        model, X_test, y_test, threshold, reg_test
    )
    print("Perfil medio por resultado (test):\n", profile_err.to_string(), "\n")
    print("Errores por tipo de producto (test):\n", seg_type.to_string(), "\n")
    print("Errores por régimen (test):\n", seg_reg.to_string(), "\n")
    print(f"Falsos negativos en test: {len(fn)}")


if __name__ == "__main__":
    main()
