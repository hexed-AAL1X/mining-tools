"""Entrenamiento, experimentación y selección de modelos.

Flujo (solo usa train y validación; el conjunto de prueba NO se toca aquí):
  1. Partición estratificada 70 / 15 / 15.
  2. Baseline: DummyClassifier(strategy="prior").
  3. Para cada familia de modelos: búsqueda de hiperparámetros con Optuna,
     evaluando con validación cruzada estratificada de 5 pliegues SOLO sobre
     train (métrica: PR-AUC).
  4. Se reajusta cada mejor configuración sobre train y se evalúa en validación.
  5. Se elige el modelo con mayor PR-AUC en validación y se fija el umbral que
     maximiza F1 en validación.
  6. Se guarda el pipeline y la metadata para inferencia.

Ejecución:  python -m src.train
"""

from __future__ import annotations

import json
from datetime import datetime

import joblib
import optuna
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import (
    CV_FOLDS,
    DATA_RAW,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_TRIALS,
    RANDOM_STATE,
    TABLES_DIR,
)
from src.data import (
    load_raw,
    quality_report,
    split_features_target,
    train_val_test_split,
)
from src.features import INPUT_COLS, build_pipeline
from src.metrics import best_f1_threshold, compute_metrics, metrics_table

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------- #
# Espacios de búsqueda
# --------------------------------------------------------------------------- #
def _lr_estimator(trial: optuna.Trial):
    return LogisticRegression(
        C=trial.suggest_float("C", 1e-3, 1e2, log=True),
        class_weight="balanced",
        max_iter=5000,
    )


def _rf_estimator(trial: optuna.Trial):
    max_depth = trial.suggest_int("max_depth", 3, 20)
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 400, step=100),
        max_depth=max_depth,
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
        max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _hgb_estimator(trial: optuna.Trial):
    return HistGradientBoostingClassifier(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 64),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 100),
        l2_regularization=trial.suggest_float("l2_regularization", 0.0, 10.0),
        max_iter=trial.suggest_int("max_iter", 100, 500, step=100),
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


CANDIDATES = {
    "logistic_regression": _lr_estimator,
    "random_forest": _rf_estimator,
    "hist_gradient_boosting": _hgb_estimator,
}


# --------------------------------------------------------------------------- #
# Experimentación
# --------------------------------------------------------------------------- #
def tune_model(name, make_estimator, X_train, y_train):
    """Optuna maximiza la PR-AUC media en validación cruzada (solo train)."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        pipe = build_pipeline(make_estimator(trial))
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=1
        )
        return scores["test_score"].mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        study_name=name,
    )
    study.optimize(objective, n_trials=N_TRIALS)

    trials = study.trials_dataframe()
    trials.insert(0, "modelo", name)
    return study, trials


def evaluate_baseline_cv(X_train, y_train) -> float:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pipe = build_pipeline(DummyClassifier(strategy="prior"))
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring="average_precision")
    return float(scores["test_score"].mean())


def fit_final(name, params, X_train, y_train):
    """Reajusta la mejor configuración sobre todo el conjunto de entrenamiento."""
    if name == "baseline_prior":
        estimator = DummyClassifier(strategy="prior")
    else:
        class _FixedTrial:
            def suggest_float(self, key, *_, **__):
                return params[key]

            def suggest_int(self, key, *_, **__):
                return params[key]

            def suggest_categorical(self, key, *_):
                return params[key]

        estimator = CANDIDATES[name](_FixedTrial())
    pipe = build_pipeline(estimator)
    pipe.fit(X_train, y_train)
    return pipe


# --------------------------------------------------------------------------- #
# Pipeline principal
# --------------------------------------------------------------------------- #
def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(DATA_RAW)
    quality_report(df).to_csv(TABLES_DIR / "quality_report.csv", index=False)

    X, y = split_features_target(df)
    (X_train, X_val, X_test), (y_train, y_val, y_test) = train_val_test_split(X, y)
    print(f"train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    print(f"tasa de falla train={y_train.mean():.4f} val={y_val.mean():.4f}")

    # 1) Baseline ----------------------------------------------------------- #
    baseline_cv = evaluate_baseline_cv(X_train, y_train)
    baseline_fit = fit_final("baseline_prior", {}, X_train, y_train)
    results = {
        "baseline_prior": compute_metrics(
            y_val, baseline_fit.predict_proba(X_val)[:, 1], threshold=0.5
        )
    }
    cv_scores = {"baseline_prior": baseline_cv}
    best_params = {"baseline_prior": {}}

    # 2) Modelos con Optuna -------------------------------------------------- #
    all_trials = []
    for name, make_estimator in CANDIDATES.items():
        print(f"\nBuscando hiperparámetros: {name} ({N_TRIALS} trials)")
        study, trials = tune_model(name, make_estimator, X_train, y_train)
        all_trials.append(trials)
        cv_scores[name] = study.best_value
        best_params[name] = study.best_params

        pipe = fit_final(name, study.best_params, X_train, y_train)
        proba_val = pipe.predict_proba(X_val)[:, 1]
        results[name] = compute_metrics(y_val, proba_val, threshold=0.5)
        print(
            f"  CV PR-AUC={study.best_value:.4f} | "
            f"val PR-AUC={results[name]['pr_auc']:.4f} | params={study.best_params}"
        )

    # 3) Selección y umbral -------------------------------------------------- #
    comparison = metrics_table(results)
    comparison.insert(0, "cv_pr_auc", pd.Series(cv_scores).round(4))
    comparison.to_csv(TABLES_DIR / "model_comparison_validation.csv")
    pd.concat(all_trials, ignore_index=True).to_csv(
        TABLES_DIR / "optuna_trials.csv", index=False
    )
    print("\nComparación en validación:")
    print(comparison.to_string())

    candidate_names = [n for n in results if n != "baseline_prior"]
    best_name = max(candidate_names, key=lambda n: results[n]["pr_auc"])

    final_pipe = fit_final(best_name, best_params[best_name], X_train, y_train)
    proba_val = final_pipe.predict_proba(X_val)[:, 1]
    threshold = best_f1_threshold(y_val, proba_val)
    val_metrics = compute_metrics(y_val, proba_val, threshold=threshold)

    joblib.dump(final_pipe, MODEL_PATH)

    metadata = {
        "modelo_seleccionado": best_name,
        "hiperparametros": best_params[best_name],
        "umbral_decision": threshold,
        "criterio_umbral": "maximiza F1 en validación",
        "cv_pr_auc_train": cv_scores[best_name],
        "metricas_validacion": val_metrics,
        "features_entrada": INPUT_COLS,
        "tamano_split": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "random_state": RANDOM_STATE,
        "versiones": {"python_sklearn": sklearn.__version__},
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "nota": "El modelo se ajusta solo con train; el test se usa en evaluate.py.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"\nModelo seleccionado: {best_name} | umbral={threshold:.4f}")
    print(f"Guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()
