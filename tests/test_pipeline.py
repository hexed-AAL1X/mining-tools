"""Pruebas básicas de reproducibilidad y ausencia de leakage."""

import numpy as np
import pandas as pd
import pytest

from src.config import DATA_RAW, ID_COLS, LEAKAGE_COLS, TARGET
from src.data import load_raw, split_features_target, train_val_test_split
from src.features import INPUT_COLS, add_features, build_pipeline
from sklearn.linear_model import LogisticRegression


@pytest.fixture(scope="module")
def data():
    df = load_raw(DATA_RAW)
    X, y = split_features_target(df)
    return X, y


def test_leakage_and_ids_are_excluded(data):
    X, _ = data
    for col in [*LEAKAGE_COLS, *ID_COLS, TARGET]:
        assert col not in X.columns, f"{col} no debe ser feature"
    assert set(X.columns) == set(INPUT_COLS)


def test_split_sizes_and_stratification(data):
    X, y = data
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = train_val_test_split(X, y)
    assert len(X_tr) + len(X_va) + len(X_te) == len(X)
    assert abs(len(X_te) / len(X) - 0.15) < 0.01
    assert abs(len(X_va) / len(X) - 0.15) < 0.01
    # estratificación: tasa de falla similar en cada partición
    assert abs(y_tr.mean() - y.mean()) < 0.005
    assert abs(y_te.mean() - y.mean()) < 0.01
    # sin solapamiento de filas
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert set(X_tr.index).isdisjoint(X_va.index)


def test_add_features_formulas():
    X = pd.DataFrame({
        "Air temperature [K]": [300.0],
        "Process temperature [K]": [310.0],
        "Rotational speed [rpm]": [1500.0],
        "Torque [Nm]": [40.0],
        "Tool wear [min]": [100],
        "Type": ["L"],
    })
    out = add_features(X)
    assert out["temp_diff_K"].iloc[0] == pytest.approx(10.0)
    expected_power = 40.0 * 1500.0 * 2 * np.pi / 60
    assert out["power_W"].iloc[0] == pytest.approx(expected_power)
    # no debe modificar el DataFrame original
    assert "temp_diff_K" not in X.columns


def test_pipeline_fits_and_predicts_probabilities(data):
    X, y = data
    pipe = build_pipeline(LogisticRegression(max_iter=1000))
    pipe.fit(X.iloc[:500], y.iloc[:500])
    proba = pipe.predict_proba(X.iloc[500:600])
    assert proba.shape == (100, 2)
    assert np.all((proba >= 0) & (proba <= 1))
