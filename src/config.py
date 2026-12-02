"""Configuración central del proyecto (rutas, semilla y nombres de columnas)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw" / "ai4i2020.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

RANDOM_STATE = 42

# Variable objetivo
TARGET = "Machine failure"

# Identificadores: no aportan información predictiva generalizable
ID_COLS = ["UDI", "Product ID"]

# Columnas de tipo de falla (TWF, HDF, PWF, OSF, RNF): se conocen solo DESPUÉS
# de que la falla ocurre, por lo que usarlas sería data leakage.
LEAKAGE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Variables de entrada originales del sensor / operación
RAW_NUM_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
CAT_COLS = ["Type"]

# Variables derivadas con fundamento físico (ver add_features en features.py)
ENGINEERED_NUM_COLS = ["temp_diff_K", "power_W"]

NUM_COLS = RAW_NUM_COLS + ENGINEERED_NUM_COLS

# Proporciones de la partición (estratificada por la variable objetivo)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

CV_FOLDS = 5
N_TRIALS = 30
