"""Demo interactiva: predicción de falla de máquina (Streamlit).

Ejecución local (desde la raíz del proyecto):
    streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # necesario para importar src.features al deserializar

from src.config import METADATA_PATH, MODEL_PATH  # noqa: E402

st.set_page_config(page_title="Predicción de falla de máquina", page_icon="🛠️")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(METADATA_PATH.read_text())
    return model, meta


model, meta = load_artifacts()
threshold = meta["umbral_decision"]

st.title("🛠️ Predicción de falla de máquina")
st.write(
    "Ingresa las lecturas de un equipo para estimar la probabilidad de falla. "
    "El modelo fue entrenado con el dataset AI4I 2020 (datos sintéticos de "
    "mantenimiento predictivo). **Es una demostración académica, no una "
    "herramienta de decisión industrial.**"
)

with st.sidebar:
    st.header("Lecturas del equipo")
    product_type = st.selectbox("Tipo de producto", ["L", "M", "H"], index=0,
                                help="L = baja calidad, M = media, H = alta")
    air_temp = st.slider("Temperatura del aire [K]", 295.0, 305.0, 300.0, 0.1)
    process_temp = st.slider("Temperatura del proceso [K]", 305.0, 315.0, 310.0, 0.1)
    rpm = st.slider("Velocidad de rotación [rpm]", 1100, 2900, 1500, 1)
    torque = st.slider("Torque [Nm]", 3.0, 80.0, 40.0, 0.1)
    tool_wear = st.slider("Desgaste de la herramienta [min]", 0, 260, 100, 1)

entrada = pd.DataFrame([{
    "Type": product_type,
    "Air temperature [K]": air_temp,
    "Process temperature [K]": process_temp,
    "Rotational speed [rpm]": rpm,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
}])

proba = float(model.predict_proba(entrada)[:, 1][0])
alerta = proba >= threshold

col1, col2, col3 = st.columns(3)
col1.metric("Probabilidad de falla", f"{proba:.1%}")
col2.metric("Umbral de decisión", f"{threshold:.1%}")
col3.metric("Resultado", "⚠️ Alerta" if alerta else "✅ Normal")

if alerta:
    st.error("La probabilidad supera el umbral: se recomienda inspección del equipo.")
else:
    st.success("La probabilidad está por debajo del umbral de decisión.")

with st.expander("Detalles del modelo"):
    st.write(f"**Modelo:** {meta['modelo_seleccionado']}")
    st.write(f"**Hiperparámetros:** {meta['hiperparametros']}")
    val = meta["metricas_validacion"]
    st.write(
        f"**Validación:** PR-AUC={val['pr_auc']:.3f} · ROC-AUC={val['roc_auc']:.3f} · "
        f"Recall={val['recall']:.3f} · Precision={val['precision']:.3f}"
    )
    st.caption("Advertencia: el umbral se eligió maximizando F1 en validación; "
               "ver README para limitaciones.")

st.subheader("Entrada enviada al modelo")
st.dataframe(entrada, hide_index=True)
