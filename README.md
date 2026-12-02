# Mantenimiento predictivo: detección de fallas de máquina

Proyecto integrador del curso **Data Mining Tools – CC209** (UPC). Solución de Data Science de extremo a extremo: problema → EDA → preparación → modelamiento → experimentación → interpretación → aplicación.

**Integrante:** Leonardo Leoncio Bravo Ricapa (U20211c688) · **Docente:** Carlos Fernando Montoya Cubas

---

## 1. Problema y pregunta

**Pregunta principal:** dadas las lecturas de sensores y operación de una máquina (temperaturas, velocidad, torque, desgaste de herramienta y tipo de producto), ¿la máquina fallará en el siguiente ciclo de operación?

- **Unidad de análisis:** una observación de operación de una máquina (una fila).
- **Tipo de problema:** clasificación binaria, con fuerte desbalance (≈3.4 % de fallas).
- **Necesidad:** detectar fallas antes de que ocurran para programar inspección o mantenimiento y evitar paradas no planificadas.
- **Utilidad esperada:** un modelo que detecte la mayoría de las fallas reales (alto *recall*) con pocas alarmas falsas (alta *precision*).
- **Criterios de éxito:**
  1. PR-AUC claramente superior al baseline (0.034).
  2. Recall ≥ 0.80 en el conjunto de prueba.
  3. Precision que no genere alarmas en exceso.

## 2. Dataset y procedencia

| Ítem | Detalle |
|---|---|
| Nombre | AI4I 2020 Predictive Maintenance Dataset |
| Fuente | UCI Machine Learning Repository (id 601): <https://archive.ics.uci.edu/dataset/601> |
| Referencia | Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. AI4I 2020 Conference. |
| Licencia | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Observaciones | 10 000 filas |
| Variables | 14 columnas (ver diccionario abajo) |
| Período temporal | No aplica: los datos son de una simulación sin marca de tiempo |
| Variable objetivo | `Machine failure` (1 = falla, 0 = sin falla) |
| Tipo de datos | Sintéticos, generados para simular una línea de manufactura |

**Diccionario de variables**

| Variable | Descripción | Uso en el modelo |
|---|---|---|
| `UDI`, `Product ID` | Identificadores | Excluidas (no generalizan) |
| `Type` | Calidad del producto: L (baja), M (media), H (alta) | Entrada (one-hot) |
| `Air temperature [K]` | Temperatura del aire | Entrada |
| `Process temperature [K]` | Temperatura del proceso | Entrada |
| `Rotational speed [rpm]` | Velocidad de rotación | Entrada |
| `Torque [Nm]` | Torque | Entrada |
| `Tool wear [min]` | Minutos de uso de la herramienta (desgaste) | Entrada |
| `Machine failure` | **Objetivo** | Variable objetivo |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Subtipo de falla (desgaste, disipación de calor, potencia, sobreesfuerzo, aleatoria) | **Excluidas por leakage** |

**Limitaciones conocidas del dataset:** son datos sintéticos (ver sección 13), no provienen de una planta real; la fuente es de manufactura, no de minería; no tienen componente temporal, por lo que cada fila se trata como independiente.

**Justificación de adecuación:** contiene variables físicas de proceso y una etiqueta binaria de falla con suficientes casos positivos (339) para entrenar y evaluar modelos con validación cruzada.

## 3. Análisis exploratorio (EDA)

Ejecutar: `python -m src.eda` → figuras en `reports/figures/` (01–07) y tablas en `reports/tables/`.

| Pregunta | Qué muestran los datos | Interpretación (del grupo) |
|---|---|---|
| **P1. ¿Qué tan desbalanceado está el objetivo?** | 339 fallas (3.39 %) vs 9 661 sin falla ([01](reports/figures/01_target_distribution.png)). | Un clasificador trivial que nunca predice falla tiene 96.6 % de accuracy; por eso se usa PR-AUC y recall. |
| **P2. ¿Qué variables difieren entre fallas y no fallas?** | En fallas: torque mayor (media 50.2 vs 39.6 Nm), desgaste mayor (143.8 vs 106.7 min), velocidad menor (mediana 1365 vs 1507 rpm) ([02](reports/figures/02_numeric_distributions_by_failure.png), [summary_by_class.csv](reports/tables/summary_by_class.csv)). | Consistente con sobreesfuerzo y desgaste. Ojo: son asociaciones, no causas probadas. |
| **P2. Tipo de producto** | Tasa de falla: L 3.92 %, M 2.77 %, H 2.09 % ([04](reports/figures/04_failure_rate_by_type.png)). | Diferencia pequeña; se conserva la variable por si aporta. |
| **P2. Desgaste** | La tasa de falla crece con el desgaste ([05](reports/figures/05_failure_rate_by_tool_wear.png)). | Señal monotónica esperable. |
| **P3. Mecanismos físicos** | La potencia mecánica (torque × ω) es mayor en fallas; las fallas se concentran en diferencias de temperatura bajas y velocidades bajas ([06](reports/figures/06_physical_mechanisms.png)). | Motiva las variables derivadas `temp_diff_K` y `power_W`. |
| **P4. Calidad** | Sin nulos ni duplicados ([quality_report.csv](reports/tables/quality_report.csv)). Hay 9 filas con falla sin ningún subtipo y 18 sin falla con algún subtipo. | Inconsistencia en la etiqueta; se documenta y se reconoce como ruido posible. |
| **Outliers** | Velocidad: 4.18 % fuera del rango IQR (valores hasta 2886 rpm); torque: 0.69 % ([outliers_iqr.csv](reports/tables/outliers_iqr.csv)). | Se conservan (ver sección 4). |

**Correlación:** [03](reports/figures/03_correlation_heatmap.png). Hay dos pares muy correlacionados: temperatura del aire vs. proceso (r = 0.88) y torque vs. velocidad (r = −0.88). La primera motiva la variable `temp_diff_K`; la segunda implica que la importancia por permutación de estas variables está mezclada (ver sección 11). Con la falla, las correlaciones son débiles: torque r = 0.19, desgaste r = 0.11 y temperatura del aire r = 0.08. Por eso una relación lineal simple no basta.

## 4. Calidad y preparación de datos

| Problema | Decisión | Justificación |
|---|---|---|
| Nulos y duplicados | Ninguno encontrado; no se requiere acción | Verificado en `quality_report` |
| Identificadores (`UDI`, `Product ID`) | Excluidos | No tienen valor predictivo generalizable |
| Subtipos de falla (`TWF`…`RNF`) | **Excluidos** | Se conocen después de la falla: usarlos sería leakage |
| Inconsistencia de etiquetas (9 + 18 filas) | Se conservan y se documentan | No hay evidencia para corregirlas; se reconoce como posible ruido |
| Outliers de velocidad (418) y torque (69) | Se **conservan** | Son valores físicamente plausibles y parte del patrón de falla (las fallas con velocidad alta aparecen en el rango extremo); eliminarlos sesgaría el modelo hacia el caso normal |
| Escala de variables numéricas | `StandardScaler` dentro del pipeline | Necesario para regresión logística; no altera árboles |
| Categoría `Type` | One-hot con `handle_unknown="ignore"` | Evita fallos si aparece una categoría nueva en producción |
| Variables derivadas | `temp_diff_K` = Process − Air; `power_W` = torque · ω | Base física del EDA (P3). Son transformaciones sin estado, por lo que no filtran información del objetivo |

## 5. Separación de datos

- **Estrategia:** partición **estratificada** por la variable objetivo, 70 % train / 15 % validación / 15 % prueba, `random_state = 42`.
- **Tamaños:** train 7 000 (3.39 % fallas) · validación 1 500 (3.40 %) · prueba 1 500 (51 fallas).
- **Justificación de la estratificación:** con solo 3.4 % de positivos, una partición aleatoria podría dejar muy pocas fallas en validación o prueba.
- **Protección contra leakage:**
  - El conjunto de **prueba no se usa** para elegir modelos, hiperparámetros ni umbral. Se evalúa una sola vez, al final (`src/evaluate.py`).
  - Escaladores, codificadores y K-Means se ajustan **solo con train**, dentro del pipeline o en la validación cruzada.
  - La validación cruzada de 5 pliegues se hace solo sobre train.

## 6. Flujo reproducible de preprocesamiento

```python
Pipeline([
    ("features", FunctionTransformer(add_features)),   # temp_diff_K, power_W
    ("preprocess", ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),           # 7 numéricas
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])),
    ("model", estimator),
])
```

Todo el flujo está en `src/features.py`. El artefacto guardado (`models/best_model.joblib`) contiene el pipeline completo: la entrada es el dato crudo y no hay que replicar transformaciones a mano.

## 7. Baseline y modelos

- **Baseline:** `DummyClassifier(strategy="prior")`, que predice la tasa de falla del entrenamiento como probabilidad constante. Su PR-AUC equivale a la prevalencia (0.034).
- **Alternativas comparadas (al menos dos, exigido):**
  1. Regresión logística (con `class_weight="balanced"`): modelo lineal e interpretable.
  2. Random Forest: ensamble de árboles con bagging.
  3. HistGradientBoosting: boosting de árboles, capaz de capturar umbrales no lineales.

**Resultados en validación** (`reports/tables/model_comparison_validation.csv`, umbral 0.5 para la comparación):

| Modelo | CV PR-AUC (train) | PR-AUC (val) | ROC-AUC (val) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **HistGradientBoosting** | **0.892** | **0.824** | 0.944 | 0.844 | 0.745 | 0.792 |
| Random Forest | 0.867 | 0.818 | 0.951 | 1.000 | 0.628 | 0.771 |
| Regresión logística | 0.500 | 0.408 | 0.872 | 0.150 | 0.765 | 0.251 |
| Baseline (prior) | 0.034 | 0.034 | 0.500 | 0.000 | 0.000 | 0.000 |

**Lectura:**
- La regresión logística es claramente inferior, lo que sugiere que la relación entre sensores y falla no es lineal. Es una inferencia a partir de la diferencia de desempeño, no una prueba directa.
- Random Forest y HistGradientBoosting quedan **muy cerca** en validación (diferencia de 0.006 en PR-AUC, con solo 51 fallas en validación). Esa diferencia **no es estadísticamente concluyente**; se elige HistGradientBoosting por su mejor PR-AUC en CV y en validación, no por un margen grande.
- Random Forest tiene precision 1.00 pero recall 0.63: es más conservador. Para mantenimiento, un falso negativo suele costar más, así que el recall pesa más.

## 8. Experimentación sistemática

- **Búsqueda de hiperparámetros:** Optuna (sampler TPE, semilla 42), 30 *trials* por familia de modelos. Objetivo: PR-AUC media en validación cruzada estratificada de 5 pliegues **sobre train**.
- **Registro de experimentos:** cada *trial* con sus parámetros y su puntaje se guarda en [`reports/tables/optuna_trials.csv`](reports/tables/optuna_trials.csv). Así se puede identificar qué configuración produjo cada resultado.
- **Mejor configuración (HistGradientBoosting):** `learning_rate=0.0464`, `max_leaf_nodes=31`, `min_samples_leaf=11`, `l2_regularization=9.09`, `max_iter=400`, `class_weight="balanced"`.
- **Umbral de decisión:** 0.935, elegido para maximizar F1 **en validación**. Es un umbral alto, por lo que solo se alerta con probabilidades muy altas.
- **MLflow:** no se usó. El registro se hace con Optuna + CSV, que cumple el requisito de identificar configuraciones con menos dependencias. Se reconoce como una simplificación.

## 9. Técnica adicional: segmentación con K-Means

**Justificación:** las fallas podrían concentrarse en regímenes de operación distintos (p. ej. alta carga con bajo desgaste). K-Means permite describir esos regímenes y **analizar el error por segmento**, algo que las métricas globales no muestran. No se usa como feature del modelo: se usa solo para análisis descriptivo y de errores. Probar el cluster como feature sería un experimento futuro.

- **Ajuste:** solo con train, sobre las 5 variables de operación escaladas. Se evaluó k = 2…8 con el coeficiente de silueta ([08](reports/figures/08_kmeans_silhouette.png)). Silueta: k=2 0.259, **k=3 0.263**, k=4 0.239. Los valores son bajos (<0.3): los regímenes **no están bien separados**; se usan como guía descriptiva, no como grupos naturales.

| Régimen | n (train) | Tasa de falla (train) | Perfil |
|---|---|---|---|
| 0 | 2 798 | 2.0 % | Temperaturas bajas, torque medio, desgaste bajo |
| 1 | 2 720 | **6.0 %** | Temperaturas altas, torque medio, desgaste medio |
| 2 | 1 482 | 2.0 % | Velocidad alta (≈1 794 rpm), torque bajo (≈27 Nm) |

El régimen 1 concentra la mayor tasa de falla (6 %, tres veces la de los regímenes 0 y 2), lo que es consistente con el EDA ([09](reports/figures/09_regime_failure_rate.png)).

## 10. Resultados en el conjunto de prueba

Evaluación final, una sola vez (`python -m src.evaluate`):

| Métrica | Modelo final | Baseline |
|---|---|---|
| **PR-AUC** | **0.936** (IC 95 %: 0.877–0.987) | 0.034 |
| ROC-AUC | 0.988 | 0.500 |
| **Recall** | **0.843** (IC 95 %: 0.745–0.936) | 0.000 |
| Precision | 0.977 | 0.000 |
| F1 | 0.905 | 0.000 |
| Accuracy | 0.994 | 0.966 |

Matriz de confusión (test, umbral 0.935): **VP = 43, FN = 8, FP = 1, VN = 1 448** ([10](reports/figures/10_test_curves_confusion.png)).

**Cómo interpretar estos números:**
- El modelo detecta 43 de 51 fallas (84 %) con solo 1 alarma falsa de 1 449 casos normales. El baseline no detecta ninguna.
- El IC 95 % del recall es amplio (0.745–0.936) porque hay solo 51 fallas en test. Podría haber una variación real de ±10 puntos.
- El PR-AUC en test (0.936) es **mayor** que en validación (0.824) y que en CV (0.892). Eso indica que la variabilidad entre particiones es considerable, así que el resultado debe leerse como un rango (~0.82–0.94), no como un número exacto.

## 11. Interpretabilidad

Método: **importancia por permutación** sobre las variables originales de entrada, medida como caída de PR-AUC en test ([11](reports/figures/11_permutation_importance.png), [tabla](reports/tables/permutation_importance_test.csv)).

| Variable | Caída de PR-AUC |
|---|---|
| Torque [Nm] | 0.721 |
| Temperatura del aire [K] | 0.576 |
| Velocidad [rpm] | 0.570 |
| Temperatura del proceso [K] | 0.403 |
| Desgaste de herramienta [min] | 0.288 |
| Tipo de producto | 0.027 |

**Lectura:**
- **Torque** es la variable más relevante, en línea con el EDA y con el mecanismo de sobreesfuerzo y potencia.
- El **desgaste** aparece menos importante de lo que sugiere el EDA. Una posible explicación es que las fallas por desgaste (TWF) tienen torque y velocidad dentro del rango normal (medias de 37.8 Nm y 1566 rpm), así que el modelo las distingue mediante el desgaste, pero solo en una franja pequeña (ver sección 12). Es una hipótesis, no un resultado probado.
- **Precaución:** las temperaturas aparecen muy importantes, pero la permutación de `Air temperature` también altera `temp_diff_K`, que se deriva de ella. Su importancia está **mezclada** con la de la variable derivada. Por eso no conviene interpretar la importancia de temperaturas de forma aislada.
- **Tipo de producto** casi no aporta (0.027): la tasa de falla por tipo tiene poca diferencia.
- Se usó permutación y no SHAP porque es agnóstica al modelo y directa de calcular; SHAP (TreeExplainer) sería una mejora posible, no requerida.

## 12. Análisis de errores

Errores en test (8 falsos negativos, 1 falso positivo). Ejecutar con `python -m src.evaluate` → [`reports/tables/`](reports/tables/).

**Evidencia (datos):**
- Los 8 falsos negativos tienen **desgaste alto** (media 207 min) frente a 143 min de los verdaderos positivos ([error_profile_by_outcome.csv](reports/tables/error_profile_by_outcome.csv), [12](reports/figures/12_error_analysis_boxplots.png)).
- Al cruzar post-hoc con los subtipos reales (que **no** son features): 4 FN son TWF (desgaste), 3 son OSF (sobreesfuerzo), 1 no tiene ningún subtipo. [false_negatives_test.csv](reports/tables/false_negatives_test.csv).
- Por tipo de producto: H recall 0.50 (solo 2 fallas en test, no concluyente); L recall 0.84 (5 FN); M recall 0.89 (2 FN).
- Por régimen: el régimen 2 (velocidad alta) tiene 3 FN de 8 fallas; el régimen 1 tiene 3 FN y 1 FP.

**Hipótesis (no verificadas, por lo tanto especulación):**
1. Los FN por **sobreesfuerzo (OSF)** ocurren cuando torque × desgaste supera un umbral; en el dataset ese umbral es casi determinista. Uno de los FN tiene un valor justo por debajo del umbral de decisión (probabilidad 0.923 frente a 0.935). Una variable `torque × desgaste` podría corregir esto.
2. Los FN por **desgaste (TWF)** ocurren en un rango de desgaste alto (en los datos, entre 198 y 253 min). Según la documentación del dataset, el momento de esta falla es aleatorio dentro de ese rango; si es así, sería una limitación irreducible con estas variables. Esto no lo hemos verificado en los datos.
3. El FN sin ningún subtipo probablemente es **ruido de etiqueta** (ver sección 3).

**Importante:** la hipótesis 1 surgió al mirar errores del conjunto de prueba. Si se incorporara la variable al modelo, habría que validarla **solo con validación** y no con prueba. Se deja como trabajo futuro para no contaminar la evaluación final.

## 13. Aplicación, despliegue y arquitectura

**Aplicación:** Streamlit (`app/streamlit_app.py`). El usuario ingresa las lecturas del equipo y obtiene la probabilidad de falla, el umbral y una alerta.

**Arquitectura de la solución:**

```mermaid
flowchart LR
    U[Usuario] --> A[Aplicación Streamlit]
    A --> P[Preprocesamiento<br/>features + escalado + one-hot]
    P --> M[Modelo HistGradientBoosting<br/>models/best_model.joblib]
    M --> S[Probabilidad de falla]
    S --> D{proba ≥ umbral 0.935?}
    D -- Sí --> AL[⚠️ Alerta: inspeccionar]
    D -- No --> OK[✅ Normal]
```

**Docker:**

```bash
docker build -t mantenimiento-predictivo .
docker run -p 8501:8501 mantenimiento-predictivo
```

Luego abrir <http://localhost:8501>. La imagen se probó: construye correctamente y el servidor responde con HTTP 200.

**Notas sobre el alcance:** no es infraestructura de producción. Demuestra que el modelo se puede usar fuera del notebook/entorno de experimentación.

## 14. Reproducibilidad

**Requisitos:** Python 3.12. Dependencias fijadas en [`requirements.txt`](requirements.txt).

```bash
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda        # EDA: figuras y tablas descriptivas
python -m src.train      # Optuna + selección + umbral (~5 min) -> models/
python -m src.evaluate   # Evaluación final en test + interpretación + errores
pytest -q tests          # Pruebas de leakage, partición y pipeline
jupyter nbconvert --to notebook --execute --inplace notebooks/01_resumen_proyecto.ipynb  # Resumen con resultados
python -m src.make_slides   # Genera la presentación PPTX
streamlit run app/streamlit_app.py
```

**Verificación:** el flujo completo se ejecutó desde cero en un entorno nuevo, instalando solo `requirements.txt`. Las tablas de métricas, los intervalos de confianza, la importancia por permutación, los falsos negativos y la metadata del modelo coinciden exactamente con la ejecución original.

Todas las semillas están fijadas (`RANDOM_STATE = 42`), por lo que los resultados son reproducibles en el mismo entorno.

**Estructura del repositorio:**

```
.
├── data/raw/ai4i2020.csv        # Dataset original (sin modificar)
├── notebooks/01_resumen_proyecto.ipynb  # Resumen de resultados (ejecutado)
├── src/
│   ├── config.py                # Rutas, semilla, nombres de columnas
│   ├── data.py                  # Carga, calidad, partición estratificada
│   ├── features.py              # Variables derivadas y Pipeline
│   ├── clustering.py            # K-Means de regímenes (solo train)
│   ├── metrics.py               # Métricas y umbral (validación)
│   ├── train.py                 # Optuna, selección y guardado del modelo
│   ├── evaluate.py              # Test, IC, permutación, errores, clustering
│   ├── eda.py                   # EDA descriptivo
│   └── make_slides.py           # Genera la presentación PPTX
├── app/streamlit_app.py         # Demo interactiva
├── Presentacion_Proyecto_Integrador.pptx
├── models/                      # best_model.joblib + model_metadata.json
├── reports/
│   ├── figures/                 # Figuras 01–12
│   └── tables/                  # Tablas de resultados y logs
├── tests/test_pipeline.py       # Pruebas de leakage y pipeline
├── Dockerfile · .dockerignore · requirements.txt
└── README.md
```

## 15. Matriz de decisiones de herramientas

| Necesidad | Herramienta elegida | Alternativa considerada | Justificación |
|---|---|---|---|
| EDA | pandas + matplotlib + seaborn | ydata-profiling | Gráficos específicos a las preguntas del EDA; un reporte automático genera muchas figuras sin interpretación |
| Preparación | scikit-learn `Pipeline` + `ColumnTransformer` | Transformaciones manuales en pandas | Evita leakage: los transformadores se ajustan solo con train y el flujo es reproducible |
| Modelamiento | HistGradientBoosting, Random Forest, regresión logística | XGBoost / LightGBM | HistGradientBoosting está en scikit-learn: menos dependencias y mismo tipo de modelo; con 7 000 filas, XGBoost no aportaría ventaja clara |
| Experimentación | Optuna + validación cruzada estratificada | GridSearchCV | Búsqueda más eficiente con el mismo presupuesto; registro por *trial* en CSV |
| Interpretabilidad | Importancia por permutación | SHAP (TreeExplainer) | Agnóstica al modelo y sin dependencias extra; SHAP sería una mejora posible |
| Clustering | K-Means | DBSCAN / GMM | Simple, interpretable y con k elegido por silueta; la silueta baja indica separación limitada |
| Aplicación | Streamlit | FastAPI | Interfaz interactiva para demostrar el modelo a una audiencia; FastAPI sería mejor para integrar en sistemas |
| Despliegue | Docker | Ejecución local | Garantiza el mismo entorno en otra máquina |
| Registro de experimentos | Optuna trials en CSV | MLflow | Suficiente para identificar configuraciones; MLflow sería mejor si hubiera muchos experimentos |

## 16. Conclusiones

1. Con las variables de sensores y operación, es posible **detectar la mayoría de las fallas** de este dataset (recall 0.84, PR-AUC 0.94 en test) con muy pocas alarmas falsas. El baseline no detecta ninguna.
2. Las variables con más peso son el **torque**, la **velocidad** y las **temperaturas**, en línea con el mecanismo de sobreesfuerzo y potencia del EDA.
3. Los errores más frecuentes son fallas con **desgaste alto** que el modelo no detecta. Eso sugiere que hay mecanismos de falla que dependen de variables no presentes en el dataset o de momentos aleatorios.
4. La diferencia entre HistGradientBoosting y Random Forest **no es concluyente** con el tamaño de datos disponible.

## 17. Qué NO puede concluirse

- **No se puede** afirmar que el modelo funcionaría en una planta real: los datos son sintéticos y generados con reglas de falla conocidas.
- **No se puede** atribuir causalidad a las variables: la importancia por permutación mide asociación predictiva, no causa.
- **No se puede** concluir que un modelo es "mejor" entre HistGradientBoosting y Random Forest con esta evidencia.
- **No se puede** estimar el costo económico de falsos negativos y falsos positivos: no hay datos de costos.
- **No se puede** generalizar a minería: el dataset es de manufactura.

## 18. Limitaciones y riesgos

**Del dataset:**
- Datos sintéticos: el desempeño alto refleja que las fallas se generaron con reglas casi deterministas. En datos reales, el desempeño sería **sustancialmente menor**.
- Etiquetas inconsistentes en 27 filas (9 + 18).
- Sin componente temporal: en mantenimiento real, la historia de cada máquina es clave.
- Solo 51 fallas en test: el intervalo de confianza es amplio.

**Del modelo y la metodología:**
- El umbral (0.935) se eligió maximizando F1 en validación. No se tuvo en cuenta un costo asimétrico.
- El modelo final se ajustó **solo con train** (no se reajustó con train + validación). Reajustar podría mejorar algo, pero impediría usar el umbral validado.
- El EDA se calculó sobre el dataset completo. Es descriptivo y no ajusta parámetros, pero el grupo debe ser consciente de que vio la distribución de todas las filas.
- La variable `power_W` y `temp_diff_K` se diseñaron con conocimiento físico del problema, que proviene de la documentación del dataset.

**Riesgos de uso:**
- Usar la herramienta como única fuente de decisión de mantenimiento podría dejar pasar fallas no detectadas (8 de 51 en test).
- Alarmas falsas, aunque pocas en test, generarían inspecciones innecesarias.
- Cambios en la planta (nuevos productos, sensores recalibrados) pueden degradar el modelo sin que se note. Se requeriría monitoreo continuo.

## 19. Trabajo futuro

1. Validar la variable de **sobreesfuerzo** (`torque × desgaste`) usando solo validación, con el objetivo de corregir los FN de tipo OSF.
2. Calcular un **análisis de costos** (costo de falla no detectada vs. costo de inspección) para elegir el umbral con base económica.
3. Agregar **SHAP** para explicaciones locales por caso.
4. Reajustar el modelo final con train + validación y reportar el efecto.
5. Repetir el experimento con validación cruzada anidada o con varias semillas, para estimar mejor la variabilidad.
6. Obtener datos reales de una planta (idealmente de minería) y comparar el desempeño.
7. Agregar un componente temporal (series de tiempo o características rezagadas) si se dispone de historia por máquina.

## 20. Uso de herramientas de IA generativa

Se usó Cursor (IA generativa) como apoyo para dar formato al README, y para escribir algunas funciones de visualización y la presentación. Las decisiones técnicas, el análisis y las conclusiones son del grupo.

## 21. Pendientes del grupo

- [x] Nombres de integrantes.
- [x] Presentación en PPTX (`Presentacion_Proyecto_Integrador.pptx`).
- [ ] Revisar y entender todas las secciones: en la exposición oral, todos los integrantes deben poder explicar el proyecto completo.
- [x] Ejecutar el flujo completo en un entorno limpio para confirmar la reproducibilidad (verificado: resultados idénticos).
- [x] Notebook de resumen con resultados (`notebooks/01_resumen_proyecto.ipynb`).
