"""Genera la presentación del proyecto (PPTX) usando las figuras y tablas del repo.

Ejecución:  python -m src.make_slides
Salida:     Presentacion_Proyecto_Integrador.pptx (raíz del proyecto)
"""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from src.config import FIGURES_DIR, ROOT

OUT = ROOT / "Presentacion_Proyecto_Integrador.pptx"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
ORANGE = RGBColor(0xDD, 0x84, 0x52)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
RED = RGBColor(0xC6, 0x28, 0x28)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDE_NO = [0]


def _text(slide, x, y, w, h, text, size=18, bold=False, color=GRAY,
          align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def _bullets(slide, x, y, w, h, items, size=18):
    """items: lista de str o (str, nivel). Nivel 1 = sub-viñeta."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        text, level = (item, 0) if isinstance(item, str) else item
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        run = p.add_run()
        prefix = "•  " if level == 0 else "–  "
        run.text = ("      " * level) + prefix + text
        run.font.size = Pt(size - 2 * level)
        run.font.color.rgb = GRAY if level else RGBColor(0x22, 0x22, 0x22)
    return box


def _new_slide(title, subtitle=None):
    slide = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.1))
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    _text(slide, 0.5, 0.18, 12.3, 0.8, title, size=30, bold=True, color=WHITE,
          anchor=MSO_ANCHOR.MIDDLE)
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(1.1),
                                    prs.slide_width, Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = ORANGE
    accent.line.fill.background()
    if subtitle:
        _text(slide, 0.5, 1.25, 12.3, 0.5, subtitle, size=17, color=NAVY, bold=True)
    _text(slide, 12.2, 7.0, 0.9, 0.3, str(SLIDE_NO[0]), size=11, color=GRAY,
          align=PP_ALIGN.RIGHT)
    return slide


def _image(slide, name, x, y, w=None, h=None):
    kwargs = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(FIGURES_DIR / name), Inches(x), Inches(y), **kwargs)


def _table(slide, x, y, w, rows, col_widths=None, size=14, row_h=0.42, highlight_row=None):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * n_rows))
    table = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(val)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = r == 0 or (highlight_row is not None and r == highlight_row)
            para.font.color.rgb = WHITE if r == 0 else RGBColor(0x22, 0x22, 0x22)
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and r == highlight_row:
                cell.fill.fore_color.rgb = RGBColor(0xFC, 0xE8, 0xD8)
            else:
                cell.fill.fore_color.rgb = LIGHT if r % 2 else WHITE
    return shape


def _card(slide, x, y, w, h, big, small, color=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = color
    box.line.width = Pt(1.5)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = big
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = small
    r2.font.size = Pt(13)
    r2.font.color.rgb = GRAY


def _flow(slide, y, steps):
    """Diagrama de flujo horizontal con cajas y flechas."""
    n = len(steps)
    box_w, gap = 1.9, 0.38
    total = n * box_w + (n - 1) * gap
    x0 = (13.333 - total) / 2
    for i, label in enumerate(steps):
        x = x0 + i * (box_w + gap)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                     Inches(box_w), Inches(1.1))
        box.fill.solid()
        box.fill.fore_color.rgb = NAVY if i < n - 1 else ORANGE
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = WHITE
        if i < n - 1:
            arrow = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + box_w + 0.05),
                                           Inches(y + 0.4), Inches(gap - 0.1), Inches(0.3))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = GRAY
            arrow.line.fill.background()


# --------------------------------------------------------------------------- #
# Diapositivas
# --------------------------------------------------------------------------- #
def slide_title():
    slide = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(3.55),
                                 Inches(3), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    _text(slide, 0.8, 1.6, 11.5, 1.2, "Mantenimiento predictivo", size=44, bold=True, color=WHITE)
    _text(slide, 0.8, 2.6, 11.5, 0.9, "Detección de fallas de máquina con Machine Learning",
          size=24, color=WHITE)
    _text(slide, 0.8, 3.9, 11.5, 1.6,
          "Proyecto Integrador de Data Science · Data Mining Tools (CC209)\n"
          "Leonardo Leoncio Bravo Ricapa (U20211c688)\n"
          "Docente: Carlos Fernando Montoya Cubas",
          size=18, color=WHITE)
    _text(slide, 0.8, 6.6, 11.5, 0.5,
          "Universidad Peruana de Ciencias Aplicadas", size=14, color=ORANGE)


def slide_problem():
    s = _new_slide("Problema y pregunta")
    _text(s, 0.6, 1.5, 12, 0.9,
          "¿La máquina fallará en el siguiente ciclo de operación, "
          "a partir de sus lecturas de sensores?",
          size=24, bold=True, color=NAVY)
    _bullets(s, 0.6, 2.9, 6.0, 3.8, [
        "Unidad de análisis: una observación de operación de una máquina",
        "Tipo: clasificación binaria con fuerte desbalance (3.4 % de fallas)",
        "Utilidad: programar inspecciones antes de una falla",
        "Costo de error: una falla no detectada suele costar más que una alarma falsa",
    ], size=18)
    _text(s, 7.0, 2.9, 5.8, 0.5, "Criterios de éxito", size=20, bold=True, color=ORANGE)
    _bullets(s, 7.0, 3.5, 5.8, 3.0, [
        "PR-AUC muy por encima del baseline (0.034)",
        "Recall ≥ 0.80 en el conjunto de prueba",
        "Pocas alarmas falsas (precision alta)",
    ], size=18)


def slide_dataset():
    s = _new_slide("Dataset y procedencia")
    _bullets(s, 0.6, 1.5, 6.4, 5.0, [
        "AI4I 2020 Predictive Maintenance (UCI, id 601)",
        "Licencia CC BY 4.0 · Datos sintéticos de una línea de manufactura",
        "10 000 observaciones · 14 variables · sin nulos ni duplicados",
        "Objetivo: Machine failure (1 = falla)",
        "Entradas: tipo de producto, temperaturas, velocidad, torque, desgaste",
        "Excluidos: IDs y subtipos de falla (TWF, HDF, PWF, OSF, RNF) por leakage",
    ], size=18)
    _card(s, 7.6, 1.6, 2.4, 1.6, "10 000", "observaciones")
    _card(s, 10.3, 1.6, 2.4, 1.6, "339", "fallas (3.4 %)", color=ORANGE)
    _card(s, 7.6, 3.5, 2.4, 1.6, "5", "variables de sensor")
    _card(s, 10.3, 3.5, 2.4, 1.6, "51", "fallas en test (15 %)", color=ORANGE)
    _text(s, 7.6, 5.4, 5.1, 1.0,
          "Limitación: datos sintéticos y de manufactura, no de minería.",
          size=14, color=RED, bold=True)


def slide_eda_target_and_features():
    s = _new_slide("EDA: desbalance y diferencias entre clases")
    _image(s, "01_target_distribution.png", 0.5, 1.5, w=5.6)
    _image(s, "02_numeric_distributions_by_failure.png", 6.4, 1.5, w=6.6)
    _bullets(s, 0.6, 5.2, 5.6, 1.8, [
        "Un modelo que nunca predice falla tiene 96.6 % de accuracy",
        "Por eso se usa PR-AUC y recall",
    ], size=15)
    _bullets(s, 6.5, 5.9, 6.5, 1.2, [
        "En fallas: más torque (50 vs 40 Nm) y más desgaste (144 vs 107 min)",
        "Son asociaciones, no causas probadas",
    ], size=15)


def slide_eda_physics():
    s = _new_slide("EDA: mecanismos físicos que motivan las features")
    _image(s, "06_physical_mechanisms.png", 0.5, 1.5, w=8.3)
    _bullets(s, 9.0, 1.7, 4.0, 5.0, [
        "Diferencia de temperatura (proceso − aire)",
        ("Se usa como feature: temp_diff_K", 1),
        "Potencia mecánica (torque × ω)",
        ("Mayor en fallas; feature: power_W", 1),
        "Velocidad baja y diferencia de temperatura baja concentran fallas",
    ], size=17)


def slide_quality():
    s = _new_slide("Calidad y preparación de datos")
    rows = [
        ["Problema", "Decisión", "Justificación"],
        ["Nulos / duplicados", "Ninguno", "Verificado"],
        ["IDs (UDI, Product ID)", "Excluidos", "No generalizan"],
        ["Subtipos de falla", "Excluidos", "Leakage: se conocen después de la falla"],
        ["Etiquetas inconsistentes (27)", "Se documentan", "Sin evidencia para corregirlas"],
        ["Outliers de velocidad (418) y torque (69)", "Se conservan", "Valores plausibles y parte del patrón de falla"],
        ["Escala y categoría Type", "Scaler + one-hot en el pipeline", "Reproducible, sin leakage"],
    ]
    _table(s, 0.6, 1.5, 12.1, rows, col_widths=[4.2, 3.4, 4.5], size=15, row_h=0.6)


def slide_split_pipeline():
    s = _new_slide("Separación de datos y flujo reproducible")
    _bullets(s, 0.6, 1.4, 12, 1.8, [
        "Partición estratificada 70 / 15 / 15 (train 7 000 · val 1 500 · test 1 500)",
        "Test se usa una sola vez; validación elige modelo y umbral; CV de 5 pliegues sobre train",
    ], size=18)
    _flow(s, 3.3, ["Datos crudos", "Features\n(temp_diff, power)", "Escalado\n+ one-hot",
                   "Modelo", "Umbral 0.935", "Alerta / Normal"])
    _bullets(s, 0.6, 5.2, 12, 1.6, [
        "Escaladores y K-Means se ajustan solo con train → sin data leakage",
        "Todo el flujo está en un Pipeline de scikit-learn guardado como .joblib",
    ], size=17)


def slide_models():
    s = _new_slide("Baseline y modelos: comparación en validación")
    rows = [
        ["Modelo", "CV PR-AUC (train)", "PR-AUC (val)", "ROC-AUC (val)", "Precision", "Recall", "F1"],
        ["HistGradientBoosting", "0.892", "0.824", "0.944", "0.844", "0.745", "0.792"],
        ["Random Forest", "0.867", "0.818", "0.951", "1.000", "0.628", "0.771"],
        ["Regresión logística", "0.500", "0.408", "0.872", "0.150", "0.765", "0.251"],
        ["Baseline (prior)", "0.034", "0.034", "0.500", "0.000", "0.000", "0.000"],
    ]
    _table(s, 0.6, 1.5, 12.1, rows, col_widths=[3.1, 1.9, 1.5, 1.6, 1.5, 1.4, 1.1],
           size=15, row_h=0.55, highlight_row=1)
    _bullets(s, 0.6, 4.6, 12, 2.2, [
        "Optuna (30 trials por modelo), métrica PR-AUC en validación cruzada sobre train",
        "Logística es claramente inferior: sugiere relación no lineal",
        "HGB y Random Forest están muy cerca (0.006): diferencia no concluyente con 51 fallas",
        "Se elige HGB por mejor PR-AUC en CV y en validación",
    ], size=17)


def slide_test_results():
    s = _new_slide("Resultados en test (una sola evaluación)")
    _card(s, 0.6, 1.5, 2.8, 1.6, "0.94", "PR-AUC (baseline 0.03)")
    _card(s, 3.6, 1.5, 2.8, 1.6, "0.84", "Recall (43 de 51 fallas)", color=ORANGE)
    _card(s, 6.6, 1.5, 2.8, 1.6, "0.98", "Precision (1 falsa alarma)")
    _card(s, 9.6, 1.5, 2.8, 1.6, "0.91", "F1")
    _bullets(s, 0.6, 3.4, 5.6, 3.5, [
        "IC 95 % (bootstrap): PR-AUC 0.88–0.99 · Recall 0.74–0.94",
        "Matriz: VP 43 · FN 8 · FP 1 · VN 1 448",
        "El IC es amplio: solo hay 51 fallas en test",
        "PR-AUC en test (0.94) > validación (0.82): la variabilidad entre particiones es real, así que se lee como rango",
    ], size=16)
    _image(s, "10_test_curves_confusion.png", 6.5, 3.6, w=6.4)


def slide_interpretability():
    s = _new_slide("Interpretabilidad: importancia por permutación")
    _image(s, "11_permutation_importance.png", 0.5, 1.5, w=6.8)
    _bullets(s, 7.5, 1.7, 5.4, 5.0, [
        "Torque es la variable más relevante (caída de PR-AUC 0.72)",
        "Temperaturas y velocidad también pesan",
        "Desgaste pesa menos de lo que sugiere el EDA",
        ("Sus fallas (TWF) tienen torque y velocidad normales: hipótesis", 1),
        "Precaución: torque y velocidad correlacionan −0.88; temperaturas correlacionan 0.88",
        ("La importancia de temperatura está mezclada con temp_diff", 1),
        "Importancia ≠ causalidad",
    ], size=16)


def slide_errors():
    s = _new_slide("Análisis de errores")
    _bullets(s, 0.6, 1.5, 6.0, 5.2, [
        "8 falsos negativos (FN) y 1 falso positivo (FP) en test",
        "Evidencia: los FN tienen desgaste alto (media 207 min) vs 143 min de los VP",
        "Cruce post-hoc con subtipos reales (no son features):",
        ("4 FN por desgaste (TWF) · 3 por sobreesfuerzo (OSF) · 1 sin subtipo", 1),
        "Régimen 2 (velocidad alta): 3 FN de 8 fallas",
    ], size=17)
    _text(s, 7.0, 1.5, 5.8, 0.5, "Hipótesis (no verificadas)", size=20, bold=True, color=ORANGE)
    _bullets(s, 7.0, 2.1, 5.8, 4.5, [
        "OSF: torque × desgaste sobre un umbral → feature candidata",
        ("Propuesta de trabajo futuro, validar solo con validación", 1),
        "TWF: posible limitación con estas variables",
        "1 FN sin subtipo: probablemente ruido de etiqueta",
    ], size=17)


def slide_clustering():
    s = _new_slide("Técnica adicional: K-Means de regímenes de operación")
    _image(s, "09_regime_failure_rate.png", 0.5, 1.5, w=6.4)
    _bullets(s, 7.2, 1.6, 5.7, 5.0, [
        "Justificación: describir regímenes y analizar el error por segmento",
        "k = 3 elegido por silueta (0.263) sobre train",
        ("Silueta baja: los regímenes no están bien separados", 1),
        "Régimen 1 (temperaturas altas): 6 % de falla vs 2 % en los demás",
        "Descriptivo: no se probó como feature del modelo",
    ], size=17)


def slide_app():
    s = _new_slide("Aplicación y despliegue")
    _flow(s, 1.8, ["Usuario", "App Streamlit", "Preproceso", "Modelo (.joblib)",
                   "Probabilidad", "Alerta / Normal"])
    _bullets(s, 0.6, 3.5, 6.2, 3.2, [
        "Interfaz interactiva: ingresar lecturas y ver probabilidad y alerta",
        "Docker: la imagen se construye y responde HTTP 200",
        "Funciona sin internet, con plan de contingencia",
    ], size=17)
    _text(s, 7.2, 3.5, 5.7, 0.5, "Cómo ejecutarlo", size=20, bold=True, color=ORANGE)
    _bullets(s, 7.2, 4.1, 5.7, 2.5, [
        "streamlit run app/streamlit_app.py",
        "docker build -t mantenimiento-predictivo .",
        "docker run -p 8501:8501 mantenimiento-predictivo",
    ], size=15)


def slide_limits():
    s = _new_slide("Limitaciones y qué NO se puede concluir")
    _text(s, 0.6, 1.4, 6.0, 0.5, "Limitaciones", size=20, bold=True, color=ORANGE)
    _bullets(s, 0.6, 2.0, 6.0, 5.0, [
        "Datos sintéticos: el desempeño real sería menor",
        "Datos de manufactura, no de minería",
        "Sin componente temporal",
        "Solo 51 fallas en test: intervalo amplio",
        "Umbral elegido por F1, sin análisis de costos",
        "Modelo final ajustado solo con train",
    ], size=17)
    _text(s, 7.0, 1.4, 5.8, 0.5, "No se puede concluir", size=20, bold=True, color=RED)
    _bullets(s, 7.0, 2.0, 5.8, 5.0, [
        "Que funcionaría en una planta real",
        "Causalidad entre variables y falla",
        "Que HGB sea mejor que Random Forest",
        "Costos de falsos positivos y negativos",
        "Generalización a minería",
    ], size=17)


def slide_conclusions():
    s = _new_slide("Conclusiones y trabajo futuro")
    _bullets(s, 0.6, 1.5, 6.0, 5.2, [
        "Con sensores y operación se detecta la mayoría de fallas (recall 0.84, PR-AUC 0.94)",
        "Torque, velocidad y temperaturas son las variables con más peso",
        "Los errores son sobre todo fallas con desgaste alto",
        "HGB y Random Forest no se distinguen con esta evidencia",
    ], size=18)
    _text(s, 7.0, 1.5, 5.8, 0.5, "Trabajo futuro", size=20, bold=True, color=ORANGE)
    _bullets(s, 7.0, 2.1, 5.8, 4.8, [
        "Validar la variable torque × desgaste (solo con validación)",
        "Análisis de costos para elegir el umbral",
        "SHAP para explicaciones por caso",
        "Reajustar con train + validación",
        "Datos reales de planta, idealmente de minería",
    ], size=17)


def slide_thanks():
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    _text(s, 0.8, 2.6, 11.5, 1.2, "¡Gracias!", size=48, bold=True, color=WHITE)
    _text(s, 0.8, 3.8, 11.5, 1.0, "Preguntas", size=24, color=ORANGE)
    _text(s, 0.8, 5.6, 11.5, 0.8,
          "Código, datos y reproducibilidad: repositorio del proyecto (README.md)",
          size=16, color=WHITE)


def build():
    slide_title()
    slide_problem()
    slide_dataset()
    slide_eda_target_and_features()
    slide_eda_physics()
    slide_quality()
    slide_split_pipeline()
    slide_models()
    slide_test_results()
    slide_interpretability()
    slide_errors()
    slide_clustering()
    slide_app()
    slide_limits()
    slide_conclusions()
    slide_thanks()
    prs.save(OUT)
    print(f"Presentación guardada en {OUT} ({len(prs.slides)} diapositivas)")


if __name__ == "__main__":
    build()
