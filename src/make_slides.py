"""Genera la presentación del proyecto (PPTX) usando las figuras y tablas del repo.

Diseño sobrio: fondo blanco, una sola letra de acento, texto en frases cortas
y notas del orador para exponer con naturalidad.

Ejecución:  python -m src.make_slides
Salida:     Presentacion_Proyecto_Integrador.pptx (raíz del proyecto)
"""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, ROOT

OUT = ROOT / "Presentacion_Proyecto_Integrador.pptx"

INK = RGBColor(0x1E, 0x1E, 0x1E)
BODY = RGBColor(0x44, 0x44, 0x44)
MUTED = RGBColor(0x8A, 0x8A, 0x8A)
ACCENT = RGBColor(0xC0, 0x6A, 0x3A)
HEAD_FILL = RGBColor(0xF3, 0xF1, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDE_NO = [0]


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _tb(slide, x, y, w, h):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return tf


def _run(p, text, size, color=BODY, bold=False, font=None):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    if font:
        r.font.name = font
    return r


def _first(tf):
    return tf.paragraphs[0]


def _header(slide, kicker, title):
    SLIDE_NO[0] += 1
    _run(_first(_tb(slide, 0.8, 0.55, 11.5, 0.4)), kicker.upper(), 12, ACCENT, bold=True)
    _run(_first(_tb(slide, 0.8, 0.9, 11.8, 1.0)), title, 32, INK, bold=True)


def _paragraphs(slide, x, y, w, lines, size=19, gap=14):
    """Párrafos sueltos, sin viñetas."""
    tf = _tb(slide, x, y, w, 4.5)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.15
        _run(p, line, size, BODY)
    return tf


def _code(slide, x, y, w, lines, size=16):
    tf = _tb(slide, x, y, w, 0.5 * len(lines) + 0.3)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        _run(p, line, size, INK, font="Consolas")


def _notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def _footer(slide):
    p = _first(_tb(slide, 11.9, 6.95, 0.9, 0.3))
    p.alignment = PP_ALIGN.RIGHT
    _run(p, str(SLIDE_NO[0]), 11, MUTED)


def _image(slide, name, x, y, w=None, h=None):
    kwargs = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)
    return slide.shapes.add_picture(str(FIGURES_DIR / name), Inches(x), Inches(y), **kwargs)


def _table(slide, x, y, w, rows, col_widths, size=15, row_h=0.5):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * len(rows)))
    table = shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.bold = r == 0
            para.font.color.rgb = INK if r == 0 else BODY
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEAD_FILL if r == 0 else WHITE
    return shape


# --------------------------------------------------------------------------- #
# Diapositivas
# --------------------------------------------------------------------------- #
def s_title():
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    bar = s.shapes.add_shape(1, Inches(0.8), Inches(2.2), Inches(0.12), Inches(2.3))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    _run(_first(_tb(s, 1.2, 2.1, 11, 1.4)), "¿Podemos ver venir una falla de máquina?", 40, INK, bold=True)
    _run(_first(_tb(s, 1.2, 3.5, 11, 0.6)), "Proyecto integrador · Data Mining Tools (CC209)", 20, BODY)
    tf = _tb(s, 1.2, 5.5, 11, 1.2)
    _run(_first(tf), "Leonardo Leoncio Bravo Ricapa · U20211c688", 16, BODY)
    _run(tf.add_paragraph(), "Docente: Carlos Fernando Montoya Cubas", 16, MUTED)
    _notes(s, "Buenas. Nuestro proyecto intenta responder si una máquina va a fallar, "
              "usando solo sus lecturas de sensores. Lo vamos a contar en orden: "
              "de dónde salen los datos, qué hicimos, qué salió y qué no podemos afirmar.")


def s_problem():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Problema", "¿Qué queríamos saber?")
    _paragraphs(s, 0.8, 2.2, 11.3, [
        "Con las lecturas de una máquina (temperatura, velocidad, torque y desgaste de la "
        "herramienta), queríamos saber si va a fallar en el siguiente ciclo de operación.",
        "Nos preocupa más perder una falla real que tener una alarma de más. Por eso miramos "
        "sobre todo el recall, no solo la accuracy.",
        "Consideramos útil el modelo si detecta al menos 8 de cada 10 fallas y supera "
        "claramente a una solución trivial.",
    ], size=21, gap=22)
    _footer(s)
    _notes(s, "La pregunta es concreta: sí o no, falla en el siguiente ciclo. "
              "Y definimos antes qué significa que el resultado sirva, para no quedarnos con "
              "una métrica bonita sin sentido.")


def s_data():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Datos", "Usamos el dataset AI4I 2020")
    _paragraphs(s, 0.8, 2.2, 11.3, [
        "Son 10 000 observaciones de una línea de manufactura simulada, publicadas en el "
        "repositorio UCI con licencia CC BY 4.0.",
        "Solo 339 son fallas, un 3.4 %. Es un problema desbalanceado y eso condiciona todo lo demás.",
        "Quitamos los identificadores y los subtipos de falla (TWF, HDF, PWF, OSF, RNF). "
        "Esas columnas solo se conocen cuando la falla ya ocurrió; usarlas sería hacer trampa.",
        "Una limitación clara: son datos sintéticos, no de una planta real, y no son de minería.",
    ], size=19, gap=16)
    _footer(s)
    _notes(s, "Aclarar que los datos son sintéticos desde el principio. Si preguntan por qué "
              "no usamos datos de minería: elegimos este dataset porque es público, tiene una "
              "etiqueta de falla clara y sus variables son de sensores. Reconocer que no es de minería.")


def s_target():
    s = prs.slides.add_slide(BLANK)
    _header(s, "EDA", "Lo primero que salta: el desbalance")
    _image(s, "01_target_distribution.png", 0.7, 2.2, w=5.6)
    _paragraphs(s, 6.8, 2.4, 5.8, [
        "Un modelo que nunca predice falla tendría 96.6 % de accuracy. Eso suena bien y no sirve para nada.",
        "Por eso miramos PR-AUC y recall.",
        "No hay nulos ni duplicados. Sí hay 27 filas con etiquetas raras, por ejemplo falla sin "
        "ningún subtipo marcado. Las documentamos y no las borramos.",
    ], size=18, gap=16)
    _footer(s)
    _notes(s, "El 96.6 % suena bien, pero casi todas las filas son 'no falla'. "
              "Conviene decirlo antes de que alguien lo note.")


def s_numeric():
    s = prs.slides.add_slide(BLANK)
    _header(s, "EDA", "Qué cambia cuando hay falla")
    _image(s, "02_numeric_distributions_by_failure.png", 0.6, 2.2, w=7.9)
    _paragraphs(s, 8.8, 2.3, 4.0, [
        "En las fallas el torque es más alto: 50 Nm en promedio, frente a 40.",
        "El desgaste también: 144 min frente a 107.",
        "Y la velocidad tiende a ser más baja.",
        "Son asociaciones. Que aparezcan juntas no prueba que una cause la otra.",
    ], size=17, gap=14)
    _footer(s)
    _notes(s, "Acá hay que separar lo que muestran los datos de lo que nosotros interpretamos. "
              "Los datos muestran que coinciden; la causa es una hipótesis.")


def s_physics():
    s = prs.slides.add_slide(BLANK)
    _header(s, "EDA", "Dos pistas físicas")
    _image(s, "06_physical_mechanisms.png", 0.6, 2.2, w=8.2)
    _paragraphs(s, 9.1, 2.3, 3.8, [
        "La diferencia entre la temperatura del proceso y la del aire (temp_diff_K).",
        "La potencia mecánica, torque por velocidad angular (power_W).",
        "Las dos tienen sentido físico, así que las agregamos como variables derivadas.",
    ], size=17, gap=14)
    _footer(s)
    _notes(s, "No las inventamos al azar: son magnitudes que un ingeniero mira. "
              "Esa es la razón de incluirlas.")


def s_prep():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Preparación", "Qué decidimos y por qué")
    rows = [
        ["Problema", "Qué hicimos", "Por qué"],
        ["Identificadores (UDI, Product ID)", "Los quitamos", "No aportan nada que generalice"],
        ["Subtipos de falla", "Los quitamos", "Se conocen después de la falla: leakage"],
        ["27 etiquetas inconsistentes", "Las documentamos", "No hay evidencia para corregirlas"],
        ["Outliers de velocidad (418) y torque (69)", "Los conservamos",
         "Son valores plausibles y forman parte del patrón de falla"],
        ["Escala y tipo de producto", "StandardScaler y one-hot", "Va dentro del pipeline, así no hay fuga"],
    ]
    _table(s, 0.8, 2.2, 11.7, rows, [4.2, 3.0, 4.5], size=15, row_h=0.62)
    _footer(s)
    _notes(s, "El caso que más discutimos fueron los outliers. Quitarlos parecía lo lógico, "
              "pero justamente las fallas con velocidad alta están en esa cola. Los dejamos.")


def s_split():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Metodología", "Cómo separamos y qué se ejecuta")
    _paragraphs(s, 0.8, 2.2, 11.3, [
        "Partimos los datos en 70 % entrenamiento, 15 % validación y 15 % prueba. Lo hicimos "
        "estratificado, para que las fallas queden repartidas en los tres grupos.",
        "El conjunto de prueba lo usamos una sola vez, al final. Los modelos y el umbral se "
        "eligieron con validación.",
    ], size=19, gap=16)
    _code(s, 0.8, 4.6, 11.5, [
        "datos crudos → variables derivadas → escalado + one-hot → modelo → umbral 0.935 → alerta",
    ], size=17)
    _paragraphs(s, 0.8, 5.5, 11.3, [
        "Todo el preprocesamiento vive dentro de un Pipeline de scikit-learn. Así no tenemos que "
        "repetir transformaciones a mano y no se filtra información de prueba.",
    ], size=17, gap=6)
    _footer(s)
    _notes(s, "Aquí es donde cuidamos el leakage. Si alguien pregunta cómo sabemos que no "
              "hicimos trampa: el test nunca se miró hasta el final.")


def s_models():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Modelos", "Probamos tres modelos y un baseline")
    rows = [
        ["Modelo", "PR-AUC en validación", "Recall", "Precision"],
        ["HistGradientBoosting", "0.824", "0.745", "0.844"],
        ["Random Forest", "0.818", "0.628", "1.000"],
        ["Regresión logística", "0.408", "0.765", "0.150"],
        ["Baseline (prior)", "0.034", "0.000", "0.000"],
    ]
    _table(s, 0.8, 2.2, 7.4, rows, [2.9, 2.0, 1.2, 1.3], size=15, row_h=0.55)
    _paragraphs(s, 8.6, 2.3, 4.2, [
        "Random Forest y HistGradientBoosting quedan prácticamente empatados.",
        "Con 51 fallas en validación no podemos decir que uno sea mejor.",
        "Nos quedamos con HGB porque tuvo el mejor PR-AUC también en validación cruzada.",
        "La regresión logística se queda atrás: los sensores no se comportan de forma lineal.",
    ], size=16, gap=12)
    _footer(s)
    _notes(s, "Insisto en lo del empate. Muchos proyectos dicen 'ganó X' con una diferencia "
              "de dos centésimas y eso no es evidencia.")


def s_results():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Resultados", "En prueba detectamos 43 de 51 fallas")
    _paragraphs(s, 0.8, 2.2, 4.7, [
        "PR-AUC de 0.94 (IC 95 %: 0.88 a 0.99), frente a 0.03 del baseline.",
        "Recall de 0.84 y precisión de 0.98: solo una falsa alarma entre 1 449 casos normales.",
        "El intervalo del recall es amplio, de 0.74 a 0.94, porque hay pocas fallas en prueba.",
        "El PR-AUC en prueba salió más alto que en validación (0.82). Lo leemos como un rango, no como un número exacto.",
    ], size=17, gap=14)
    _image(s, "10_test_curves_confusion.png", 5.8, 2.9, w=7.1)
    _footer(s)
    _notes(s, "Acá la honestidad importa: el número bueno del test no es la verdad absoluta. "
              "Con tan pocas fallas, un par de casos cambian bastante el recall.")


def s_interp():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Interpretación", "¿Qué mira el modelo?")
    _image(s, "11_permutation_importance.png", 0.6, 2.2, w=6.4)
    _paragraphs(s, 7.4, 2.3, 5.4, [
        "El torque es lo que más pesa: si lo permutamos, la PR-AUC cae 0.72.",
        "Las temperaturas y la velocidad también importan. Pero están muy correlacionadas, así que su importancia se reparte entre variables parecidas.",
        "El desgaste pesa menos de lo que esperábamos en el EDA.",
        "Esto mide poder predictivo, no causa.",
    ], size=16, gap=12)
    _footer(s)
    _notes(s, "Si el profe pregunta por la importancia de la temperatura: está mezclada con "
              "la diferencia de temperatura, que se calcula a partir de la misma columna. Lo admitimos.")


def s_errors():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Errores", "Dónde se equivoca")
    _paragraphs(s, 0.8, 2.2, 6.2, [
        "Los 8 falsos negativos tienen desgaste alto: 207 min en promedio, frente a 143 de las fallas bien detectadas.",
        "Mirando después los subtipos reales (sin usarlos como variables): 4 son por desgaste, 3 por sobreesfuerzo y 1 no tiene subtipo.",
        "Nuestra hipótesis: el sobreesfuerzo depende de torque por desgaste con un umbral. Eso sugiere una variable que no probamos.",
    ], size=17, gap=14)
    _image(s, "12_error_analysis_boxplots.png", 7.2, 2.4, w=5.6)
    _footer(s)
    _notes(s, "Distinguir bien: lo de desgaste alto es un dato. Lo del umbral es una hipótesis. "
              "No la metimos al modelo porque la idea salió de mirar errores de prueba.")


def s_clusters():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Técnica adicional", "Segmentar con K-Means")
    _image(s, "09_regime_failure_rate.png", 0.6, 2.2, w=6.2)
    _paragraphs(s, 7.2, 2.3, 5.4, [
        "Elegimos k = 3 por la silueta, pero la silueta es baja (0.26). Los grupos no están bien separados.",
        "El régimen 1, con temperaturas altas, tiene 6 % de falla. Los otros dos tienen 2 %.",
        "Lo usamos para analizar los errores, no como variable del modelo.",
    ], size=17, gap=14)
    _footer(s)
    _notes(s, "Esta parte es más descriptiva. Si la silueta fuera alta, la historia sería más fuerte; "
              "con 0.26 hay que frenarse.")


def s_app():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Aplicación", "Una demo que se puede correr")
    _paragraphs(s, 0.8, 2.2, 11.3, [
        "Hicimos una app en Streamlit: se ingresan las lecturas y se ve la probabilidad y si hay alerta. "
        "También la empaquetamos en Docker, y la imagen responde en el puerto 8501.",
    ], size=19, gap=8)
    _code(s, 0.8, 4.0, 11.5, [
        "streamlit run app/streamlit_app.py",
        "docker build -t mantenimiento-predictivo .",
        "docker run -p 8501:8501 mantenimiento-predictivo",
    ], size=17)
    _footer(s)
    _notes(s, "Si internet falla en la exposición, la demo corre local con Streamlit, "
              "así que tenemos plan B.")


def s_limits():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Límites", "Lo que no podemos afirmar")
    _paragraphs(s, 0.8, 2.2, 11.3, [
        "Que funcionaría en una planta real. Los datos son sintéticos y las reglas de falla son bastante determinísticas.",
        "Que el umbral esté optimizado para costos. Lo elegimos maximizando F1, no con costos reales.",
        "Que sirva para minería. El dataset es de manufactura.",
        "Que el resultado sea estable. Hay solo 51 fallas en prueba y el intervalo es amplio.",
    ], size=19, gap=16)
    _footer(s)
    _notes(s, "La guía pide explícitamente distinguir lo que se puede concluir de lo que no. "
              "Conviene responder esta parte con calma y con ejemplos concretos del proyecto.")


def s_conclusions():
    s = prs.slides.add_slide(BLANK)
    _header(s, "Cierre", "Conclusiones y lo que seguiría")
    _paragraphs(s, 0.8, 2.2, 5.6, [
        "Con sensores y datos de operación detectamos la mayoría de las fallas de este dataset.",
        "El torque, la velocidad y las temperaturas son lo que más pesa.",
        "Los errores vienen de fallas con desgaste alto.",
    ], size=18, gap=14)
    _paragraphs(s, 7.0, 2.2, 5.5, [
        "Probar la variable torque por desgaste, validando solo con validación.",
        "Analizar costos para elegir el umbral.",
        "Reentrenar con train y validación juntos.",
        "Buscar datos reales de una planta.",
    ], size=18, gap=14)
    _footer(s)
    _notes(s, "Cerrar con lo que haríamos después, porque el proyecto no termina aquí.")


def s_thanks():
    s = prs.slides.add_slide(BLANK)
    SLIDE_NO[0] += 1
    _run(_first(_tb(s, 0.8, 2.6, 11.5, 1.2)), "Gracias", 44, INK, bold=True)
    _run(_first(_tb(s, 0.8, 3.7, 11.5, 0.8)), "¿Preguntas?", 24, ACCENT)
    _run(_first(_tb(s, 0.8, 5.6, 11.5, 0.6)),
         "Repositorio: github.com/hexed-AAL1X/mining-tools", 16, MUTED)
    _notes(s, "Si preguntan algo que no sabemos, decirlo. Es mejor que inventar.")


def build():
    s_title()
    s_problem()
    s_data()
    s_target()
    s_numeric()
    s_physics()
    s_prep()
    s_split()
    s_models()
    s_results()
    s_interp()
    s_errors()
    s_clusters()
    s_app()
    s_limits()
    s_conclusions()
    s_thanks()
    prs.save(OUT)
    print(f"Presentación guardada en {OUT} ({len(prs.slides)} diapositivas)")


if __name__ == "__main__":
    build()
