"""SentryBox: demostración académica del modelo Ridge entrenado en el notebook."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SentryBox | Estimación", page_icon="📊", layout="wide")

ETIQUETAS = {
    "edad": "Edad (años)", "horas_semana": "Horas trabajadas por semana",
    "anios_en_ocupacion": "Años en la ocupación", "personas_en_negocio": "Personas en el negocio",
    "sexo_mujer": "Sexo registrado en la encuesta", "estado_civil": "Estado civil",
    "nivel_educativo": "Nivel educativo (código ENAHO)", "es_empleador": "Condición laboral",
    "ayuda_familiar_no_remunerado": "Ayuda familiar no remunerada",
    "registro_sunat": "Registro SUNAT", "lleva_libros_contables": "Lleva libros contables",
    "tiene_ocupacion_secundaria": "Tiene ocupación secundaria", "subsector_ciiu": "Subsector CIIU (código)",
    "dominio": "Dominio geográfico (código)", "estrato": "Estrato de encuesta (código)",
    "mes_encuesta": "Mes de encuesta (código)"
}
OPCIONES = {
    "sexo_mujer": {0: "Hombre (0)", 1: "Mujer (1)"},
    "estado_civil": {1: "Conviviente (1)", 2: "Casado/a (2)", 3: "Viudo/a (3)",
                     4: "Divorciado/a (4)", 5: "Separado/a (5)", 6: "Soltero/a (6)"},
    "es_empleador": {0: "Independiente (0)", 1: "Empleador (1)"},
    "registro_sunat": {1: "Persona jurídica (1)", 2: "Persona natural con RUC (2)", 3: "Sin RUC (3)"},
    "dominio": {8: "Lima Metropolitana (8)"},
}
for variable in ("ayuda_familiar_no_remunerado", "lleva_libros_contables", "tiene_ocupacion_secundaria"):
    OPCIONES[variable] = {0: "No (0)", 1: "Sí (1)"}

@st.cache_resource
def cargar_paquete():
    # Abrir únicamente el archivo generado por el notebook y obtenido de fuente confiable.
    return joblib.load(Path(__file__).resolve().parent / "modelo.joblib")

st.title("SentryBox · Estimación de ganancia")
st.caption("Prototipo académico de regresión · ENAHO 2025")
st.write("Ingresa los datos para estimar la ganancia neta mensual de la ocupación principal.")
st.warning("Demostración académica. No predice mora ni capacidad de pago y no debe usarse para aprobar o rechazar créditos.")

try:
    paquete = cargar_paquete()
    if not isinstance(paquete, dict) or not all(k in paquete for k in ("modelo", "pistas", "campos")):
        raise ValueError("El archivo no tiene el formato esperado. Genera modelo.joblib con el notebook de esta entrega.")
except (FileNotFoundError, ValueError, AttributeError, ImportError, ModuleNotFoundError) as exc:
    st.error(f"No se pudo cargar el modelo: {exc}")
    st.info("Coloca modelo.joblib junto a main.py y usa requirements.txt de la misma ejecución del notebook.")
    st.stop()

st.info("Las categorías utilizan códigos de ENAHO. Este prototipo requiere verificar su significado y disponibilidad antes de un uso real. No se solicitan nombres ni DNI; la app no guarda los valores ingresados.")

with st.form("formulario"):
    entradas = {}
    for nombre in paquete["pistas"]:
        campo = paquete["campos"][nombre]
        etiqueta = ETIQUETAS.get(nombre, nombre)
        if campo["tipo"] == "numero":
            if campo["entero"]:
                entradas[nombre] = st.number_input(etiqueta, min_value=int(campo["min"]),
                    max_value=int(campo["max"]), value=int(campo["valor"]), step=1)
            else:
                entradas[nombre] = st.number_input(etiqueta, min_value=float(campo["min"]),
                    max_value=float(campo["max"]), value=float(campo["valor"]), step=0.1, format="%.2f")
        else:
            opciones = campo["opciones"]
            entradas[nombre] = st.selectbox(etiqueta, opciones,
                format_func=lambda valor, n=nombre: OPCIONES.get(n, {}).get(valor, f"Código {valor:g}"))
    calcular = st.form_submit_button("Calcular estimación", type="primary")

if calcular:
    caso = pd.DataFrame([entradas], columns=paquete["pistas"])
    prediccion = float(paquete["modelo"].predict(caso)[0])
    st.subheader("Resultado")
    st.metric("Ganancia neta mensual estimada", f"S/ {prediccion:,.2f}")
    st.caption("El resultado es una estimación, no una ganancia observada. El modelo tiende a subestimar en el análisis exploratorio.")

with st.expander("Sobre el modelo y sus límites"):
    st.write(f"Modelo: {paquete.get('modelo_nombre', 'Ridge log')}. Registros de entrenamiento: {paquete.get('filas_entrenamiento', 'no indicado')}.")
    st.write("Datos nacionales de comercio minorista con ganancia positiva informada, sin factores de expansión. Falta evaluación independiente con datos apropiados para bodegas de Lima.")
