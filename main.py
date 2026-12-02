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

CIIU = {4711: 'Venta al por menor en almacenes no especializados, con predominio en productos alimenticios, bebidas y tabaco', 4721: 'Venta al por menor de alimentos en almacenes especializados', 4722: 'Venta al por menor de bebidas en almacenes especializados', 4723: 'Venta al por menor de tabaco en almacenes especializados', 4730: 'Venta al por menor de combustible para vehículos automotores en almacenes especializados', 4741: 'Venta al por menor de computadoras, unidades periféricas, programas informáticos y equipos de telecomunicaciones en almacenes especializados', 4751: 'Venta al por menor de productos textiles en almacenes especializados', 4752: 'Venta al por menor de artículos de ferretería, pinturas y productos de vidrio en almacenes especializados', 4753: 'Venta al por menor de alfombras, cubiertas de pared y piso en almacenes especializados', 4759: 'Venta al por menor de electrodomésticos,  muebles, aparatos de iluminación, y otros artículos para el hogar en almacenes especializados', 4761: 'Venta al por menor de libros, periódicos y artículos de papelería en almacenes especializados', 4763: 'Venta al por menor de artículos de deporte en almacenes especializados', 4764: 'Venta al por menor de juegos y juguetes en almacenes especializados', 4771: 'Venta al por menor de prendas de vestir, calzado y artículos de cuero en almacenes especializados', 4772: 'Venta al por menor de productos farmacéuticos y medicinales, cosméticos y artículos de tocador en almacenes especializados', 4773: 'Otras ventas al por menor de productos nuevos en almacenes especializados', 4781: 'Venta al por menor de alimentos, bebidas y productos del tabaco en puestos de venta y mercados', 4782: 'Venta al por menor de productos textiles, prendas de vestir y calzado en puestos de venta y mercados', 4789: 'Venta al por menor de otros productos en puestos de venta y mercados', 4791: 'Venta al por menor a través de pedido por correo o internet', 4799: 'Otros tipos de venta al por menor no realizada en almacenes, puestos de venta o mercados'}

# Leyendas: diccionario ENAHO 2025 (P301A, DOMINIO y ESTRATO) y tabla CIIU Rev. 4.
OPCIONES["nivel_educativo"] = {
    1: "Sin nivel", 2: "Educación inicial", 3: "Primaria incompleta", 4: "Primaria completa",
    5: "Secundaria incompleta", 6: "Secundaria completa",
    7: "Superior no universitaria incompleta", 8: "Superior no universitaria completa",
    9: "Superior universitaria incompleta", 10: "Superior universitaria completa",
    11: "Maestría o doctorado", 12: "Educación básica especial"
}
OPCIONES["dominio"] = {1: "Costa norte", 2: "Costa centro", 3: "Costa sur",
    4: "Sierra norte", 5: "Sierra centro", 6: "Sierra sur", 7: "Selva", 8: "Lima Metropolitana"}
OPCIONES["estrato"] = {1: "Localidad de 500 000 o más habitantes",
    2: "Localidad de 100 000 a 499 999 habitantes",
    3: "Localidad de 50 000 a 99 999 habitantes",
    4: "Localidad de 20 000 a 49 999 habitantes",
    5: "Localidad de 2 000 a 19 999 habitantes",
    6: "Localidad de 500 a 1 999 habitantes",
    7: "Área de empadronamiento rural compuesta", 8: "Área de empadronamiento rural simple"}
OPCIONES["mes_encuesta"] = dict(enumerate(["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio",
    "Julio", "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"], start=1))
OPCIONES["subsector_ciiu"] = CIIU
AYUDAS = {
    "subsector_ciiu": "Elige la actividad que más se parezca. Una bodega con venta predominante de alimentos y bebidas puede corresponder a 4711; verifica la actividad concreta.",
    "dominio": "Región geográfica usada por la encuesta. No es un distrito ni equivale automáticamente al lugar comercial.",
    "estrato": "Clasificación geográfica de la muestra del INEI; no es un nivel socioeconómico. Si no conoces el código, selecciona No lo sé.",
    "mes_encuesta": "Es el mes de la entrevista ENAHO, no necesariamente el mes de apertura o de solicitud. Si no existe, selecciona No lo sé.",
    "nivel_educativo": "Último nivel educativo aprobado, según las categorías de la encuesta."
}
DESCONOCIDAS = {"subsector_ciiu", "dominio", "estrato", "mes_encuesta"}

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

st.info("Las opciones muestran la descripción y el código original de ENAHO. No se solicitan nombres ni DNI; la app no guarda los datos ingresados.")
st.caption("Cuando selecciones 'No lo sé', el modelo usará la categoría más frecuente del entrenamiento. Es una aproximación y puede cambiar el resultado; no recupera el dato real.")
with st.expander("¿Qué significan los datos y códigos?"):
    st.write("**Ganancia neta mensual:** la variable del estudio es la ganancia de la ocupación principal del mes anterior reportada en ENAHO. No son las ventas totales. La estimación es aproximada y no está validada como ganancia real de una bodega.")
    st.write("**Actividad (CIIU):** clasificación del tipo de comercio; cada opción muestra su nombre y código. En una bodega que vende principalmente alimentos y bebidas, 4711 puede ser relevante, pero la clasificación debe verificarse.")
    st.write("**Dominio:** región utilizada por la encuesta. **Estrato:** tipo o tamaño de localidad en el diseño muestral; no es el nivel socioeconómico. **Mes de encuesta:** mes de la entrevista, que no necesariamente existe para un cliente de la aplicación.")
    st.write("**Educación:** último nivel aprobado. **Registro SUNAT:** situación indicada en las categorías de la encuesta. Selecciona lo que corresponda y revisa el diccionario oficial si tienes dudas.")
    st.caption("Fuente: diccionario ENAHO 2025 y tabla CIIU Revisión 4 del INEI. No se transformó ni reentrenó el modelo.")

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
            if nombre in DESCONOCIDAS:
                opciones = [None] + opciones
            seleccion = st.selectbox(etiqueta, opciones, help=AYUDAS.get(nombre),
                format_func=lambda valor, n=nombre: ("No lo sé" if valor is None else
                    f"{OPCIONES.get(n, {}).get(valor, 'Categoría')} (código {valor:g})"))
            entradas[nombre] = float("nan") if seleccion is None else seleccion
    calcular = st.form_submit_button("Calcular estimación", type="primary")

if calcular:
    caso = pd.DataFrame([entradas], columns=paquete["pistas"])
    prediccion = float(paquete["modelo"].predict(caso)[0])
    desconocidas = [ETIQUETAS.get(k, k) for k in DESCONOCIDAS if pd.isna(entradas[k])]
    if desconocidas:
        st.warning("Se usó la categoría más frecuente para: " + ", ".join(sorted(desconocidas)) + ". La estimación puede cambiar si se conocen esos datos.")
    st.subheader("Resultado")
    st.metric("Ganancia neta mensual estimada", f"S/ {prediccion:,.2f}")
    st.caption("El resultado es una estimación, no una ganancia observada. El modelo tiende a subestimar en el análisis exploratorio.")

with st.expander("Sobre el modelo y sus límites"):
    st.write(f"Modelo: {paquete.get('modelo_nombre', 'Ridge log')}. Registros de entrenamiento: {paquete.get('filas_entrenamiento', 'no indicado')}.")
    st.write("Datos nacionales de comercio minorista con ganancia positiva informada, sin factores de expansión. Falta evaluación independiente con datos apropiados para bodegas de Lima.")
