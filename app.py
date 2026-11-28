"""Aplicación del modelo (nivel 1 de la sección F6B).

Qué hace: abre modelo.joblib, el paquete que guarda el cuaderno 12, y arma
sola un formulario web con un campo por cada pista. Cuando la persona pulsa
«Calcular», le pasa esos datos al modelo y muestra la respuesta.

Qué se cambia para cada proyecto: solo el bloque TEXTOS (parte 2).
El resto del código sirve para cualquier modelo del cuaderno 12.
"""

# =====================================================================
# 1. LIBRERÍAS: herramientas que el programa necesita
# =====================================================================
import joblib            # abre el archivo modelo.joblib que se guardó en Colab
import pandas as pd      # arma la tabla con los datos del caso, igual que en Colab
import streamlit as st   # convierte este programa en una página web con formulario


# =====================================================================
# 2. TEXTOS: lo que ve la persona en la página
# =====================================================================
# Cambien SOLO el texto entre comillas. No cambien los nombres en MAYÚSCULAS
# ni lo que va a la izquierda de los dos puntos en ETIQUETAS y OPCIONES.
# Si llenaron «Textos de su aplicación» en la página, ya vienen puestos.
# ---------------------------------------------------------------- TEXTOS: lo único que cambian
TITULO = "Nombre de su startup · qué hace la aplicación"
DESCRIPCION = "Ingrese los datos y pulse Calcular."
# Qué significa el número que se muestra
RESULTADO = "ganancia_neta_mes estimado"
# Clasificación: qué hacer si la probabilidad supera el umbral, y si no lo supera
SI_SUPERA = "Revisar este caso con una persona"
NO_SUPERA = "Seguir el proceso de siempre"
# La pregunta que ve la persona por cada pista.
# Izquierda: nombre de la columna (no se cambia). Derecha: cómo se pregunta (sí se cambia).
ETIQUETAS = {
    "edad": "edad",
    "horas_semana": "horas semana",
}
# Opcional: palabras en lugar de números. La persona ve «Sí»; el modelo recibe 1.
OPCIONES = {}
# Agrupamiento: el nombre de negocio de cada grupo, por ejemplo {0: "Clientes nuevos"}
GRUPOS = {}
# Nota final, en letra pequeña
AVISO = "Ejemplo de clase. La decisión final la toma una persona."
# ---------------------------------------------------------------- de aquí para abajo no se cambia

# Título de la pestaña del navegador.
st.set_page_config(page_title=TITULO)


# =====================================================================
# 3. ABRIR EL MODELO: una sola vez
# =====================================================================
# Streamlit vuelve a ejecutar este archivo de arriba abajo cada vez que la
# persona toca algo en la página. @st.cache_resource guarda el modelo en
# memoria la primera vez, para no abrir el archivo en cada clic.
@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")


# =====================================================================
# 4. LEER EL PAQUETE: qué guardó el cuaderno 12 en modelo.joblib
# =====================================================================
# El paquete es un diccionario: un conjunto de datos con nombre.
# .get(nombre, valor) usa el valor de la derecha si ese dato no existe.
paquete = cargar_paquete()
modelo = paquete["modelo"]                             # el modelo ya entrenado
TIPO = paquete.get("tipo", "clasificacion")            # clasificación, regresión o agrupamiento
COLUMNAS = paquete["columnas"]                         # las columnas que vio el modelo, en su orden
PISTAS = paquete.get("pistas", COLUMNAS)               # las columnas del CSV original
CAMPOS = paquete.get("campos", {})                     # cómo es cada pista: número (con su rango) u opciones

st.title(TITULO)                                       # título grande de la página
st.write(DESCRIPCION)                                  # texto debajo del título


# =====================================================================
# 5. EL FORMULARIO: un campo por cada pista
# =====================================================================
# st.form agrupa los campos: el modelo calcula solo al pulsar «Calcular»,
# no cada vez que se escribe un número.
with st.form("caso"):
    valores = {}                                       # aquí se guarda lo que escribe la persona
    for pista in PISTAS:                               # se repite una vez por cada pista
        campo = CAMPOS.get(pista, {"tipo": "numero"})
        texto = ETIQUETAS.get(pista, pista.replace("_", " ").capitalize())   # la pregunta del bloque TEXTOS

        if campo["tipo"] == "opciones":
            # Pista de texto o de sí/no: una lista para elegir entre los valores
            # que el modelo vio al entrenar. format_func muestra la palabra de
            # OPCIONES (por ejemplo «Sí») en lugar del valor guardado (1).
            valores[pista] = st.selectbox(texto, campo["opciones"],
                                          format_func=lambda v, p=pista: str(OPCIONES.get(p, {}).get(v, v)))
        elif campo.get("entero", True):
            # Número entero: solo acepta valores entre el mínimo y el máximo
            # que el modelo vio al entrenar. Fuera de ese rango, el modelo inventa.
            valores[pista] = st.number_input(texto, min_value=int(campo.get("min", 0)),
                                             max_value=int(campo.get("max", 10**9)),
                                             value=int(campo.get("valor", campo.get("min", 0))), step=1)
        else:
            # Número con decimales: la misma regla del rango.
            valores[pista] = st.number_input(texto, min_value=float(campo["min"]),
                                             max_value=float(campo["max"]), value=float(campo["valor"]))

    enviar = st.form_submit_button("Calcular")         # True solo en el momento en que se pulsa


# =====================================================================
# 6. LA PREDICCIÓN: solo cuando se pulsa «Calcular»
# =====================================================================
if enviar:
    # Se arma una tabla de una fila con los datos del caso y se deja igual
    # a la que vio el modelo en Colab: el texto se vuelve columnas de 0 y 1,
    # y las columnas quedan con los mismos nombres y en el mismo orden.
    caso = pd.get_dummies(pd.DataFrame([valores]), dtype=int)
    caso = caso.reindex(columns=COLUMNAS, fill_value=0)

    if TIPO == "clasificacion":
        UMBRAL = paquete["umbral"]                             # el umbral elegido en F5
        p = float(modelo.predict_proba(caso)[0, 1])            # probabilidad del valor que se quiere detectar
        st.metric(RESULTADO, f"{p:.0%}")                       # se muestra como porcentaje
        if p > UMBRAL:                                         # se compara con el umbral
            st.warning(f"{SI_SUPERA} (supera el umbral de {UMBRAL:.0%}).")
        else:
            st.success(f"{NO_SUPERA} (no supera el umbral de {UMBRAL:.0%}).")
    elif TIPO == "regresion":
        valor = float(modelo.predict(caso)[0])                 # un número: predict, sin umbral
        st.metric(RESULTADO, f"{valor:,.2f}")
    else:
        grupo = int(modelo.predict(caso)[0])                   # el grupo más cercano
        st.metric(RESULTADO, GRUPOS.get(grupo, f"Grupo {grupo}"))

    st.caption(AVISO)                                          # nota final, en letra pequeña
