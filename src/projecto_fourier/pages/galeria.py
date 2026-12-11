
import streamlit as st
from pathlib import Path
import numpy as np
from PIL import Image

# Directorio raíz del paquete: src/projecto_fourier/
BASE_DIR = Path(__file__).resolve().parents[1]

from projecto_fourier.filtros.frequency import (
    pasa_bajas,
    pasa_altas,
    notch
)


def mostrar_filtro(ruta, filtro, titulo=None, descripcion=None, **parametros):

    # Cargar imagen
    original = np.array(
        Image.open(BASE_DIR / ruta).convert("L")
    )

    # Aplicar la función que recibimos
    resultado = filtro(original, **parametros)

    # Por si la función devuelve (imagen, espectro)
    if isinstance(resultado, tuple):
        resultado = resultado[0]

    # Mostrar resultados
    if titulo:
        st.subheader(titulo)

    if descripcion:
        st.markdown(descripcion)

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            original,
            caption="Imagen Original",
            width="stretch"
        )

    with col2:
        st.image(
            resultado,
            caption=filtro.__name__.replace("_"," ").title(),
            width="stretch",
            clamp=True
        )

    st.divider()


st.title("Galería de filtros")


mostrar_filtro(
    "images/galeria/nuestro_bogota.jpeg",
    pasa_bajas,
    radio=40
)


mostrar_filtro(
    "images/galeria/pato.jpeg",
    pasa_altas,
    radio=1
)


mostrar_filtro(
    "images/galeria/camino.jpeg",
    pasa_altas,
    radio=150
)


mostrar_filtro(
    "images/galeria/ciudad.jpeg",
    pasa_altas,
    radio=50
)


mostrar_filtro(
    "images/galeria/patos_closeup.jpeg",
    pasa_altas,
    radio=2,
)

mostrar_filtro(
    "images/galeria/lago.jpeg",
    pasa_bajas,
    radio=5,
)

mostrar_filtro(
    "images/galeria/camino_noche.jpeg",
    pasa_altas,
    radio=1,
)

mostrar_filtro(
    "images/galeria/lago2.jpeg",
    pasa_bajas,
    radio=70,
)




# EXPERIMENTO 3
# mostrar_filtro(
#     "images/galeria/camino.jpeg",
#     notch,
#     titulo="Filtro Notch",
#     descripcion="Eliminación de ruido periódico.",
#     radio=12,
#     dx=35,
#     dy=35
# )
