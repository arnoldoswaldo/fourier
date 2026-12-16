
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
from projecto_fourier.filtros.frequency import (
    pasa_bajas,
    pasa_altas,
    notch,
    calcular_fft,
    crear_mascara_notch,
    reconstruir_imagen,
)

def notch_multiple(imagen_gris, pares, orden=2):
    """pares: lista de tuplas (freq_u, freq_v, radio)"""
    fshift, _ = calcular_fft(imagen_gris)
    mascara = np.ones(imagen_gris.shape, dtype=np.float64)
    for freq_u, freq_v, radio in pares:
        mascara *= crear_mascara_notch(
            imagen_gris.shape, freq_u=freq_u, freq_v=freq_v, radio_notch=radio, orden=orden
        )
    # Proteger la componente DC (brillo promedio)
    mascara[imagen_gris.shape[0] // 2, imagen_gris.shape[1] // 2] = 1.0
    return reconstruir_imagen(fshift * mascara)

# 1. Duck — queda 100% limpia
mostrar_filtro(
    "images/galeria/duck.jpg",
    notch_multiple,
    pares=[(16, 0, 4), (5, 5, 2.5)],
)

# 2. Period input (trama diagonal) — queda muy limpia
mostrar_filtro(
    "images/galeria/period_input.jpg",
    notch_multiple,
    pares=[(142, 67, 30), (144, -66, 30), (1, -133, 25), (286, 2, 25)],
)

# 3. Original_Image (Apollo 17 con malla en anillo)
mostrar_filtro(
    "images/galeria/Original_Image.png",
    notch_multiple,
    pares=[
        (230, 0, 40), (0, 230, 40), (163, 162, 40), (163, -162, 40),
        (95, 0, 20), (0, 61, 20), (68, 67, 20), (68, -67, 20),
    ],
)

# 4. Camarógrafo (ruido_periodico.jpg): pico principal en (7, 3)-(7, 4) con fuga
#    espectral vertical (dy = 2..5) + armónicos por saturación en 0/255
mostrar_filtro(
    "images/explicacion/ruido_periodico.jpg",
    notch_multiple,
    pares=[
        (7, 2, 1.5), (7, 3, 1.5), (7, 4, 1.5), (7, 5, 1.5),
        (13, 6, 2), (14, 7, 2), (21, 10, 2.5), (27, 14, 2), (28, 14, 2),
    ],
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
