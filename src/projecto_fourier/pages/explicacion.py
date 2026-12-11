import io
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="EXPLICACION",
    layout="centered",
)


# --------------------------------
# FUNCIONES AUXILIARES
# --------------------------------
def calcular_espectro_log(
    gris: np.ndarray,
    centrar: bool = True,
    normalizado: bool = True,
) -> np.ndarray:
    """Calcula la magnitud logarítmica del espectro, centrado opcionalmente."""
    f = np.fft.fft2(gris)
    if centrar:
        f = np.fft.fftshift(f)
    magnitud = np.abs(f)
    if normalizado:
        return np.log1p(magnitud)
    return magnitud


def fig_to_png_buffer(espectro: np.ndarray, figsize: tuple[int, int] = (5, 5), dpi: int = 200) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=figsize, facecolor="black")
    ax.set_facecolor("black")
    ax.imshow(espectro, cmap="gray", interpolation="nearest")
    ax.set_axis_off()
    ax.margins(0)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        bbox_inches="tight",
        pad_inches=0,
        facecolor="black",
        edgecolor="black",
        dpi=dpi,
    )
    buf.seek(0)
    plt.close(fig)
    return buf


def render_fourier_section(titulo_seccion: str, gris: np.ndarray, explicacion: str) -> None:
    st.markdown(f"### {titulo_seccion}")
    espectro = calcular_espectro_log(gris, centrar=True)

    col1, col2 = st.columns(2, gap="small")

    with col1:
        st.markdown("#### Imagen original")
        st.image(gris, clamp=True, width="stretch")

    with col2:
        st.markdown("#### Espectro de Fourier")
        buf = fig_to_png_buffer(espectro)
        st.image(buf, width="stretch")

    st.markdown(explicacion)


# --------------------------------
# ENCABEZADO
# --------------------------------
st.title("Transformada de Fourier en imágenes")
st.caption("Procesamiento digital de imágenes · Guía de implementación")
st.divider()

# --------------------------------
# INTRODUCCIÓN
# --------------------------------
st.header("Introducción")

with st.container(border=True):
    st.markdown(
        """
        En este apartado explicaremos el proceso de desarrollo
        del programa, detallando cada uno de los pasos y las
        decisiones que tomamos durante su implementación.

        Nuestro objetivo es que cualquier persona pueda comprender
        su funcionamiento, reproducirlo por cuenta propia y,
        sobre todo, descubrir la belleza de la transformada de
        Fourier y una de sus fascinantes aplicaciones:
        el procesamiento de imágenes.
        """
    )

# --------------------------------
# ACLARACIONES Y RGB VS GRISES
# --------------------------------
st.header("Antes de comenzar")

st.markdown(
    """
    La transformada de Fourier también puede aplicarse al
    procesamiento de imágenes a color mediante sus componentes RGB.
    Sin embargo, en este proyecto nos limitaremos a explorar su
    aplicación en imágenes en escala de grises.
    """
)

st.info(
    """
    **Importante:** Trabajaremos con imágenes en escala de grises,
    donde cada píxel estará representado por un único valor de
    intensidad, comprendido entre 0 (negro) y 255 (blanco).
    """
)

imagen_graves = np.array(Image.open(BASE_DIR / "images/explicacion/graves.jpeg").convert("RGB"))
gris_graves = cv2.cvtColor(imagen_graves, cv2.COLOR_RGB2GRAY)

col1, col2 = st.columns(2, gap="small")

with col1:
    st.markdown("#### **Imagen original**")
    st.image(
        imagen_graves,
        caption="Imagen en formato RGB",
        width="stretch",
    )

with col2:
    st.markdown("#### **Escala de grises**")
    st.image(
        gris_graves,
        caption="Imagen convertida a escala de grises",
        width="stretch",
        clamp=True,
    )

st.divider()

# --------------------------------
# EL ESPECTRO PERDIDO
# --------------------------------
st.header("El espectro perdido")

st.markdown(
    """
    Los formatos de compresión con pérdida sacrifican la exactitud de los
    datos originales al descartar información que el ojo o el oído humano
    difícilmente perciben, lo que inevitablemente introduce microalteraciones,
    pérdida de nitidez y artefactos.
    """
)

# 1. Blanco uniforme generado en código
gris_white = np.full((256, 256), 255, dtype=np.uint8)
explicacion_white = """
Toda la matriz tiene exactamente el mismo valor (`255`) en cada píxel, sin bordes ni
transiciones. Al no haber cambios espaciales, toda la energía se concentra en la
**componente de frecuencia cero (DC)** en el centro mientras el resto del plano permanece oscuro.
"""
render_fourier_section("Blanco generado en Python", gris_white, explicacion_white)

# 2. Compresión JPEG
jpg = np.array(Image.open(BASE_DIR / "images/explicacion/blanco.jpg").convert("RGB"))
gris_jpg = cv2.cvtColor(jpg, cv2.COLOR_RGB2GRAY)
explicacion_jpg = """
Aunque visualmente parezca blanco uniforme, el formato **`.jpg`** aplica
compresión con pérdida mediante la Transformada Coseno Discreta (DCT) en
bloques de 8 x 8 píxeles y descarta o redondea coeficientes. Esas
pequeñas variaciones residuales (oscilaciones, artefactos de bloque y *ringing*
en frecuencias medias/altas) aparecen como energía extra repartida fuera del
punto central en el espectro.
"""
render_fourier_section("Oculto.jpg", gris_jpg, explicacion_jpg)

# 3. Recorte
recorte = np.array(Image.open(BASE_DIR / "images/explicacion/blanco_recorte.jpg").convert("RGB"))
gris_recorte = cv2.cvtColor(recorte, cv2.COLOR_RGB2GRAY)
explicacion_recorte = (
    "Al aplicar la **Transformada de Fourier** en un recorte, los destellos extra "
    "que vemos aparecen por un fenómeno llamado **fuga espectral**: Fourier asume que la imagen "
    "se repite infinitamente, y por eso vemos como si la imagen se repitiera pero con un desplazamiento."
)
render_fourier_section("RecorteOculto.jpg", gris_recorte, explicacion_recorte)

# 4. PNG sin pérdida
png = np.array(Image.open(BASE_DIR / "images/explicacion/blanco.png").convert("RGB"))
gris_png = cv2.cvtColor(png, cv2.COLOR_RGB2GRAY)
explicacion_png = """
A diferencia del JPG, **`.png`** es un formato sin pérdida, por lo que no introduce artefactos de
compresión por bloques.
"""
render_fourier_section("Oculto.png", gris_png, explicacion_png)

st.divider()

# --------------------------------
# ACERCA DEL ESPECTRO 2D
# --------------------------------
st.header("Acerca del Espectro 2D")

espectro_centrado = calcular_espectro_log(gris_graves, centrar=True,normalizado=False)
espectro_centrado_norm = calcular_espectro_log(gris_graves, centrar=True)
espectro_sin_centrar = calcular_espectro_log(gris_graves, centrar=False)

st.markdown(
    """
    Para empezar, notemos que el centro de la imagen representa una componente
    DC, la cual representa un brillo promedio en la imagen.
    """
)

col1, col2 = st.columns([1, 3], gap="small")

with col1:
    st.image(fig_to_png_buffer(espectro_sin_centrar), width="stretch")

with col2:
    st.markdown(
        """
        **Sin centrar (`fft2`):** La frecuencia cero (componente DC) se
        ubica en la esquina superior izquierda `(0, 0)` y las frecuencias
        altas quedan en el centro.
        """
    )

col1, col2 = st.columns([1, 3], gap="small")

with col1:
    st.image(fig_to_png_buffer(espectro_centrado_norm), width="stretch")

with col2:
    st.markdown(
        """
        **Centrado (`fftshift`):** Intercambia los cuadrantes diagonalmente
        para mover la frecuencia promedio DC al centro de la imagen, colocando las
        frecuencias bajas cerca del centro y las altas hacia los bordes.
        """
    )

col1, col2 = st.columns([1, 3], gap="small")

with col1:
    st.image(fig_to_png_buffer(espectro_centrado), width="stretch")

with col2:
    st.markdown(
        """
        Nótese que si no se normaliza el espectro, se observa un punto blanco pequeño centrado, 
        por el hecho de ser el promedio del brillo, pero no se apreciarán las variaciones con 
        respecto a la imagen completa, esto por su tamaño.
        """
    )





# --------------------------------
# FILTROS
# --------------------------------

st.subheader("Filtros")

st.markdown(
    """
    En la aplicación principal se pueden comparar tres diseños de máscaras:
    **ideal**, con una transición abrupta; **Butterworth**, cuya transición
    depende del orden del filtro; y **gaussiano**, con una atenuación suave.
    En las demostraciones siguientes se utiliza el diseño gaussiano para
    mantener una explicación visual sencilla.
    """
)

tab1, tab2, tab3 = st.tabs([
    "Pasa Bajas",
    "Pasa Altas",
    "Notch"
])


# --------------------------------
# FUNCIONES AUXILIARES
# --------------------------------

def cargar_imagen(ruta):

    original = np.array(
        Image.open(ruta).convert("RGB")
    )

    gris = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2GRAY
    )

    return original, gris


def obtener_espectro(imagen):

    f = np.fft.fft2(imagen)
    f = np.fft.fftshift(f)

    return np.log1p(np.abs(f))


def normalizar_espectro(espectro):

    return cv2.normalize(
        espectro,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)


def aplicar_filtro_frecuencia(gris, mascara):

    # Transformada de Fourier
    f = np.fft.fft2(gris)

    # Centrar el espectro
    f_centrada = np.fft.fftshift(f)

    # Aplicar máscara
    g = mascara * f_centrada

    # Transformada inversa
    resultado = np.fft.ifft2(
        np.fft.ifftshift(g)
    )

    resultado = np.real(resultado)

    return resultado, g


def mostrar_par(
    titulo1,
    imagen1,
    titulo2,
    imagen2
):

    col1, col2 = st.columns(2, gap="medium")

    with col1:

        st.markdown(f"**{titulo1}**")

        st.image(
            imagen1,
            width="stretch",
            clamp=True
        )

    with col2:

        st.markdown(f"**{titulo2}**")

        st.image(
            imagen2,
            width="stretch",
            clamp=True
        )


def mostrar_procesamiento(
    original,
    gris,
    espectro_original,
    mascara,
    espectro_filtrado,
    resultado
):

    st.subheader("Orden de procesamiento")

    # FILA 1
    mostrar_par(
        "1. Imagen original",
        original,
        "2. Imagen en escala de grises",
        gris
    )

    # FILA 2
    mostrar_par(
        "3. Espectro original",
        normalizar_espectro(espectro_original),
        "4. Máscara del filtro",
        mascara
    )

    # FILA 3
    mostrar_par(
        "5. Espectro con la máscara",
        normalizar_espectro(espectro_filtrado),
        "6. Resultado final",
        resultado
    )


# ================================================
# FILTRO PASA BAJAS
# ================================================

with tab1:

    # IMAGEN DE ENTRADA
    RUTA_IMAGEN_BAJAS = BASE_DIR / "images/explicacion/flores.jpg"

    st.subheader("Fundamentos teóricos")

    st.markdown(
        """
        El filtro **pasa bajas** permite el paso de las frecuencias
        bajas y atenúa las frecuencias altas.

        Las frecuencias bajas representan cambios suaves de intensidad
        en la imagen, mientras que las altas contienen información
        relacionada con los detalles, bordes y transiciones bruscas.

        Al reducir las frecuencias altas conseguimos suavizar la imagen,
        eliminando pequeños detalles y parte del ruido, aunque también
        podemos perder nitidez.

        Para implementarlo utilizaremos una máscara gaussiana, cuya
        atenuación aumenta progresivamente a medida que nos alejamos
        del centro del espectro.
        """
    )

    st.markdown("**Casos de uso**")

    st.markdown(
        """
        - Reducción de ruido de alta frecuencia.
        - Suavizado de imágenes antes de detectar objetos.
        - Eliminación de pequeños detalles y texturas.
        - Preparación de imágenes para visión artificial.
        """
    )

    radio = st.slider(
        "Radio de corte",
        5, 150, 40,
        key="radio_bajas"
    )

    original, gris = cargar_imagen(
        RUTA_IMAGEN_BAJAS
    )

    filas, columnas = gris.shape

    y, x = np.ogrid[:filas, :columnas]

    centro_y = filas // 2
    centro_x = columnas // 2

    distancia = np.sqrt(
        (y - centro_y)**2 +
        (x - centro_x)**2
    )

    # Máscara gaussiana pasa bajas
    mascara = np.exp(
        -(distancia**2) / (2 * radio**2)
    )

    resultado, g = aplicar_filtro_frecuencia(
        gris,
        mascara
    )

    resultado = np.clip(
        resultado,
        0,
        255
    ).astype(np.uint8)

    mostrar_procesamiento(
        original,
        gris,
        obtener_espectro(gris),
        (mascara * 255).astype(np.uint8),
        np.log1p(np.abs(g)),
        resultado
    )


# ================================================
# FILTRO PASA ALTAS
# ================================================

with tab2:

    # IMAGEN DE ENTRADA
    RUTA_IMAGEN_ALTAS = BASE_DIR / "images/explicacion/india_catalina.jpeg"

    st.subheader("Fundamentos teóricos")

    st.markdown(
        """
        El filtro **pasa altas** realiza el proceso contrario al
        pasa bajas: permite el paso de las frecuencias altas y
        atenúa las frecuencias bajas.

        De esta manera, conserva principalmente las transiciones
        bruscas de intensidad, como los bordes y detalles de una imagen.

        Su aplicación permite resaltar contornos y estructuras,
        aunque también puede amplificar el ruido presente.

        Utilizaremos una máscara gaussiana complementaria a la del
        filtro pasa bajas.
        """
    )

    st.markdown("**Casos de uso**")

    st.markdown(
        """
        - Detección y realce de bordes.
        - Resaltado de detalles y texturas.
        - Análisis de estructuras y contornos.
        - Procesamiento previo a técnicas de segmentación.
        """
    )

    radio = st.slider(
        "Radio de corte",
        0, 150, 40,
        key="radio_altas"
    )

    original, gris = cargar_imagen(
        RUTA_IMAGEN_ALTAS
    )

    filas, columnas = gris.shape

    y, x = np.ogrid[:filas, :columnas]

    centro_y = filas // 2
    centro_x = columnas // 2

    distancia = np.sqrt(
        (y - centro_y)**2 +
        (x - centro_x)**2
    )

    # Máscara pasa altas
    pasa_bajas = np.exp(
        -(distancia**2) / (2 * radio**2)
    )

    mascara = 1 - pasa_bajas

    resultado, g = aplicar_filtro_frecuencia(
        gris,
        mascara
    )

    resultado = cv2.normalize(
        np.abs(resultado),
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    mostrar_procesamiento(
        original,
        gris,
        obtener_espectro(gris),
        (mascara * 255).astype(np.uint8),
        np.log1p(np.abs(g)),
        resultado
    )


# ================================================
# FILTRO NOTCH
# ================================================

with tab3:

    # IMAGEN DE ENTRADA
    RUTA_IMAGEN_NOTCH = BASE_DIR / "images/explicacion/ruido_periodico.jpg"

    st.subheader("Fundamentos teóricos")

    st.markdown(
        """
        El filtro **Notch** permite eliminar frecuencias específicas
        del espectro sin modificar necesariamente el resto de ellas.

        A diferencia de los filtros pasa bajas y pasa altas, que actúan
        sobre regiones completas, el Notch trabaja sobre puntos o
        pequeñas regiones determinadas del espectro.

        Es especialmente útil para eliminar ruido periódico, que suele
        aparecer como puntos brillantes alejados del centro.

        Como la transformada de Fourier de una imagen real presenta
        simetría conjugada, debemos eliminar también la frecuencia
        simétrica correspondiente.
        """
    )

    st.markdown("**Casos de uso**")

    st.markdown(
        """
        - Eliminación de interferencias periódicas.
        - Reducción de patrones de líneas repetitivas.
        - Eliminación de ruido producido por interferencias eléctricas.
        - Corrección de patrones periódicos en imágenes escaneadas.
        """
    )

    radio = st.slider(
        "Radio de rechazo",
        0, 40, 12,
        key="radio_notch"
    )

    desplazamiento_x = st.slider(
        "Desplazamiento horizontal",
        0, 100, 35,
        key="notch_x"
    )

    desplazamiento_y = st.slider(
        "Desplazamiento vertical",
        -100, 100, 35,
        key="notch_y"
    )

    original, gris = cargar_imagen(
        RUTA_IMAGEN_NOTCH
    )

    filas, columnas = gris.shape

    y, x = np.ogrid[:filas, :columnas]

    centro_y = filas // 2
    centro_x = columnas // 2

    # Distancia respecto a los dos puntos simétricos
    d1 = np.sqrt(
        (y - (centro_y + desplazamiento_y))**2 +
        (x - (centro_x + desplazamiento_x))**2
    )

    d2 = np.sqrt(
        (y - (centro_y - desplazamiento_y))**2 +
        (x - (centro_x - desplazamiento_x))**2
    )

    # Máscara Notch Reject gaussiana
    notch1 = 1 - np.exp(
        -(d1**2) / (2 * radio**2)
    )

    notch2 = 1 - np.exp(
        -(d2**2) / (2 * radio**2)
    )

    mascara = notch1 * notch2

    resultado, g = aplicar_filtro_frecuencia(
        gris,
        mascara
    )

    resultado = np.clip(
        resultado,
        0,
        255
    ).astype(np.uint8)

    mostrar_procesamiento(
        original,
        gris,
        obtener_espectro(gris),
        (mascara * 255).astype(np.uint8),
        np.log1p(np.abs(g)),
        resultado
    )
