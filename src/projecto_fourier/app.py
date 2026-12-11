import os
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from filtros.frequency import (
    agregar_ruido_periodico,
    calcular_fft,
    calcular_metricas_referencia,
    crear_mascara,
    crear_mascara_notch,
    generar_explicacion_automatica,
    reconstruir_imagen,
)

st.set_page_config(page_title="Laboratorio de Fourier 2D", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "images"

# Catálogo de imágenes organizadas por propósito experimental
CATALOGO_IMAGENES = {
    "1. Arquitectura / Urbana (Bordes y detalles)": IMG_DIR / "galeria" / "arquitectura.jpeg",
    "2. Ciudad (Alternativa urbana)": IMG_DIR / "galeria" / "ciudad.jpeg",
    "3. Naturaleza (Texturas y hojas)": IMG_DIR / "galeria" / "naturaleza.jpeg",
    "4. Flores (Texturas orgánicas)": IMG_DIR / "explicacion" / "flores.jpg",
    "5. Rostro / Escultura (Suavizado de rasgos)": IMG_DIR / "explicacion" / "india_catalina.jpeg",
    "6. Sintética Alto Contraste (Patrones matemáticos)": IMG_DIR / "galeria" / "sinteica_altocontraste.png",
}


def normalizar_visualizacion(matriz: np.ndarray) -> np.ndarray:
    """Normaliza matrices (espectros o diferencias) a uint8 [0, 255] para Streamlit."""
    m_min, m_max = matriz.min(), matriz.max()
    if m_max - m_min < 1e-8:
        return np.zeros_like(matriz, dtype=np.uint8)
    norm = (matriz - m_min) / (m_max - m_min) * 255.0
    return norm.astype(np.uint8)


def cargar_imagen_gris(opcion: str, archivo_subido) -> np.ndarray:
    if archivo_subido is not None:
        img = Image.open(archivo_subido).convert("L")
        return np.array(img)

    ruta = CATALOGO_IMAGENES.get(opcion)
    if ruta and ruta.exists():
        img = Image.open(ruta).convert("L")
        # Redimensionar si es muy grande para mantener fluidez interactiva
        img.thumbnail((600, 600))
        return np.array(img)

    # Respaldo sintético si alguna ruta aún no se ha copiado
    x = np.linspace(-1, 1, 400)
    X, Y = np.meshgrid(x, x)
    tablero = ((np.sin(10 * np.pi * X) > 0) ^ (np.sin(10 * np.pi * Y) > 0)).astype(np.uint8) * 255
    return tablero


# --- BARRA LATERAL: SELECCIÓN DE IMAGEN ---
st.sidebar.title("Laboratorio de Fourier 2D")
st.sidebar.markdown("### 1. Selección de Imagen de Prueba")

fuente = st.sidebar.radio("Fuente de imagen:", ["Catálogo experimental", "Subir imagen propia"])
archivo_subido = None
opcion_catalogo = None

if fuente == "Catálogo experimental":
    opcion_catalogo = st.sidebar.selectbox("Selecciona el caso de estudio:", list(CATALOGO_IMAGENES.keys()))
else:
    archivo_subido = st.sidebar.file_uploader("Sube una imagen (JPG/PNG):", type=["jpg", "jpeg", "png"])

img_original = cargar_imagen_gris(opcion_catalogo, archivo_subido)

st.title("Demostración Experimental: Procesamiento en el Dominio de la Frecuencia")
st.markdown(
    "Explora cómo la **Transformada de Fourier 2D** descompone una imagen en frecuencias espaciales: "
    "el **centro del espectro** concentra las variaciones suaves (bajas frecuencias), mientras que las "
    "**zonas periféricas** representan bordes, ruido y detalles finos (altas frecuencias)."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Pasa Bajas y Pasa Altas",
    "2. Ideal vs. Butterworth vs. Gaussiano",
    "3. Experimento Notch (Ruido Periódico)",
    "4. Guía de Exposición y Conclusiones",
])

# ==============================================================================
# PESTAÑA 1: EXPLORADOR ESPECTRAL Y FILTRADO BÁSICO
# ==============================================================================
with tab1:
    col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns(4)
    with col_ctrl1:
        modo = st.selectbox("Comportamiento del filtro:", ["Pasa Bajas", "Pasa Altas"])
    with col_ctrl2:
        modelo = st.selectbox("Modelo matemático:", ["Gaussiano", "Butterworth", "Ideal"])
    with col_ctrl3:
        max_radio = min(img_original.shape) // 2
        d0 = st.slider("Radio de corte (D₀):", min_value=2, max_value=max_radio, value=min(35, max_radio))
    with col_ctrl4:
        orden = st.slider("Orden Butterworth (n):", min_value=1, max_value=10, value=2, disabled=(modelo != "Butterworth"))

    fshift, espectro_orig = calcular_fft(img_original)
    mascara = crear_mascara(img_original.shape, modelo, modo, d0, orden)
    fshift_filtrado = fshift * mascara
    espectro_filt = np.log1p(np.abs(fshift_filtrado))
    img_filtrada = reconstruir_imagen(fshift_filtrado)
    diferencia = np.abs(img_original.astype(np.float64) - img_filtrada.astype(np.float64))

    st.subheader("Comparación en el Dominio Espacial")
    c1, c2, c3 = st.columns(3)
    c1.image(img_original, caption="Imagen Original", use_container_width=True)
    c2.image(img_filtrada, caption=f"Resultado ({modelo} - {modo})", use_container_width=True)
    c3.image(normalizar_visualizacion(diferencia), caption="Diferencia Visual |Original - Filtrada|", use_container_width=True)

    st.subheader("Representación en el Dominio de la Frecuencia")
    f1, f2, f3 = st.columns(3)
    f1.image(normalizar_visualizacion(espectro_orig), caption="Espectro Original (Centro = Bajas Frecuencias)", use_container_width=True)
    f2.image((mascara * 255).astype(np.uint8), caption=f"Máscara H(u,v) - Blanco: pasa, Negro: atenúa", use_container_width=True)
    f3.image(normalizar_visualizacion(espectro_filt), caption="Espectro Resultante tras aplicar H(u,v)", use_container_width=True)

    st.info(generar_explicacion_automatica(modelo, modo, d0, orden))

# ==============================================================================
# PESTAÑA 2: COMPARACIÓN DE LOS TRES MODELOS DE FILTROS
# ==============================================================================
with tab2:
    st.markdown(
        "Compara bajo **exactamente las mismas condiciones** (misma imagen y mismo radio de corte $D_0$) "
        "cómo afecta la forma de transición de cada filtro a la reconstrucción espacial."
    )
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        modo_comp = st.radio("Tipo de paso:", ["Pasa Bajas", "Pasa Altas"], horizontal=True)
    with cc2:
        d0_comp = st.slider("Radio de corte compartido (D₀):", 2, min(img_original.shape) // 2, 30)
    with cc3:
        n_comp = st.slider("Orden Butterworth fijo (n):", 1, 10, 2)

    fshift, _ = calcular_fft(img_original)
    modelos = ["Ideal", "Butterworth", "Gaussiano"]
    cols_modelos = st.columns(3)

    for idx, mod_nombre in enumerate(modelos):
        H = crear_mascara(img_original.shape, mod_nombre, modo_comp, d0_comp, n_comp)
        rec = reconstruir_imagen(fshift * H)
        with cols_modelos[idx]:
            st.markdown(f"#### {mod_nombre}")
            st.image(rec, caption=f"Reconstrucción {mod_nombre} (D₀={d0_comp})", use_container_width=True)
            st.image((H * 255).astype(np.uint8), caption=f"Máscara {mod_nombre}", use_container_width=True)

    st.success(
        "**Análisis comparativo:** El filtro **Ideal** presenta anillos concéntricos (*ringing*) alrededor de los bordes "
        "debido a su corte abrupto. **Butterworth** suaviza esa transición controlando la pendiente con el orden $n$. "
        "El filtro **Gaussiano** produce el resultado más natural y libre de artefactos."
    )

# ==============================================================================
# PESTAÑA 3: EXPERIMENTO NOTCH CON RUIDO PERIÓDICO CONTROLADO
# ==============================================================================
with tab3:
    st.markdown(
        "Este experimento parte de la **imagen limpia como referencia**, le añade una interferencia sinusoidal "
        "artificial y utiliza un **filtro Notch** para suprimir los picos de frecuencia correspondientes."
    )

    nc1, nc2, nc3, nc4 = st.columns(4)
    with nc1:
        freq_u = st.slider("Frecuencia horizontal (u₀):", -80, 80, 30)
    with nc2:
        freq_v = st.slider("Frecuencia vertical (v₀):", -80, 80, 25)
    with nc3:
        amplitud = st.slider("Amplitud del ruido:", 10, 120, 50)
    with nc4:
        radio_notch = st.slider("Radio de rechazo Notch:", 2, 20, 6)

    # 1. Contaminar imagen limpia
    img_ruidosa = agregar_ruido_periodico(img_original, freq_u, freq_v, amplitud)
    fshift_ruido, espectro_ruido = calcular_fft(img_ruidosa)

    # 2. Aplicar máscara Notch
    mascara_notch = crear_mascara_notch(img_original.shape, freq_u, freq_v, radio_notch)
    fshift_limpio = fshift_ruido * mascara_notch
    espectro_limpio = np.log1p(np.abs(fshift_limpio))
    img_restaurada = reconstruir_imagen(fshift_limpio)

    # Visualización espacial
    r1, r2, r3 = st.columns(3)
    r1.image(img_original, caption="1. Imagen Limpia (Referencia)", use_container_width=True)
    r2.image(img_ruidosa, caption="2. Imagen + Ruido Periódico", use_container_width=True)
    r3.image(img_restaurada, caption="3. Imagen Restaurada (Filtro Notch)", use_container_width=True)

    # Visualización espectral
    e1, e2, e3 = st.columns(3)
    e1.image(normalizar_visualizacion(espectro_ruido), caption="Espectro con Picos de Interferencia", use_container_width=True)
    e2.image((mascara_notch * 255).astype(np.uint8), caption="Máscara Notch (Puntos negros bloquean picos)", use_container_width=True)
    e3.image(normalizar_visualizacion(espectro_limpio), caption="Espectro Filtrado (Picos atenuados)", use_container_width=True)

    # Evaluación cuantitativa válida (contra referencia limpia)
    met_ruido = calcular_metricas_referencia(img_original, img_ruidosa)
    met_restaurada = calcular_metricas_referencia(img_original, img_restaurada)

    st.subheader("Evaluación Cuantitativa respecto a la Imagen Limpia Original")
    df_metricas = pd.DataFrame(
        {
            "Métrica": ["MSE (Menor es mejor)", "PSNR en dB (Mayor es mejor)", "SSIM (1.0 es idéntica)"],
            "Imagen Contaminada con Ruido": [
                round(met_ruido["MSE"], 2),
                round(met_ruido["PSNR"], 2),
                round(met_ruido["SSIM"], 4),
            ],
            "Imagen Restaurada con Notch": [
                round(met_restaurada["MSE"], 2),
                round(met_restaurada["PSNR"], 2),
                round(met_restaurada["SSIM"], 4),
            ],
        }
    )
    st.table(df_metricas)

# ==============================================================================
# PESTAÑA 4: GUÍA PARA LA EXPOSICIÓN
# ==============================================================================
with tab4:
    st.subheader("Guía de Selección de Filtros en Fourier 2D")
    st.markdown(
        """
        | Objetivo del Procesamiento | Filtro Recomendado | Justificación Física / Matemática |
        | :--- | :--- | :--- |
        | **Suavizado y reducción de ruido aleatorio** | **Pasa Bajas Gaussiano** | Atenúa altas frecuencias sin introducir oscilaciones (*ringing*) en los bordes. |
        | **Detección y realce de bordes/estructuras** | **Pasa Altas Butterworth** | Permite controlar la pendiente de corte mediante el orden $n$ para resaltar contornos sin amplificar ruido extremo. |
        | **Eliminación de interferencia periódica** | **Filtro Notch** | Actúa selectivamente sobre los picos puntuales $(u_0, v_0)$ y $(-u_0, -v_0)$ sin destruir el resto del espectro. |
        | **Análisis teórico de corte abrupto** | **Filtro Ideal** | Útil para demostrar el fenómeno de Gibbs / *ringing* al truncar frecuencias abruptamente. |
        """
    )