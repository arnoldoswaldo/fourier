import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import structural_similarity as ssim


def calcular_fft(imagen_gris: np.ndarray):
    """Calcula la FFT 2D centrada y su espectro de magnitud en escala logarítmica."""
    f = np.fft.fft2(imagen_gris.astype(np.float64))
    fshift = np.fft.fftshift(f)
    espectro = np.log1p(np.abs(fshift))
    return fshift, espectro


def reconstruir_imagen(fshift_filtrado: np.ndarray) -> np.ndarray:
    """Aplica la IFFT 2D y normaliza el resultado al rango [0, 255]."""
    f_ishift = np.fft.ifftshift(fshift_filtrado)
    img_rec = np.abs(np.fft.ifft2(f_ishift))
    img_rec = np.clip(img_rec, 0, 255)
    return img_rec.astype(np.uint8)


def crear_mascara(shape, tipo_filtro: str, modo: str, d0: float, orden: int = 2) -> np.ndarray:
    """
    Genera la máscara H(u,v) en el dominio de la frecuencia.
    tipo_filtro: 'Ideal', 'Butterworth', 'Gaussiano'
    modo: 'Pasa Bajas', 'Pasa Altas'
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    V, U = np.meshgrid(v, u)
    D = np.sqrt(U**2 + V**2)
    d0 = max(float(d0), 1e-5)

    if tipo_filtro == "Ideal":
        H = (D <= d0).astype(np.float64)
    elif tipo_filtro == "Butterworth":
        H = 1.0 / (1.0 + (D / d0) ** (2 * orden))
    elif tipo_filtro == "Gaussiano":
        H = np.exp(-(D**2) / (2.0 * (d0**2)))
    else:
        H = np.ones_like(D, dtype=np.float64)

    if modo == "Pasa Altas":
        H = 1.0 - H

    return H


def agregar_ruido_periodico(imagen_gris: np.ndarray, freq_u: float, freq_v: float, amplitud: float):
    """
    Agrega interferencia sinusoidal controlada 2D y devuelve la imagen contaminada
    junto con las coordenadas de los picos espectrales esperados.
    """
    rows, cols = imagen_gris.shape
    x = np.arange(cols)
    y = np.arange(rows)
    X, Y = np.meshgrid(x, y)

    # Onda sinusoidal 2D
    ruido = amplitud * np.sin(2 * np.pi * (freq_u * X / cols + freq_v * Y / rows))
    img_ruidosa = np.clip(imagen_gris.astype(np.float64) + ruido, 0, 255).astype(np.uint8)
    return img_ruidosa


def crear_mascara_notch(shape, freq_u: float, freq_v: float, radio_notch: float = 5.0, orden: int = 2) -> np.ndarray:
    """
    Crea un filtro Notch Butterworth rechazo de banda que elimina pares conjugados
    en (+u0, +v0) y (-u0, -v0) respecto al centro del espectro.
    """
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    V, U = np.meshgrid(v, u)

    # En numpy: eje vertical (filas) corresponde a freq_v y eje horizontal (columnas) a freq_u
    D1 = np.sqrt((U - freq_v) ** 2 + (V - freq_u) ** 2)
    D2 = np.sqrt((U + freq_v) ** 2 + (V + freq_u) ** 2)

    d0 = max(float(radio_notch), 1.0)
    H1 = 1.0 / (1.0 + (d0 / np.maximum(D1, 1e-5)) ** (2 * orden))
    H2 = 1.0 / (1.0 + (d0 / np.maximum(D2, 1e-5)) ** (2 * orden))

    return H1 * H2


def calcular_metricas_referencia(img_limpia: np.ndarray, img_evaluada: np.ndarray) -> dict:
    """Calcula MSE, PSNR y SSIM solo cuando existe una imagen limpia de referencia."""
    return {
        "MSE": float(mse(img_limpia, img_evaluada)),
        "PSNR": float(psnr(img_limpia, img_evaluada, data_range=255)),
        "SSIM": float(ssim(img_limpia, img_evaluada, data_range=255)),
    }


def generar_explicacion_automatica(tipo_filtro: str, modo: str, d0: float, orden: int = 2) -> str:
    """Genera una descripción didáctica automática del efecto físico y matemático del filtro."""
    if modo == "Pasa Bajas":
        efecto = (
            "conserva las variaciones lentas de intensidad (centro del espectro) y atenúa los detalles finos "
            "y bordes (frecuencias altas). Como consecuencia, la imagen presenta un efecto de suavizado."
        )
    else:
        efecto = (
            "bloquea las bajas frecuencias (zonas homogéneas) y deja pasar únicamente los cambios bruscos "
            "de intensidad. Como resultado, se resaltan los bordes, contornos y texturas finas."
        )

    if tipo_filtro == "Ideal":
        comportamiento = (
            f"Al usar un corte **Ideal** ($D_0={d0}$), la transición abrupta en la máscara introduce "
            "oscilaciones espaciales conocidas como efecto de anillo (*ringing*)."
        )
    elif tipo_filtro == "Butterworth":
        comportamiento = (
            f"El modelo **Butterworth** ($D_0={d0}$, orden $n={orden}$) ofrece una transición controlada "
            "que equilibra nitidez y reducción de artefactos de anillo."
        )
    else:
        comportamiento = (
            f"La campana **Gaussiana** ($D_0={d0}$) proporciona una atenuación completamente suave y progresiva, "
            "eliminando por completo el efecto *ringing*."
        )

    return f"Se observa que el filtro **{tipo_filtro} {modo}** {efecto} {comportamiento}"

# ==============================================================================
# FUNCIONES DE COMPATIBILIDAD PARA PÁGINAS EXISTENTES (galeria.py, explicacion.py)
# ==============================================================================

def pasa_bajas(imagen_gris: np.ndarray, radio: float = 30.0, tipo: str = "Gaussiano", orden: int = 2) -> np.ndarray:
    """Wrapper compatible con llamadas anteriores de pasa_bajas."""
    fshift, _ = calcular_fft(imagen_gris)
    mascara = crear_mascara(imagen_gris.shape, tipo_filtro=tipo, modo="Pasa Bajas", d0=radio, orden=orden)
    return reconstruir_imagen(fshift * mascara)


def pasa_altas(imagen_gris: np.ndarray, radio: float = 30.0, tipo: str = "Gaussiano", orden: int = 2) -> np.ndarray:
    """Wrapper compatible con llamadas anteriores de pasa_altas."""
    fshift, _ = calcular_fft(imagen_gris)
    mascara = crear_mascara(imagen_gris.shape, tipo_filtro=tipo, modo="Pasa Altas", d0=radio, orden=orden)
    return reconstruir_imagen(fshift * mascara)


def notch(imagen_gris: np.ndarray, freq_u: float = 30.0, freq_v: float = 25.0, radio: float = 6.0, orden: int = 2) -> np.ndarray:
    """Wrapper compatible con llamadas anteriores de notch."""
    fshift, _ = calcular_fft(imagen_gris)
    mascara = crear_mascara_notch(imagen_gris.shape, freq_u=freq_u, freq_v=freq_v, radio_notch=radio, orden=orden)
    return reconstruir_imagen(fshift * mascara)