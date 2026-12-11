import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Comparación 1D y 2D", layout="wide")
st.title("Comparación del filtrado: señales 1D e imágenes 2D")
st.markdown(
    """
    Una señal de voz o audio puede modelarse como una función de una variable,
    mientras que una imagen se representa mediante dos variables espaciales.
    En ambos casos, la transformada de Fourier permite identificar componentes
    frecuenciales y atenuar interferencias conocidas.
    """
)

n = 1024
t = np.arange(n)
frecuencia_ruido = 18
senal_limpia = (
    0.65 * np.sin(2 * np.pi * 4 * t / n)
    + 0.25 * np.sin(2 * np.pi * 9 * t / n)
)
ruido = 0.35 * np.cos(2 * np.pi * frecuencia_ruido * t / n)
senal_ruidosa = senal_limpia + ruido

radio = st.slider("Ancho de rechazo (bins)", 1, 15, 3)
frecuencia = st.slider("Frecuencia interferente (bin)", 5, 100, frecuencia_ruido)

# Reconstruir la señal ruidosa para que la frecuencia elegida por el usuario
# coincida con la posición de los picos eliminados.
ruido = 0.35 * np.cos(2 * np.pi * frecuencia * t / n)
senal_ruidosa = senal_limpia + ruido

F = np.fft.fftshift(np.fft.fft(senal_ruidosa))
frecuencias = np.fft.fftshift(np.fft.fftfreq(n)) * n
mascara = np.ones(n)
mascara[np.abs(frecuencias - frecuencia) <= radio] = 0
mascara[np.abs(frecuencias + frecuencia) <= radio] = 0
F_filtrada = F * mascara
senal_filtrada = np.real(np.fft.ifft(np.fft.ifftshift(F_filtrada)))

mse_entrada = float(np.mean((senal_limpia - senal_ruidosa) ** 2))
mse_salida = float(np.mean((senal_limpia - senal_filtrada) ** 2))
potencia = np.mean(senal_limpia ** 2)
snr_entrada = 10 * np.log10(potencia / max(mse_entrada, 1e-15))
snr_salida = 10 * np.log10(potencia / max(mse_salida, 1e-15))

fig, axes = plt.subplots(3, 1, figsize=(11, 8))
axes[0].plot(t, senal_limpia)
axes[0].set_title("Señal 1D limpia (referencia)")
axes[1].plot(t, senal_ruidosa)
axes[1].set_title("Señal contaminada con interferencia periódica")
axes[2].plot(t, senal_filtrada)
axes[2].set_title("Señal después del filtro notch")
for ax in axes:
    ax.set_xlabel("Muestra")
    ax.grid(True, alpha=0.25)
st.pyplot(fig)
plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(frecuencias, np.log1p(np.abs(F)), label="Espectro de entrada")
ax.plot(frecuencias, np.log1p(np.abs(F_filtrada)), label="Espectro filtrado")
ax.set_xlim(-100, 100)
ax.set_xlabel("Frecuencia (bins)")
ax.set_ylabel("Magnitud logarítmica")
ax.legend()
ax.grid(True, alpha=0.25)
st.pyplot(fig)
plt.close(fig)

c1, c2 = st.columns(2)
c1.metric("MSE de la señal contaminada", f"{mse_entrada:.6f}")
c2.metric("MSE después del notch", f"{mse_salida:.6f}")
c1.metric("SNR antes del filtrado", f"{snr_entrada:.2f} dB")
c2.metric("SNR después del filtrado", f"{snr_salida:.2f} dB")

st.subheader("¿Qué se compara con una imagen 2D?")
st.table(
    {
        "Señal 1D (audio)": [
            "Una variable: tiempo o índice de muestra",
            "FFT de una dimensión",
            "Picos en frecuencias positivas y negativas",
            "Filtro notch sobre bins frecuenciales",
        ],
        "Imagen 2D": [
            "Dos variables: coordenadas x e y",
            "FFT bidimensional",
            "Pares de componentes frecuenciales en el plano",
            "Máscara notch sobre regiones del espectro 2D",
        ],
    }
)
st.caption(
    "En ambos experimentos se conoce la señal o imagen limpia y se agrega "
    "una interferencia periódica controlada. Para la señal 1D se reportan "
    "MSE y SNR; PSNR se reserva para las imágenes."
)
