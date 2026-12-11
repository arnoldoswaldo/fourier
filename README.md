# 🌊 Laboratorio Experimental de Procesamiento de Imágenes en el Dominio de la Frecuencia (Fourier 2D)

Aplicación interactiva desarrollada en **Python** y **Streamlit** diseñada como una herramienta experimental y didáctica para comprender el funcionamiento de la **Transformada Rápida de Fourier (FFT 2D)** aplicada al procesamiento digital de imágenes y señales.

Más allá de aplicar filtros de forma aislada, este laboratorio permite **visualizar, comparar y evaluar cuantitativamente** cómo actúan distintos filtros en el espectro de frecuencias y cuál es su impacto real en el dominio espacial.

---

## ✨ Características Principales

* **🔍 Exploración Espectral y Espacial Simultánea:**
  * Visualización en tiempo real de la **imagen original**, la **imagen filtrada** y el **mapa de diferencia absoluta** ($|I_{\text{orig}} - I_{\text{filt}}|$).
  * Representación logarítmica del **espectro de magnitud antes y después** del filtrado junto con la **máscara $H(u,v)$** aplicada.
  * **Explicaciones didácticas automáticas** que interpretan el efecto físico y matemático según los parámetros elegidos.
* **⚖️ Comparativa Directa de Modelos (Ideal vs. Butterworth vs. Gaussiano):**
  * Evaluación lado a lado bajo el mismo radio de corte ($D_0$) y orden ($n$) para observar fenómenos como el **efecto de anillo (*ringing*)** del filtro Ideal frente a la transición controlada de Butterworth y la suavidad sin artefactos del filtro Gaussiano.
* **🎯 Experimento Controlado con Filtro Notch (Ruido Periódico):**
  * Inyección paramétrica de interferencia sinusoidal 2D (frecuencia horizontal $u_0$, vertical $v_0$ y amplitud).
  * Identificación visual de los picos espectrales conjugados y supresión selectiva mediante máscara **Notch Butterworth**.
  * Evaluación objetiva contra la imagen limpia de referencia mediante **MSE**, **PSNR (dB)** y **SSIM**.
* **📊 Comparación entre Dominio 1D y 2D:**
  * Contraste entre el análisis espectral de señales unidimensionales (con cálculo de **SNR**) e imágenes bidimensionales.
* **🖼️ Catálogo de Casos de Estudio + Carga Propia:**
  * Incluye imágenes seleccionadas estratégicamente para estudiar distintas propiedades frecuenciales (arquitectura/bordes, naturaleza/texturas, rostros e imágenes sintéticas de alto contraste), además de soporte para subir imágenes propias.

---

## 🗂️ Estructura del Proyecto

```text
fourier/
├── pyproject.toml                  # Configuración del proyecto y dependencias (uv)
├── uv.lock                         # Archivo de bloqueo de versiones
├── README.md                       # Documentación del proyecto
└── src/
    └── projecto_fourier/
        ├── app.py                  # Aplicación principal y pestañas experimentales
        ├── filtros/
        │   └── frequency.py        # Motor matemático: FFT, máscaras, ruido, métricas
        ├── pages/
        │   ├── comparacion_1d.py   # Análisis comparativo entre señales 1D e imágenes 2D
        │   ├── explicacion.py      # Fundamentos teóricos y visuales
        │   └── galeria.py          # Galería interactiva de pruebas
        └── images/
            ├── explicacion/        # Recursos gráficos de apoyo teórico
            └── galeria/            # Banco de imágenes de prueba (urbana, naturaleza, sintética)
```

---

## 🚀 Instalación y Ejecución

Este proyecto utiliza **[uv](https://docs.astral.sh/uv/)** para una gestión rápida y reproducible de entornos y dependencias en Python.

### 1. Clonar el repositorio
```bash
git clone https://github.com/arnoldoswaldo/fourier.git  
cd fourier
```

### 2. Instalar dependencias
```bash
uv sync
```
*(Opcional) Si deseas instalar el paquete local en modo editable:*
```bash
uv pip install -e .
```

### 3. Ejecutar la aplicación
```bash
uv run streamlit run src/projecto_fourier/app.py
```
La aplicación se abrirá automáticamente en tu navegador en `http://localhost:8501`.

---

## 🧪 Guía de Experimentos Incluidos

| Experimento | Caso de Estudio Recomendado | Objetivo Didáctico | Evaluación Aplicada |
| :--- | :--- | :--- | :--- |
| **Pasa Bajas** | Fotografía urbana / Rostro | Observar el suavizado y la atenuación de detalles finos y texturas. | Análisis visual, máscara y espectro resultante. |
| **Pasa Altas** | Arquitectura / Naturaleza | Resaltar bordes, contornos y variaciones rápidas de intensidad. | Análisis visual de bordes y mapa de diferencia. |
| **Ideal vs. Butterworth vs. Gaussiano** | Imagen sintética o arquitectura | Comparar la transición abrupta (*ringing*) frente a atenuaciones suaves. | Comparación simultánea de máscaras y reconstrucciones. |
| **Filtro Notch** | Imagen limpia + ruido sinusoidal | Localizar picos periódicos en el espectro y eliminarlos sin degradar la imagen. | Métricas con referencia: **MSE**, **PSNR** y **SSIM**. |
| **Comparación 1D vs. 2D** | Señal sintética e imagen | Comprender la extensión de la Transformada de Fourier de 1D a 2D. | Espectros comparados y relación **SNR**. |

---

## 🛠️ Tecnologías Utilizadas

* **Python 3.12+**
* **Streamlit** — Interfaz web interactiva.
* **NumPy & SciPy** — Cálculo matricial y Transformada Rápida de Fourier (FFT/IFFT).
* **Pillow (PIL) / OpenCV** — Carga y preprocesamiento de imágenes.
* **scikit-image** — Métricas de calidad de imagen (`MSE`, `PSNR`, `SSIM`).
* **Pandas** — Tabulación de resultados experimentales.

---

## 📄 Licencia

Este proyecto fue desarrollado con fines académicos y educativos. Puedes utilizarlo, modificarlo y distribuirlo citando la fuente original.
