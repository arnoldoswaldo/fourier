# Proyecto Fourier

Aplicación interactiva para estudiar el filtrado de imágenes en el dominio de la frecuencia mediante la DFT 2D.

## Requisitos

- Python 3.14 o superior, según `pyproject.toml`.
- `uv`.

## Preparar el entorno

Desde la carpeta raíz del proyecto:

```bash
uv sync --locked
```

## Ejecutar la aplicación

```bash
uv run streamlit run src/projecto_fourier/app.py
```

Streamlit mostrará la aplicación principal y las páginas disponibles:

- **Filtrado de imágenes:** carga una fotografía y aplica filtros pasa bajas, pasa altas o notch.
- **Explicación:** presenta los fundamentos y ejemplos visuales de Fourier 2D.
- **Galería:** muestra ejemplos de filtrado.
- **Comparación 1D y 2D:** compara la eliminación de una interferencia periódica en una señal 1D con el procedimiento aplicado a imágenes 2D.

## Criterios experimentales

- El filtrado de la aplicación principal se aplica al canal de luminancia Y del espacio YCrCb. Las componentes cromáticas se conservan.
- Para pasa bajas y pasa altas se pueden comparar máscaras ideales, Butterworth y gaussianas.
- Para notch se agrega una interferencia sinusoidal conocida a la luminancia original. MSE y PSNR se calculan entre la luminancia limpia de referencia y la luminancia recuperada.
- No se presentan MSE y PSNR como medidas de calidad para pasa bajas o pasa altas, porque estos filtros modifican intencionalmente el contenido de la imagen.
- En la comparación de señales 1D se reportan MSE y SNR frente a la señal limpia conocida. PSNR se reserva para imágenes.

## Estructura

```text
src/projecto_fourier/
├── app.py
├── filtros/
│   └── frequency.py
├── pages/
│   ├── explicacion.py
│   ├── galeria.py
│   └── comparacion_1d.py
└── images/
```
