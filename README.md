# Spur Gear Recognition — Sistema Metrologico Visual para Engranajes Rectos

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green)](https://opencv.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.11%2B-orange)](https://scipy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-passing-brightgreen)]()

> **Pipeline completo de caracterizacion metrologica de engranajes rectos a partir de imagenes 2D.**  
> Calibracion -> Segmentacion -> Conteo redundante (Polar + Hull) -> Validacion cruzada -> Metrologia -> Correccion ISO 54 -> Visualizaciones.

---

## Resumen

| Aspecto | Detalle |
|---------|---------|
| **Problema** | Conteo automático de dientes y metrología de engranajes desde imagen |
| **Enfoque** | Dos métodos independientes + validación cruzada (ΔZ ≤ 1) |
| **Norma** | ISO 54 (módulos estándar, diámetros teóricos) |
| **Salidas** | JSON + 3 visualizaciones PNG (anotada, perfiles, dashboard) |
| **Interfaces** | Python API · CLI · GUI (Tkinter) · Jupyter Notebook |

---

## Arquitectura del Pipeline

```
┌──────────────┐   ┌───────────────┐   ┌──────────────────────┐
│  CALIBRACIÓN │──▶│ SEGMENTACIÓN  │──▶│   CONTEO REDUNDANTE  │
│  (px/mm)     │   │  (contorno)   │   │  Polar  +  Hull      │
└──────────────┘   └───────────────┘   └──────────┬───────────┘
                                                  │
                        ┌─────────────────────────┴─────────────────────────┐
                        ▼                                                   ▼
                 ┌───────────────┐                                 ┌───────────────┐
                 │   METROLOGÍA  │                                 │   ISO 54      │
                 │  (diámetros)  │                                 │  CORRECCIÓN   │
                 └───────┬───────┘                                 └───────┬───────┘
                         │                                             │
                         └─────────────────────┬─────────────────────┘
                                               ▼
                                      ┌──────────────────┐
                                      │  VISUALIZACIÓN   │
                                      │  (3 PNG + JSON)  │
                                      └──────────────────┘
```

---

## Caracteristicas Principales

### Conteo Redundante (Core)
- **Metodo A — Polar Unwrapping**: Desenrollado polar -> perfil radial 1D -> deteccion de picos (SciPy `find_peaks`)
- **Metodo B — Casco Convexo**: Defectos de convexidad (OpenCV) -> valles + maximos radiales
- **Validacion Cruzada**: ΔZ = 0 (valido) | ΔZ = 1 (advertencia, elige mayor confianza) | ΔZ > 1 (inconsistente)

### Metrologia Completa
- Diametro exterior (`da`), primitivo (`d`), raiz (`df`)
- Modulo calculado y modulo ISO asignado
- Paso circular (`p = π·m`)
- Errores porcentuales vs. teoricos ISO

### Norma ISO 54
Modulos estandar: `0.5 | 0.8 | 1.0 | 1.25 | 1.5 | 2.0 | 2.5 | 3.0 | 4.0 | 5.0 | 6.0 mm`

### Visualizaciones (Auto-generadas en `output/`)
| Archivo | Descripción |
|---------|-------------|
| `gear_annotated.png` | Contorno, centroide, numeración dientes (1…Z), círculo de paso, metadata |
| `radial_profile_comparison.png` | Perfil polar (picos) vs. distancias radiales hull (valles) |
| `gear_report.png` | Dashboard: tabla ISO, validación, resumen métricas |

---

## Instalacion Rapida

```bash
# 1. Clonar
git clone https://github.com/<tu-usuario>/GearRecognition.git
cd GearRecognition

# 2. Entorno (recomendado)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 3. Dependencias
pip install -r requirements.txt
```

**requirements.txt**
```txt
opencv-python-headless>=4.8
numpy>=1.26
scipy>=1.11
matplotlib>=3.8
pandas>=2.1
scikit-image>=0.22
pillow>=10.0
```

---

## Interfaces

### 1. Python API (Programática)
```python
from src.pipeline import run_pipeline_from_file, PipelineConfig, CalibrationMode

config = PipelineConfig(
    calibration_mode=CalibrationMode.MANUAL_SCALE,
    calibration_params={"px_per_mm": 10.0},
    output_dir="output"
)

result = run_pipeline_from_file("gear.png", config)

print(f"Z = {result.teeth_count_final}")
print(f"Módulo ISO = {result.module_iso:.3f} mm")
print(f"d = {result.pitch_diameter_mm:.2f} mm")
print(f"da = {result.tip_diameter_mm:.2f} mm")
print(f"df = {result.root_diameter_mm:.2f} mm")

from src.pipeline import print_summary
print_summary(result)          # Consola formateada
result.save_json("result.json") # JSON completo
```

### 2. Engranaje Sintético (Validación sin imágenes reales)
```python
from src.pipeline import run_pipeline_synthetic

result = run_pipeline_synthetic(
    teeth_count=28,
    module_val=4.0,
    img_size=800,
    noise_level=0.02
)
# Genera imagen, ejecuta pipeline, valida contra ground truth
```

### 3. GUI de Escritorio (Tkinter — Tema Linear-inspired Dark)
```bash
python -m src.gui
```
- **Panel izquierdo**: Configuración por pestañas (Carga/Calibración · Segmentación · Conteo · Resultados)
- **Panel derecho**: 4 vistas con scroll (Original · Anotada · Perfil Radial · Reporte)
- **Auto-redraw** al redimensionar ventana
- **DPI-aware** en Windows (nativo, sin borrosidad)

### 4. Jupyter Notebook (Demo Interactivo)
```bash
jupyter notebook notebooks/gear_characterization_demo.ipynb
```
Contenido:
- Generación de engranaje sintético con ground truth
- Ejecución pipeline completo célula a célula
- Análisis detallado: segmentación, conteo polar/hull, validación, metrología, ISO
- Visualización de todas las salidas inline

---

## Estructura del Proyecto

```
GearRecognition/
├── src/
│   ├── calibration/          # calibrator.py (ArUco, objeto conocido, manual)
│   ├── segmentation/         # segmenter.py (preproc, binarización, morfología, contorno)
│   ├── tooth_counting/
│   │   ├── polar_unwrapping.py      # Método A
│   │   ├── convex_hull.py           # Método B
│   │   └── cross_validation.py      # Validación ΔZ
│   ├── metrology/            # geometry.py (diámetros, módulo)
│   ├── iso_correction/       # standardizer.py (ISO 54)
│   ├── visualization/        # plotter.py (3 PNG + dashboard)
│   ├── utils/
│   │   └── gear_generator.py  # Sintético (ground truth)
│   ├── pipeline.py           # Orquestador principal
│   └── gui.py                # Tkinter GUI
├── notebooks/
│   └── gear_characterization_demo.ipynb   # Demo interactivo
├── tests/
│   ├── test_pipeline.py
│   └── test_gear_generator.py
├── data/                     # (gitignored) imágenes de prueba
├── output/                   # (gitignored) resultados generados
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Configuracion Avanzada

### Segmentación
```python
segmentation_params = {
    "blur_kernel": (5, 5),           # Gaussiano
    "binarize_method": "otsu",       # "otsu" | "adaptive"
    "invert": False,                 # Invertir
    "morph_operation": "close",      # "close" | "open" | None
    "morph_kernel": 5                # Tamaño kernel
}
```

### Conteo Polar
```python
polar_params = {
    "num_angles": 3600,              # Resolución angular
    "min_distance": 5,               # Dist. mínima picos
    "prominence_factor": 0.15,       # Prominencia relativa
    "height_factor": 0.1,            # Altura mínima relativa
    "use_image_warp": False          # cv2.warpPolar (más robusto)
}
```

### Conteo Hull
```python
hull_params = {
    "min_depth_ratio": 0.03,         # Prof. mínima / radio
    "max_depth_ratio": 0.5,          # Prof. máxima / radio
    "min_angle_deg": 20.0,           # Ángulo mínimo valle
    "max_angle_deg": 160.0           # Ángulo máximo valle
}
```

---

## Testing

```bash
# Suite completa
python -m pytest tests/ -v

# Test específico
python -m pytest tests/test_pipeline.py::test_pipeline_synthetic -v
```

Tests cubren: pipeline sintético, calibración, segmentación, conteo polar/hull, validación cruzada, metrología, corrección ISO.

---

## Calibracion (px/mm) — Clave para Medidas Correctas

El sistema necesita el factor **px/mm** (píxeles por milímetro) para convertir píxeles → milímetros reales. Tres modos:

### 1. MANUAL_SCALE — Rápido / Conocido
```python
config = PipelineConfig(
    calibration_mode=CalibrationMode.MANUAL_SCALE,
    calibration_params={"px_per_mm": 10.0}
)
```
**Cuándo:** Ya conoces el factor o mides `diámetro_px / diámetro_mm` en la imagen.

### 2. ARUCO — Automático / Preciso (Recomendado producción)
```python
config = PipelineConfig(
    calibration_mode=CalibrationMode.ARUCO,
    calibration_params={"marker_size_mm": 50.0}
)
```
**Requisitos:**
- Imprime marcador ArUco (dict 4×4/5×5, ej. `cv2.aruco.DICT_4X4_50`)
- Mide su **lado real en mm** con calibre
- Colócalo **mismo plano y distancia** que el engranaje
- Visible completo, buena luz, sin recortes

### 3. KNOWN_OBJECT — Objeto de referencia
```python
config = PipelineConfig(
    calibration_mode=CalibrationMode.KNOWN_OBJECT,
    calibration_params={"known_size_mm": 24.26}
)
```
Usa un objeto de tamaño conocido (moneda, regla) visible en la imagen.

---

### Requisitos de Imagen para Buena Calibracion

| Factor | Recomendación |
|--------|---------------|
| **Plano** | Cámara **perpendicular** al engranaje (≤ 5°) |
| **Distancia** | Igual para calibrador + engranaje (ARUCO/KNOWN_OBJECT) |
| **Iluminación** | Uniforme, sin sombras duras ni reflejos especulares |
| **Fondo** | Alto contraste (engranaje oscuro/claro según fondo) |
| **Resolución** | ≥ 10 px/mm (diámetro ≥ 500 px) |
| **Distorsión** | Lente 35–50 mm equiv.; evita gran angular |

---

### Verificacion Rapida

Tras ejecutar, revisa en consola:
```text
--- CALIBRACION ---
  px/mm:         10.0000

--- METROLOGIA CRUDA ---
  d_a medido:    119.5 mm   # Compara con calibre real
  m_calculado:   3.98 mm    # Debe estar cerca de módulo estándar (4.0)
```
**Si `d_a medido` difiere > 1–2%:** Recalibra (mejora foto, usa ArUco).

---

### Errores Comunes

| Síntoma | Causa | Solución |
|---------|-------|----------|
| `d_a medido` muy alto/bajo | `px_per_mm` incorrecto | Recalibra con ArUco o regla en imagen |
| Módulo ISO salta (ej. 3.5→4.0) | Ruido en diámetros | Mejora iluminación/segmentación |
| ArUco no detecta | Marcador cortado / borroso / poca luz | Rehaz foto, imprime mayor, mejor luz |
| `px_per_mm` cambia entre fotos | Distancia cámara variable | Fija cámara (trípode) + misma distancia |

---

### Flujo Practico Recomendado

1. **Testing / primera vez:** `MANUAL_SCALE` con `px_per_mm` estimado → ajusta hasta `d_a medido` ≈ real
2. **Producción / precisión:** Imprime ArUco 50 mm, pégalo en base junto al engranaje → `ARUCO` automático
3. **Validación:** `run_pipeline_synthetic(teeth_count=28, module_val=4.0)` → debe dar Z=28, m≈4.0

---

## Formatos de Entrada Soportados

| Formato | Notas |
|---------|-------|
| **Grayscale / Binaria** | Optimo — sin conversion |
| **RGB / BGR** | Auto-conversion a gris interna |
| **PNG, JPG, BMP, TIFF** | Via OpenCV `imread` |

> **Recomendación**: Imagen binaria (engranaje blanco, fondo negro) o grayscale de alto contraste. La GUI y pipeline aceptan ambos; internamente se convierte a grayscale.

---

## Licencia

MIT License — ver [LICENSE](LICENSE).

---

## Contribuir

1. Fork
2. `git checkout -b feature/mejora`
3. `git commit -m 'feat: descripción'`
4. `git push origin feature/mejora`
5. Pull Request

---

## Contacto

Desarrollado para caracterización metrológica automatizada de engranajes rectos.  
Issues y PRs bienvenidos.