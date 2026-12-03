"""Generador de engranajes sintéticos para pruebas y validación del sistema metrológico.

Este módulo genera imágenes sintéticas de engranajes rectos con un número conocido
de dientes (Z), módulo (m) y dimensiones geométricas basadas en la norma ISO 54.
"""

from __future__ import annotations
import numpy as np
import cv2
from pathlib import Path

def generate_synthetic_gear(
    teeth_count: int = 20,
    module_val: float = 2.0,
    img_size: int = 800,
    noise_level: float = 0.0
) -> tuple[np.ndarray, dict]:
    """Genera una imagen binaria/escala de grises de un engranaje recto sintético.

    Args:
        teeth_count: Número de dientes (Z).
        module_val: Módulo del engranaje (m) en mm.
        img_size: Tamaño de la imagen cuadrada en píxeles.
        noise_level: Nivel de ruido opcional para robustez.

    Returns:
        image: Imagen en escala de grises (uint8) con el engranaje en blanco sobre fondo negro.
        metadata: Diccionario con los parámetros teóricos reales (Z, m, diametros, centro, etc.).
    """
    # Validaciones básicas
    if teeth_count < 6:
        raise ValueError("El número de dientes Z debe ser al menos 6.")
    
    # Parámetros geométricos teóricos (ISO 54)
    # Escala de dibujo: 1 mm = px_per_mm píxeles
    # Hacemos que el diámetro exterior ocupe aprox el 75% del tamaño de imagen
    d_a = module_val * (teeth_count + 2) # Diámetro exterior
    target_px_size = img_size * 0.75
    px_per_mm = target_px_size / d_a
    
    # Radios en píxeles
    r_a = (module_val * (teeth_count + 2) / 2.0) * px_per_mm  # Radio exterior
    r_f = (module_val * (teeth_count - 2.5) / 2.0) * px_per_mm # Radio de raíz
    r_d = (module_val * teeth_count / 2.0) * px_per_mm         # Radio primitivo
    
    center = (img_size // 2, img_size // 2)
    
    # Generar contorno paramétrico del engranaje en coordenadas polares
    # Número de puntos para muestreo suave
    num_points = max(2000, teeth_count * 100)
    theta = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    
    # Perfil de diente compuesto por una onda coseno modulada por el número de dientes
    # Amplitud de la onda de dientes = (r_a - r_f) / 2
    amplitude = (r_a - r_f) / 2.0
    mean_radius = (r_a + r_f) / 2.0
    
    # Usamos una función trocoidal/cosenoidal para simular crestas (puntas) y valles (raíz)
    # cos(Z * theta) tiene picos en 0, 2pi/Z, etc.
    # Invertimos o ajustamos para que las crestas sean agudas o planas
    tooth_profile = mean_radius + amplitude * np.cos(teeth_count * theta)
    
    # Agregar un pequeño avellanado o agujero central (buje del engranaje)
    # Creamos la máscara del engranaje llenando el polígono exterior y restando el agujero central
    pts_x = center[0] + tooth_profile * np.cos(theta)
    pts_y = center[1] + tooth_profile * np.sin(theta)
    
    gear_pts = np.stack((pts_x, pts_y), axis=-1).astype(np.int32)
    
    # Crear imagen en blanco (negro de fondo)
    canvas = np.zeros((img_size, img_size), dtype=np.uint8)
    
    # Dibujar cuerpo exterior del engranaje
    cv2.fillPoly(canvas, [gear_pts], 255)
    
    # Agujero central del eje (ej. 30% del radio primitivo)
    r_hole = int(r_d * 0.3)
    cv2.circle(canvas, center, r_hole, 0, -1)
    
    # Añadir ruido opcional si se requiere
    if noise_level > 0.0:
        noise = np.random.normal(0, noise_level * 255, canvas.shape).astype(np.int32)
        canvas = np.clip(canvas.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)
        
    metadata = {
        "teeth_count": teeth_count,
        "module": module_val,
        "px_per_mm": px_per_mm,
        "pitch_diameter": module_val * teeth_count,
        "tip_diameter": d_a,
        "root_diameter": module_val * (teeth_count - 2.5),
        "circular_pitch": np.pi * module_val,
        "center": center,
        "r_a": r_a,
        "r_f": r_f,
        "r_d": r_d
    }
    
    return canvas, metadata

def save_synthetic_gear_sample(output_path: str | Path = "data/synthetic_gear.png") -> Path:
    """Genera y guarda una imagen de prueba de un engranaje sintético."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    
    img, meta = generate_synthetic_gear(teeth_count=20, module_val=2.5, img_size=800)
    cv2.imwrite(str(out_p), img)
    return out_p
