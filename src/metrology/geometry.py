"""Módulo de metrología: cálculo de dimensiones geométricas y parámetros del engranaje.

Implementa las fórmulas de AGENT.md para diámetros, módulo, paso, etc.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import cv2


@dataclass
class GearGeometry:
    """Geometría medida del engranaje (valores en píxeles y mm)."""
    # En píxeles
    r_a_px: float = 0.0       # Radio exterior promedio
    r_f_px: float = 0.0       # Radio de raíz promedio
    r_d_px: float = 0.0       # Radio primitivo estimado
    center_px: Tuple[float, float] = (0.0, 0.0)

    # En mm (requiere px_per_mm)
    r_a_mm: float = 0.0
    r_f_mm: float = 0.0
    r_d_mm: float = 0.0
    d_a_measured_mm: float = 0.0   # Diámetro exterior medido
    d_f_measured_mm: float = 0.0   # Diámetro de raíz medido
    d_d_measured_mm: float = 0.0   # Diámetro primitivo medido

    # Parámetros calculados
    module_calculated: float = 0.0     # m_calculado = d_a / (Z + 2)
    circular_pitch_calculated: float = 0.0
    pressure_angle_estimated: float = 20.0  # Asumido estándar


@dataclass
class MetrologyResult:
    """Resultado completo de metrología."""
    success: bool
    message: str
    geometry: Optional[GearGeometry] = None
    px_per_mm: float = 0.0
    teeth_count: int = 0
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def estimate_radii_from_contour(
    contour: np.ndarray,
    centroid: Tuple[float, float],
    num_angular_bins: int = 360
) -> Tuple[float, float, float]:
    """Estima radios exterior, raíz y primitivo desde el contorno.

    Usa percentiles de distancias radiales para robustez ante ruido.

    Args:
        contour: Contorno principal (N, 1, 2) o (N, 2).
        centroid: Centroide (cx, cy).
        num_angular_bins: Bins angulares para perfil radial.

    Returns:
        (r_a_px, r_f_px, r_d_px): Radios exterior, raíz y primitivo en píxeles.
    """
    if contour.ndim == 3:
        pts = contour.reshape(-1, 2)
    else:
        pts = contour

    cx, cy = centroid
    # Coordenadas polares
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    radii = np.sqrt(dx**2 + dy**2)
    angles = np.arctan2(dy, dx)
    angles = np.mod(angles, 2 * np.pi)

    # Perfil radial promediado por bins angulares
    bin_edges = np.linspace(0, 2 * np.pi, num_angular_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    radial_profile = np.zeros(num_angular_bins)
    bin_counts = np.zeros(num_angular_bins, dtype=int)

    for r, a in zip(radii, angles):
        bin_idx = np.searchsorted(bin_edges, a) - 1
        bin_idx = np.clip(bin_idx, 0, num_angular_bins - 1)
        radial_profile[bin_idx] += r
        bin_counts[bin_idx] += 1

    # Promediar bins con datos
    valid = bin_counts > 0
    radial_profile[valid] /= bin_counts[valid]
    # Interpolar bins vacíos
    if not np.all(valid):
        from scipy.interpolate import interp1d
        valid_centers = bin_centers[valid]
        valid_radii = radial_profile[valid]
        if len(valid_centers) > 2:
            interp = interp1d(valid_centers, valid_radii, kind='linear', bounds_error=False, fill_value="extrapolate")
            radial_profile = interp(bin_centers)

    # Radio exterior: percentil 95 (robusto a picos)
    r_a_px = float(np.percentile(radial_profile, 95))
    # Radio de raíz: percentil 5 (valle de dientes)
    r_f_px = float(np.percentile(radial_profile, 5))
    # Radio primitivo: promedio ponderado o punto medio
    r_d_px = (r_a_px + r_f_px) / 2.0

    return r_a_px, r_f_px, r_d_px


def compute_gear_geometry(
    contour: np.ndarray,
    centroid: Tuple[float, float],
    px_per_mm: float,
    teeth_count: int
) -> GearGeometry:
    """Calcula la geometría completa del engranaje en px y mm.

    Args:
        contour: Contorno principal.
        centroid: Centroide.
        px_per_mm: Factor de calibración.
        teeth_count: Número de dientes validado (Z_final).

    Returns:
        GearGeometry con todas las dimensiones.
    """
    # Estimar radios en píxeles
    r_a_px, r_f_px, r_d_px = estimate_radii_from_contour(contour, centroid)

    # Convertir a mm
    r_a_mm = r_a_px / px_per_mm
    r_f_mm = r_f_px / px_per_mm
    r_d_mm = r_d_px / px_per_mm

    # Diámetros medidos
    d_a_measured = 2.0 * r_a_mm
    d_f_measured = 2.0 * r_f_mm
    d_d_measured = 2.0 * r_d_mm

    # Módulo calculado desde diámetro exterior medido: m = d_a / (Z + 2)
    module_calc = d_a_measured / (teeth_count + 2) if teeth_count > 0 else 0.0

    # Paso circular calculado
    p_calc = np.pi * module_calc if module_calc > 0 else 0.0

    return GearGeometry(
        r_a_px=r_a_px, r_f_px=r_f_px, r_d_px=r_d_px,
        center_px=centroid,
        r_a_mm=r_a_mm, r_f_mm=r_f_mm, r_d_mm=r_d_mm,
        d_a_measured_mm=d_a_measured,
        d_f_measured_mm=d_f_measured,
        d_d_measured_mm=d_d_measured,
        module_calculated=module_calc,
        circular_pitch_calculated=p_calc
    )


def run_metrology(
    contour: np.ndarray,
    centroid: Tuple[float, float],
    px_per_mm: float,
    teeth_count: int
) -> MetrologyResult:
    """Ejecuta el pipeline completo de metrología dimensional.

    Args:
        contour: Contorno principal segmentado.
        centroid: Centroide del engranaje.
        px_per_mm: Factor de calibración.
        teeth_count: Número de dientes validado (Z_final).

    Returns:
        MetrologyResult con geometría medida y calculada.
    """
    try:
        if px_per_mm <= 0:
            raise ValueError("px_per_mm debe ser > 0")

        if teeth_count <= 0:
            raise ValueError("teeth_count debe ser > 0")

        geometry = compute_gear_geometry(contour, centroid, px_per_mm, teeth_count)

        return MetrologyResult(
            success=True,
            message=f"Metrología exitosa: m_calc={geometry.module_calculated:.4f} mm, d_a={geometry.d_a_measured_mm:.2f} mm",
            geometry=geometry,
            px_per_mm=px_per_mm,
            teeth_count=teeth_count,
            details={
                "r_a_px": geometry.r_a_px,
                "r_f_px": geometry.r_f_px,
                "r_d_px": geometry.r_d_px,
                "center_px": geometry.center_px
            }
        )

    except Exception as e:
        return MetrologyResult(
            success=False,
            message=f"Error en metrología: {str(e)}",
            details={"error": str(e)}
        )