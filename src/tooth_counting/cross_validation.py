"""Validación cruzada entre métodos de conteo de dientes.

Compara Z_polar vs Z_hull según criterios de AGENT.md:
- ΔZ = 0: Validado alta confianza
- ΔZ = 1: Advertencia menor, seleccionar mayor prominencia
- ΔZ > 1: Error de inconsistencia
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
from enum import Enum
import numpy as np

from .polar_unwrapping import PolarUnwrappingResult, count_teeth_polar_unwrapping
from .convex_hull import ConvexHullResult, count_teeth_convex_hull


class ValidationStatus(str, Enum):
    """Estado de validación cruzada."""
    VALIDATED = "VALIDATED"        # ΔZ = 0
    WARNING = "WARNING"            # ΔZ = 1
    INCONSISTENT = "INCONSISTENT"  # ΔZ > 1
    ERROR = "ERROR"                # Fallo en uno o ambos métodos


@dataclass
class CrossValidationResult:
    """Resultado de la validación cruzada."""
    status: ValidationStatus
    message: str
    z_polar: int
    z_hull: int
    z_final: int
    delta_z: int
    confidence: float  # 0.0 - 1.0
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def cross_validate_tooth_count(
    polar_result: PolarUnwrappingResult,
    hull_result: ConvexHullResult,
    prominence_weight: float = 0.5
) -> CrossValidationResult:
    """Valida la consistencia entre ambos métodos de conteo.

    Args:
        polar_result: Resultado del método polar.
        hull_result: Resultado del método hull.
        prominence_weight: Peso para decisión en caso ΔZ=1 (no usado directamente aquí).

    Returns:
        CrossValidationResult con conteo final validado.
    """
    # Verificar éxito de ambos métodos
    if not polar_result.success or not hull_result.success:
        failed = []
        if not polar_result.success:
            failed.append(f"Polar: {polar_result.message}")
        if not hull_result.success:
            failed.append(f"Hull: {hull_result.message}")

        return CrossValidationResult(
            status=ValidationStatus.ERROR,
            message="; ".join(failed),
            z_polar=polar_result.teeth_count if polar_result.success else 0,
            z_hull=hull_result.teeth_count if hull_result.success else 0,
            z_final=0,
            delta_z=abs(polar_result.teeth_count - hull_result.teeth_count),
            confidence=0.0,
            details={
                "polar_success": polar_result.success,
                "hull_success": hull_result.success,
                "polar_message": polar_result.message,
                "hull_message": hull_result.message
            }
        )

    z_polar = polar_result.teeth_count
    z_hull = hull_result.teeth_count
    delta_z = abs(z_polar - z_hull)

    # Determinar estado y conteo final
    if delta_z == 0:
        status = ValidationStatus.VALIDATED
        z_final = z_polar
        confidence = 1.0
        message = f"Validación exitosa: Z = {z_final} (ambos métodos coinciden)"

    elif delta_z == 1:
        status = ValidationStatus.WARNING
        # Seleccionar el método con mayor "calidad" (prominencia promedio para polar, tips/valleys ratio para hull)
        polar_prom = np.mean(polar_result.peak_prominences) if polar_result.peak_prominences is not None and len(polar_result.peak_prominences) > 0 else 0
        hull_quality = hull_result.details.get("num_tips", 0) / max(hull_result.details.get("num_valleys", 1), 1)

        # Normalizar y comparar
        if polar_prom > hull_quality:
            z_final = z_polar
            chosen = "polar"
        else:
            z_final = z_hull
            chosen = "hull"

        confidence = 0.7
        message = f"Advertencia: ΔZ = 1. Seleccionado método {chosen}: Z = {z_final}"

    else:
        status = ValidationStatus.INCONSISTENT
        # No hay consenso claro, usar el más común o promediar
        z_final = round((z_polar + z_hull) / 2)
        confidence = 0.3
        message = f"ERROR DE INCONSISTENCIA: ΔZ = {delta_z} > 1. Z_polar={z_polar}, Z_hull={z_hull}. Posible fallo de segmentación u oclusión."

    return CrossValidationResult(
        status=status,
        message=message,
        z_polar=z_polar,
        z_hull=z_hull,
        z_final=z_final,
        delta_z=delta_z,
        confidence=confidence,
        details={
            "polar_peaks": len(polar_result.peak_indices) if polar_result.peak_indices is not None else 0,
            "polar_mean_prominence": float(np.mean(polar_result.peak_prominences)) if polar_result.peak_prominences is not None and len(polar_result.peak_prominences) > 0 else 0,
            "hull_tips": hull_result.details.get("num_tips", 0),
            "hull_valleys": hull_result.details.get("num_valleys", 0),
            "chosen_method": "polar" if delta_z == 1 and z_final == z_polar else ("hull" if delta_z == 1 else "average")
        }
    )


def count_teeth_redundant(
    contour: np.ndarray,
    centroid: Tuple[float, float],
    image: Optional[np.ndarray] = None,
    polar_params: Optional[dict] = None,
    hull_params: Optional[dict] = None
) -> CrossValidationResult:
    """Ejecuta ambos métodos y valida cruzadamente (pipeline completo de conteo).

    Args:
        contour: Contorno principal.
        centroid: Centroide del engranaje.
        image: Imagen original (para polar warp).
        polar_params: Parámetros opcionales para método polar.
        hull_params: Parámetros opcionales para método hull.

    Returns:
        CrossValidationResult consolidado.
    """
    polar_params = polar_params or {}
    hull_params = hull_params or {}

    # Método A: Polar Unwrapping
    polar_result = count_teeth_polar_unwrapping(
        contour, centroid, image, **polar_params
    )

    # Método B: Convex Hull
    hull_result = count_teeth_convex_hull(
        contour, **hull_params
    )

    # Validación cruzada
    return cross_validate_tooth_count(polar_result, hull_result)