"""Módulo de corrección ISO 54: normalización de módulo y reconstrucción teórica.

Implementa la serie de módulos preferentes ISO 54 y recálculo de diámetros estándar.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np


# Serie de módulos preferentes ISO 54 (mm)
ISO_MODULES: List[float] = [0.5, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]

# Módulos adicionales (series menos comunes, opcional)
ISO_MODULES_EXTENDED: List[float] = [
    0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0,
    1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0,
    3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0
]


@dataclass
class ISOCorrectionResult:
    """Resultado de la corrección y estandarización ISO."""
    success: bool
    message: str
    module_calculated: float = 0.0
    module_iso: float = 0.0
    module_deviation: float = 0.0
    module_deviation_pct: float = 0.0
    teeth_count: int = 0

    # Diámetros teóricos ISO
    pitch_diameter_iso: float = 0.0      # d = m_iso * Z
    tip_diameter_iso: float = 0.0        # d_a = m_iso * (Z + 2)
    root_diameter_iso: float = 0.0       # d_f = m_iso * (Z - 2.5)
    circular_pitch_iso: float = 0.0      # p = π * m_iso

    # Diámetros medidos (para comparación)
    tip_diameter_measured: float = 0.0
    pitch_diameter_measured: float = 0.0
    root_diameter_measured: float = 0.0

    # Errores
    tip_diameter_error_pct: float = 0.0
    pitch_diameter_error_pct: float = 0.0
    root_diameter_error_pct: float = 0.0

    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def find_closest_iso_module(
    module_calculated: float,
    use_extended: bool = False
) -> Tuple[float, float, float]:
    """Encuentra el módulo ISO más cercano al calculado.

    Args:
        module_calculated: Módulo estimado de la medición.
        use_extended: Si True, usa serie extendida.

    Returns:
        (module_iso, deviation_abs, deviation_pct)
    """
    modules = ISO_MODULES_EXTENDED if use_extended else ISO_MODULES
    modules_arr = np.array(modules)

    idx = np.argmin(np.abs(modules_arr - module_calculated))
    module_iso = float(modules_arr[idx])
    deviation_abs = abs(module_calculated - module_iso)
    deviation_pct = (deviation_abs / module_iso) * 100.0 if module_iso > 0 else 0.0

    return module_iso, deviation_abs, deviation_pct


def compute_iso_geometry(
    module_iso: float,
    teeth_count: int
) -> Tuple[float, float, float, float]:
    """Calcula diámetros teóricos según ISO para un módulo y Z dados.

    Fórmulas estándar para engranajes rectos (ángulo de presión 20°):
    - d  = m * Z           (diámetro primitivo)
    - d_a = m * (Z + 2)    (diámetro exterior / punta)
    - d_f = m * (Z - 2.5)  (diámetro de raíz / pie)
    - p  = π * m           (paso circular)

    Args:
        module_iso: Módulo estandarizado ISO.
        teeth_count: Número de dientes.

    Returns:
        (d, d_a, d_f, p): Diámetros primitivo, exterior, raíz y paso circular.
    """
    d = module_iso * teeth_count
    d_a = module_iso * (teeth_count + 2)
    d_f = module_iso * (teeth_count - 2.5)
    p = np.pi * module_iso

    return d, d_a, d_f, p


def compute_measurement_errors(
    measured: Tuple[float, float, float],
    theoretical: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Calcula errores porcentuales entre medido y teórico.

    Args:
        measured: (d_a, d, d_f) medidos.
        theoretical: (d_a, d, d_f) teóricos ISO.

    Returns:
        (error_d_a_pct, error_d_pct, error_d_f_pct)
    """
    errors = []
    for m, t in zip(measured, theoretical):
        if t != 0:
            err = abs(m - t) / t * 100.0
        else:
            err = 0.0
        errors.append(err)
    return tuple(errors)


def apply_iso_correction(
    module_calculated: float,
    teeth_count: int,
    measured_diameters: Tuple[float, float, float],  # (d_a, d, d_f) medidos
    use_extended_series: bool = False
) -> ISOCorrectionResult:
    """Aplica la corrección ISO completa.

    Args:
        module_calculated: Módulo estimado de metrología (m_calculado).
        teeth_count: Número de dientes validado (Z_final).
        measured_diameters: Tupla (d_a_measured, d_measured, d_f_measured) en mm.
        use_extended_series: Usar serie extendida de módulos.

    Returns:
        ISOCorrectionResult con geometría ISO y errores.
    """
    try:
        if teeth_count <= 0:
            raise ValueError("teeth_count debe ser > 0")

        d_a_meas, d_meas, d_f_meas = measured_diameters

        # 1. Encontrar módulo ISO más cercano
        m_iso, dev_abs, dev_pct = find_closest_iso_module(module_calculated, use_extended_series)

        # 2. Geometría teórica ISO
        d_iso, d_a_iso, d_f_iso, p_iso = compute_iso_geometry(m_iso, teeth_count)

        # 3. Errores de medición vs ISO
        err_da, err_d, err_df = compute_measurement_errors(
            (d_a_meas, d_meas, d_f_meas),
            (d_a_iso, d_iso, d_f_iso)
        )

        return ISOCorrectionResult(
            success=True,
            message=f"ISO correction: m={m_iso:.3f} mm (calc={module_calculated:.3f}, Δ={dev_pct:.2f}%), Z={teeth_count}",
            module_calculated=module_calculated,
            module_iso=m_iso,
            module_deviation=dev_abs,
            module_deviation_pct=dev_pct,
            teeth_count=teeth_count,
            pitch_diameter_iso=d_iso,
            tip_diameter_iso=d_a_iso,
            root_diameter_iso=d_f_iso,
            circular_pitch_iso=p_iso,
            tip_diameter_measured=d_a_meas,
            pitch_diameter_measured=d_meas,
            root_diameter_measured=d_f_meas,
            tip_diameter_error_pct=err_da,
            pitch_diameter_error_pct=err_d,
            root_diameter_error_pct=err_df,
            details={
                "iso_modules_used": ISO_MODULES_EXTENDED if use_extended_series else ISO_MODULES,
                "selected_module_index": int(np.argmin(np.abs(np.array(ISO_MODULES_EXTENDED if use_extended_series else ISO_MODULES) - module_calculated))),
                "deviation_abs_mm": dev_abs
            }
        )

    except Exception as e:
        return ISOCorrectionResult(
            success=False,
            message=f"Error en corrección ISO: {str(e)}",
            details={"error": str(e)}
        )