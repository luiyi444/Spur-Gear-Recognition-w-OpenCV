"""Pipeline principal de caracterización metrológica de engranajes.

Integra calibración, segmentación, conteo redundante, metrología, corrección ISO y visualización.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, Any
from pathlib import Path
import json
import numpy as np
import cv2

# Importar submódulos
from calibration.calibrator import (
    CalibrationMode, calibrate_image, CalibrationResult,
    create_aruco_marker_image
)
from segmentation.segmenter import (
    segment_gear, SegmentationResult
)
from tooth_counting.polar_unwrapping import (
    count_teeth_polar_unwrapping, PolarUnwrappingResult
)
from tooth_counting.convex_hull import (
    count_teeth_convex_hull, ConvexHullResult
)
from tooth_counting.cross_validation import (
    count_teeth_redundant, cross_validate_tooth_count, CrossValidationResult,
    ValidationStatus
)
from metrology.geometry import (
    run_metrology, MetrologyResult, GearGeometry
)
from iso_correction.standardizer import (
    apply_iso_correction, ISOCorrectionResult
)
from visualization.plotter import (
    run_full_visualization_pipeline, VisualizationResult
)
from utils.gear_generator import generate_synthetic_gear


@dataclass
class PipelineConfig:
    """Configuración global del pipeline."""
    # Calibración
    calibration_mode: CalibrationMode = CalibrationMode.MANUAL_SCALE
    calibration_params: Dict[str, Any] = None

    # Segmentación
    segmentation_params: Dict[str, Any] = None

    # Conteo polar
    polar_params: Dict[str, Any] = None

    # Conteo hull
    hull_params: Dict[str, Any] = None

    # Visualización
    output_dir: str = "output"
    save_visualizations: bool = True

    def __post_init__(self):
        if self.calibration_params is None:
            self.calibration_params = {"px_per_mm": 10.0}  # Default para sintético
        if self.segmentation_params is None:
            self.segmentation_params = {
                "blur_kernel": (5, 5),
                "binarize_method": "otsu",
                "invert": False,
                "morph_operation": "close",
                "morph_kernel": 5
            }
        if self.polar_params is None:
            self.polar_params = {
                "num_angles": 3600,
                "min_distance": 5,
                "prominence_factor": 0.15,
                "height_factor": 0.1,
                "use_image_warp": False
            }
        if self.hull_params is None:
            self.hull_params = {
                "min_depth_ratio": 0.03,
                "max_depth_ratio": 0.5,
                "min_angle_deg": 20.0,
                "max_angle_deg": 160.0
            }


@dataclass
class PipelineResult:
    """Resultado completo del pipeline."""
    success: bool
    message: str
    calibration: Optional[CalibrationResult] = None
    segmentation: Optional[SegmentationResult] = None
    polar_count: Optional[PolarUnwrappingResult] = None
    hull_count: Optional[ConvexHullResult] = None
    cross_validation: Optional[CrossValidationResult] = None
    metrology: Optional[MetrologyResult] = None
    iso_correction: Optional[ISOCorrectionResult] = None
    visualization: Optional[VisualizationResult] = None

    # Resumen numérico final
    teeth_count_final: int = 0
    module_iso: float = 0.0
    pitch_diameter_mm: float = 0.0
    tip_diameter_mm: float = 0.0
    root_diameter_mm: float = 0.0
    circular_pitch_mm: float = 0.0
    measurement_error_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convierte a diccionario para serialización JSON."""
        # Excluir objetos no serializables directamente
        data = {}
        for key, value in asdict(self).items():
            if value is None:
                data[key] = None
            elif hasattr(value, '__dataclass_fields__'):
                # Es un dataclass, convertir recursivamente
                data[key] = self._dataclass_to_dict(value)
            elif isinstance(value, (np.ndarray, np.generic)):
                data[key] = value.tolist() if hasattr(value, 'tolist') else float(value)
            else:
                data[key] = value
        return data

    def _dataclass_to_dict(self, obj) -> Dict[str, Any]:
        result = {}
        for field_name in obj.__dataclass_fields__:
            val = getattr(obj, field_name)
            if val is None:
                result[field_name] = None
            elif hasattr(val, '__dataclass_fields__'):
                result[field_name] = self._dataclass_to_dict(val)
            elif isinstance(val, (np.ndarray, np.generic)):
                result[field_name] = val.tolist() if hasattr(val, 'tolist') else float(val)
            else:
                result[field_name] = val
        return result

    def save_json(self, path: str) -> None:
        """Guarda el resultado en JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


def run_pipeline(
    image: np.ndarray,
    config: Optional[PipelineConfig] = None
) -> PipelineResult:
    """Ejecuta el pipeline completo de caracterización de engranajes.

    Args:
        image: Imagen de entrada (BGR o escala de grises).
        config: Configuración del pipeline (opcional, usa defaults si None).

    Returns:
        PipelineResult con todos los resultados intermedios y finales.
    """
    config = config or PipelineConfig()

    try:
        # ===== 1. CALIBRACIÓN =====
        calibration = calibrate_image(image, config.calibration_mode, **config.calibration_params)
        if not calibration.success:
            return PipelineResult(
                success=False,
                message=f"Fallo en calibración: {calibration.message}",
                calibration=calibration
            )
        px_per_mm = calibration.px_per_mm

        # ===== 2. SEGMENTACIÓN =====
        segmentation = segment_gear(image, **config.segmentation_params)
        if not segmentation.success:
            return PipelineResult(
                success=False,
                message=f"Fallo en segmentación: {segmentation.message}",
                calibration=calibration,
                segmentation=segmentation
            )

        contour = segmentation.contour
        centroid = segmentation.centroid

        # ===== 3. CONTEO REDUNDANTE DE DIENTES =====
        # Método A: Polar Unwrapping
        polar_count = count_teeth_polar_unwrapping(
            contour, centroid, image, **config.polar_params
        )

        # Método B: Convex Hull
        hull_count = count_teeth_convex_hull(
            contour, **config.hull_params
        )

        # Validación cruzada
        cross_validation = cross_validate_tooth_count(polar_count, hull_count)

        if cross_validation.status == ValidationStatus.ERROR:
            # Si hay error crítico, continuar con el mejor disponible
            pass

        z_final = cross_validation.z_final

        # ===== 4. METROLOGÍA =====
        metrology = run_metrology(contour, centroid, px_per_mm, z_final)

        # ===== 5. CORRECCIÓN ISO =====
        if metrology.success and metrology.geometry:
            geo = metrology.geometry
            measured_diameters = (
                geo.d_a_measured_mm,
                geo.d_d_measured_mm,
                geo.d_f_measured_mm
            )
            iso_correction = apply_iso_correction(
                metrology.geometry.module_calculated,
                z_final,
                measured_diameters
            )
        else:
            iso_correction = ISOCorrectionResult(
                success=False,
                message="Metrología fallida, no se puede aplicar corrección ISO"
            )

        # ===== 6. VISUALIZACIÓN =====
        visualization = None
        if config.save_visualizations:
            visualization = run_full_visualization_pipeline(
                image, contour, centroid,
                polar_count, hull_count, cross_validation,
                metrology, iso_correction,
                config.output_dir
            )

        # ===== RESUMEN FINAL =====
        final_result = PipelineResult(
            success=True,
            message="Pipeline completado exitosamente",
            calibration=calibration,
            segmentation=segmentation,
            polar_count=polar_count,
            hull_count=hull_count,
            cross_validation=cross_validation,
            metrology=metrology,
            iso_correction=iso_correction,
            visualization=visualization,
            teeth_count_final=z_final,
            module_iso=iso_correction.module_iso if iso_correction.success else 0.0,
            pitch_diameter_mm=iso_correction.pitch_diameter_iso if iso_correction.success else 0.0,
            tip_diameter_mm=iso_correction.tip_diameter_iso if iso_correction.success else 0.0,
            root_diameter_mm=iso_correction.root_diameter_iso if iso_correction.success else 0.0,
            circular_pitch_mm=iso_correction.circular_pitch_iso if iso_correction.success else 0.0,
            measurement_error_pct=iso_correction.tip_diameter_error_pct if iso_correction.success else 0.0
        )

        return final_result

    except Exception as e:
        return PipelineResult(
            success=False,
            message=f"Error inesperado en pipeline: {str(e)}"
        )


def run_pipeline_from_file(
    image_path: str,
    config: Optional[PipelineConfig] = None
) -> PipelineResult:
    """Ejecuta pipeline desde archivo de imagen.

    Args:
        image_path: Ruta a la imagen.
        config: Configuración opcional.

    Returns:
        PipelineResult.
    """
    image = cv2.imread(image_path)
    if image is None:
        return PipelineResult(
            success=False,
            message=f"No se pudo cargar la imagen: {image_path}"
        )
    return run_pipeline(image, config)


def run_pipeline_synthetic(
    teeth_count: int = 20,
    module_val: float = 2.0,
    img_size: int = 800,
    config: Optional[PipelineConfig] = None,
    noise_level: float = 0.0
) -> PipelineResult:
    """Ejecuta pipeline con engranaje sintético generado (para pruebas).

    Args:
        teeth_count: Z del engranaje sintético.
        module_val: Módulo en mm.
        img_size: Tamaño imagen.
        config: Configuración (se sobrescribe calibración MANUAL_SCALE).
        noise_level: Ruido opcional.

    Returns:
        PipelineResult.
    """
    # Generar engranaje sintético
    image, metadata = generate_synthetic_gear(
        teeth_count=teeth_count,
        module_val=module_val,
        img_size=img_size,
        noise_level=noise_level
    )

    # Configurar calibración manual con px_per_mm real del generador
    if config is None:
        config = PipelineConfig()
    config.calibration_mode = CalibrationMode.MANUAL_SCALE
    config.calibration_params = {"px_per_mm": metadata["px_per_mm"]}

    return run_pipeline(image, config)


def print_summary(result: PipelineResult) -> None:
    """Imprime resumen legible en consola."""
    print("\n" + "=" * 60)
    print("RESULTADO CARACTERIZACION ENGRANAJE")
    print("=" * 60)

    if not result.success:
        print(f"[FAIL] {result.message}")
        return

    print(f"[OK] {result.message}")
    print(f"\n--- CONTEO DE DIENTES ---")
    print(f"  Z (polar):     {result.polar_count.teeth_count if result.polar_count else 'N/A'}")
    print(f"  Z (hull):      {result.hull_count.teeth_count if result.hull_count else 'N/A'}")
    print(f"  dZ:            {result.cross_validation.delta_z if result.cross_validation else 'N/A'}")
    print(f"  Z FINAL:       {result.teeth_count_final}")
    print(f"  Estado:        {result.cross_validation.status.value if result.cross_validation else 'N/A'}")
    print(f"  Confianza:     {result.cross_validation.confidence:.0%}" if result.cross_validation else "")

    print(f"\n--- CALIBRACION ---")
    print(f"  px/mm:         {result.calibration.px_per_mm:.4f}" if result.calibration else "")

    print(f"\n--- METROLOGIA CRUDA ---")
    if result.metrology and result.metrology.geometry:
        g = result.metrology.geometry
        print(f"  d_a medido:    {g.d_a_measured_mm:.3f} mm")
        print(f"  m_calculado:   {g.module_calculated:.4f} mm")

    print(f"\n--- CORRECCION ISO 54 ---")
    if result.iso_correction and result.iso_correction.success:
        iso = result.iso_correction
        print(f"  Modulo ISO:    {iso.module_iso:.3f} mm (d={iso.module_deviation_pct:.2f}%)")
        print(f"  d (primitivo): {iso.pitch_diameter_iso:.3f} mm")
        print(f"  da (exterior): {iso.tip_diameter_iso:.3f} mm (medido: {iso.tip_diameter_measured:.3f}, err: {iso.tip_diameter_error_pct:.2f}%)")
        print(f"  df (raiz):     {iso.root_diameter_iso:.3f} mm")
        print(f"  Paso (p):      {iso.circular_pitch_iso:.3f} mm")

    print(f"\n--- VISUALIZACIONES ---")
    if result.visualization and result.visualization.success:
        for name, path in result.visualization.output_paths.items():
            print(f"  {name}: {path}")

    print("=" * 60 + "\n")