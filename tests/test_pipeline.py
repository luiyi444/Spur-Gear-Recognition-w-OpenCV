"""Pruebas unitarias para el pipeline principal."""

import sys
from pathlib import Path
import numpy as np

# Añadir src al path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from pipeline import run_pipeline_synthetic, PipelineConfig, CalibrationMode
from utils.gear_generator import generate_synthetic_gear

def test_pipeline_synthetic():
    """Test del pipeline completo con engranaje sintético."""
    result = run_pipeline_synthetic(teeth_count=20, module_val=2.0, img_size=600, noise_level=0.0)
    
    assert result.success, f"Pipeline falló: {result.message}"
    assert result.teeth_count_final > 0, "Conteo final debe ser > 0"
    assert result.module_iso > 0, "Módulo ISO debe ser > 0"
    assert result.pitch_diameter_mm > 0, "Diámetro primitivo debe ser > 0"
    
    # Verificar que el módulo ISO es uno de los estándar
    from iso_correction.standardizer import ISO_MODULES
    assert result.module_iso in ISO_MODULES, f"Módulo {result.module_iso} no está en ISO_MODULES"
    
    print("[PASS] test_pipeline_synthetic")

def test_pipeline_config():
    """Test de configuración del pipeline."""
    config = PipelineConfig(
        calibration_mode=CalibrationMode.MANUAL_SCALE,
        calibration_params={"px_per_mm": 10.0},
        output_dir="test_output"
    )
    
    assert config.calibration_mode == CalibrationMode.MANUAL_SCALE
    assert config.calibration_params["px_per_mm"] == 10.0
    assert config.output_dir == "test_output"
    
    print("[PASS] test_pipeline_config")

def test_calibration_modes():
    """Test de modos de calibración disponibles."""
    from calibration.calibrator import CalibrationMode
    
    assert CalibrationMode.ARUCO == "ARUCO"
    assert CalibrationMode.KNOWN_OBJECT == "KNOWN_OBJECT"
    assert CalibrationMode.MANUAL_SCALE == "MANUAL_SCALE"
    
    print("[PASS] test_calibration_modes")

def test_segmentation():
    """Test de segmentación básica."""
    from segmentation.segmenter import segment_gear
    
    image, _ = generate_synthetic_gear(teeth_count=20, module_val=2.0, img_size=400)
    result = segment_gear(image)
    
    assert result.success, "Segmentación debe ser exitosa"
    assert result.contour is not None, "Contorno no debe ser None"
    assert result.centroid is not None, "Centroide no debe ser None"
    assert result.area_px > 0, "Área debe ser > 0"
    
    print("[PASS] test_segmentation")

def test_tooth_counting_polar():
    """Test de conteo polar."""
    from segmentation.segmenter import segment_gear
    from tooth_counting.polar_unwrapping import count_teeth_polar_unwrapping
    
    image, _ = generate_synthetic_gear(teeth_count=20, module_val=2.0, img_size=400)
    seg = segment_gear(image)
    
    polar = count_teeth_polar_unwrapping(seg.contour, seg.centroid, image, use_image_warp=False)
    
    assert polar.success, f"Conteo polar falló: {polar.message}"
    assert polar.teeth_count > 0, "Debe detectar al menos 1 diente"
    
    print("[PASS] test_tooth_counting_polar")

def test_tooth_counting_hull():
    """Test de conteo hull."""
    from segmentation.segmenter import segment_gear
    from tooth_counting.convex_hull import count_teeth_convex_hull
    
    image, _ = generate_synthetic_gear(teeth_count=20, module_val=2.0, img_size=400)
    seg = segment_gear(image)
    
    hull = count_teeth_convex_hull(seg.contour)
    
    assert hull.success, f"Conteo hull falló: {hull.message}"
    assert hull.teeth_count > 0, "Debe detectar al menos 1 diente"
    
    print("[PASS] test_tooth_counting_hull")

def test_cross_validation():
    """Test de validación cruzada."""
    from segmentation.segmenter import segment_gear
    from tooth_counting.polar_unwrapping import count_teeth_polar_unwrapping
    from tooth_counting.convex_hull import count_teeth_convex_hull
    from tooth_counting.cross_validation import cross_validate_tooth_count
    
    image, _ = generate_synthetic_gear(teeth_count=20, module_val=2.0, img_size=400)
    seg = segment_gear(image)
    
    polar = count_teeth_polar_unwrapping(seg.contour, seg.centroid, image, use_image_warp=False)
    hull = count_teeth_convex_hull(seg.contour)
    
    cv = cross_validate_tooth_count(polar, hull)
    
    assert cv.z_final > 0, "Conteo final debe ser > 0"
    assert cv.confidence >= 0.0 and cv.confidence <= 1.0, "Confianza debe estar en [0, 1]"
    
    print("[PASS] test_cross_validation")

def test_metrology():
    """Test de metrología."""
    from segmentation.segmenter import segment_gear
    from metrology.geometry import run_metrology
    
    image, meta = generate_synthetic_gear(teeth_count=20, module_val=2.0, img_size=400)
    seg = segment_gear(image)
    
    metrology = run_metrology(seg.contour, seg.centroid, meta["px_per_mm"], 20)
    
    assert metrology.success, f"Metrología falló: {metrology.message}"
    assert metrology.geometry is not None, "Geometría no debe ser None"
    assert metrology.geometry.module_calculated > 0, "Módulo calculado debe ser > 0"
    
    print("[PASS] test_metrology")

def test_iso_correction():
    """Test de corrección ISO."""
    from iso_correction.standardizer import apply_iso_correction, ISO_MODULES
    
    # Caso típico: módulo calculado cerca de 2.0
    result = apply_iso_correction(
        module_calculated=2.05,
        teeth_count=20,
        measured_diameters=(65.0, 58.0, 52.0)
    )
    
    assert result.success, f"Corrección ISO falló: {result.message}"
    assert result.module_iso in ISO_MODULES, "Módulo ISO debe ser estándar"
    assert result.module_iso == 2.0, "Debe asignar módulo 2.0"
    
    print("[PASS] test_iso_correction")

if __name__ == "__main__":
    test_pipeline_synthetic()
    test_pipeline_config()
    test_calibration_modes()
    test_segmentation()
    test_tooth_counting_polar()
    test_tooth_counting_hull()
    test_cross_validation()
    test_metrology()
    test_iso_correction()
    print("\n[OK] Todas las pruebas del pipeline pasaron exitosamente.")