"""Pruebas unitarias para el generador de engranajes sintéticos."""

import sys
from pathlib import Path
import numpy as np

# Añadir src al path si es necesario
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils.gear_generator import generate_synthetic_gear, save_synthetic_gear_sample

def test_generate_synthetic_gear():
    z = 24
    m = 2.0
    img, meta = generate_synthetic_gear(teeth_count=z, module_val=m, img_size=600)
    
    assert isinstance(img, np.ndarray), "La imagen debe ser un array de NumPy."
    assert img.shape == (600, 600), "Las dimensiones de la imagen deben ser 600x600."
    assert meta["teeth_count"] == z, "El número de dientes Z debe coincidir."
    assert meta["module"] == m, "El módulo debe coincidir."
    assert meta["pitch_diameter"] == m * z, "El diámetro primitivo debe ser m * Z."
    
    print("[PASS] test_generate_synthetic_gear ejecutado correctamente.")

def test_save_sample():
    out_path = Path("data/test_gear.png")
    saved_path = save_synthetic_gear_sample(out_path)
    assert saved_path.exists(), "El archivo de imagen sintética debe haberse creado."
    print(f"[PASS] test_save_sample guardado en {saved_path}.")
    
    # Limpiar archivo de prueba
    if saved_path.exists():
        saved_path.unlink()
    if saved_path.parent.exists() and not any(saved_path.parent.iterdir()):
        saved_path.parent.rmdir()

if __name__ == "__main__":
    test_generate_synthetic_gear()
    test_save_sample()
    print("Todas las pruebas del generador pasaron exitosamente.")
