"""Módulo de calibración métrica: detección de ArUco, objeto conocido y escala manual.

Implementa las tres modalidades de calibración definidas en AGENT.md:
1. ARUCO: Marcadores ArUco para obtener px/mm.
2. KNOWN_OBJECT: Figura geométrica de referencia (círculo/cuadrado).
3. MANUAL_SCALE: Factor de conversión pre-calculado.
"""

from __future__ import annotations
from enum import Enum
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import cv2


class CalibrationMode(str, Enum):
    """Modos de calibración soportados."""
    ARUCO = "ARUCO"
    KNOWN_OBJECT = "KNOWN_OBJECT"
    MANUAL_SCALE = "MANUAL_SCALE"


@dataclass
class CalibrationResult:
    """Resultado de la calibración con factor de escala y metadatos."""
    px_per_mm: float
    mode: CalibrationMode
    success: bool
    message: str
    details: dict


def detect_aruco_markers(
    image: np.ndarray,
    dictionary_id: int = cv2.aruco.DICT_4X4_50
) -> Tuple[List[np.ndarray], List[int], Optional[np.ndarray]]:
    """Detecta marcadores ArUco en la imagen.

    Args:
        image: Imagen en escala de grises o BGR.
        dictionary_id: Diccionario ArUco a utilizar.

    Returns:
        corners: Lista de esquinas detectadas (N, 4, 2).
        ids: IDs de los marcadores detectados.
        rejected: Candidatos rechazados.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, rejected = detector.detectMarkers(gray)
    return corners or [], ids.flatten().tolist() if ids is not None else [], rejected


def compute_px_per_mm_from_aruco(
    corners: List[np.ndarray],
    ids: List[int],
    marker_size_mm: float,
    target_id: Optional[int] = None
) -> Tuple[float, dict]:
    """Calcula px/mm a partir de marcadores ArUco detectados.

    Args:
        corners: Esquinas de marcadores detectados.
        ids: IDs correspondientes.
        marker_size_mm: Tamaño real del marcador en mm.
        target_id: ID específico a usar (None = promediar todos).

    Returns:
        px_per_mm: Factor de conversión.
        details: Diccionario con información de depuración.
    """
    if not corners or not ids:
        raise ValueError("No se detectaron marcadores ArUco.")

    px_per_mm_values = []
    used_ids = []

    for corner, marker_id in zip(corners, ids):
        if target_id is not None and marker_id != target_id:
            continue

        # Calcular perímetro del marcador en píxeles
        corner = corner.reshape(4, 2)
        perimeter_px = cv2.arcLength(corner, True)
        # Perímetro real = 4 * lado
        perimeter_mm = 4.0 * marker_size_mm
        px_per_mm = perimeter_px / perimeter_mm
        px_per_mm_values.append(px_per_mm)
        used_ids.append(marker_id)

    if not px_per_mm_values:
        raise ValueError(f"No se encontró marcador con ID {target_id}.")

    avg_px_per_mm = float(np.mean(px_per_mm_values))
    std_px_per_mm = float(np.std(px_per_mm_values))

    return avg_px_per_mm, {
        "marker_ids_used": used_ids,
        "individual_px_per_mm": px_per_mm_values,
        "mean_px_per_mm": avg_px_per_mm,
        "std_px_per_mm": std_px_per_mm,
        "marker_size_mm": marker_size_mm
    }


def detect_known_circle(
    image: np.ndarray,
    expected_diameter_mm: float,
    min_radius_px: int = 10,
    max_radius_px: int = 500
) -> Tuple[float, dict]:
    """Detecta un círculo de referencia conocido en la imagen (modo KNOWN_OBJECT).

    Args:
        image: Imagen en escala de grises o BGR.
        expected_diameter_mm: Diámetro real del círculo en mm.
        min_radius_px: Radio mínimo esperado en píxeles.
        max_radius_px: Radio máximo esperado en píxeles.

    Returns:
        px_per_mm: Factor de conversión calculado.
        details: Información de depuración.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Suavizado para reducir ruido
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    # Detección de círculos por Transformada de Hough
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=gray.shape[0] // 4,
        param1=100,
        param2=30,
        minRadius=min_radius_px,
        maxRadius=max_radius_px
    )

    if circles is None:
        raise ValueError("No se detectó ningún círculo de referencia.")

    circles = np.uint16(np.around(circles[0]))
    # Seleccionar el círculo más cercano al centro de la imagen
    h, w = gray.shape[:2]
    center_img = np.array([w // 2, h // 2])
    best_circle = min(circles, key=lambda c: np.linalg.norm(c[:2] - center_img))

    radius_px = float(best_circle[2])
    px_per_mm = (2.0 * radius_px) / expected_diameter_mm

    return px_per_mm, {
        "detected_center": (int(best_circle[0]), int(best_circle[1])),
        "detected_radius_px": radius_px,
        "expected_diameter_mm": expected_diameter_mm,
        "num_circles_found": len(circles)
    }


def detect_known_square(
    image: np.ndarray,
    expected_side_mm: float,
    min_area_px: int = 100
) -> Tuple[float, dict]:
    """Detecta un cuadrado de referencia conocido (modo KNOWN_OBJECT alternativo).

    Args:
        image: Imagen en escala de grises o BGR.
        expected_side_mm: Lado real del cuadrado en mm.
        min_area_px: Área mínima en píxeles para filtrar ruido.

    Returns:
        px_per_mm: Factor de conversión calculado.
        details: Información de depuración.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Binarización adaptativa
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Encontrar contornos
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_contour = None
    best_score = float('inf')

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        # Aproximar a polígono
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:
            # Verificar que sea aproximadamente cuadrado
            rect = cv2.minAreaRect(cnt)
            w, h = rect[1]
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else float('inf')

            if aspect_ratio < 1.3:  # Cercano a cuadrado
                # Puntuar por proximidad al centro
                h_img, w_img = gray.shape[:2]
                center_cnt = np.mean(approx.reshape(4, 2), axis=0)
                center_img = np.array([w_img // 2, h_img // 2])
                dist = np.linalg.norm(center_cnt - center_img)

                if dist < best_score:
                    best_score = dist
                    best_contour = cnt

    if best_contour is None:
        raise ValueError("No se detectó cuadrado de referencia válido.")

    # Calcular lado promedio en píxeles
    rect = cv2.minAreaRect(best_contour)
    side_px = float(np.mean(rect[1]))
    px_per_mm = side_px / expected_side_mm

    return px_per_mm, {
        "detected_center": tuple(map(int, cv2.minAreaRect(best_contour)[0])),
        "detected_side_px": side_px,
        "expected_side_mm": expected_side_mm,
        "aspect_ratio": max(rect[1]) / min(rect[1])
    }


def calibrate_image(
    image: np.ndarray,
    mode: CalibrationMode,
    **kwargs
) -> CalibrationResult:
    """Función principal de calibración que despacha según el modo.

    Args:
        image: Imagen de entrada (BGR o escala de grises).
        mode: Modo de calibración (ARUCO, KNOWN_OBJECT, MANUAL_SCALE).
        **kwargs: Argumentos específicos por modo:
            - ARUCO: marker_size_mm (float), dictionary_id (int, opcional), target_id (int, opcional)
            - KNOWN_OBJECT: object_type ("circle"|"square"), expected_size_mm (float)
            - MANUAL_SCALE: px_per_mm (float)

    Returns:
        CalibrationResult con el factor de escala y metadatos.
    """
    try:
        if mode == CalibrationMode.ARUCO:
            marker_size_mm = kwargs.get("marker_size_mm")
            if marker_size_mm is None:
                raise ValueError("ARUCO requiere 'marker_size_mm'.")
            dictionary_id = kwargs.get("dictionary_id", cv2.aruco.DICT_4X4_50)
            target_id = kwargs.get("target_id")

            corners, ids, _ = detect_aruco_markers(image, dictionary_id)
            px_per_mm, details = compute_px_per_mm_from_aruco(corners, ids, marker_size_mm, target_id)

            return CalibrationResult(
                px_per_mm=px_per_mm,
                mode=mode,
                success=True,
                message=f"Calibración ArUco exitosa: {px_per_mm:.4f} px/mm",
                details=details
            )

        elif mode == CalibrationMode.KNOWN_OBJECT:
            object_type = kwargs.get("object_type", "circle")
            expected_size_mm = kwargs.get("expected_size_mm")
            if expected_size_mm is None:
                raise ValueError("KNOWN_OBJECT requiere 'expected_size_mm'.")

            if object_type == "circle":
                px_per_mm, details = detect_known_circle(image, expected_size_mm)
            elif object_type == "square":
                px_per_mm, details = detect_known_square(image, expected_size_mm)
            else:
                raise ValueError(f"Tipo de objeto desconocido: {object_type}")

            return CalibrationResult(
                px_per_mm=px_per_mm,
                mode=mode,
                success=True,
                message=f"Calibración objeto conocido exitosa: {px_per_mm:.4f} px/mm",
                details=details
            )

        elif mode == CalibrationMode.MANUAL_SCALE:
            px_per_mm = kwargs.get("px_per_mm")
            if px_per_mm is None or px_per_mm <= 0:
                raise ValueError("MANUAL_SCALE requiere 'px_per_mm' > 0.")

            return CalibrationResult(
                px_per_mm=float(px_per_mm),
                mode=mode,
                success=True,
                message=f"Escala manual asignada: {px_per_mm:.4f} px/mm",
                details={"px_per_mm": px_per_mm}
            )

        else:
            raise ValueError(f"Modo de calibración no soportado: {mode}")

    except Exception as e:
        return CalibrationResult(
            px_per_mm=0.0,
            mode=mode,
            success=False,
            message=f"Error en calibración: {str(e)}",
            details={}
        )


def create_aruco_marker_image(
    marker_id: int,
    size_px: int = 200,
    dictionary_id: int = cv2.aruco.DICT_4X4_50,
    border_bits: int = 1
) -> np.ndarray:
    """Genera una imagen de marcador ArUco para impresión/calibración.

    Args:
        marker_id: ID del marcador.
        size_px: Tamaño de la imagen en píxeles.
        dictionary_id: Diccionario ArUco.
        border_bits: Bits de borde blanco.

    Returns:
        Imagen del marcador (escala de grises).
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px, border_bits)
    return marker_img