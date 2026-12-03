"""Módulo de segmentación: preprocesamiento, filtrado y extracción de contorno principal.

Pipeline: Gris -> Gaussian Blur -> Threshold (Otsu/Binary) -> Morfología -> Contornos
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import cv2


@dataclass
class SegmentationResult:
    """Resultado de la segmentación con contorno principal y metadatos."""
    success: bool
    message: str
    contour: Optional[np.ndarray] = None
    centroid: Optional[Tuple[float, float]] = None
    mask: Optional[np.ndarray] = None
    bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
    area_px: float = 0.0
    perimeter_px: float = 0.0
    circularity: float = 0.0
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def preprocess_image(
    image: np.ndarray,
    blur_kernel: Tuple[int, int] = (5, 5),
    blur_sigma: float = 1.0
) -> np.ndarray:
    """Convierte a escala de grises y aplica suavizado Gaussiano.

    Args:
        image: Imagen BGR o escala de grises.
        blur_kernel: Tamaño del kernel Gaussiano (impar, impar).
        blur_sigma: Desviación estándar Gaussiana.

    Returns:
        Imagen en escala de grises suavizada.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Gaussian Blur para reducir ruido
    blurred = cv2.GaussianBlur(gray, blur_kernel, blur_sigma)
    return blurred


def binarize_image(
    image: np.ndarray,
    method: str = "otsu",
    invert: bool = False,
    threshold_val: int = 127,
    adaptive_block: int = 11,
    adaptive_c: int = 2
) -> np.ndarray:
    """Binariza la imagen usando Otsu, umbral fijo o adaptativo.

    Args:
        image: Imagen en escala de grises.
        method: "otsu", "fixed", "adaptive_mean", "adaptive_gaussian".
        invert: Si True, invierte la máscara (objeto blanco -> negro).
        threshold_val: Umbral fijo para method="fixed".
        adaptive_block: Tamaño de vecindario para umbral adaptativo (impar).
        adaptive_c: Constante restada del promedio ponderado.

    Returns:
        Imagen binaria (0 o 255).
    """
    if method == "otsu":
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "fixed":
        _, binary = cv2.threshold(image, threshold_val, 255, cv2.THRESH_BINARY)
    elif method == "adaptive_mean":
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
            adaptive_block, adaptive_c
        )
    elif method == "adaptive_gaussian":
        binary = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            adaptive_block, adaptive_c
        )
    else:
        raise ValueError(f"Método de binarización desconocido: {method}")

    if invert:
        binary = cv2.bitwise_not(binary)

    return binary


def apply_morphology(
    binary: np.ndarray,
    operation: str = "close",
    kernel_size: int = 5,
    kernel_shape: int = cv2.MORPH_ELLIPSE,
    iterations: int = 1
) -> np.ndarray:
    """Aplica operaciones morfológicas para limpiar la máscara.

    Args:
        binary: Imagen binaria.
        operation: "close", "open", "dilate", "erode".
        kernel_size: Tamaño del kernel (impar).
        kernel_shape: Forma del kernel (cv2.MORPH_ELLIPSE, RECT, CROSS).
        iterations: Número de iteraciones.

    Returns:
        Imagen binaria procesada.
    """
    kernel = cv2.getStructuringElement(kernel_shape, (kernel_size, kernel_size))

    if operation == "close":
        result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=iterations)
    elif operation == "open":
        result = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
    elif operation == "dilate":
        result = cv2.dilate(binary, kernel, iterations=iterations)
    elif operation == "erode":
        result = cv2.erode(binary, kernel, iterations=iterations)
    else:
        raise ValueError(f"Operación morfológica desconocida: {operation}")

    return result


def find_main_contour(
    binary: np.ndarray,
    min_area: float = 100.0,
    max_area_ratio: float = 0.95
) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
    """Encuentra el contorno principal (mayor área válida) en la máscara binaria.

    Args:
        binary: Imagen binaria (objeto blanco, fondo negro).
        min_area: Área mínima para considerar un contorno válido.
        max_area_ratio: Ratio máximo de área respecto a la imagen completa.

    Returns:
        main_contour: Contorno principal (N, 1, 2) o None.
        all_contours: Lista de todos los contornos encontrados.
    """
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, []

    img_area = binary.shape[0] * binary.shape[1]
    max_area_allowed = img_area * max_area_ratio

    valid_contours = [
        cnt for cnt in contours
        if min_area <= cv2.contourArea(cnt) <= max_area_allowed
    ]

    if not valid_contours:
        return None, contours

    # Seleccionar el de mayor área
    main_contour = max(valid_contours, key=cv2.contourArea)
    return main_contour, contours


def compute_centroid(contour: np.ndarray) -> Tuple[float, float]:
    """Calcula el centroide (momentos) de un contorno.

    Args:
        contour: Contorno (N, 1, 2).

    Returns:
        (cx, cy): Coordenadas del centroide.
    """
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        # Fallback: bounding rect center
        x, y, w, h = cv2.boundingRect(contour)
        return float(x + w / 2), float(y + h / 2)

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    return float(cx), float(cy)


def compute_shape_descriptors(contour: np.ndarray) -> dict:
    """Calcula descriptores de forma del contorno principal.

    Args:
        contour: Contorno principal.

    Returns:
        Diccionario con área, perímetro, circularidad, bounding box, etc.
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    circularity = 0.0
    if perimeter > 0:
        circularity = 4.0 * np.pi * area / (perimeter ** 2)

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / h if h > 0 else 0.0

    # Rectángulo mínimo rotado
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect)
    box = np.intp(box)

    return {
        "area_px": float(area),
        "perimeter_px": float(perimeter),
        "circularity": float(circularity),
        "bbox": (x, y, w, h),
        "aspect_ratio": aspect_ratio,
        "min_area_rect": {
            "center": tuple(map(float, rect[0])),
            "size": tuple(map(float, rect[1])),
            "angle": float(rect[2])
        },
        "min_area_rect_box": box
    }


def create_mask_from_contour(
    image_shape: Tuple[int, int],
    contour: np.ndarray
) -> np.ndarray:
    """Crea una máscara binaria rellenando el contorno.

    Args:
        image_shape: (height, width) de la imagen.
        contour: Contorno a rellenar.

    Returns:
        Máscara binaria (0/255).
    """
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    return mask


def segment_gear(
    image: np.ndarray,
    blur_kernel: Tuple[int, int] = (5, 5),
    blur_sigma: float = 1.0,
    binarize_method: str = "otsu",
    invert: bool = False,
    morph_operation: str = "close",
    morph_kernel: int = 5,
    morph_iterations: int = 1,
    min_area: float = 100.0,
    max_area_ratio: float = 0.95
) -> SegmentationResult:
    """Pipeline completo de segmentación para engranajes.

    Args:
        image: Imagen de entrada (BGR o gris).
        blur_kernel: Kernel para Gaussian Blur.
        blur_sigma: Sigma para Gaussian Blur.
        binarize_method: Método de umbralización.
        invert: Invertir máscara (True para backlight: engranaje oscuro sobre fondo claro).
        morph_operation: Operación morfológica.
        morph_kernel: Tamaño kernel morfológico.
        morph_iterations: Iteraciones morfológicas.
        min_area: Área mínima de contorno válido.
        max_area_ratio: Ratio máximo de área.

    Returns:
        SegmentationResult con contorno, centroide, máscara y descriptores.
    """
    try:
        # 1. Preprocesamiento
        gray = preprocess_image(image, blur_kernel, blur_sigma)

        # 2. Binarización
        binary = binarize_image(gray, method=binarize_method, invert=invert)

        # 3. Morfología
        binary = apply_morphology(binary, morph_operation, morph_kernel, cv2.MORPH_ELLIPSE, morph_iterations)

        # 4. Extracción de contorno principal
        main_contour, all_contours = find_main_contour(binary, min_area, max_area_ratio)

        if main_contour is None:
            return SegmentationResult(
                success=False,
                message="No se encontró contorno válido en la imagen.",
                details={"num_contours_found": len(all_contours)}
            )

        # 5. Centroide y descriptores
        centroid = compute_centroid(main_contour)
        descriptors = compute_shape_descriptors(main_contour)
        mask = create_mask_from_contour(image.shape, main_contour)

        return SegmentationResult(
            success=True,
            message=f"Segmentación exitosa. Área: {descriptors['area_px']:.0f} px², Circularidad: {descriptors['circularity']:.3f}",
            contour=main_contour,
            centroid=centroid,
            mask=mask,
            bbox=descriptors["bbox"],
            area_px=descriptors["area_px"],
            perimeter_px=descriptors["perimeter_px"],
            circularity=descriptors["circularity"],
            details={
                "num_contours_total": len(all_contours),
                "descriptors": descriptors,
                "binarize_method": binarize_method,
                "invert": invert
            }
        )

    except Exception as e:
        return SegmentationResult(
            success=False,
            message=f"Error en segmentación: {str(e)}",
            details={"error": str(e)}
        )


def refine_contour_approximation(
    contour: np.ndarray,
    epsilon_factor: float = 0.001
) -> np.ndarray:
    """Aproxima el contorno con polígono de Douglas-Peucker para suavizar.

    Args:
        contour: Contorno original.
        epsilon_factor: Factor de precisión (fracción del perímetro).

    Returns:
        Contorno aproximado.
    """
    peri = cv2.arcLength(contour, True)
    epsilon = epsilon_factor * peri
    approx = cv2.approxPolyDP(contour, epsilon, True)
    return approx