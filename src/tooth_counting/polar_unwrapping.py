"""Método A: Conteo de dientes por Desenrollado Polar (Polar Unwrapping).

Transforma el contorno a coordenadas polares y detecta picos en el perfil radial.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import cv2
from scipy.signal import find_peaks


@dataclass
class PolarUnwrappingResult:
    """Resultado del conteo por desenrollado polar."""
    success: bool
    message: str
    teeth_count: int = 0
    radial_profile: Optional[np.ndarray] = None
    angles: Optional[np.ndarray] = None
    peak_indices: Optional[np.ndarray] = None
    peak_angles: Optional[np.ndarray] = None
    peak_prominences: Optional[np.ndarray] = None
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def contour_to_polar(
    contour: np.ndarray,
    center: Tuple[float, float],
    num_angles: int = 3600
) -> Tuple[np.ndarray, np.ndarray]:
    """Convierte un contorno cartesiano a perfil radial polar r(θ).

    Args:
        contour: Contorno (N, 1, 2) o (N, 2).
        center: Centroide (cx, cy).
        num_angles: Número de muestras angulares uniformes.

    Returns:
        angles: Array de ángulos en radianes [0, 2π).
        radial_profile: Radio correspondiente a cada ángulo.
    """
    # Asegurar forma (N, 2)
    if contour.ndim == 3:
        pts = contour.reshape(-1, 2).astype(np.float32)
    else:
        pts = contour.astype(np.float32)

    cx, cy = center
    # Coordenadas relativas al centro
    rel_pts = pts - np.array([cx, cy])

    # Convertir a polares
    radii = np.sqrt(rel_pts[:, 0]**2 + rel_pts[:, 1]**2)
    angles = np.arctan2(rel_pts[:, 1], rel_pts[:, 0])
    # Normalizar a [0, 2π)
    angles = np.mod(angles, 2 * np.pi)

    # Ordenar por ángulo
    sort_idx = np.argsort(angles)
    angles = angles[sort_idx]
    radii = radii[sort_idx]

    # Interpolar a grid angular uniforme
    uniform_angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
    # Usar interp1d para interpolar
    from scipy.interpolate import interp1d

    # Manejar el wrap-around: duplicar primer/último punto
    angles_wrapped = np.concatenate([angles, [angles[0] + 2 * np.pi]])
    radii_wrapped = np.concatenate([radii, [radii[0]]])

    interp_func = interp1d(angles_wrapped, radii_wrapped, kind='linear', bounds_error=False, fill_value="extrapolate")
    uniform_radii = interp_func(uniform_angles)

    return uniform_angles, uniform_radii


def warp_polar_image(
    image: np.ndarray,
    center: Tuple[float, float],
    max_radius: float,
    output_height: int = 512,
    output_width: int = 360
) -> np.ndarray:
    """Aplica transformación polar a la imagen completa usando cv2.warpPolar.

    Args:
        image: Imagen de entrada (gris o binaria).
        center: Centro de la transformación (cx, cy).
        max_radius: Radio máximo a incluir.
        output_height: Alto de la imagen polar (eje radial).
        output_width: Ancho de la imagen polar (eje angular, 360°).

    Returns:
        Imagen desenrollada (output_height x output_width).
    """
    # cv2.warpPolar espera (center_x, center_y) y dsize = (width, height)
    # flags: WARP_POLAR_LINEAR + WARP_INVERSE_MAP para forward mapping
    flags = cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP
    polar_img = cv2.warpPolar(
        image,
        dsize=(output_width, output_height),
        center=center,
        maxRadius=max_radius,
        flags=flags
    )
    return polar_img


def extract_radial_profile_from_polar(
    polar_image: np.ndarray,
    method: str = "max"
) -> np.ndarray:
    """Extrae el perfil radial 1D de la imagen polar.

    Args:
        polar_image: Imagen polar (H x W) donde filas = radio, columnas = ángulo.
        method: "max", "mean", "median" para colapsar el eje radial.

    Returns:
        Perfil 1D de longitud W (muestras angulares).
    """
    if method == "max":
        profile = np.max(polar_image, axis=0)
    elif method == "mean":
        profile = np.mean(polar_image, axis=0)
    elif method == "median":
        profile = np.median(polar_image, axis=0)
    else:
        raise ValueError(f"Método de extracción desconocido: {method}")

    return profile.astype(np.float32)


def detect_peaks_in_profile(
    profile: np.ndarray,
    min_distance: int = 5,
    prominence_factor: float = 0.15,
    height_factor: float = 0.1
) -> Tuple[np.ndarray, dict]:
    """Detecta picos en el perfil radial usando find_peaks de SciPy.

    Args:
        profile: Perfil radial 1D.
        min_distance: Distancia mínima entre picos (en muestras angulares).
        prominence_factor: Factor de prominencia relativa al rango dinámico.
        height_factor: Factor de altura mínima relativa al rango dinámico.

    Returns:
        peak_indices: Índices de los picos detectados.
        properties: Propiedades de los picos (prominences, heights, etc.).
    """
    # Normalizar perfil a [0, 1] para parámetros robustos
    p_min, p_max = np.min(profile), np.max(profile)
    dynamic_range = p_max - p_min

    if dynamic_range == 0:
        return np.array([], dtype=int), {}

    prominence = prominence_factor * dynamic_range
    height = p_min + height_factor * dynamic_range

    # Suavizado ligero para reducir ruido de cuantización
    from scipy.ndimage import gaussian_filter1d
    smooth_profile = gaussian_filter1d(profile, sigma=1.0)

    peaks, properties = find_peaks(
        smooth_profile,
        distance=min_distance,
        prominence=prominence,
        height=height
    )

    return peaks, properties


def count_teeth_polar_unwrapping(
    contour: np.ndarray,
    centroid: Tuple[float, float],
    image: Optional[np.ndarray] = None,
    num_angles: int = 3600,
    min_distance: int = 5,
    prominence_factor: float = 0.15,
    height_factor: float = 0.1,
    use_image_warp: bool = True,
    max_radius_factor: float = 1.1
) -> PolarUnwrappingResult:
    """Conteo principal por desenrollado polar (Método A).

    Args:
        contour: Contorno principal del engranaje.
        centroid: Centroide (cx, cy).
        image: Imagen original opcional para warpPolar (mejor que solo contorno).
        num_angles: Resolución angular.
        min_distance: Distancia mínima entre picos.
        prominence_factor: Factor de prominencia.
        height_factor: Factor de altura mínima.
        use_image_warp: Si True y hay imagen, usa cv2.warpPolar (más robusto).
        max_radius_factor: Factor para max_radius en warpPolar.

    Returns:
        PolarUnwrappingResult con conteo y perfil radial.
    """
    try:
        cx, cy = centroid

        if use_image_warp and image is not None:
            # Usar imagen completa para mayor robustez
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            # Estimar radio máximo desde contorno
            if contour.ndim == 3:
                pts = contour.reshape(-1, 2)
            else:
                pts = contour
            radii = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
            max_radius = float(np.max(radii) * max_radius_factor)

            # Transformación polar de la imagen
            polar_img = warp_polar_image(gray, (cx, cy), max_radius,
                                         output_height=512, output_width=num_angles)

            # Extraer perfil radial (máximo a lo largo del radio)
            profile = extract_radial_profile_from_polar(polar_img, method="max")
            angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)

        else:
            # Usar solo el contorno (más rápido, menos robusto a ruido)
            angles, profile = contour_to_polar(contour, centroid, num_angles)

        # Detectar picos
        peaks, properties = detect_peaks_in_profile(
            profile, min_distance, prominence_factor, height_factor
        )

        teeth_count = len(peaks)
        peak_angles = angles[peaks] if len(peaks) > 0 else np.array([])
        peak_prominences = properties.get("prominences", np.array([]))

        if teeth_count == 0:
            return PolarUnwrappingResult(
                success=False,
                message="No se detectaron picos en el perfil polar.",
                teeth_count=0,
                radial_profile=profile,
                angles=angles,
                details={"profile_range": (float(np.min(profile)), float(np.max(profile)))}
            )

        return PolarUnwrappingResult(
            success=True,
            message=f"Conteo polar exitoso: Z = {teeth_count}",
            teeth_count=teeth_count,
            radial_profile=profile,
            angles=angles,
            peak_indices=peaks,
            peak_angles=peak_angles,
            peak_prominences=peak_prominences,
            details={
                "num_angles": num_angles,
                "min_distance": min_distance,
                "prominence_factor": prominence_factor,
                "height_factor": height_factor,
                "used_image_warp": use_image_warp and image is not None,
                "peak_properties": properties
            }
        )

    except Exception as e:
        return PolarUnwrappingResult(
            success=False,
            message=f"Error en conteo polar: {str(e)}",
            details={"error": str(e)}
        )