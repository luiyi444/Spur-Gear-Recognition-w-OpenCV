"""Método B: Conteo de dientes por Análisis Geométrico y Casco Convexo.

Calcula el casco convexo, analiza defectos de convexidad y detecta vértices de crestas.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import cv2

from segmentation.segmenter import compute_centroid


@dataclass
class ConvexHullResult:
    """Resultado del conteo por casco convexo y defectos."""
    success: bool
    message: str
    teeth_count: int = 0
    hull: Optional[np.ndarray] = None
    hull_indices: Optional[np.ndarray] = None
    defects: Optional[np.ndarray] = None
    tip_indices: Optional[np.ndarray] = None
    tip_points: Optional[np.ndarray] = None
    valley_indices: Optional[np.ndarray] = None
    valley_points: Optional[np.ndarray] = None
    radial_distances: Optional[np.ndarray] = None
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def compute_convex_hull(contour: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula el casco convexo del contorno.

    Args:
        contour: Contorno (N, 1, 2) o (N, 2).

    Returns:
        hull: Puntos del casco convexo (M, 1, 2).
        hull_indices: Índices de los puntos del contorno original que forman el casco.
    """
    if contour.ndim == 3:
        cnt = contour
    else:
        cnt = contour.reshape(-1, 1, 2)

    # returnPoints=False devuelve índices, True devuelve coordenadas
    hull_indices = cv2.convexHull(cnt, returnPoints=False)
    hull_points = cv2.convexHull(cnt, returnPoints=True)

    return hull_points, hull_indices.flatten()


def compute_convexity_defects(
    contour: np.ndarray,
    hull_indices: np.ndarray
) -> Optional[np.ndarray]:
    """Calcula los defectos de convexidad (indentaciones).

    Args:
        contour: Contorno original.
        hull_indices: Índices del casco convexo.

    Returns:
        Array de defectos (N, 4): [start_idx, end_idx, farthest_idx, depth]
        o None si no hay defectos.
    """
    if contour.ndim == 3:
        cnt = contour
    else:
        cnt = contour.reshape(-1, 1, 2)

    if len(hull_indices) < 3:
        return None

    defects = cv2.convexityDefects(cnt, hull_indices.reshape(-1, 1))
    return defects


def filter_significant_defects(
    defects: np.ndarray,
    contour: np.ndarray,
    min_depth_ratio: float = 0.03,
    max_depth_ratio: float = 0.5,
    min_angle_deg: float = 20.0,
    max_angle_deg: float = 160.0
) -> List[dict]:
    """Filtra defectos significativos que corresponden a valles entre dientes.

    Args:
        defects: Array de defectos de cv2.convexityDefects.
        contour: Contorno original.
        min_depth_ratio: Profundidad mínima como fracción del radio aproximado.
        max_depth_ratio: Profundidad máxima (filtrar ruido grande).
        min_angle_deg: Ángulo mínimo del defecto (grados).
        max_angle_deg: Ángulo máximo del defecto (grados).

    Returns:
        Lista de diccionarios con defectos válidos y sus propiedades.
    """
    if defects is None or len(defects) == 0:
        return []

    if contour.ndim == 3:
        pts = contour.reshape(-1, 2)
    else:
        pts = contour

    # Estimar radio aproximado del engranaje
    centroid = np.mean(pts, axis=0)
    radii = np.sqrt(np.sum((pts - centroid)**2, axis=1))
    approx_radius = np.median(radii)

    min_depth = min_depth_ratio * approx_radius
    max_depth = max_depth_ratio * approx_radius

    valid_defects = []
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i]
        start_pt = pts[s]
        end_pt = pts[e]
        far_pt = pts[f]
        depth = d / 256.0  # cv2 devuelve depth * 256

        # Filtrar por profundidad
        if depth < min_depth or depth > max_depth:
            continue

        # Calcular ángulo en el vértice del valle (punto far)
        v1 = start_pt - far_pt
        v2 = end_pt - far_pt
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            continue

        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_angle))

        if angle_deg < min_angle_deg or angle_deg > max_angle_deg:
            continue

        valid_defects.append({
            "start_idx": int(s),
            "end_idx": int(e),
            "far_idx": int(f),
            "depth": float(depth),
            "angle_deg": float(angle_deg),
            "start_point": start_pt,
            "end_point": end_pt,
            "valley_point": far_pt
        })

    return valid_defects


def find_tooth_tips_from_hull(
    contour: np.ndarray,
    hull_indices: np.ndarray,
    centroid: Tuple[float, float],
    valid_defects: List[dict]
) -> Tuple[np.ndarray, np.ndarray]:
    """Identifica las puntas de dientes usando máximos radiales en el contorno.

    Los valles ya están dados por los defectos. Las puntas son máximos locales
    de la distancia radial en el contorno original, entre valles consecutivos.

    Args:
        contour: Contorno original.
        hull_indices: Índices del casco convexo (ordenados).
        centroid: Centroide del engranaje.
        valid_defects: Defectos válidos filtrados (valles).

    Returns:
        tip_indices: Índices en el contorno original de las puntas.
        tip_points: Coordenadas de las puntas.
    """
    if contour.ndim == 3:
        pts = contour.reshape(-1, 2)
    else:
        pts = contour

    cx, cy = centroid
    # Calcular distancias radiales de TODO el contorno
    radii = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)

    # Usar los valles (far_idx de defectos) para segmentar el contorno en sectores
    # y encontrar el máximo radial en cada sector
    if not valid_defects:
        return np.array([], dtype=int), np.array([])

    valley_indices = sorted([d["far_idx"] for d in valid_defects])
    n = len(pts)
    tip_indices = []

    # Para cada par de valles consecutivos (circular), buscar máximo radial
    for i in range(len(valley_indices)):
        v_start = valley_indices[i]
        v_end = valley_indices[(i + 1) % len(valley_indices)]

        # Manejar wrap-around
        if v_end > v_start:
            sector_radii = radii[v_start:v_end]
            sector_indices = np.arange(v_start, v_end)
        else:
            sector_radii = np.concatenate([radii[v_start:], radii[:v_end]])
            sector_indices = np.concatenate([np.arange(v_start, n), np.arange(0, v_end)])

        if len(sector_radii) > 0:
            max_idx_local = np.argmax(sector_radii)
            tip_indices.append(int(sector_indices[max_idx_local]))

    tip_indices = np.array(tip_indices, dtype=int)
    tip_points = pts[tip_indices]

    return tip_indices, tip_points


def count_teeth_convex_hull(
    contour: np.ndarray,
    min_depth_ratio: float = 0.03,
    max_depth_ratio: float = 0.5,
    min_angle_deg: float = 20.0,
    max_angle_deg: float = 160.0
) -> ConvexHullResult:
    """Conteo principal por casco convexo y defectos de convexidad (Método B).

    Args:
        contour: Contorno principal del engranaje.
        min_depth_ratio: Profundidad mínima relativa al radio.
        max_depth_ratio: Profundidad máxima relativa al radio.
        min_angle_deg: Ángulo mínimo del valle.
        max_angle_deg: Ángulo máximo del valle.

    Returns:
        ConvexHullResult con conteo y geometría.
    """
    try:
        # 1. Casco convexo
        hull_points, hull_indices = compute_convex_hull(contour)

        # 2. Defectos de convexidad
        defects = compute_convexity_defects(contour, hull_indices)

        # 3. Filtrar defectos significativos (valles entre dientes)
        valid_defects = filter_significant_defects(
            defects, contour, min_depth_ratio, max_depth_ratio,
            min_angle_deg, max_angle_deg
        )

        # 4. Encontrar puntas de dientes (máximos radiales en vértices del hull)
        centroid = compute_centroid(contour)
        tip_indices, tip_points = find_tooth_tips_from_hull(contour, hull_indices, centroid, valid_defects)

        # 5. Contar: número de puntas = número de dientes
        # Alternativamente: número de valles válidos = número de dientes
        # Usamos el que sea más consistente
        num_tips = len(tip_indices)
        num_valleys = len(valid_defects)

        # Heurística: en un engranaje ideal, tips == valleys == Z
        # Si difieren, usar el más probable (promedio redondeado)
        if num_tips == num_valleys:
            teeth_count = num_tips
        else:
            # Usar el que esté más cerca de un número entero razonable
            # y que sea consistente con la geometría
            teeth_count = round((num_tips + num_valleys) / 2)

        if teeth_count == 0:
            return ConvexHullResult(
                success=False,
                message="No se detectaron dientes (cero puntas y valles).",
                teeth_count=0,
                hull=hull_points,
                hull_indices=hull_indices,
                defects=defects,
                details={
                    "num_hull_vertices": len(hull_indices),
                    "num_raw_defects": len(defects) if defects is not None else 0,
                    "num_valid_defects": len(valid_defects)
                }
            )

        # Extraer puntos de valle para visualización
        valley_points = np.array([d["valley_point"] for d in valid_defects]) if valid_defects else np.array([])
        valley_indices = np.array([d["far_idx"] for d in valid_defects]) if valid_defects else np.array([])

        return ConvexHullResult(
            success=True,
            message=f"Conteo hull exitoso: Z = {teeth_count} (puntas={num_tips}, valles={num_valleys})",
            teeth_count=teeth_count,
            hull=hull_points,
            hull_indices=hull_indices,
            defects=defects,
            tip_indices=tip_indices,
            tip_points=tip_points,
            valley_indices=valley_indices,
            valley_points=valley_points,
            radial_distances=compute_radial_distances(contour, centroid),
            details={
                "num_hull_vertices": len(hull_indices),
                "num_raw_defects": len(defects) if defects is not None else 0,
                "num_valid_defects": len(valid_defects),
                "num_tips": num_tips,
                "num_valleys": num_valleys,
                "defect_params": {
                    "min_depth_ratio": min_depth_ratio,
                    "max_depth_ratio": max_depth_ratio,
                    "min_angle_deg": min_angle_deg,
                    "max_angle_deg": max_angle_deg
                }
            }
        )

    except Exception as e:
        return ConvexHullResult(
            success=False,
            message=f"Error en conteo hull: {str(e)}",
            details={"error": str(e)}
        )


def compute_radial_distances(
    contour: np.ndarray,
    centroid: Tuple[float, float]
) -> np.ndarray:
    """Calcula las distancias radiales de cada punto del contorno al centroide.

    Args:
        contour: Contorno (N, 1, 2) o (N, 2).
        centroid: Centroide (cx, cy).

    Returns:
        Array de distancias radiales.
    """
    if contour.ndim == 3:
        pts = contour.reshape(-1, 2)
    else:
        pts = contour

    cx, cy = centroid
    distances = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
    return distances