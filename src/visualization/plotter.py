"""Módulo de visualización: generación de plots, anotaciones y máscaras explicativas.

Genera las salidas visuales requeridas en AGENT.md sección 8.1.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Backend no interactivo
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path


@dataclass
class VisualizationResult:
    """Resultado de la visualización con rutas de archivos generados."""
    success: bool
    message: str
    output_paths: Dict[str, str] = None
    figures: List[Any] = None

    def __post_init__(self):
        if self.output_paths is None:
            self.output_paths = {}
        if self.figures is None:
            self.figures = []


def draw_contour_and_centroid(
    image: np.ndarray,
    contour: np.ndarray,
    centroid: Tuple[float, float],
    color_contour: Tuple[int, int, int] = (0, 255, 0),
    color_centroid: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2
) -> np.ndarray:
    """Dibuja contorno y centroide sobre la imagen.

    Args:
        image: Imagen base (BGR o gris).
        contour: Contorno principal.
        centroid: Centroide (cx, cy).
        color_contour: Color BGR del contorno.
        color_centroid: Color BGR del centroide.
        thickness: Grosor de línea.

    Returns:
        Imagen anotada (BGR).
    """
    if len(image.shape) == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()

    # Dibujar contorno
    cv2.drawContours(vis, [contour], -1, color_contour, thickness)

    # Dibujar centroide
    cx, cy = map(int, centroid)
    cv2.circle(vis, (cx, cy), 5, color_centroid, -1)
    cv2.drawMarker(vis, (cx, cy), color_centroid, cv2.MARKER_CROSS, 20, 2)

    return vis


def draw_tooth_numbers(
    image: np.ndarray,
    contour: np.ndarray,
    centroid: Tuple[float, float],
    teeth_count: int,
    method: str = "polar",
    polar_result: Optional[Any] = None,
    hull_result: Optional[Any] = None,
    color: Tuple[int, int, int] = (255, 255, 0),
    font_scale: float = 0.5
) -> np.ndarray:
    """Numera cada diente detectado (1 a Z) en la imagen.

    Args:
        image: Imagen base.
        contour: Contorno.
        centroid: Centroide.
        teeth_count: Número de dientes.
        method: "polar" o "hull" para elegir origen de ángulos.
        polar_result: Resultado del método polar (opcional).
        hull_result: Resultado del método hull (opcional).
        color: Color BGR del texto.
        font_scale: Escala de fuente.

    Returns:
        Imagen con números de dientes.
    """
    if len(image.shape) == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()

    cx, cy = centroid

    # Obtener ángulos de las crestas/puntas
    if method == "polar" and polar_result is not None and polar_result.peak_angles is not None:
        angles = polar_result.peak_angles
        # Radio para colocar texto: radio exterior + margen
        if contour.ndim == 3:
            pts = contour.reshape(-1, 2)
        else:
            pts = contour
        radii = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
        r_text = np.max(radii) + 15
    elif method == "hull" and hull_result is not None and hull_result.tip_points is not None:
        # Calcular ángulos de las puntas
        tips = hull_result.tip_points
        dx = tips[:, 0] - cx
        dy = tips[:, 1] - cy
        angles = np.arctan2(dy, dx)
        angles = np.mod(angles, 2 * np.pi)
        # Ordenar por ángulo
        sort_idx = np.argsort(angles)
        angles = angles[sort_idx]
        r_text = np.max(np.sqrt(dx**2 + dy**2)) + 15
    else:
        # Fallback: distribución uniforme
        angles = np.linspace(0, 2 * np.pi, teeth_count, endpoint=False)
        if contour.ndim == 3:
            pts = contour.reshape(-1, 2)
        else:
            pts = contour
        radii = np.sqrt((pts[:, 0] - cx)**2 + (pts[:, 1] - cy)**2)
        r_text = np.max(radii) + 15

    # Dibujar números
    for i, angle in enumerate(angles):
        x = int(cx + r_text * np.cos(angle))
        y = int(cy + r_text * np.sin(angle))
        cv2.putText(vis, str(i + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 1, cv2.LINE_AA)

    return vis


def draw_pitch_circle(
    image: np.ndarray,
    centroid: Tuple[float, float],
    pitch_diameter_mm: float,
    px_per_mm: float,
    color: Tuple[int, int, int] = (255, 0, 255),
    thickness: int = 2,
    linestyle: str = "dashed"
) -> np.ndarray:
    """Dibuja el círculo del diámetro primitivo (paso) sobre el engranaje.

    Args:
        image: Imagen base.
        centroid: Centroide.
        pitch_diameter_mm: Diámetro primitivo en mm.
        px_per_mm: Factor de calibración.
        color: Color BGR.
        thickness: Grosor.
        linestyle: "solid", "dashed", "dotted".

    Returns:
        Imagen con círculo de paso.
    """
    if len(image.shape) == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()

    cx, cy = map(int, centroid)
    radius_px = int((pitch_diameter_mm / 2.0) * px_per_mm)

    if linestyle == "dashed":
        # Dibujar círculo punteado manualmente
        for angle in np.arange(0, 360, 10):
            start_angle = angle
            end_angle = angle + 5
            cv2.ellipse(vis, (cx, cy), (radius_px, radius_px), 0,
                       start_angle, end_angle, color, thickness)
    elif linestyle == "dotted":
        for angle in np.arange(0, 360, 15):
            x = int(cx + radius_px * np.cos(np.radians(angle)))
            y = int(cy + radius_px * np.sin(np.radians(angle)))
            cv2.circle(vis, (x, y), max(1, thickness), color, -1)
    else:
        cv2.circle(vis, (cx, cy), radius_px, color, thickness)

    return vis


def draw_radial_profile_comparison(
    polar_result: Any,
    hull_result: Any,
    output_path: str,
    title: str = "Comparativa Perfil Radial: Polar vs Hull"
) -> plt.Figure:
    """Genera gráfico comparativo del perfil radial 1D (Polar vs Hull).

    Args:
        polar_result: Resultado del método polar.
        hull_result: Resultado del método hull.
        output_path: Ruta para guardar la figura.
        title: Título del gráfico.

    Returns:
        Figura de matplotlib.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Subplot 1: Perfil polar
    if polar_result.radial_profile is not None and polar_result.angles is not None:
        angles_deg = np.degrees(polar_result.angles)
        ax1 = axes[0]
        ax1.plot(angles_deg, polar_result.radial_profile, 'b-', linewidth=0.8, label='Perfil Polar')
        if polar_result.peak_angles is not None and len(polar_result.peak_angles) > 0:
            peak_deg = np.degrees(polar_result.peak_angles)
            # Interpolar valores radiales en picos
            from scipy.interpolate import interp1d
            interp = interp1d(polar_result.angles, polar_result.radial_profile, kind='linear', bounds_error=False, fill_value="extrapolate")
            peak_radii = interp(polar_result.peak_angles)
            ax1.plot(peak_deg, peak_radii, 'ro', markersize=6, label=f'Picos (Z={polar_result.teeth_count})')
        ax1.set_ylabel('Radio (px)')
        ax1.set_title('Método A: Desenrollado Polar')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

    # Subplot 2: Distancias radiales hull / defectos
    if hull_result.radial_distances is not None:
        ax2 = axes[1]
        # Para hull, usar distancias radiales del contorno
        # Generar ángulos correspondientes
        n = len(hull_result.radial_distances)
        angles_deg = np.linspace(0, 360, n, endpoint=False)
        ax2.plot(angles_deg, hull_result.radial_distances, 'g-', linewidth=0.8, label='Distancias Radiales')
        if hull_result.valley_points is not None and len(hull_result.valley_points) > 0:
            # Marcar valles
            pass
        ax2.set_xlabel('Ángulo (grados)')
        ax2.set_ylabel('Radio (px)')
        ax2.set_title('Método B: Análisis Radial (Hull)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def create_annotated_visualization(
    image: np.ndarray,
    contour: np.ndarray,
    centroid: Tuple[float, float],
    teeth_count: int,
    pitch_diameter_mm: float,
    px_per_mm: float,
    polar_result: Optional[Any] = None,
    hull_result: Optional[Any] = None,
    output_path: str = "output/gear_annotated.png"
) -> np.ndarray:
    """Crea la visualización completa anotada (imagen única con todo).

    Args:
        image: Imagen original.
        contour: Contorno principal.
        centroid: Centroide.
        teeth_count: Z final validado.
        pitch_diameter_mm: Diámetro primitivo ISO.
        px_per_mm: Factor de calibración.
        polar_result: Resultado método polar.
        hull_result: Resultado método hull.
        output_path: Ruta de salida.

    Returns:
        Imagen anotada completa.
    """
    vis = image.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # 1. Contorno y centroide
    vis = draw_contour_and_centroid(vis, contour, centroid)

    # 2. Números de dientes (usar polar si disponible, sino hull)
    method = "polar" if polar_result and polar_result.success else "hull"
    vis = draw_tooth_numbers(vis, contour, centroid, teeth_count, method, polar_result, hull_result)

    # 3. Círculo de paso (diámetro primitivo)
    vis = draw_pitch_circle(vis, centroid, pitch_diameter_mm, px_per_mm)

    # 4. Texto informativo
    cx, cy = map(int, centroid)
    info_lines = [
        f"Z = {teeth_count}",
        f"d = {pitch_diameter_mm:.2f} mm",
        f"px/mm = {px_per_mm:.2f}"
    ]
    for i, line in enumerate(info_lines):
        y_pos = cy - 60 + i * 25
        cv2.putText(vis, line, (cx - 80, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, line, (cx - 80, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    # Guardar
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, vis)

    return vis


def generate_report_figure(
    polar_result: Any,
    hull_result: Any,
    cross_val_result: Any,
    metrology_result: Any,
    iso_result: Any,
    output_path: str = "output/gear_report.png"
) -> plt.Figure:
    """Genera figura de reporte completo tipo dashboard.

    Args:
        polar_result: Resultado polar.
        hull_result: Resultado hull.
        cross_val_result: Validación cruzada.
        metrology_result: Metrología.
        iso_result: Corrección ISO.
        output_path: Ruta de salida.

    Returns:
        Figura matplotlib.
    """
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Perfil polar (grande, ocupa 2 columnas)
    ax1 = fig.add_subplot(gs[0, :2])
    if polar_result.radial_profile is not None and polar_result.angles is not None:
        angles_deg = np.degrees(polar_result.angles)
        ax1.plot(angles_deg, polar_result.radial_profile, 'b-', linewidth=0.7)
        if polar_result.peak_angles is not None:
            peak_deg = np.degrees(polar_result.peak_angles)
            from scipy.interpolate import interp1d
            interp = interp1d(polar_result.angles, polar_result.radial_profile, bounds_error=False, fill_value="extrapolate")
            peak_r = interp(polar_result.peak_angles)
            ax1.plot(peak_deg, peak_r, 'ro', markersize=5)
    ax1.set_title(f'Método A: Polar Unwrapping (Z={polar_result.teeth_count})')
    ax1.set_ylabel('Radio (px)')
    ax1.grid(True, alpha=0.3)

    # 2. Estado de validación
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    status_color = {'VALIDATED': 'green', 'WARNING': 'orange', 'INCONSISTENT': 'red', 'ERROR': 'red'}
    color = status_color.get(cross_val_result.status.value, 'black')
    ax2.text(0.5, 0.8, 'VALIDACIÓN CRUZADA', ha='center', fontsize=12, weight='bold', transform=ax2.transAxes)
    ax2.text(0.5, 0.6, f'ΔZ = {cross_val_result.delta_z}', ha='center', fontsize=14, transform=ax2.transAxes)
    ax2.text(0.5, 0.4, f'Z_polar = {cross_val_result.z_polar}', ha='center', fontsize=11, transform=ax2.transAxes)
    ax2.text(0.5, 0.3, f'Z_hull = {cross_val_result.z_hull}', ha='center', fontsize=11, transform=ax2.transAxes)
    ax2.text(0.5, 0.15, f'Z_final = {cross_val_result.z_final}', ha='center', fontsize=14, weight='bold', color=color, transform=ax2.transAxes)
    ax2.text(0.5, 0.02, cross_val_result.status.value, ha='center', fontsize=11, color=color, transform=ax2.transAxes)

    # 3. Tabla de resultados ISO
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')
    if iso_result.success:
        table_data = [
            ['Parámetro', 'Medido (mm)', 'ISO Teórico (mm)', 'Error (%)'],
            ['Módulo (m)', f'{iso_result.module_calculated:.4f}', f'{iso_result.module_iso:.4f}', f'{iso_result.module_deviation_pct:.2f}'],
            ['Diám. Primitivo (d)', f'{iso_result.pitch_diameter_measured:.3f}', f'{iso_result.pitch_diameter_iso:.3f}', f'{iso_result.pitch_diameter_error_pct:.2f}'],
            ['Diám. Exterior (da)', f'{iso_result.tip_diameter_measured:.3f}', f'{iso_result.tip_diameter_iso:.3f}', f'{iso_result.tip_diameter_error_pct:.2f}'],
            ['Diám. Raíz (df)', f'{iso_result.root_diameter_measured:.3f}', f'{iso_result.root_diameter_iso:.3f}', f'{iso_result.root_diameter_error_pct:.2f}'],
            ['Paso Circular (p)', '-', f'{iso_result.circular_pitch_iso:.3f}', '-'],
        ]
        table = ax3.table(cellText=table_data[1:], colLabels=table_data[0],
                          cellLoc='center', loc='center', colWidths=[0.2, 0.2, 0.2, 0.2])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        for i in range(len(table_data)):
            for j in range(4):
                cell = table[(i, j)]
                if i == 0:
                    cell.set_facecolor('#4472C4')
                    cell.set_text_props(color='white', weight='bold')
                elif i == len(table_data) - 1:
                    cell.set_facecolor('#D9E2F3')
    ax3.set_title('Resultados Metrológicos y Corrección ISO 54', fontsize=12, pad=20)

    # 4. Perfil radial hull / defectos
    ax4 = fig.add_subplot(gs[2, :2])
    if hull_result.radial_distances is not None and len(hull_result.radial_distances) > 0:
        n = len(hull_result.radial_distances)
        angles_deg = np.linspace(0, 360, n, endpoint=False)
        ax4.plot(angles_deg, hull_result.radial_distances, 'g-', linewidth=0.7, label='Dist. radial')
        if hull_result.valley_indices is not None and len(hull_result.valley_indices) > 0:
            valley_angles = angles_deg[hull_result.valley_indices]
            valley_radii = hull_result.radial_distances[hull_result.valley_indices]
            ax4.plot(valley_angles, valley_radii, 'ro', markersize=4, label='Valles')
        ax4.legend()
    else:
        ax4.text(0.5, 0.5, 'Datos radiales no disponibles', ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title(f'Método B: Convex Hull Analysis (Z={hull_result.teeth_count})')
    ax4.set_xlabel('Ángulo (grados)')
    ax4.set_ylabel('Radio (px)')
    ax4.grid(True, alpha=0.3)

    # 5. Resumen textual
    ax5 = fig.add_subplot(gs[2, 2])
    ax5.axis('off')
    summary = f"""RESUMEN
Z final: {cross_val_result.z_final}
Módulo ISO: {iso_result.module_iso:.3f} mm
Diám. Primitivo: {iso_result.pitch_diameter_iso:.2f} mm
Diám. Exterior: {iso_result.tip_diameter_iso:.2f} mm
Diám. Raíz: {iso_result.root_diameter_iso:.2f} mm
Paso Circular: {iso_result.circular_pitch_iso:.3f} mm
Error d_a: {iso_result.tip_diameter_error_pct:.2f}%
Confianza: {cross_val_result.confidence:.0%}"""
    ax5.text(0.05, 0.95, summary, transform=ax5.transAxes, fontsize=9,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return fig


def run_full_visualization_pipeline(
    image: np.ndarray,
    contour: np.ndarray,
    centroid: Tuple[float, float],
    polar_result: Any,
    hull_result: Any,
    cross_val_result: Any,
    metrology_result: Any,
    iso_result: Any,
    output_dir: str = "output"
) -> VisualizationResult:
    """Ejecuta el pipeline completo de visualización generando todos los artefactos.

    Args:
        image: Imagen original.
        contour: Contorno principal.
        centroid: Centroide.
        polar_result: Resultado polar.
        hull_result: Resultado hull.
        cross_val_result: Validación cruzada.
        metrology_result: Metrología.
        iso_result: Corrección ISO.
        output_dir: Directorio de salida.

    Returns:
        VisualizationResult con rutas generadas.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    figures = []

    try:
        # 1. Imagen anotada principal
        annotated_path = out_dir / "gear_annotated.png"
        px_per_mm = metrology_result.px_per_mm if metrology_result.success else 1.0
        pitch_d = iso_result.pitch_diameter_iso if iso_result.success else 0.0
        create_annotated_visualization(
            image, contour, centroid, cross_val_result.z_final,
            pitch_d, px_per_mm, polar_result, hull_result,
            str(annotated_path)
        )
        paths["annotated"] = str(annotated_path)

        # 2. Comparativa perfil radial
        profile_path = out_dir / "radial_profile_comparison.png"
        fig = draw_radial_profile_comparison(polar_result, hull_result, str(profile_path))
        figures.append(fig)
        paths["radial_profile"] = str(profile_path)

        # 3. Reporte dashboard
        report_path = out_dir / "gear_report.png"
        fig = generate_report_figure(
            polar_result, hull_result, cross_val_result,
            metrology_result, iso_result, str(report_path)
        )
        figures.append(fig)
        paths["report"] = str(report_path)

        return VisualizationResult(
            success=True,
            message=f"Visualizaciones generadas en {output_dir}",
            output_paths=paths,
            figures=figures
        )

    except Exception as e:
        return VisualizationResult(
            success=False,
            message=f"Error en visualización: {str(e)}",
            output_paths=paths,
            figures=figures
        )