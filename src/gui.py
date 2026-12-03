#!/usr/bin/env python3
"""
Gear Recognition - Enhanced GUI
Linear-inspired warm dark theme with professional polish
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
import json
from pathlib import Path
import sys

# Añadir directorio raíz del proyecto al path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2
import numpy as np
from PIL import Image, ImageTk

from pipeline import (
    run_pipeline_from_file,
    run_pipeline_synthetic,
    PipelineConfig,
    CalibrationMode,
    print_summary
)


# ============================================================================
# DESIGN SYSTEM - Linear-inspired Warm Dark
# ============================================================================
class DesignTokens:
    GROUND = "#08090A"
    SURFACE_1 = "#16171C"
    SURFACE_2 = "#1E1F25"
    SURFACE_3 = "#26272E"
    # Hairline borders - 6-digit hex simulating rgba(255,255,255,0.06) on dark bg
    HAIRLINE = "#1A1B20"      # ~6% white on #08090A
    HAIRLINE_STRONG = "#2A2B30" # ~10% white on #08090A
    TEXT_PRIMARY = "#F7F8F8"
    TEXT_SECONDARY = "#9CA3AF"
    TEXT_MUTED = "#6B7280"
    TEXT_INVERSE = "#08090A"
    ACCENT = "#5E6AD2"
    ACCENT_HOVER = "#7C8AFF"
    ACCENT_PRESSED = "#4A56B8"
    ACCENT_BG = "#2A2E4A"
    SUCCESS = "#10B981"
    WARNING = "#F59E0B"
    ERROR = "#EF4444"
    FONT_DISPLAY = ("Segoe UI", 13, "bold")
    FONT_HEADING = ("Segoe UI", 11, "bold")
    FONT_BODY = ("Segoe UI", 10)
    FONT_BODY_SMALL = ("Segoe UI", 9)
    FONT_MONO = ("Consolas", 9)
    FONT_MONO_SMALL = ("Consolas", 8)
    SPACE_1 = 4
    SPACE_2 = 8
    SPACE_3 = 12
    SPACE_4 = 16
    SPACE_5 = 20
    SPACE_6 = 24
    SPACE_8 = 32
    SPACE_10 = 40
    SPACE_12 = 48
    SPACE_16 = 64
    RADIUS_SM = 6
    RADIUS_MD = 10
    RADIUS_LG = 12
    RADIUS_XL = 16
    SHADOW_1 = "#00000040"
    SHADOW_2 = "#00000060"


class Card(tk.Frame):
    def __init__(self, parent, elevated=False, **kwargs):
        bg = DesignTokens.SURFACE_2 if elevated else DesignTokens.SURFACE_1
        super().__init__(parent, bg=bg, highlightbackground=DesignTokens.HAIRLINE,
                         highlightthickness=1, **kwargs)
        self.configure(bd=0)
        self.elevated = elevated


class SectionHeader(tk.Frame):
    def __init__(self, parent, title, subtitle=None, **kwargs):
        super().__init__(parent, bg=DesignTokens.SURFACE_1, **kwargs)
        title_lbl = tk.Label(self, text=title, font=DesignTokens.FONT_HEADING,
                              fg=DesignTokens.TEXT_PRIMARY, bg=DesignTokens.SURFACE_1)
        title_lbl.pack(anchor=tk.W)
        if subtitle:
            sub_lbl = tk.Label(self, text=subtitle, font=DesignTokens.FONT_BODY_SMALL,
                                fg=DesignTokens.TEXT_MUTED, bg=DesignTokens.SURFACE_1)
            sub_lbl.pack(anchor=tk.W, pady=(2, 0))


class AccentButton(tk.Button):
    def __init__(self, parent, text, command=None, **kwargs):
        super().__init__(parent, text=text, command=command,
                         font=DesignTokens.FONT_BODY,
                         fg=DesignTokens.TEXT_INVERSE,
                         bg=DesignTokens.ACCENT,
                         activeforeground=DesignTokens.TEXT_INVERSE,
                         activebackground=DesignTokens.ACCENT_HOVER,
                         bd=0, cursor="hand2",
                         padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_2, **kwargs)
        self.bind("<Enter>", lambda e: self.config(bg=DesignTokens.ACCENT_HOVER))
        self.bind("<Leave>", lambda e: self.config(bg=DesignTokens.ACCENT))
        self.bind("<ButtonPress-1>", lambda e: self.config(bg=DesignTokens.ACCENT_PRESSED))
        self.bind("<ButtonRelease-1>", lambda e: self.config(bg=DesignTokens.ACCENT_HOVER))


class SecondaryButton(tk.Button):
    def __init__(self, parent, text, command=None, **kwargs):
        super().__init__(parent, text=text, command=command,
                         font=DesignTokens.FONT_BODY,
                         fg=DesignTokens.TEXT_PRIMARY,
                         bg=DesignTokens.SURFACE_2,
                         activeforeground=DesignTokens.TEXT_PRIMARY,
                         activebackground=DesignTokens.SURFACE_3,
                         bd=0, cursor="hand2",
                         padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_2,
                         highlightbackground=DesignTokens.HAIRLINE, highlightthickness=1, **kwargs)
        self.bind("<Enter>", lambda e: self.config(bg=DesignTokens.SURFACE_3))
        self.bind("<Leave>", lambda e: self.config(bg=DesignTokens.SURFACE_2))


class ParamEntry(tk.Entry):
    def __init__(self, parent, textvariable=None, width=10, **kwargs):
        super().__init__(parent, textvariable=textvariable, width=width,
                         font=DesignTokens.FONT_MONO, fg=DesignTokens.TEXT_PRIMARY,
                         bg=DesignTokens.SURFACE_2, insertbackground=DesignTokens.ACCENT,
                         bd=0, highlightbackground=DesignTokens.HAIRLINE, highlightthickness=1,
                         relief=tk.FLAT, **kwargs)
        self.bind("<FocusIn>", lambda e: self.config(highlightbackground=DesignTokens.ACCENT, highlightthickness=2))
        self.bind("<FocusOut>", lambda e: self.config(highlightbackground=DesignTokens.HAIRLINE, highlightthickness=1))


class ParamLabel(tk.Label):
    def __init__(self, parent, text, **kwargs):
        super().__init__(parent, text=text, font=DesignTokens.FONT_BODY_SMALL,
                         fg=DesignTokens.TEXT_SECONDARY, bg=DesignTokens.SURFACE_1, **kwargs)


class StatusBadge(tk.Label):
    def __init__(self, parent, text, status="neutral", **kwargs):
        colors = {"success": DesignTokens.SUCCESS, "warning": DesignTokens.WARNING,
                  "error": DesignTokens.ERROR, "info": DesignTokens.ACCENT, "neutral": DesignTokens.TEXT_MUTED}
        bg_colors = {"success": "#064E3B", "warning": "#78350F", "error": "#7F1D1D",
                     "info": DesignTokens.ACCENT_BG, "neutral": DesignTokens.SURFACE_2}
        fg = colors.get(status, DesignTokens.TEXT_MUTED)
        bg = bg_colors.get(status, DesignTokens.SURFACE_2)
        super().__init__(parent, text=text, font=DesignTokens.FONT_MONO_SMALL,
                         fg=fg, bg=bg, padx=DesignTokens.SPACE_2, pady=DesignTokens.SPACE_1, **kwargs)


class ScrollableCanvas(tk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=DesignTokens.SURFACE_1, **kwargs)
        self.canvas = tk.Canvas(self, bg=DesignTokens.GROUND, highlightthickness=0, bd=0)
        self.h_scroll = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.v_scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.h_scroll.set, yscrollcommand=self.v_scroll.set)
        self.h_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.image_ref = None
    def display_image(self, cv_image, max_size=2000):
        if cv_image is None: return
        if len(cv_image.shape) == 3:
            rgb = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
        h, w = rgb.shape[:2]
        # Use canvas size if available for better fit
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w > 50 and canvas_h > 50:
            max_size = max(canvas_w, canvas_h)
        scale = min(max_size / w, max_size / h, 1.0)
        new_w, new_h = int(w * scale), int(h * scale)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        pil_img = Image.fromarray(rgb)
        self.image_ref = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.image_ref)
        self.canvas.config(scrollregion=(0, 0, new_w, new_h))


def setup_style():
    style = ttk.Style()
    try: style.theme_use('clam')
    except: pass
    style.configure("Custom.TNotebook", background=DesignTokens.SURFACE_1, borderwidth=0, tabmargins=[0, 0, 0, 0])
    style.configure("Custom.TNotebook.Tab", background=DesignTokens.SURFACE_1,
                    foreground=DesignTokens.TEXT_SECONDARY, padding=[DesignTokens.SPACE_5, DesignTokens.SPACE_3],
                    font=DesignTokens.FONT_BODY, borderwidth=0)
    style.map("Custom.TNotebook.Tab",
              background=[("selected", DesignTokens.SURFACE_2), ("active", DesignTokens.SURFACE_2)],
              foreground=[("selected", DesignTokens.ACCENT), ("active", DesignTokens.TEXT_PRIMARY)],
              expand=[("selected", True)])
    style.configure("Custom.Vertical.TScrollbar", background=DesignTokens.SURFACE_2, troughcolor=DesignTokens.SURFACE_1,
                    bordercolor=DesignTokens.SURFACE_1, arrowcolor=DesignTokens.TEXT_MUTED,
                    darkcolor=DesignTokens.SURFACE_2, lightcolor=DesignTokens.SURFACE_2)
    style.configure("Custom.Horizontal.TScrollbar", background=DesignTokens.SURFACE_2, troughcolor=DesignTokens.SURFACE_1,
                    bordercolor=DesignTokens.SURFACE_1, arrowcolor=DesignTokens.TEXT_MUTED,
                    darkcolor=DesignTokens.SURFACE_2, lightcolor=DesignTokens.SURFACE_2)
    style.configure("Custom.TCombobox", fieldbackground=DesignTokens.SURFACE_2, background=DesignTokens.SURFACE_2,
                    foreground=DesignTokens.TEXT_PRIMARY, arrowcolor=DesignTokens.TEXT_MUTED,
                    bordercolor=DesignTokens.HAIRLINE, lightcolor=DesignTokens.SURFACE_2,
                    darkcolor=DesignTokens.SURFACE_2, padding=DesignTokens.SPACE_2)
    style.map("Custom.TCombobox", fieldbackground=[("readonly", DesignTokens.SURFACE_2)],
              selectbackground=[("readonly", DesignTokens.ACCENT_BG)],
              selectforeground=[("readonly", DesignTokens.TEXT_PRIMARY)])
    style.configure("Custom.TRadiobutton", background=DesignTokens.SURFACE_1, foreground=DesignTokens.TEXT_PRIMARY,
                    font=DesignTokens.FONT_BODY, focuscolor=DesignTokens.ACCENT)
    style.map("Custom.TRadiobutton", background=[("active", DesignTokens.SURFACE_2)],
              foreground=[("active", DesignTokens.ACCENT)])
    style.configure("Custom.TCheckbutton", background=DesignTokens.SURFACE_1, foreground=DesignTokens.TEXT_PRIMARY,
                    font=DesignTokens.FONT_BODY, focuscolor=DesignTokens.ACCENT)
    style.map("Custom.TCheckbutton", background=[("active", DesignTokens.SURFACE_2)],
              foreground=[("active", DesignTokens.ACCENT)])
    style.configure("Custom.TSeparator", background=DesignTokens.HAIRLINE)


class GearRecognitionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Gear Recognition - Metrología de Engranajes")
        self.root.geometry("1280x800")
        self.root.minsize(1000, 700)
        self.root.configure(bg=DesignTokens.GROUND)

        # Variables
        self.image_path = None
        self.original_image = None
        self.result = None
        self.display_image = None

        setup_style()
        self.setup_ui()

    def setup_ui(self):
        # Main paned window
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL, style="Custom.TPanedwindow")
        main_paned.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_4)

        # === LEFT PANEL: CONTROLS ===
        left_frame = Card(main_paned, elevated=True)
        main_paned.add(left_frame, weight=1)
        left_frame.pack_propagate(False)
        left_frame.configure(width=420)

        # Notebook for config tabs
        self.notebook = ttk.Notebook(left_frame, style="Custom.TNotebook")
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)

        # Tabs
        self.tab_load = Card(self.notebook)
        self.notebook.add(self.tab_load, text="  Carga y Calibración  ")
        self.setup_load_tab()

        self.tab_seg = Card(self.notebook)
        self.notebook.add(self.tab_seg, text="  Segmentación  ")
        self.setup_segmentation_tab()

        self.tab_count = Card(self.notebook)
        self.notebook.add(self.tab_count, text="  Conteo Dientes  ")
        self.setup_counting_tab()

        self.tab_results = Card(self.notebook)
        self.notebook.add(self.tab_results, text="  Resultados  ")
        self.setup_results_tab()

        # Action buttons
        action_frame = tk.Frame(left_frame, bg=DesignTokens.SURFACE_1)
        action_frame.pack(fill=tk.X, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)

        AccentButton(action_frame, text="▶ Ejecutar Pipeline",
                     command=self.run_pipeline_thread).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        SecondaryButton(action_frame, text="🧪 Sintético",
                        command=self.run_synthetic_thread).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        SecondaryButton(action_frame, text="💾 Guardar JSON",
                        command=self.save_results).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        SecondaryButton(action_frame, text="🖼️ Guardar Imagen",
                        command=self.save_annotated).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # === RIGHT PANEL: IMAGE VIEWS ===
        right_frame = Card(main_paned, elevated=True)
        main_paned.add(right_frame, weight=3)

        # Image notebook
        self.image_notebook = ttk.Notebook(right_frame, style="Custom.TNotebook")
        self.image_notebook.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)

        self.tab_original = Card(self.image_notebook)
        self.image_notebook.add(self.tab_original, text=" Original ")
        self.setup_image_view(self.tab_original, "original")

        self.tab_annotated = Card(self.image_notebook)
        self.image_notebook.add(self.tab_annotated, text=" Anotada ")
        self.setup_image_view(self.tab_annotated, "annotated")

        self.tab_profile = Card(self.image_notebook)
        self.image_notebook.add(self.tab_profile, text=" Perfil Radial ")
        self.setup_image_view(self.tab_profile, "profile")

        self.tab_report = Card(self.image_notebook)
        self.image_notebook.add(self.tab_report, text=" Reporte ")
        self.setup_image_view(self.tab_report, "report")

        # Status bar
        status_frame = tk.Frame(self.root, bg=DesignTokens.SURFACE_1, height=32)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=0, pady=0)
        status_frame.pack_propagate(False)

        self.status_var = tk.StringVar(value="Listo - Cargue una imagen de engranaje")
        status_lbl = tk.Label(status_frame, textvariable=self.status_var, font=DesignTokens.FONT_BODY_SMALL,
                               fg=DesignTokens.TEXT_SECONDARY, bg=DesignTokens.SURFACE_1, anchor=tk.W)
        status_lbl.pack(side=tk.LEFT, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_1)

        # Version badge
        version_lbl = tk.Label(status_frame, text="v1.0.0", font=DesignTokens.FONT_MONO_SMALL,
                                fg=DesignTokens.TEXT_MUTED, bg=DesignTokens.SURFACE_1)
        version_lbl.pack(side=tk.RIGHT, padx=DesignTokens.SPACE_3)

    def setup_image_view(self, parent, view_name):
        canvas = ScrollableCanvas(parent)
        canvas.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_2, pady=DesignTokens.SPACE_2)
        # Bind resize to redraw image
        canvas.canvas.bind('<Configure>', lambda e: self._on_canvas_resize(view_name))
        setattr(self, f"canvas_{view_name}", canvas)

    def _on_canvas_resize(self, view_name):
        """Redraw image when canvas is resized"""
        # Skip if no result or no image yet
        if not self.result or not self.result.visualization:
            return
        canvas = getattr(self, f"canvas_{view_name}", None)
        if not canvas:
            return
        # Debounce resize events
        if hasattr(self, '_resize_timer'):
            self.root.after_cancel(self._resize_timer)
        self._resize_timer = self.root.after(100, lambda: self._redraw_view(view_name))

    def _redraw_view(self, view_name):
        """Redraw a specific view after resize"""
        if not self.result or not self.result.visualization:
            return
        paths = self.result.visualization.output_paths
        if view_name == "annotated" and paths.get("annotated"):
            img = cv2.imread(paths["annotated"])
            if img is not None:
                getattr(self, "canvas_annotated").display_image(img)
        elif view_name == "profile" and paths.get("radial_profile"):
            img = cv2.imread(paths["radial_profile"])
            if img is not None:
                getattr(self, "canvas_profile").display_image(img)
        elif view_name == "report" and paths.get("report"):
            img = cv2.imread(paths["report"])
            if img is not None:
                getattr(self, "canvas_report").display_image(img)
        elif view_name == "original" and self.original_image is not None:
            getattr(self, "canvas_original").display_image(self.original_image)

    def setup_load_tab(self):
        # Image load
        frame = tk.Frame(self.tab_load, bg=DesignTokens.SURFACE_1)
        frame.pack(fill=tk.X, padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_4)

        SectionHeader(frame, "Carga de Imagen", "Seleccione una imagen de engranaje").pack(fill=tk.X, pady=(0, DesignTokens.SPACE_3))

        SecondaryButton(frame, text="📂 Cargar Imagen", command=self.load_image).pack(fill=tk.X, pady=DesignTokens.SPACE_2)

        self.lbl_image_info = tk.Label(frame, text="Ninguna imagen cargada", font=DesignTokens.FONT_BODY_SMALL,
                                        fg=DesignTokens.TEXT_MUTED, bg=DesignTokens.SURFACE_1, anchor=tk.W)
        self.lbl_image_info.pack(fill=tk.X, pady=DesignTokens.SPACE_2)

        # Calibration
        cal_frame = Card(frame)
        cal_frame.pack(fill=tk.X, pady=DesignTokens.SPACE_4)
        cal_inner = tk.Frame(cal_frame, bg=DesignTokens.SURFACE_2)
        cal_inner.pack(fill=tk.X, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)

        SectionHeader(cal_inner, "Calibración", "Factor de escala px/mm").pack(fill=tk.X, pady=(0, DesignTokens.SPACE_3))

        self.cal_mode = tk.StringVar(value=CalibrationMode.MANUAL_SCALE)
        for text, mode in [("Manual (px/mm)", CalibrationMode.MANUAL_SCALE),
                            ("ArUco Marker", CalibrationMode.ARUCO),
                            ("Objeto Conocido", CalibrationMode.KNOWN_OBJECT)]:
            rb = ttk.Radiobutton(cal_inner, text=text, variable=self.cal_mode, value=mode, style="Custom.TRadiobutton")
            rb.pack(anchor=tk.W, pady=2)

        # px/mm
        px_frame = tk.Frame(cal_inner, bg=DesignTokens.SURFACE_2)
        px_frame.pack(fill=tk.X, pady=DesignTokens.SPACE_2)
        ParamLabel(px_frame, text="px/mm:").pack(side=tk.LEFT)
        self.px_per_mm = tk.DoubleVar(value=10.0)
        ParamEntry(px_frame, textvariable=self.px_per_mm, width=10).pack(side=tk.LEFT, padx=DesignTokens.SPACE_2)

        # ArUco params
        aruco_frame = tk.Frame(cal_inner, bg=DesignTokens.SURFACE_2)
        aruco_frame.pack(fill=tk.X, pady=DesignTokens.SPACE_2)
        ParamLabel(aruco_frame, text="Tamaño marcador (mm):").pack(side=tk.LEFT)
        self.aruco_size = tk.DoubleVar(value=50.0)
        ParamEntry(aruco_frame, textvariable=self.aruco_size, width=10).pack(side=tk.LEFT, padx=DesignTokens.SPACE_2)

    def setup_segmentation_tab(self):
        frame = tk.Frame(self.tab_seg, bg=DesignTokens.SURFACE_1)
        frame.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_4)

        SectionHeader(frame, "Parámetros de Segmentación").pack(fill=tk.X, pady=(0, DesignTokens.SPACE_3))

        card = Card(frame)
        card.pack(fill=tk.X, pady=DesignTokens.SPACE_2)
        inner = tk.Frame(card, bg=DesignTokens.SURFACE_2)
        inner.pack(fill=tk.X, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)

        # Use grid for inner
        row = 0
        ParamLabel(inner, text="Kernel Blur:").grid(row=row, column=0, sticky=tk.W, pady=4)
        self.blur_kx = tk.IntVar(value=5)
        self.blur_ky = tk.IntVar(value=5)
        ParamEntry(inner, textvariable=self.blur_kx, width=5).grid(row=row, column=1, padx=2)
        tk.Label(inner, text="x", font=DesignTokens.FONT_BODY_SMALL, fg=DesignTokens.TEXT_MUTED, bg=DesignTokens.SURFACE_2).grid(row=row, column=2)
        ParamEntry(inner, textvariable=self.blur_ky, width=5).grid(row=row, column=3, padx=2)

        row += 1
        ParamLabel(inner, text="Binarización:").grid(row=row, column=0, sticky=tk.W, pady=4)
        self.bin_method = tk.StringVar(value="otsu")
        combo = ttk.Combobox(inner, textvariable=self.bin_method, values=["otsu", "adaptive"], width=12, state="readonly", style="Custom.TCombobox")
        combo.grid(row=row, column=1, columnspan=3, sticky=tk.W)

        row += 1
        self.invert = tk.BooleanVar(value=False)
        cb = ttk.Checkbutton(inner, text="Invertir imagen", variable=self.invert, style="Custom.TCheckbutton")
        cb.grid(row=row, column=0, columnspan=4, sticky=tk.W, pady=4)

        row += 1
        ParamLabel(inner, text="Operación Morfológica:").grid(row=row, column=0, sticky=tk.W, pady=4)
        self.morph_op = tk.StringVar(value="close")
        combo2 = ttk.Combobox(inner, textvariable=self.morph_op, values=["close", "open", "none"], width=12, state="readonly", style="Custom.TCombobox")
        combo2.grid(row=row, column=1, columnspan=3, sticky=tk.W)

        row += 1
        ParamLabel(inner, text="Kernel Morfológico:").grid(row=row, column=0, sticky=tk.W, pady=4)
        self.morph_kernel = tk.IntVar(value=5)
        ParamEntry(inner, textvariable=self.morph_kernel, width=5).grid(row=row, column=1, sticky=tk.W)

    def setup_counting_tab(self):
        frame = tk.Frame(self.tab_count, bg=DesignTokens.SURFACE_1)
        frame.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_4)

        # Use grid for frame children
        frame.grid_columnconfigure(0, weight=1)
        row = 0

        # Polar
        polar_card = Card(frame)
        polar_card.grid(row=row, column=0, sticky=tk.EW, pady=DesignTokens.SPACE_2)
        row += 1
        polar_inner = tk.Frame(polar_card, bg=DesignTokens.SURFACE_2)
        polar_inner.grid(row=0, column=0, sticky=tk.EW, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)
        polar_inner.grid_columnconfigure(1, weight=1)

        SectionHeader(polar_inner, "Método A: Desenrollado Polar", "Perfil radial + detección de picos").grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=(0, DesignTokens.SPACE_3))

        param_row = 1
        params = [
            ("Resolución angular:", "polar_angles", 3600),
            ("Dist. mínima picos:", "polar_min_dist", 5),
            ("Factor prominencia:", "polar_prom", 0.15),
            ("Factor altura:", "polar_height", 0.1),
        ]
        for label, var_name, default in params:
            ParamLabel(polar_inner, text=label).grid(row=param_row, column=0, sticky=tk.W, pady=3)
            if isinstance(default, int):
                var = tk.IntVar(value=default)
            else:
                var = tk.DoubleVar(value=default)
            setattr(self, var_name, var)
            ParamEntry(polar_inner, textvariable=var, width=10).grid(row=param_row, column=1, sticky=tk.W)
            param_row += 1

        self.polar_use_warp = tk.BooleanVar(value=False)
        cb = ttk.Checkbutton(polar_inner, text="Usar cv2.warpPolar (imagen completa)", variable=self.polar_use_warp, style="Custom.TCheckbutton")
        cb.grid(row=param_row, column=0, columnspan=2, sticky=tk.W, pady=DesignTokens.SPACE_3)

        # Hull
        row += 1
        hull_card = Card(frame)
        hull_card.grid(row=row, column=0, sticky=tk.EW, pady=DesignTokens.SPACE_2)
        row += 1
        hull_inner = tk.Frame(hull_card, bg=DesignTokens.SURFACE_2)
        hull_inner.grid(row=0, column=0, sticky=tk.EW, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)
        hull_inner.grid_columnconfigure(1, weight=1)

        SectionHeader(hull_inner, "Método B: Casco Convexo", "Defectos de convexidad + máximos radiales").grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=(0, DesignTokens.SPACE_3))

        param_row = 1
        params = [
            ("Prof. mínima / radio:", "hull_min_depth", 0.03),
            ("Prof. máxima / radio:", "hull_max_depth", 0.5),
            ("Ángulo mínimo (°):", "hull_min_angle", 20.0),
            ("Ángulo máximo (°):", "hull_max_angle", 160.0),
        ]
        for label, var_name, default in params:
            ParamLabel(hull_inner, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
            var = tk.DoubleVar(value=default)
            setattr(self, var_name, var)
            ParamEntry(hull_inner, textvariable=var, width=10).grid(row=row, column=1, sticky=tk.W)
            row += 1

    def setup_results_tab(self):
        frame = tk.Frame(self.tab_results, bg=DesignTokens.SURFACE_1)
        frame.pack(fill=tk.BOTH, expand=True, padx=DesignTokens.SPACE_4, pady=DesignTokens.SPACE_4)

        SectionHeader(frame, "Resultados", "Salida del pipeline").pack(fill=tk.X, pady=(0, DesignTokens.SPACE_3))

        card = Card(frame, elevated=True)
        card.pack(fill=tk.BOTH, expand=True)

        self.results_text = scrolledtext.ScrolledText(card, wrap=tk.WORD,
                                                       font=DesignTokens.FONT_MONO, bg=DesignTokens.SURFACE_2,
                                                       fg=DesignTokens.TEXT_PRIMARY, insertbackground=DesignTokens.ACCENT,
                                                       bd=0, highlightthickness=0, padx=DesignTokens.SPACE_3, pady=DesignTokens.SPACE_3)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self.results_text.insert(tk.END, "Ejecute el pipeline para ver resultados...\n")
        self.results_text.config(state=tk.DISABLED)

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Seleccionar imagen de engranaje",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("Todos", "*.*")]
        )
        if path:
            self.image_path = path
            self.original_image = cv2.imread(path)
            if self.original_image is not None:
                canvas = getattr(self, "canvas_original")
                canvas.display_image(self.original_image)
                h, w = self.original_image.shape[:2]
                self.lbl_image_info.config(text=f"{Path(path).name}  ({w}×{h})", fg=DesignTokens.TEXT_PRIMARY)
                self.status_var.set(f"Imagen cargada: {Path(path).name}")
            else:
                messagebox.showerror("Error", "No se pudo cargar la imagen")

    def build_config(self):
        return PipelineConfig(
            calibration_mode=CalibrationMode(self.cal_mode.get()),
            calibration_params={"px_per_mm": self.px_per_mm.get(), "marker_size_mm": self.aruco_size.get()},
            segmentation_params={
                "blur_kernel": (self.blur_kx.get(), self.blur_ky.get()),
                "binarize_method": self.bin_method.get(),
                "invert": self.invert.get(),
                "morph_operation": self.morph_op.get() if self.morph_op.get() != "none" else None,
                "morph_kernel": self.morph_kernel.get()
            },
            polar_params={
                "num_angles": self.polar_angles.get(),
                "min_distance": self.polar_min_dist.get(),
                "prominence_factor": self.polar_prom.get(),
                "height_factor": self.polar_height.get(),
                "use_image_warp": self.polar_use_warp.get()
            },
            hull_params={
                "min_depth_ratio": self.hull_min_depth.get(),
                "max_depth_ratio": self.hull_max_depth.get(),
                "min_angle_deg": self.hull_min_angle.get(),
                "max_angle_deg": self.hull_max_angle.get()
            },
            output_dir="output", save_visualizations=True
        )

    def run_pipeline_thread(self):
        if not self.image_path:
            messagebox.showwarning("Advertencia", "Primero cargue una imagen")
            return
        self.status_var.set("Ejecutando pipeline...")
        self.root.config(cursor="watch")
        thread = threading.Thread(target=self._run_pipeline_worker)
        thread.daemon = True
        thread.start()

    def _run_pipeline_worker(self):
        try:
            config = self.build_config()
            result = run_pipeline_from_file(self.image_path, config)
            self.root.after(0, lambda: self.on_pipeline_complete(result))
        except Exception as e:
            self.root.after(0, lambda: self.on_pipeline_error(str(e)))

    def run_synthetic_thread(self):
        self.status_var.set("Generando engranaje sintético...")
        self.root.config(cursor="watch")
        thread = threading.Thread(target=self._run_synthetic_worker)
        thread.daemon = True
        thread.start()

    def _run_synthetic_worker(self):
        try:
            result = run_pipeline_synthetic(teeth_count=28, module_val=4.0, img_size=800, noise_level=0.02)
            self.root.after(0, lambda: self.on_pipeline_complete(result))
        except Exception as e:
            self.root.after(0, lambda: self.on_pipeline_error(str(e)))

    def on_pipeline_complete(self, result):
        self.result = result
        self.root.config(cursor="")

        if result.success:
            self.status_var.set(f"✓ Completado - Z={result.teeth_count_final}, m={result.module_iso:.3f} mm")

            if result.visualization and result.visualization.success:
                annotated_path = result.visualization.output_paths.get("annotated")
                if annotated_path:
                    img = cv2.imread(annotated_path)
                    if img is not None:
                        getattr(self, "canvas_annotated").display_image(img)

                profile_path = result.visualization.output_paths.get("radial_profile")
                if profile_path:
                    img = cv2.imread(profile_path)
                    if img is not None:
                        getattr(self, "canvas_profile").display_image(img)

                report_path = result.visualization.output_paths.get("report")
                if report_path:
                    img = cv2.imread(report_path)
                    if img is not None:
                        getattr(self, "canvas_report").display_image(img)

            self.update_results_text(result)
            self.notebook.select(self.tab_results)
            self.image_notebook.select(self.tab_annotated)
        else:
            self.status_var.set(f"✗ Error: {result.message}")
            messagebox.showerror("Error en Pipeline", result.message)

    def on_pipeline_error(self, error_msg):
        self.root.config(cursor="")
        self.status_var.set(f"✗ Error: {error_msg}")
        messagebox.showerror("Error", error_msg)

    def update_results_text(self, result):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete(1.0, tk.END)
        import io, sys
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        print_summary(result)
        sys.stdout = old_stdout
        self.results_text.insert(tk.END, buffer.getvalue())
        self.results_text.config(state=tk.DISABLED)

    def save_results(self):
        if not self.result:
            messagebox.showwarning("Advertencia", "No hay resultados para guardar")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json"), ("Todos", "*.*")])
        if path:
            try:
                self.result.save_json(path)
                messagebox.showinfo("Éxito", f"Resultados guardados en:\n{path}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar: {e}")

    def save_annotated(self):
        if not self.result or not self.result.visualization:
            messagebox.showwarning("Advertencia", "No hay imagen anotada para guardar")
            return
        annotated_path = self.result.visualization.output_paths.get("annotated")
        if not annotated_path:
            messagebox.showwarning("Advertencia", "No se encontró imagen anotada")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Todos", "*.*")])
        if path:
            try:
                import shutil
                shutil.copy2(annotated_path, path)
                messagebox.showinfo("Éxito", f"Imagen guardada en:\n{path}")
            except Exception as e:
                messagebox.showerror("Error", f"No se pudo guardar: {e}")


def main():
    # DPI awareness for Windows (better resolution)
    try:
        from ctypes import windll
        windll.shcore.SetProcessDpiAwareness(1)  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    except:
        pass
    
    root = tk.Tk()
    try:
        root.tk.call("source", "azure.tcl")
        root.tk.call("set_theme", "dark")
    except:
        pass
    app = GearRecognitionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()