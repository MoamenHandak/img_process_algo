"""
Shoreline Analysis & Water Extraction Studio
-------------------------------------------
A comprehensive GUI for coastal remote sensing analysis:
- Water Indices (NDWI, MNDWI) & Otsu Water Masking
- Multi-Otsu Multi-Class Image Segmentation
- USGS DSAS Shoreline Change Statistics (SCE, NSM, EPR, LRR, LCI, WLR)
- Automatic Shoreline Extraction from Water Masks
- Interactive Data Tables, High-Res Plots & CSV Export
"""

import os
import sys
import csv
import webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

# Ensure matplotlib uses TkAgg
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.cm as cm

# Try importing PIL and OpenCV
try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Import algorithmic tools and predetermined Landsat presets
import shoreline_tools as st
import landsat_presets as lp
import map_identifier as mi
import studio_server as srv


# Enable Windows High DPI scaling if supported
try:
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass


class ShorelineStudioApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Shoreline Analysis & Water Extraction Studio (DSAS & Otsu)")
        self.geometry("1260x860")
        self.minsize(1050, 700)

        # Style configuration
        self._configure_styles()

        # Shared state
        self.current_water_index = None
        self.current_water_mask = None
        self.current_green_band = None
        self.current_other_band = None
        self.current_nir_band = None
        self.current_swir_band = None
        self.current_preview_rgb = None
        self.extracted_shorelines = []  # list of dicts: {'name', 'year', 'uncertainty', 'points'}

        # Predetermined Landsat presets & Front Page footage state
        self.landsat_presets = lp.ensure_presets_generated()
        self.landsat_title_to_id = {p["title"]: p["id"] for p in self.landsat_presets}
        self._footage_frames = []
        self._footage_idx = 0
        self._footage_playing = True
        self._footage_after_id = None
        self._thumb_photo = None
        self._front_mode = tk.StringVar(value="footage")

        # Build UI Structure
        self._build_header()
        self._build_notebook()
        self._build_statusbar()

        # Populate initial demo states
        self.after(100, self._load_initial_demos)

    def _configure_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        # Colors
        bg_dark = "#1e293b"      # slate-800
        accent = "#0284c7"       # sky-600
        text_light = "#f8fafc"   # slate-50

        style.configure("Header.TFrame", background=bg_dark)
        style.configure("Header.TLabel", background=bg_dark, foreground=text_light, font=("Segoe UI", 16, "bold"))
        style.configure("SubHeader.TLabel", background=bg_dark, foreground="#94a3b8", font=("Segoe UI", 9))

        style.configure("TNotebook", tabmargins=[4, 4, 4, 0])
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=[14, 6])
        style.map("TNotebook.Tab", background=[("selected", "#e2e8f0")])

        style.configure("Sidebar.TLabelframe", padding=10)
        style.configure("Sidebar.TLabelframe.Label", font=("Segoe UI", 9, "bold"), foreground="#0f172a")

        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"), foreground="#0284c7")
        style.configure("Action.TButton", font=("Segoe UI", 9, "bold"), foreground="#15803d")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#334155")

    def _build_header(self):
        header_frame = ttk.Frame(self, style="Header.TFrame", padding="16 10")
        header_frame.pack(fill="x", side="top")

        title_lbl = ttk.Label(header_frame, text="🌊 Shoreline Analysis & Water Extraction Studio", style="Header.TLabel")
        title_lbl.pack(anchor="w")

        sub_lbl = ttk.Label(
            header_frame,
            text="Remote Sensing Indices (NDWI/MNDWI) • Otsu / Multi-Otsu Thresholding • DSAS Coastal Change Statistics",
            style="SubHeader.TLabel"
        )
        sub_lbl.pack(anchor="w")

    def _build_statusbar(self):
        self.status_var = tk.StringVar(value="Ready. Select a tab or run a demo to get started.")
        bar = ttk.Frame(self, padding="6 4", relief="sunken")
        bar.pack(fill="x", side="bottom")
        lbl = ttk.Label(bar, textvariable=self.status_var, style="Status.TLabel")
        lbl.pack(side="left")

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=6)

        # Tabs
        self.tab_front = ttk.Frame(self.notebook)
        self.tab_water = ttk.Frame(self.notebook)
        self.tab_multi_otsu = ttk.Frame(self.notebook)
        self.tab_dsas = ttk.Frame(self.notebook)
        self.tab_about = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_front, text=" 🏠 Front Page & Live Showcase ")
        self.notebook.add(self.tab_water, text=" 🌊 Water Indices & Otsu ")
        self.notebook.add(self.tab_multi_otsu, text=" 📊 Multi-Otsu Segmentation ")
        self.notebook.add(self.tab_dsas, text=" 📐 DSAS Shoreline Change ")
        self.notebook.add(self.tab_about, text=" ℹ️ Methodology & Guide ")

        self._setup_front_tab()
        self._setup_water_tab()
        self._setup_multi_otsu_tab()
        self._setup_dsas_tab()
        self._setup_about_tab()

    # =========================================================================
    # TAB 0: FRONT PAGE (REAL FOOTAGE + PREDETERMINED LANDSAT SELECTOR)
    # =========================================================================
    def _setup_front_tab(self):
        paned = ttk.PanedWindow(self.tab_front, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=6, pady=6)

        # Left/Center: Real Algorithm Footage & Live Execution Stage
        stage_container = ttk.Frame(paned, padding=6)
        paned.add(stage_container, weight=3)

        # Top mode & quick-launch bar
        top_bar = ttk.Frame(stage_container)
        top_bar.pack(fill="x", pady=(0, 6))

        ttk.Radiobutton(
            top_bar, text="🎬 Real Algorithm Footage",
            variable=self._front_mode, value="footage",
            command=self._switch_front_mode
        ).pack(side="left", padx=(0, 12))

        ttk.Radiobutton(
            top_bar, text="⚡ Live Algo Output on Selected Landsat",
            variable=self._front_mode, value="live",
            command=self._switch_front_mode
        ).pack(side="left", padx=(0, 12))

        ttk.Button(top_bar, text="🌐 Open Web Front Page", style="Accent.TButton",
                   command=self._open_web_front_page).pack(side="right", padx=2)
        ttk.Button(top_bar, text="📐 Open DSAS",
                   command=lambda: self.notebook.select(self.tab_dsas)).pack(side="right", padx=2)
        ttk.Button(top_bar, text="🌊 Open Water Lab",
                   command=lambda: self.notebook.select(self.tab_water)).pack(side="right", padx=2)

        # Stacked stage frames (footage vs live matplotlib output)
        self.front_stage_stack = ttk.Frame(stage_container)
        self.front_stage_stack.pack(fill="both", expand=True)

        # 1) Footage Player Frame
        self.footage_frame = ttk.Frame(self.front_stage_stack)
        self.footage_canvas_lbl = tk.Label(self.footage_frame, bg="#020617", text="Loading real algorithm footage...", fg="#94a3b8")
        self.footage_canvas_lbl.pack(fill="both", expand=True)

        ctrl_bar = ttk.Frame(self.footage_frame, padding="0 6 0 0")
        ctrl_bar.pack(fill="x")
        self.btn_play_pause = ttk.Button(ctrl_bar, text="⏸ Pause", command=self._toggle_footage_playback)
        self.btn_play_pause.pack(side="left", padx=(0, 6))
        ttk.Button(ctrl_bar, text="⏮ Restart", command=self._restart_footage).pack(side="left", padx=(0, 10))
        self.lbl_footage_phase = ttk.Label(ctrl_bar, text="Stage 1/4: Landsat Band Ingestion -> MNDWI", font=("Segoe UI", 9, "bold"), foreground="#0284c7")
        self.lbl_footage_phase.pack(side="left")

        # 2) Live Algo Output Frame (Matplotlib 2x2)
        self.live_frame = ttk.Frame(self.front_stage_stack)
        self.fig_front_live = Figure(figsize=(8, 5.2), dpi=100)
        self.fig_front_live.patch.set_facecolor("#0f172a")
        self.ax_fl_rgb = self.fig_front_live.add_subplot(221)
        self.ax_fl_idx = self.fig_front_live.add_subplot(222)
        self.ax_fl_mask = self.fig_front_live.add_subplot(223)
        self.ax_fl_multi = self.fig_front_live.add_subplot(224)
        self.canvas_front_live = FigureCanvasTkAgg(self.fig_front_live, master=self.live_frame)
        self.canvas_front_live.get_tk_widget().pack(fill="both", expand=True)

        self.footage_frame.pack(fill="both", expand=True)

        # Right Sidebar: Predetermined Landsat Photos Selector
        right_panel = ttk.LabelFrame(paned, text="🛰️ Predetermined Landsat Photos", style="Sidebar.TLabelframe", width=360)
        paned.add(right_panel, weight=1)

        ttk.Label(
            right_panel,
            text="Select a Landsat satellite photo below to inspect its metadata and apply NDWI/MNDWI, Otsu, Multi-Otsu & Shoreline extraction:",
            wraplength=330,
            foreground="#475569",
            font=("Segoe UI", 9)
        ).pack(fill="x", pady=(0, 6))

        list_frame = ttk.Frame(right_panel)
        list_frame.pack(fill="x", pady=4)
        self.listbox_landsats = tk.Listbox(
            list_frame, height=6, font=("Segoe UI", 9),
            exportselection=False, selectbackground="#0284c7", selectforeground="#ffffff"
        )
        for p in self.landsat_presets:
            self.listbox_landsats.insert(tk.END, p["title"])
        self.listbox_landsats.pack(fill="x")
        self.listbox_landsats.bind("<<ListboxSelect>>", self._on_front_landsat_select)

        # Preview thumbnail
        self.lbl_front_thumb = tk.Label(right_panel, bg="#0f172a", bd=1, relief="solid")
        self.lbl_front_thumb.pack(fill="x", pady=6)

        self.lbl_front_meta = ttk.Label(
            right_panel, text="", wraplength=330, justify="left",
            font=("Segoe UI", 9), foreground="#0f172a"
        )
        self.lbl_front_meta.pack(fill="x", pady=4)

        btn_apply = ttk.Button(
            right_panel, text="⚡ Apply Algos on Selected Landsat",
            style="Action.TButton", command=self._apply_selected_landsat_on_front
        )
        btn_apply.pack(fill="x", pady=(6, 3))

        btn_send_tab1 = ttk.Button(
            right_panel, text="🌊 Open in Water & Otsu Lab",
            style="Accent.TButton", command=lambda: self._apply_selected_landsat_and_jump(self.tab_water)
        )
        btn_send_tab1.pack(fill="x", pady=2)

        btn_send_tab2 = ttk.Button(
            right_panel, text="📊 Open in Multi-Otsu Segmentation",
            command=lambda: self._apply_selected_landsat_and_jump(self.tab_multi_otsu)
        )
        btn_send_tab2.pack(fill="x", pady=2)

        ttk.Separator(right_panel, orient="horizontal").pack(fill="x", pady=6)

        btn_upload_map = ttk.Button(
            right_panel, text="🗺️ Upload Any Map / Photo (Auto-ID)",
            style="Accent.TButton", command=lambda: self._upload_and_identify_map(show_on_front=True)
        )
        btn_upload_map.pack(fill="x", pady=2)

        btn_fetch_region = ttk.Button(
            right_panel, text="🌍 Fetch Any Coast (Real Landsat)",
            command=self._fetch_landsat_by_region_dialog
        )
        btn_fetch_region.pack(fill="x", pady=2)

        self.lbl_front_results = ttk.Label(
            right_panel, text="Select a Landsat photo and click 'Apply Algos'.",
            wraplength=330, justify="left", font=("Consolas", 9), foreground="#0369a1"
        )
        self.lbl_front_results.pack(fill="x", pady=(8, 2))

        # Select Landsat 4 TM by default and load footage GIF
        self.listbox_landsats.selection_set(3)
        self._on_front_landsat_select()
        self._load_footage_gif()

    def _load_footage_gif(self):
        gif_path = os.path.join(lp.BASE_DIR, "media", "algo_footage.gif")
        if not os.path.exists(gif_path):
            try:
                import render_algo_footage as raf
                raf.render_footage()
            except Exception as e:
                self.footage_canvas_lbl.config(text=f"Could not load footage: {e}")
                return

        self._footage_frames.clear()
        try:
            im = Image.open(gif_path)
            n_frames = getattr(im, "n_frames", 1)
            for idx in range(n_frames):
                im.seek(idx)
                frame_rgb = im.convert("RGB")
                # Scale smoothly to fit nicely in the front stage
                frame_rgb = frame_rgb.resize((780, 438), Image.Resampling.BILINEAR)
                self._footage_frames.append(ImageTk.PhotoImage(frame_rgb))
        except Exception as e:
            self.footage_canvas_lbl.config(text=f"Error reading footage GIF: {e}")
            return

        if self._footage_frames:
            self._footage_idx = 0
            self._footage_playing = True
            self._animate_footage()

    def _animate_footage(self):
        if not self._footage_frames:
            return
        if self._footage_playing and self._front_mode.get() == "footage":
            idx = self._footage_idx % len(self._footage_frames)
            self.footage_canvas_lbl.config(image=self._footage_frames[idx], text="")
            stage_names = [
                "Stage 1/4: Landsat Multispectral Band Scan -> MNDWI",
                "Stage 2/4: Otsu Variance Sweep + Contour + Multi-Otsu DP",
                "Stage 3/4: Multi-Mission Landsat 1 -> 4 Shoreline Stacking",
                "Stage 4/4: USGS DSAS Perpendicular Transects & Rate Curves",
            ]
            stage_i = min(3, idx // 36)
            self.lbl_footage_phase.config(text=f"{stage_names[stage_i]}  [Frame {idx + 1}/{len(self._footage_frames)}]")
            self._footage_idx = (idx + 1) % len(self._footage_frames)
        self._footage_after_id = self.after(85, self._animate_footage)

    def _toggle_footage_playback(self):
        self._footage_playing = not self._footage_playing
        self.btn_play_pause.config(text="⏸ Pause" if self._footage_playing else "▶ Play")

    def _restart_footage(self):
        self._footage_idx = 0
        self._footage_playing = True
        self.btn_play_pause.config(text="⏸ Pause")

    def _switch_front_mode(self):
        if self._front_mode.get() == "footage":
            self.live_frame.pack_forget()
            self.footage_frame.pack(fill="both", expand=True)
        else:
            self.footage_frame.pack_forget()
            self.live_frame.pack(fill="both", expand=True)
            self._apply_selected_landsat_on_front(switch_to_live=False)

    def _get_selected_front_preset_id(self) -> str:
        sel = self.listbox_landsats.curselection()
        idx = sel[0] if sel else 0
        return self.landsat_presets[idx]["id"]

    def _on_front_landsat_select(self, _event=None):
        pid = self._get_selected_front_preset_id()
        meta = next(p for p in self.landsat_presets if p["id"] == pid)
        try:
            img = Image.open(meta["preview_path"]).resize((280, 194), Image.Resampling.BILINEAR)
            self._thumb_photo = ImageTk.PhotoImage(img)
            self.lbl_front_thumb.config(image=self._thumb_photo, text="")
        except Exception:
            self.lbl_front_thumb.config(text=meta["title"])

        self.lbl_front_meta.config(
            text=(
                f"Mission: {meta['mission']} ({meta['sensor']}) | Date: {meta.get('date', int(meta['year']))}\n"
                f"Scene ID: {meta.get('stac_item', meta['id'])}\n"
                f"Location: {meta['location']}\n"
                f"Resolution: {meta['resolution_m']} m (±{meta['uncertainty_m']} m) | {meta['bands']}\n"
                f"{meta['description']}"
            )
        )

    def _apply_landsat_preset_by_id(self, preset_id: str, auto_run_multi: bool = True):
        data = lp.load_preset_bands(preset_id)
        meta = data["meta"]
        self.current_green_band = data["green"]
        self.current_nir_band = data.get("nir")
        self.current_swir_band = data.get("swir")
        self.current_other_band = data["other"]
        self.current_preview_rgb = data.get("preview")
        self.var_index_type.set(meta["recommended_index"])
        self.var_thresh_method.set("otsu")

        # Sync comboboxes in Tabs 1 & 2 if initialized
        if hasattr(self, "var_tab1_preset"):
            self.var_tab1_preset.set(meta["title"])
        if hasattr(self, "var_tab2_preset"):
            self.var_tab2_preset.set(meta["title"])

        self.lbl_band_info.config(
            text=f"Preset: {meta['mission']} {meta['sensor']} ({int(meta['year'])}) | {meta['bands']}"
        )
        self._compute_water_index_and_mask()

        # Also update Multi-Otsu tab using the computed water index
        if auto_run_multi and self.current_water_index is not None:
            idx_norm = (self.current_water_index - np.nanmin(self.current_water_index)) / max(
                float(np.nanmax(self.current_water_index) - np.nanmin(self.current_water_index)), 1e-9
            )
            self.mo_image = idx_norm
            self.lbl_mo_source.config(text=f"{meta['mission']} {meta['sensor']} ({meta['recommended_index']})")
            self._run_multi_otsu()

        self.set_status(f"Applied {meta['recommended_index']}, Otsu & Multi-Otsu on {meta['title']}.")
        return data

    def _apply_selected_landsat_on_front(self, switch_to_live: bool = True):
        pid = self._get_selected_front_preset_id()
        data = self._apply_landsat_preset_by_id(pid, auto_run_multi=True)
        meta = data["meta"]

        if switch_to_live:
            self._front_mode.set("live")
            self.footage_frame.pack_forget()
            self.live_frame.pack(fill="both", expand=True)

        idx_img = self.current_water_index
        mask = self.current_water_mask
        t_otsu = self.current_threshold
        multi_t = st.multi_otsu(idx_img, classes=3, nbins=128)
        seg = np.digitize(idx_img, bins=multi_t)

        for ax in (self.ax_fl_rgb, self.ax_fl_idx, self.ax_fl_mask, self.ax_fl_multi):
            ax.clear()
            ax.set_facecolor("#0f172a")

        self.ax_fl_rgb.imshow(data["preview"])
        self.ax_fl_rgb.set_title(f"{meta['mission']} ({meta.get('date', int(meta['year']))}) Real Photo", color="#f8fafc", fontsize=9.5, fontweight="bold")
        self.ax_fl_rgb.axis("off")

        self.ax_fl_idx.imshow(idx_img, cmap="cividis", vmin=-1, vmax=1)
        self.ax_fl_idx.set_title(f"{meta['recommended_index']} Index Map", color="#f8fafc", fontsize=9.5, fontweight="bold")
        self.ax_fl_idx.axis("off")

        mask_rgb = np.zeros((*mask.shape, 3), dtype=np.float32)
        mask_rgb[mask] = [0.05, 0.55, 0.90]
        mask_rgb[~mask] = [0.84, 0.78, 0.65]
        self.ax_fl_mask.imshow(mask_rgb)
        if CV2_AVAILABLE:
            cs, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cs:
                longest = max(cs, key=len).squeeze()
                if len(longest) > 15:
                    self.ax_fl_mask.plot(longest[:, 0], longest[:, 1], color="#ef4444", linewidth=1.8)
        self.ax_fl_mask.set_title(f"Otsu Mask (t*={t_otsu:+.3f}) & Shoreline", color="#f8fafc", fontsize=9.5, fontweight="bold")
        self.ax_fl_mask.axis("off")

        self.ax_fl_multi.imshow(seg, cmap="viridis")
        self.ax_fl_multi.set_title(f"Multi-Otsu 3-Class ({multi_t[0]:+.2f}, {multi_t[1]:+.2f})", color="#f8fafc", fontsize=9.5, fontweight="bold")
        self.ax_fl_multi.axis("off")

        self.fig_front_live.tight_layout(pad=1.4)
        self.canvas_front_live.draw()

        water_pct = float(mask.mean() * 100.0)
        self.lbl_front_results.config(
            text=(
                f"Index: {meta['recommended_index']} | Otsu t*: {t_otsu:+.4f}\n"
                f"Water Coverage: {water_pct:.1f}%\n"
                f"Multi-Otsu Cutoffs: {multi_t[0]:+.3f}, {multi_t[1]:+.3f}"
            )
        )

    def _apply_selected_landsat_and_jump(self, target_tab):
        pid = self._get_selected_front_preset_id()
        self._apply_landsat_preset_by_id(pid, auto_run_multi=True)
        self.notebook.select(target_tab)

    def _open_web_front_page(self):
        try:
            port = srv.start_server_background(8780)
            url = f"http://127.0.0.1:{port}/front_page.html"
            webbrowser.open(url)
            self.set_status(f"Opened interactive Web Front Page (with World Map & STAC backend) at {url}")
        except Exception as e:
            html_path = os.path.join(lp.BASE_DIR, "front_page.html")
            if os.path.exists(html_path):
                webbrowser.open(f"file:///{html_path.replace(os.sep, '/')}")
                self.set_status(f"Opened Web Front Page offline ({e}).")
            else:
                messagebox.showinfo("Not Found", f"Web front page not found at:\n{html_path}")

    def _apply_single_map_array(self, arr: np.ndarray, source_name: str, show_on_front: bool = True):
        """Identify map type (Cartographic / Satellite RGB / Grayscale) and apply Otsu + Multi-Otsu."""
        res = mi.analyze_single_map_image(arr, map_type="auto", classes=3)
        info = res["info"]

        arr_f = np.asarray(arr, dtype=np.float64)
        if arr_f.max() > 1.5:
            arr_f = arr_f / 255.0
        arr_f = np.clip(arr_f, 0.0, 1.0)
        if arr_f.ndim == 2:
            preview_rgb = np.dstack([arr_f, arr_f, arr_f])
        else:
            preview_rgb = arr_f[:, :, :3]

        self.current_preview_rgb = preview_rgb
        self.current_green_band = preview_rgb[:, :, 1]
        self.current_other_band = preview_rgb[:, :, 0]
        self.current_nir_band = None
        self.current_swir_band = None

        self.current_water_index = res["water_index"]
        self.current_threshold = res["otsu_threshold"]
        self.current_water_mask = res["mask"]
        self.var_thresh_method.set("otsu")

        self.lbl_band_info.config(
            text=f"Uploaded: {source_name}\nDetected: {info['label']} ({info['confidence']*100:.0f}%)"
        )
        self._plot_water_tab()

        # Sync Multi-Otsu tab
        idx_norm = (self.current_water_index - np.nanmin(self.current_water_index)) / max(
            float(np.nanmax(self.current_water_index) - np.nanmin(self.current_water_index)), 1e-9
        )
        self.mo_image = idx_norm
        self.lbl_mo_source.config(text=f"{source_name} ({info['effective_mode']})")
        self._run_multi_otsu()

        if show_on_front:
            self._front_mode.set("live")
            self.footage_frame.pack_forget()
            self.live_frame.pack(fill="both", expand=True)

            for ax in (self.ax_fl_rgb, self.ax_fl_idx, self.ax_fl_mask, self.ax_fl_multi):
                ax.clear()
                ax.set_facecolor("#0f172a")

            self.ax_fl_rgb.imshow(preview_rgb)
            self.ax_fl_rgb.set_title(f"Uploaded: {source_name[:22]}", color="#f8fafc", fontsize=9.5, fontweight="bold")
            self.ax_fl_rgb.axis("off")

            self.ax_fl_idx.imshow(res["water_index"], cmap="cividis", vmin=-1, vmax=1)
            self.ax_fl_idx.set_title(f"Auto-ID: {info['effective_mode'].upper()}", color="#f8fafc", fontsize=9.5, fontweight="bold")
            self.ax_fl_idx.axis("off")

            mask_rgb = np.zeros((*res["mask"].shape, 3), dtype=np.float32)
            mask_rgb[res["mask"]] = [0.05, 0.55, 0.90]
            mask_rgb[~res["mask"]] = [0.84, 0.78, 0.65]
            self.ax_fl_mask.imshow(mask_rgb)
            if res["contour"] is not None:
                c = res["contour"]
                self.ax_fl_mask.plot(c[:, 0], c[:, 1], color="#ef4444", linewidth=1.8)
            self.ax_fl_mask.set_title(f"Otsu Mask (t*={res['otsu_threshold']:+.3f})", color="#f8fafc", fontsize=9.5, fontweight="bold")
            self.ax_fl_mask.axis("off")

            self.ax_fl_multi.imshow(res["segmented"], cmap="viridis")
            mt = res["multi_thresholds"]
            self.ax_fl_multi.set_title(f"Multi-Otsu ({mt[0]:+.2f}, {mt[1]:+.2f})", color="#f8fafc", fontsize=9.5, fontweight="bold")
            self.ax_fl_multi.axis("off")

            self.fig_front_live.tight_layout(pad=1.4)
            self.canvas_front_live.draw()

            self.lbl_front_results.config(
                text=(
                    f"Detected: {info['label']}\n"
                    f"Confidence: {info['confidence']*100:.0f}% | Otsu t*: {res['otsu_threshold']:+.4f}\n"
                    f"Water Coverage: {res['mask'].mean()*100:.1f}%"
                )
            )

        self.set_status(f"Auto-identified '{source_name}' as {info['label']} ({info['confidence']*100:.0f}%).")
        return res

    def _upload_and_identify_map(self, show_on_front: bool = True):
        path = filedialog.askopenfilename(
            title="Select Any Map Screenshot or Satellite Photo",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            if PIL_AVAILABLE:
                img = Image.open(path).convert("RGB")
                img.thumbnail((480, 360), Image.Resampling.BILINEAR)
                arr = np.asarray(img, dtype=np.float64) / 255.0
            else:
                arr = matplotlib.image.imread(path)
            self._apply_single_map_array(arr, os.path.basename(path), show_on_front=show_on_front)
        except Exception as e:
            messagebox.showerror("Map Identification Error", str(e))

    def _fetch_landsat_by_region_dialog(self):
        dlg = tk.Toplevel(self)
        dlg.title("Fetch Real NASA/USGS Landsat by Coastal Coordinates")
        dlg.geometry("520x420")
        dlg.transient(self)

        frm = ttk.Frame(dlg, padding=12)
        frm.pack(fill="both", expand=True)

        ttk.Label(frm, text="Quick Coastal Regions:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        regions = {
            "Damietta Promontory (Egypt)": "31.74,31.43,31.94,31.56",
            "Alexandria Coast (Egypt)": "29.85,31.18,30.02,31.28",
            "Port Said & Suez Canal (Egypt)": "32.16,31.20,32.36,31.33",
            "Rosetta Nile Mouth (Egypt)": "30.30,31.40,30.50,31.52",
            "Venice Lagoon (Italy)": "12.22,45.32,12.48,45.48",
            "Mississippi Delta (USA)": "-89.38,29.05,-89.10,29.24",
        }
        var_reg = tk.StringVar(value="Alexandria Coast (Egypt)")
        var_bbox = tk.StringVar(value=regions["Alexandria Coast (Egypt)"])

        cmb = ttk.Combobox(frm, textvariable=var_reg, values=list(regions.keys()), state="readonly")
        cmb.pack(fill="x", pady=4)
        cmb.bind("<<ComboboxSelected>>", lambda _e: var_bbox.set(regions[var_reg.get()]))

        ttk.Label(frm, text="Bounding Box (minLon,minLat,maxLon,maxLat):").pack(anchor="w", pady=(6, 2))
        ttk.Entry(frm, textvariable=var_bbox).pack(fill="x", pady=2)

        lbl_stat = ttk.Label(frm, text="Click 'Search Scenes' to query USGS Landsat C2 L2.", foreground="#0369a1")
        lbl_stat.pack(anchor="w", pady=6)

        lb = tk.Listbox(frm, height=8, font=("Consolas", 9))
        lb.pack(fill="both", expand=True, pady=4)
        found_scenes = []

        def do_search():
            nonlocal found_scenes
            try:
                bbox = [float(x.strip()) for x in var_bbox.get().split(",")]
                lbl_stat.config(text="Querying Planetary Computer STAC...")
                dlg.update()
                found_scenes = srv.search_landsat_scenes(bbox, max_cloud=15.0, limit=10)
                lb.delete(0, tk.END)
                for s in found_scenes:
                    lb.insert(tk.END, f"{s['date']} | {s['mission']} {s['sensor']} | Cloud {s['cloud_cover']}% | {s['id']}")
                if found_scenes:
                    lb.selection_set(0)
                    lbl_stat.config(text=f"Found {len(found_scenes)} real Landsat scenes. Select one & Fetch.")
                else:
                    lbl_stat.config(text="No cloud-free scenes found for that bounding box.")
            except Exception as ex:
                lbl_stat.config(text=f"Search error: {ex}")

        def do_fetch():
            sel = lb.curselection()
            if not sel or not found_scenes:
                messagebox.showinfo("Select Scene", "Search and select a scene first.", parent=dlg)
                return
            sc_meta = found_scenes[sel[0]]
            lbl_stat.config(text=f"Downloading Green, NIR, SWIR & RGB for {sc_meta['id']}...")
            dlg.update()
            try:
                res = srv.fetch_landsat_scene_bands(sc_meta["id"], var_bbox.get().strip())
                arrs = res["_arrays"]
                self.current_green_band = arrs["green"]
                self.current_nir_band = arrs["nir"]
                self.current_swir_band = arrs["swir"]
                self.current_other_band = arrs["swir"]
                self.current_preview_rgb = arrs["preview"]
                self.var_index_type.set("MNDWI")
                self.var_thresh_method.set("otsu")
                self.lbl_band_info.config(text=f"Fetched: {res['mission']} ({res['date']})\n{res['stac_item']}")
                self._compute_water_index_and_mask()

                idx_norm = (self.current_water_index - np.nanmin(self.current_water_index)) / max(
                    float(np.nanmax(self.current_water_index) - np.nanmin(self.current_water_index)), 1e-9
                )
                self.mo_image = idx_norm
                self.lbl_mo_source.config(text=f"{res['mission']} ({res['date']})")
                self._run_multi_otsu()
                self.notebook.select(self.tab_water)
                self.set_status(f"Fetched & analyzed real {res['mission']} scene ({res['stac_item']}).")
                dlg.destroy()
            except Exception as ex:
                lbl_stat.config(text=f"Fetch error: {ex}")

        btns = ttk.Frame(frm)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, text="🔍 Search Scenes", style="Accent.TButton", command=do_search).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="⚡ Fetch & Apply Algos", style="Action.TButton", command=do_fetch).pack(side="left")
        ttk.Button(btns, text="Close", command=dlg.destroy).pack(side="right")

    def set_status(self, text: str):
        self.status_var.set(text)
        self.update_idletasks()

    # =========================================================================
    # TAB 1: WATER INDICES & OTSU MASKING
    # =========================================================================
    def _setup_water_tab(self):
        paned = ttk.PanedWindow(self.tab_water, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # Left controls
        sidebar = ttk.Frame(paned, padding=8, width=320)
        paned.add(sidebar, weight=0)

        # Source group
        grp_data = ttk.LabelFrame(sidebar, text="1. Imagery Source", style="Sidebar.TLabelframe")
        grp_data.pack(fill="x", pady=4)

        ttk.Label(grp_data, text="Predetermined Landsat Photo:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        preset_titles = [p["title"] for p in self.landsat_presets]
        self.var_tab1_preset = tk.StringVar(value=preset_titles[3])
        cmb_t1 = ttk.Combobox(grp_data, textvariable=self.var_tab1_preset, values=preset_titles, state="readonly")
        cmb_t1.pack(fill="x", pady=(2, 3))
        cmb_t1.bind("<<ComboboxSelected>>", lambda _e: self._apply_landsat_preset_by_id(
            self.landsat_title_to_id[self.var_tab1_preset.get()], auto_run_multi=False
        ))

        btn_apply_preset = ttk.Button(
            grp_data, text="🛰️ Load & Apply Selected Landsat", style="Accent.TButton",
            command=lambda: self._apply_landsat_preset_by_id(
                self.landsat_title_to_id[self.var_tab1_preset.get()], auto_run_multi=False
            )
        )
        btn_apply_preset.pack(fill="x", pady=2)

        btn_demo_scene = ttk.Button(grp_data, text="✨ Generate Coastal Demo Scene", command=self._generate_synthetic_coastal_scene)
        btn_demo_scene.pack(fill="x", pady=3)

        btn_upload_any = ttk.Button(grp_data, text="🗺️ Upload Any Map / Photo (Auto-ID)", style="Accent.TButton", command=lambda: self._upload_and_identify_map(show_on_front=False))
        btn_upload_any.pack(fill="x", pady=2)

        btn_fetch_any = ttk.Button(grp_data, text="🌍 Fetch Any Coast (Real Landsat)", command=self._fetch_landsat_by_region_dialog)
        btn_fetch_any.pack(fill="x", pady=2)

        btn_load_green = ttk.Button(grp_data, text="📁 Load Green Band (Image)", command=lambda: self._load_band("green"))
        btn_load_green.pack(fill="x", pady=2)

        btn_load_nir = ttk.Button(grp_data, text="📁 Load NIR / SWIR Band (Image)", command=lambda: self._load_band("nir"))
        btn_load_nir.pack(fill="x", pady=2)

        self.lbl_band_info = ttk.Label(grp_data, text="No custom bands loaded.", foreground="#64748b", wraplength=260)
        self.lbl_band_info.pack(fill="x", pady=3)

        # Index Calculation
        grp_index = ttk.LabelFrame(sidebar, text="2. Water Index", style="Sidebar.TLabelframe")
        grp_index.pack(fill="x", pady=6)

        self.var_index_type = tk.StringVar(value="MNDWI")
        rb1 = ttk.Radiobutton(grp_index, text="MNDWI (Green - SWIR) / (Green + SWIR)", variable=self.var_index_type, value="MNDWI")
        rb1.pack(anchor="w", pady=2)
        rb2 = ttk.Radiobutton(grp_index, text="NDWI (Green - NIR) / (Green + NIR)", variable=self.var_index_type, value="NDWI")
        rb2.pack(anchor="w", pady=2)

        # Thresholding method
        grp_thresh = ttk.LabelFrame(sidebar, text="3. Threshold & Masking", style="Sidebar.TLabelframe")
        grp_thresh.pack(fill="x", pady=6)

        self.var_thresh_method = tk.StringVar(value="otsu")
        ttk.Radiobutton(grp_thresh, text="Automatic Otsu Threshold", variable=self.var_thresh_method, value="otsu", command=self._update_water_mask).pack(anchor="w", pady=1)
        ttk.Radiobutton(grp_thresh, text="Zero Threshold (t = 0.0)", variable=self.var_thresh_method, value="zero", command=self._update_water_mask).pack(anchor="w", pady=1)
        ttk.Radiobutton(grp_thresh, text="Manual Threshold", variable=self.var_thresh_method, value="manual", command=self._update_water_mask).pack(anchor="w", pady=1)

        scale_frame = ttk.Frame(grp_thresh)
        scale_frame.pack(fill="x", pady=4)
        ttk.Label(scale_frame, text="Manual t:").pack(side="left")
        self.var_manual_thresh = tk.DoubleVar(value=0.0)
        self.scale_manual = ttk.Scale(scale_frame, from_=-1.0, to=1.0, variable=self.var_manual_thresh, command=lambda v: self._on_manual_scale())
        self.scale_manual.pack(side="left", fill="x", expand=True, padx=4)
        self.lbl_manual_val = ttk.Label(scale_frame, text="0.00", width=5)
        self.lbl_manual_val.pack(side="right")

        btn_run = ttk.Button(grp_thresh, text="⚡ Compute Index & Mask", style="Action.TButton", command=self._compute_water_index_and_mask)
        btn_run.pack(fill="x", pady=4)

        # Actions & Output
        grp_act = ttk.LabelFrame(sidebar, text="4. Shoreline & Export", style="Sidebar.TLabelframe")
        grp_act.pack(fill="x", pady=6)

        btn_extract = ttk.Button(grp_act, text="📍 Extract Shoreline Contour -> DSAS", style="Accent.TButton", command=self._extract_shoreline_to_dsas)
        btn_extract.pack(fill="x", pady=3)

        btn_save_mask = ttk.Button(grp_act, text="💾 Save Water Mask as Image", command=self._export_water_mask)
        btn_save_mask.pack(fill="x", pady=2)

        # Stats summary
        self.lbl_water_stats = ttk.Label(sidebar, text="Water stats will appear here.", foreground="#0f172a", justify="left")
        self.lbl_water_stats.pack(fill="x", pady=8)

        # Right display area (Matplotlib 2x2 canvas)
        disp_frame = ttk.Frame(paned)
        paned.add(disp_frame, weight=1)

        self.fig_water = Figure(figsize=(8, 6), dpi=100)
        self.fig_water.patch.set_facecolor("#f8fafc")
        self.ax_bands = self.fig_water.add_subplot(221)
        self.ax_index = self.fig_water.add_subplot(222)
        self.ax_hist = self.fig_water.add_subplot(223)
        self.ax_mask = self.fig_water.add_subplot(224)
        self.fig_water.tight_layout(pad=2.5)

        self.canvas_water = FigureCanvasTkAgg(self.fig_water, master=disp_frame)
        self.canvas_water.get_tk_widget().pack(fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas_water, disp_frame)
        toolbar.update()

    def _on_manual_scale(self):
        val = self.var_manual_thresh.get()
        self.lbl_manual_val.config(text=f"{val:.2f}")
        if self.var_thresh_method.get() == "manual":
            self._update_water_mask()

    def _generate_synthetic_coastal_scene(self):
        rng = np.random.default_rng(42)
        H, W = 160, 240
        y, x = np.mgrid[0:H, 0:W]

        # Curved coastline: left side is water, right side is sandy coast and land
        shore_line_x = 90 + 20 * np.sin(y / 25.0) + 8 * np.cos(y / 10.0)
        dist_to_coast = x - shore_line_x

        is_water = dist_to_coast < 0

        # Green band: Water has moderate green (~0.35-0.45), land has ~0.15-0.3
        green = np.where(is_water, rng.uniform(0.32, 0.45, (H, W)), rng.uniform(0.12, 0.28, (H, W)))
        # NIR / SWIR: Water absorbs heavily (~0.02-0.08), land reflects (~0.35-0.65)
        swir = np.where(is_water, rng.uniform(0.02, 0.08, (H, W)), rng.uniform(0.35, 0.65, (H, W)))

        # Add Gaussian noise
        green += rng.normal(0, 0.015, (H, W))
        swir += rng.normal(0, 0.015, (H, W))

        self.current_green_band = np.clip(green, 0, 1)
        self.current_other_band = np.clip(swir, 0, 1)
        self.current_nir_band = None
        self.current_swir_band = None
        self.current_preview_rgb = None
        self.lbl_band_info.config(text=f"Loaded Synthetic Coastal Scene ({W}x{H})")
        self.set_status("Generated synthetic coastal scene with curved shoreline.")
        self._compute_water_index_and_mask()

    def _load_landsat_bands_demo(self):
        try:
            import el_quilish_dataset as eq
            scene = eq.generate_landsat_band_pair("Landsat 4 TM")
            self.current_green_band = scene["green"]
            self.current_other_band = scene["swir"]
            self.var_index_type.set("MNDWI")
            self.lbl_band_info.config(text="Loaded Landsat 4 TM (Green B2, SWIR B5 - El-Quilish et al. 2023)")
            self.set_status("Loaded calibrated Landsat 4 TM reflectance bands from El-Quilish et al. (2023).")
            self._compute_water_index_and_mask()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _load_band(self, which="green"):
        path = filedialog.askopenfilename(
            title=f"Select {which.upper()} Band Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            if PIL_AVAILABLE:
                img = Image.open(path).convert("L")
                arr = np.array(img, dtype=np.float64) / 255.0
            else:
                arr = matplotlib.image.imread(path)
                if arr.ndim == 3:
                    arr = arr.mean(axis=2)
                if arr.max() > 1.0:
                    arr = arr / 255.0

            if which == "green":
                self.current_green_band = arr
                self.current_preview_rgb = None
                self.set_status(f"Loaded Green Band from {os.path.basename(path)}")
            else:
                self.current_other_band = arr
                self.current_nir_band = None
                self.current_swir_band = None
                self.current_preview_rgb = None
                self.set_status(f"Loaded NIR/SWIR Band from {os.path.basename(path)}")

            self.lbl_band_info.config(
                text=f"Green: {'Loaded' if self.current_green_band is not None else 'None'} | "
                     f"NIR/SWIR: {'Loaded' if self.current_other_band is not None else 'None'}"
            )

            if self.current_green_band is not None and self.current_other_band is not None:
                self._compute_water_index_and_mask()
        except Exception as e:
            messagebox.showerror("Error Loading Image", str(e))

    def _compute_water_index_and_mask(self):
        if self.current_green_band is None or self.current_other_band is None:
            messagebox.showinfo("Missing Bands", "Please load or generate both Green and NIR/SWIR bands first.")
            return

        if self.current_green_band.shape != self.current_other_band.shape:
            # Resize other band to match green
            if CV2_AVAILABLE:
                H, W = self.current_green_band.shape
                self.current_other_band = cv2.resize(self.current_other_band, (W, H))
            else:
                messagebox.showerror("Dimension Mismatch", "Band dimensions must match.")
                return

        idx_type = self.var_index_type.get()
        if idx_type == "NDWI":
            band2 = self.current_nir_band if self.current_nir_band is not None else self.current_other_band
            self.current_water_index = st.ndwi(self.current_green_band, band2)
        else:
            band2 = self.current_swir_band if self.current_swir_band is not None else self.current_other_band
            self.current_water_index = st.mndwi(self.current_green_band, band2)

        self._update_water_mask()

    def _update_water_mask(self):
        if self.current_water_index is None:
            return

        method = self.var_thresh_method.get()
        if method == "otsu":
            t = st.otsu_threshold(self.current_water_index)
            self.current_threshold = t
        elif method == "zero":
            t = 0.0
            self.current_threshold = t
        else:
            t = self.var_manual_thresh.get()
            self.current_threshold = t

        self.current_water_mask = self.current_water_index > t

        # Update plots
        self._plot_water_tab()

    def _plot_water_tab(self):
        self.ax_bands.clear()
        self.ax_index.clear()
        self.ax_hist.clear()
        self.ax_mask.clear()

        # 1. Band preview (real satellite RGB or composite)
        if self.current_preview_rgb is not None:
            self.ax_bands.imshow(np.clip(self.current_preview_rgb, 0, 1))
            self.ax_bands.set_title("Input Landsat Photo (RGB)", fontsize=10, fontweight="bold")
            self.ax_bands.axis("off")
        elif self.current_green_band is not None and self.current_other_band is not None:
            # False-color style: R=NIR/SWIR, G=Green, B=Green
            rgb = np.dstack([self.current_other_band, self.current_green_band, self.current_green_band])
            rgb = np.clip(rgb, 0, 1)
            self.ax_bands.imshow(rgb)
            self.ax_bands.set_title("Input Composite (SWIR/Green)", fontsize=10, fontweight="bold")
            self.ax_bands.axis("off")

        # 2. Water Index Map
        if self.current_water_index is not None:
            im2 = self.ax_index.imshow(self.current_water_index, cmap="cividis", vmin=-1, vmax=1)
            self.ax_index.set_title(f"{self.var_index_type.get()} Index Map", fontsize=10, fontweight="bold")
            self.ax_index.axis("off")

        # 3. Histogram with Otsu threshold
        if self.current_water_index is not None:
            data = self.current_water_index[np.isfinite(self.current_water_index)].ravel()
            self.ax_hist.hist(data, bins=80, color="#38bdf8", edgecolor="#0284c7", alpha=0.75, density=True)
            self.ax_hist.axvline(self.current_threshold, color="#dc2626", linestyle="--", linewidth=2,
                                 label=f"Threshold: {self.current_threshold:.3f}")
            self.ax_hist.set_title("Index Pixel Distribution & Threshold", fontsize=10, fontweight="bold")
            self.ax_hist.set_xlabel("Index Value")
            self.ax_hist.set_ylabel("Density")
            self.ax_hist.legend(loc="upper right", fontsize=8)
            self.ax_hist.grid(True, linestyle=":", alpha=0.6)

        # 4. Water Mask & extracted contours
        if self.current_water_mask is not None:
            # Mask overlay: water is vivid cyan/blue
            mask_rgb = np.zeros((*self.current_water_mask.shape, 3), dtype=np.float32)
            mask_rgb[self.current_water_mask] = [0.06, 0.58, 0.89]   # Cyan/Blue water
            mask_rgb[~self.current_water_mask] = [0.85, 0.82, 0.72] # Land (sandy)
            self.ax_mask.imshow(mask_rgb)

            # Shoreline contour overlay
            if CV2_AVAILABLE:
                u8_mask = (self.current_water_mask * 255).astype(np.uint8)
                contours, _ = cv2.findContours(u8_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                for c in contours:
                    if len(c) > 20:
                        pts = c.squeeze()
                        self.ax_mask.plot(pts[:, 0], pts[:, 1], color="#ef4444", linewidth=1.5, label="Shoreline")
                        break

            self.ax_mask.set_title("Binary Water Mask & Shoreline (Red)", fontsize=10, fontweight="bold")
            self.ax_mask.axis("off")

        self.fig_water.tight_layout(pad=2.0)
        self.canvas_water.draw()

        # Update stats text
        if self.current_water_mask is not None:
            total_px = self.current_water_mask.size
            water_px = int(np.sum(self.current_water_mask))
            ratio = water_px / total_px * 100
            self.lbl_water_stats.config(
                text=f"Selected Threshold: {self.current_threshold:.4f}\n"
                     f"Water Pixels: {water_px:,} / {total_px:,}\n"
                     f"Water Coverage: {ratio:.1f} %\n"
                     f"Mean Index: {float(np.nanmean(self.current_water_index)):.3f}"
            )

    def _extract_shoreline_to_dsas(self):
        if self.current_water_mask is None:
            messagebox.showwarning("No Mask", "Please compute a water mask first.")
            return

        if not CV2_AVAILABLE:
            messagebox.showerror("OpenCV Required", "cv2 is required for automatic vector contour extraction.")
            return

        u8_mask = (self.current_water_mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(u8_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            messagebox.showwarning("No Shoreline", "No contour found in current water mask.")
            return

        # Pick the longest contour
        longest = max(contours, key=len).squeeze()
        if len(longest) < 10:
            messagebox.showwarning("Contour Too Short", "The extracted contour is too short.")
            return

        # Sort coordinates along Y or X to make a clean polyline
        pts = longest.astype(float)
        # Flip Y to treat as cartesian (Y up)
        H = self.current_water_mask.shape[0]
        pts[:, 1] = H - pts[:, 1]
        pts = pts[np.argsort(pts[:, 1])]  # sort along shoreline

        year = 2026.0
        self.extracted_shorelines.append({
            "name": f"Extracted Shoreline ({len(pts)} pts)",
            "year": year,
            "uncertainty": 5.0,
            "points": pts
        })

        self.set_status(f"Extracted shoreline with {len(pts)} vertices and sent to DSAS tab.")
        messagebox.showinfo("Shoreline Extracted",
                            f"Extracted polyline with {len(pts)} vertices!\n"
                            "Switched to DSAS Shoreline Change tab to run analysis.")
        self.notebook.select(self.tab_dsas)
        self._refresh_dsas_shorelines_ui()

    def _export_water_mask(self):
        if self.current_water_mask is None:
            messagebox.showwarning("No Mask", "No water mask to save.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All files", "*.*")],
            title="Save Water Mask"
        )
        if not path:
            return
        try:
            mask_img = (self.current_water_mask * 255).astype(np.uint8)
            if PIL_AVAILABLE:
                Image.fromarray(mask_img).save(path)
            elif CV2_AVAILABLE:
                cv2.imwrite(path, mask_img)
            self.set_status(f"Saved water mask to {os.path.basename(path)}")
            messagebox.showinfo("Export Successful", f"Saved water mask to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))

    # =========================================================================
    # TAB 2: MULTI-OTSU SEGMENTATION
    # =========================================================================
    def _setup_multi_otsu_tab(self):
        paned = ttk.PanedWindow(self.tab_multi_otsu, orient="horizontal")
        paned.pack(fill="both", expand=True)

        sidebar = ttk.Frame(paned, padding=8, width=300)
        paned.add(sidebar, weight=0)

        grp_input = ttk.LabelFrame(sidebar, text="1. Image Source", style="Sidebar.TLabelframe")
        grp_input.pack(fill="x", pady=4)

        ttk.Label(grp_input, text="Predetermined Landsat Photo:", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        preset_titles = [p["title"] for p in self.landsat_presets]
        self.var_tab2_preset = tk.StringVar(value=preset_titles[3])
        cmb_t2 = ttk.Combobox(grp_input, textvariable=self.var_tab2_preset, values=preset_titles, state="readonly")
        cmb_t2.pack(fill="x", pady=(2, 3))
        cmb_t2.bind("<<ComboboxSelected>>", lambda _e: self._apply_landsat_to_multi_otsu(
            self.landsat_title_to_id[self.var_tab2_preset.get()]
        ))

        btn_mo_landsat = ttk.Button(
            grp_input, text="🛰️ Segment Selected Landsat", style="Accent.TButton",
            command=lambda: self._apply_landsat_to_multi_otsu(
                self.landsat_title_to_id[self.var_tab2_preset.get()]
            )
        )
        btn_mo_landsat.pack(fill="x", pady=2)

        btn_demo = ttk.Button(grp_input, text="✨ Generate 3-Class Synthetic Image", command=self._generate_multi_otsu_demo)
        btn_demo.pack(fill="x", pady=3)

        btn_load = ttk.Button(grp_input, text="📁 Load Grayscale Image", command=self._load_multi_otsu_image)
        btn_load.pack(fill="x", pady=2)

        self.lbl_mo_source = ttk.Label(grp_input, text="No image loaded.", foreground="#64748b")
        self.lbl_mo_source.pack(fill="x", pady=3)

        grp_params = ttk.LabelFrame(sidebar, text="2. Multi-Otsu Parameters", style="Sidebar.TLabelframe")
        grp_params.pack(fill="x", pady=6)

        param_f = ttk.Frame(grp_params)
        param_f.pack(fill="x", pady=2)
        ttk.Label(param_f, text="Classes:").pack(side="left")
        self.var_classes = tk.IntVar(value=3)
        sp_classes = ttk.Spinbox(param_f, from_=2, to=6, textvariable=self.var_classes, width=4)
        sp_classes.pack(side="right")

        bin_f = ttk.Frame(grp_params)
        bin_f.pack(fill="x", pady=2)
        ttk.Label(bin_f, text="Histogram Bins:").pack(side="left")
        self.var_bins = tk.IntVar(value=256)
        sp_bins = ttk.Spinbox(bin_f, values=(64, 128, 256, 512), textvariable=self.var_bins, width=6)
        sp_bins.pack(side="right")

        btn_run = ttk.Button(grp_params, text="⚡ Run Multi-Otsu DP", style="Action.TButton", command=self._run_multi_otsu)
        btn_run.pack(fill="x", pady=6)

        grp_res = ttk.LabelFrame(sidebar, text="3. Calculated Thresholds", style="Sidebar.TLabelframe")
        grp_res.pack(fill="x", pady=6)
        self.txt_thresholds = tk.Text(grp_res, height=6, width=30, font=("Consolas", 9), relief="solid", bd=1)
        self.txt_thresholds.pack(fill="both", expand=True, pady=2)

        disp_frame = ttk.Frame(paned)
        paned.add(disp_frame, weight=1)

        self.fig_mo = Figure(figsize=(8, 6), dpi=100)
        self.fig_mo.patch.set_facecolor("#f8fafc")
        self.ax_mo_orig = self.fig_mo.add_subplot(131)
        self.ax_mo_seg = self.fig_mo.add_subplot(132)
        self.ax_mo_hist = self.fig_mo.add_subplot(133)
        self.fig_mo.tight_layout(pad=2.0)

        self.canvas_mo = FigureCanvasTkAgg(self.fig_mo, master=disp_frame)
        self.canvas_mo.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas_mo, disp_frame).update()

        self.mo_image = None

    def _apply_landsat_to_multi_otsu(self, preset_id: str):
        data = lp.load_preset_bands(preset_id)
        meta = data["meta"]
        idx = st.mndwi(data["green"], data["other"]) if meta["recommended_index"] == "MNDWI" else st.ndwi(data["green"], data["other"])
        idx_norm = (idx - np.nanmin(idx)) / max(float(np.nanmax(idx) - np.nanmin(idx)), 1e-9)
        self.mo_image = idx_norm
        self.lbl_mo_source.config(text=f"{meta['mission']} {meta['sensor']} ({meta['recommended_index']})")
        self._run_multi_otsu()

    def _generate_multi_otsu_demo(self):
        rng = np.random.default_rng(0)
        c1 = rng.normal(0.18, 0.05, 12000)
        c2 = rng.normal(0.52, 0.06, 12000)
        c3 = rng.normal(0.85, 0.05, 12000)
        arr = np.concatenate([c1, c2, c3]).reshape(180, 200)
        self.mo_image = np.clip(arr, 0.0, 1.0)
        self.lbl_mo_source.config(text="Synthetic 3-class distribution (180x200)")
        self.set_status("Generated synthetic multi-class dataset.")
        self._run_multi_otsu()

    def _load_multi_otsu_image(self):
        path = filedialog.askopenfilename(
            title="Select Grayscale Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        try:
            if PIL_AVAILABLE:
                img = Image.open(path).convert("L")
                arr = np.array(img, dtype=np.float64) / 255.0
            else:
                arr = matplotlib.image.imread(path)
                if arr.ndim == 3:
                    arr = arr.mean(axis=2)
                if arr.max() > 1.0:
                    arr = arr / 255.0
            self.mo_image = arr
            self.lbl_mo_source.config(text=f"Loaded {os.path.basename(path)}")
            self._run_multi_otsu()
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _run_multi_otsu(self):
        if self.mo_image is None:
            messagebox.showinfo("No Image", "Please generate demo or load an image first.")
            return

        k = self.var_classes.get()
        bins = self.var_bins.get()

        try:
            thresholds = st.multi_otsu(self.mo_image, classes=k, nbins=bins)
        except Exception as e:
            messagebox.showerror("Multi-Otsu Error", str(e))
            return

        # Display thresholds in text
        self.txt_thresholds.delete("1.0", tk.END)
        self.txt_thresholds.insert(tk.END, f"Classes: {k}\nThresholds ({k-1}):\n")
        for i, t in enumerate(thresholds, 1):
            self.txt_thresholds.insert(tk.END, f"  T{i}: {t:.4f}\n")

        # Create discrete segmentation
        segmented = np.digitize(self.mo_image, bins=thresholds)

        # Plot
        self.ax_mo_orig.clear()
        self.ax_mo_seg.clear()
        self.ax_mo_hist.clear()

        self.ax_mo_orig.imshow(self.mo_image, cmap="gray")
        self.ax_mo_orig.set_title("Input Image", fontsize=10, fontweight="bold")
        self.ax_mo_orig.axis("off")

        self.ax_mo_seg.imshow(segmented, cmap="tab10")
        self.ax_mo_seg.set_title(f"{k}-Class Segmented", fontsize=10, fontweight="bold")
        self.ax_mo_seg.axis("off")

        data = self.mo_image[np.isfinite(self.mo_image)].ravel()
        self.ax_mo_hist.hist(data, bins=bins, color="#cbd5e1", edgecolor="#94a3b8", density=True)
        colors = ["#ef4444", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6"]
        for i, t in enumerate(thresholds):
            col = colors[i % len(colors)]
            self.ax_mo_hist.axvline(t, color=col, linestyle="--", linewidth=2, label=f"T{i+1}={t:.3f}")

        self.ax_mo_hist.set_title("Histogram & Otsu Threshold Splits", fontsize=10, fontweight="bold")
        self.ax_mo_hist.set_xlabel("Pixel Value")
        self.ax_mo_hist.legend(loc="upper right", fontsize=8)
        self.ax_mo_hist.grid(True, linestyle=":", alpha=0.6)

        self.fig_mo.tight_layout(pad=2.0)
        self.canvas_mo.draw()
        self.set_status(f"Multi-Otsu computed {k-1} thresholds successfully.")

    # =========================================================================
    # TAB 3: DSAS SHORELINE CHANGE ANALYSIS
    # =========================================================================
    def _setup_dsas_tab(self):
        paned = ttk.PanedWindow(self.tab_dsas, orient="horizontal")
        paned.pack(fill="both", expand=True)

        # Left panel: parameters and shorelines table
        sidebar = ttk.Frame(paned, padding=8, width=340)
        paned.add(sidebar, weight=0)

        # 1. Baseline settings
        grp_base = ttk.LabelFrame(sidebar, text="1. Baseline & Transect Parameters", style="Sidebar.TLabelframe")
        grp_base.pack(fill="x", pady=4)

        f_sp = ttk.Frame(grp_base)
        f_sp.pack(fill="x", pady=2)
        ttk.Label(f_sp, text="Transect Spacing (m):").pack(side="left")
        self.var_dsas_spacing = tk.DoubleVar(value=50.0)
        ttk.Entry(f_sp, textvariable=self.var_dsas_spacing, width=7).pack(side="right")

        f_sea = ttk.Frame(grp_base)
        f_sea.pack(fill="x", pady=2)
        ttk.Label(f_sea, text="Seaward Length (m):").pack(side="left")
        self.var_dsas_length_sea = tk.DoubleVar(value=400.0)
        ttk.Entry(f_sea, textvariable=self.var_dsas_length_sea, width=7).pack(side="right")

        f_land = ttk.Frame(grp_base)
        f_land.pack(fill="x", pady=2)
        ttk.Label(f_land, text="Landward Length (m):").pack(side="left")
        self.var_dsas_length_land = tk.DoubleVar(value=50.0)
        ttk.Entry(f_land, textvariable=self.var_dsas_length_land, width=7).pack(side="right")

        f_side = ttk.Frame(grp_base)
        f_side.pack(fill="x", pady=2)
        ttk.Label(f_side, text="Sea Side:").pack(side="left")
        self.var_dsas_side = tk.IntVar(value=1)
        ttk.Radiobutton(f_side, text="Left (+1)", variable=self.var_dsas_side, value=1).pack(side="left", padx=6)
        ttk.Radiobutton(f_side, text="Right (-1)", variable=self.var_dsas_side, value=-1).pack(side="left")

        # 2. Shorelines list
        grp_shores = ttk.LabelFrame(sidebar, text="2. Shoreline Epochs", style="Sidebar.TLabelframe")
        grp_shores.pack(fill="x", pady=6)

        btn_load_demo = ttk.Button(grp_shores, text="✨ Load 4-Epoch Retreat Demo", command=self._load_dsas_demo)
        btn_load_demo.pack(fill="x", pady=2)

        btn_load_el_quilish = ttk.Button(grp_shores, text="🌍 Load El-Quilish 2023 (Landsat 1-4)", style="Accent.TButton", command=self._load_el_quilish_dataset)
        btn_load_el_quilish.pack(fill="x", pady=2)

        btn_import_csv = ttk.Button(grp_shores, text="📁 Import Shoreline CSV", command=self._import_shoreline_csv)
        btn_import_csv.pack(fill="x", pady=2)

        btn_clear_shores = ttk.Button(grp_shores, text="🗑️ Clear Shorelines", command=self._clear_shorelines)
        btn_clear_shores.pack(fill="x", pady=2)

        # Treeview of shorelines
        cols = ("year", "unc", "pts")
        self.tree_shores = ttk.Treeview(grp_shores, columns=cols, show="headings", height=4)
        self.tree_shores.heading("year", text="Year")
        self.tree_shores.heading("unc", text="Uncertainty(m)")
        self.tree_shores.heading("pts", text="Points")
        self.tree_shores.column("year", width=65, anchor="center")
        self.tree_shores.column("unc", width=95, anchor="center")
        self.tree_shores.column("pts", width=65, anchor="center")
        self.tree_shores.pack(fill="x", pady=4)

        # 3. Execution & Export
        grp_act = ttk.LabelFrame(sidebar, text="3. Analysis & Export", style="Sidebar.TLabelframe")
        grp_act.pack(fill="x", pady=6)

        btn_calc_dsas = ttk.Button(grp_act, text="⚡ Run DSAS Statistics", style="Action.TButton", command=self._run_dsas_analysis)
        btn_calc_dsas.pack(fill="x", pady=4)

        btn_export_csv = ttk.Button(grp_act, text="💾 Export Results to CSV", style="Accent.TButton", command=self._export_dsas_csv)
        btn_export_csv.pack(fill="x", pady=2)

        # Summary box
        self.lbl_dsas_summary = ttk.Label(sidebar, text="No DSAS run yet.", font=("Segoe UI", 9), justify="left")
        self.lbl_dsas_summary.pack(fill="x", pady=6)

        # Right side: vertical paned window (Map/Plot on top, Detailed Data Table on bottom)
        right_paned = ttk.PanedWindow(paned, orient="vertical")
        paned.add(right_paned, weight=1)

        # Visualizer Frame
        plot_frame = ttk.Frame(right_paned, height=450)
        right_paned.add(plot_frame, weight=3)

        self.fig_dsas = Figure(figsize=(8, 4.5), dpi=100)
        self.fig_dsas.patch.set_facecolor("#f8fafc")
        self.ax_dsas_map = self.fig_dsas.add_subplot(121)
        self.ax_dsas_rates = self.fig_dsas.add_subplot(122)
        self.fig_dsas.tight_layout(pad=2.5)

        self.canvas_dsas = FigureCanvasTkAgg(self.fig_dsas, master=plot_frame)
        self.canvas_dsas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(self.canvas_dsas, plot_frame).update()

        # Results Table Frame
        table_frame = ttk.LabelFrame(right_paned, text="Per-Transect DSAS Metrics Table", padding=4)
        right_paned.add(table_frame, weight=2)

        tbl_scroll = ttk.Scrollbar(table_frame, orient="vertical")
        tcols = ("id", "station", "sce", "nsm", "epr", "lrr", "lci", "wlr")
        self.tree_results = ttk.Treeview(table_frame, columns=tcols, show="headings", yscrollcommand=tbl_scroll.set)
        tbl_scroll.config(command=self.tree_results.yview)
        tbl_scroll.pack(side="right", fill="y")

        col_defs = [
            ("id", "#", 45),
            ("station", "Station (m)", 85),
            ("sce", "SCE (m)", 80),
            ("nsm", "NSM (m)", 80),
            ("epr", "EPR (m/yr)", 85),
            ("lrr", "LRR (m/yr)", 85),
            ("lci", "LCI (95%)", 85),
            ("wlr", "WLR (m/yr)", 85),
        ]
        for col_id, col_name, col_w in col_defs:
            self.tree_results.heading(col_id, text=col_name)
            self.tree_results.column(col_id, width=col_w, anchor="center")

        self.tree_results.pack(fill="both", expand=True)

        self.dsas_baseline = np.array([[0.0, 0.0], [1000.0, 0.0]])
        self.dsas_results = None

    def _load_dsas_demo(self):
        self.extracted_shorelines.clear()
        baseline = np.array([[0.0, 0.0], [1000.0, 0.0]])
        self.dsas_baseline = baseline

        years = [1990.0, 2000.0, 2010.0, 2020.0]
        uncertainties = [10.0, 8.0, 5.0, 3.0]
        xs = np.linspace(-50, 1050, 150)

        for yr, unc in zip(years, uncertainties):
            # Retreating coastline with curved embayment
            # Shoreline moves closer to baseline over time (~1.2 m/year retreat)
            y_pts = 220.0 - 1.2 * (yr - 1990.0) + 12.0 * np.sin(xs / 140.0)
            pts = np.column_stack([xs, y_pts])
            self.extracted_shorelines.append({
                "name": f"Shoreline {int(yr)}",
                "year": yr,
                "uncertainty": unc,
                "points": pts
            })

        self._refresh_dsas_shorelines_ui()
        self.set_status("Loaded USGS DSAS 4-epoch shoreline retreat demo.")
        self._run_dsas_analysis()

    def _load_el_quilish_dataset(self):
        try:
            import el_quilish_dataset as eq
            self.extracted_shorelines.clear()
            baseline, shorelines = eq.get_el_quilish_shorelines()
            self.dsas_baseline = baseline
            self.extracted_shorelines = shorelines
            self.var_dsas_spacing.set(250.0)
            self.var_dsas_length_sea.set(1800.0)
            self.var_dsas_length_land.set(100.0)
            self.var_dsas_side.set(1)
            self._refresh_dsas_shorelines_ui()
            self.set_status("Loaded El-Quilish et al. (2023) Landsat 1, 2, 3, 4 Damietta Promontory dataset.")
            self._run_dsas_analysis()
        except Exception as e:
            messagebox.showerror("Error Loading Dataset", str(e))

    def _clear_shorelines(self):
        self.extracted_shorelines.clear()
        self._refresh_dsas_shorelines_ui()
        self.tree_results.delete(*self.tree_results.get_children())
        self.ax_dsas_map.clear()
        self.ax_dsas_rates.clear()
        self.canvas_dsas.draw()
        self.lbl_dsas_summary.config(text="Cleared all shorelines.")

    def _refresh_dsas_shorelines_ui(self):
        self.tree_shores.delete(*self.tree_shores.get_children())
        for sh in self.extracted_shorelines:
            self.tree_shores.insert("", "end", values=(
                f"{sh['year']:.1f}",
                f"{sh['uncertainty']:.1f}",
                len(sh['points'])
            ))

    def _import_shoreline_csv(self):
        path = filedialog.askopenfilename(
            title="Import Shoreline Coordinates CSV",
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All files", "*.*")]
        )
        if not path:
            return

        # Simple prompt for year & uncertainty
        try:
            pts = []
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 2:
                        try:
                            x, y = float(row[0].strip()), float(row[1].strip())
                            pts.append([x, y])
                        except ValueError:
                            continue  # skip headers
            if len(pts) < 2:
                messagebox.showerror("Invalid File", "Could not parse at least 2 coordinate points from CSV.")
                return

            pts_arr = np.array(pts, dtype=float)
            year = 2020.0
            self.extracted_shorelines.append({
                "name": os.path.basename(path),
                "year": year,
                "uncertainty": 5.0,
                "points": pts_arr
            })
            self._refresh_dsas_shorelines_ui()
            self.set_status(f"Imported {len(pts)} points from {os.path.basename(path)}.")
        except Exception as e:
            messagebox.showerror("Import Error", str(e))

    def _run_dsas_analysis(self):
        if len(self.extracted_shorelines) < 2:
            messagebox.showinfo("Need Shorelines", "Please load at least 2 shoreline epochs to compute change rates.")
            return

        spacing = self.var_dsas_spacing.get()
        length_sea = self.var_dsas_length_sea.get()
        length_land = self.var_dsas_length_land.get()
        side = self.var_dsas_side.get()

        shoreline_list = [sh["points"] for sh in self.extracted_shorelines]
        years = np.array([sh["year"] for sh in self.extracted_shorelines])
        uncs = np.array([sh["uncertainty"] for sh in self.extracted_shorelines])

        try:
            origins, dirs = st.make_transects(
                self.dsas_baseline, spacing=spacing,
                length_sea=length_sea, length_land=length_land, side=side
            )
            distances = st.shoreline_distances(
                origins, dirs, shoreline_list,
                length_sea=length_sea, length_land=length_land, pick="seaward"
            )
            stats = st.dsas_statistics(distances, years, uncertainty=uncs)
        except Exception as e:
            messagebox.showerror("Calculation Error", str(e))
            return

        self.dsas_results = {
            "origins": origins,
            "dirs": dirs,
            "distances": distances,
            "stats": stats,
            "years": years,
            "spacing": spacing
        }

        # Populate Results Treeview
        self.tree_results.delete(*self.tree_results.get_children())
        n_transects = len(origins)
        for i in range(n_transects):
            station = i * spacing
            sce = stats["SCE"][i]
            nsm = stats["NSM"][i]
            epr = stats["EPR"][i]
            lrr = stats["LRR"][i]
            lci = stats["LCI"][i]
            wlr = stats["WLR"][i]

            fmt = lambda v: f"{v:.2f}" if np.isfinite(v) else "--"
            self.tree_results.insert("", "end", values=(
                f"T{i+1}", f"{station:.0f}",
                fmt(sce), fmt(nsm), fmt(epr), fmt(lrr), fmt(lci), fmt(wlr)
            ))

        # Update Summary Labels
        mean_epr = np.nanmean(stats["EPR"])
        mean_lrr = np.nanmean(stats["LRR"])
        mean_wlr = np.nanmean(stats["WLR"])
        mean_sce = np.nanmean(stats["SCE"])
        self.lbl_dsas_summary.config(
            text=f"Transects: {n_transects} | Spacing: {spacing} m\n"
                 f"Mean EPR: {mean_epr:.2f} m/yr\n"
                 f"Mean LRR: {mean_lrr:.2f} m/yr\n"
                 f"Mean WLR: {mean_wlr:.2f} m/yr\n"
                 f"Mean SCE: {mean_sce:.1f} m"
        )

        # Plot DSAS Map & Rates
        self._plot_dsas_results(origins, dirs, length_sea, length_land, stats)
        self.set_status("DSAS Shoreline Change Analysis completed successfully.")

    def _plot_dsas_results(self, origins, dirs, length_sea, length_land, stats):
        self.ax_dsas_map.clear()
        self.ax_dsas_rates.clear()

        # 1. Map View
        # Baseline
        bx, by = self.dsas_baseline[:, 0], self.dsas_baseline[:, 1]
        self.ax_dsas_map.plot(bx, by, "k-", linewidth=2.5, label="Baseline")

        # Transects
        for i, (o, d) in enumerate(zip(origins, dirs)):
            p_land = o - length_land * d
            p_sea = o + length_sea * d
            self.ax_dsas_map.plot([p_land[0], p_sea[0]], [p_land[1], p_sea[1]],
                                  color="#94a3b8", linestyle=":", linewidth=0.8)

        # Shorelines
        palette = cm.viridis(np.linspace(0.1, 0.9, len(self.extracted_shorelines)))
        for sh, col in zip(self.extracted_shorelines, palette):
            pts = sh["points"]
            self.ax_dsas_map.plot(pts[:, 0], pts[:, 1], linewidth=1.8, color=col,
                                  label=f"{int(sh['year'])} (±{sh['uncertainty']}m)")

        self.ax_dsas_map.set_title("DSAS Map View (Baseline & Transects)", fontsize=10, fontweight="bold")
        self.ax_dsas_map.set_xlabel("X (m)")
        self.ax_dsas_map.set_ylabel("Y (m)")
        self.ax_dsas_map.legend(loc="upper right", fontsize=8)
        self.ax_dsas_map.grid(True, linestyle="--", alpha=0.5)

        # 2. Rates View (EPR, LRR, WLR)
        stations = np.arange(len(origins)) * self.var_dsas_spacing.get()
        epr = stats["EPR"]
        lrr = stats["LRR"]
        wlr = stats["WLR"]
        lci = stats["LCI"]

        self.ax_dsas_rates.axhline(0, color="gray", linestyle="-", linewidth=1)
        self.ax_dsas_rates.plot(stations, epr, "o-", color="#0284c7", label="EPR (m/yr)", markersize=4)
        self.ax_dsas_rates.plot(stations, lrr, "s--", color="#16a34a", label="LRR (m/yr)", markersize=4)
        self.ax_dsas_rates.plot(stations, wlr, "^:", color="#dc2626", label="WLR (m/yr)", markersize=4)

        # Error envelope on LRR if available
        if np.any(np.isfinite(lci)):
            valid = np.isfinite(lrr) & np.isfinite(lci)
            self.ax_dsas_rates.fill_between(stations[valid], (lrr - lci)[valid], (lrr + lci)[valid],
                                            color="#16a34a", alpha=0.15, label="LRR 95% CI")

        self.ax_dsas_rates.set_title("Shoreline Change Rates Along Baseline", fontsize=10, fontweight="bold")
        self.ax_dsas_rates.set_xlabel("Baseline Distance (m)")
        self.ax_dsas_rates.set_ylabel("Change Rate (m/year)")
        self.ax_dsas_rates.legend(loc="upper right", fontsize=8)
        self.ax_dsas_rates.grid(True, linestyle="--", alpha=0.5)

        self.fig_dsas.tight_layout(pad=2.5)
        self.canvas_dsas.draw()

    def _export_dsas_csv(self):
        if self.dsas_results is None:
            messagebox.showwarning("No Results", "Run DSAS analysis first before exporting.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV file", "*.csv"), ("All files", "*.*")],
            title="Export DSAS Statistics"
        )
        if not path:
            return

        try:
            stats = self.dsas_results["stats"]
            origins = self.dsas_results["origins"]
            spacing = self.dsas_results["spacing"]

            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Transect_ID", "Station_m", "Origin_X", "Origin_Y",
                                 "SCE_m", "NSM_m", "EPR_m_yr", "LRR_m_yr", "LCI_m_yr", "WLR_m_yr"])
                for i in range(len(origins)):
                    writer.writerow([
                        f"T{i+1}",
                        i * spacing,
                        origins[i][0],
                        origins[i][1],
                        stats["SCE"][i],
                        stats["NSM"][i],
                        stats["EPR"][i],
                        stats["LRR"][i],
                        stats["LCI"][i],
                        stats["WLR"][i],
                    ])
            self.set_status(f"Exported DSAS metrics to {os.path.basename(path)}")
            messagebox.showinfo("Export Successful", f"Saved DSAS metrics to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Failed", str(e))

    # =========================================================================
    # TAB 4: METHODOLOGY & GUIDE
    # =========================================================================
    def _setup_about_tab(self):
        frame = ttk.Frame(self.tab_about, padding=20)
        frame.pack(fill="both", expand=True)

        txt = tk.Text(frame, wrap="word", font=("Segoe UI", 10), padx=14, pady=14, relief="flat", bg="#f8fafc")
        txt.pack(fill="both", expand=True)

        content = """Shoreline Analysis & Water Extraction Studio
=============================================

1. Water Indices (Tab 1)
-----------------------
• NDWI (McFeeters, 1996): (Green - NIR) / (Green + NIR)
  Designed to delineate open water features and enhance water bodies while suppressing soil and terrestrial vegetation.
• MNDWI (Xu, 2006): (Green - SWIR) / (Green + SWIR)
  Replaces NIR with SWIR band. Effectively reduces built-up land noise, making it superior for coastal and urban water delineation.
• Water Masking: Pixels > threshold are classified as water. Supports automated Otsu, zero-threshold, or manual tuning.

2. Otsu & Multi-Otsu Thresholding (Tabs 1 & 2)
---------------------------------------------
• Classic Otsu: Finds the optimal single threshold that maximizes between-class variance sigma_b^2 = w0 * w1 * (mu0 - mu1)^2.
• Multi-Otsu: Uses exact dynamic programming (DP) in O(classes * nbins^2) to split the histogram into N arbitrary contiguous classes.

3. USGS DSAS Shoreline Change Analysis (Tab 3)
---------------------------------------------
The Digital Shoreline Analysis System (DSAS) casts perpendicular transects across a reference baseline and measures shoreline displacement over time.

Key Metrics Computed:
• SCE (Shoreline Change Envelope): Total distance between farthest seaward and landward shorelines (m).
• NSM (Net Shoreline Movement): Distance between the youngest and oldest shoreline positions (m).
• EPR (End Point Rate): Net movement divided by the time elapsed between oldest and youngest surveys (m/yr).
• LRR (Linear Regression Rate): Ordinary least squares (OLS) slope of distance versus time across all dates (m/yr).
• LCI (Confidence Interval): 95% confidence interval for the LRR estimate.
• WLR (Weighted Linear Regression): Accounts for spatial measurement uncertainty (weights = 1 / uncertainty^2).

End-to-End Workflow:
1. Go to Tab 1 -> Click "✨ Generate Coastal Demo Scene" or load your own satellite bands.
2. Click "⚡ Compute Index & Mask" to delineate water.
3. Click "📍 Extract Shoreline Contour -> DSAS" to extract the shoreline vector.
4. Go to Tab 3 -> Click "✨ Load 4-Epoch Retreat Demo" (or add multi-temporal shorelines) and click "⚡ Run DSAS Statistics".
5. Explore the interactive map, change rate curves, per-transect table, and export everything to CSV!
"""
        txt.insert("1.0", content)
        txt.config(state="disabled")

    def _load_initial_demos(self):
        """Populate tabs with initial demo scenes on launch."""
        self._apply_landsat_preset_by_id("real_l8_2026_damietta", auto_run_multi=True)
        self._load_dsas_demo()
        self.notebook.select(self.tab_front)
        self.set_status("Welcome to Shoreline Analysis Studio! Real USGS Landsat presets & live footage ready.")


if __name__ == "__main__":
    app = ShorelineStudioApp()
    app.mainloop()
