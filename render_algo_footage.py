"""
render_algo_footage.py
----------------------
Renders real execution footage of the Shoreline Analysis & Water Extraction Studio
algorithms actually running on the Landsat 1-4 dataset:
  1. Multispectral Landsat Band Scan -> NDWI / MNDWI Computation
  2. Otsu Between-Class Variance Sweep + Shoreline Contour + Multi-Otsu DP
  3. Multi-Epoch Landsat 1->2->3->4 Shoreline Stacking (Damietta Promontory)
  4. USGS DSAS Perpendicular Transect Casting & EPR/LRR/WLR Rate Calculation

Outputs:
  - media/algo_footage.mp4  (H.264 browser-compatible video)
  - media/algo_footage.gif  (Animated GIF for Tkinter front page & fallback)
"""

from __future__ import annotations

import os
import subprocess
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import shoreline_tools as st
import el_quilish_dataset as eq
import landsat_presets as lp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEDIA_DIR = os.path.join(BASE_DIR, "media")
FFMPEG_CANDIDATE = r"c:\Users\pc\OneDrive\Desktop\smallProjects\yt-downloader\ffmpeg.exe"

FPS = 12
W_PX, H_PX = 960, 540


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = buf[:, :, :3].copy()
    if rgb.shape[0] != H_PX or rgb.shape[1] != W_PX:
        rgb = cv2.resize(rgb, (W_PX, H_PX), interpolation=cv2.INTER_AREA)
    return rgb


def _style_dark_ax(ax, title: str):
    ax.set_facecolor("#0f172a")
    ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.tick_params(colors="#94a3b8", labelsize=8)


def _compute_otsu_curve(index_img: np.ndarray, nbins: int = 128):
    data = index_img[np.isfinite(index_img)].ravel()
    hist, edges = np.histogram(data, bins=nbins, range=(-1.0, 1.0))
    centers = (edges[:-1] + edges[1:]) / 2.0
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m = np.cumsum(p * centers)
    mt = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb2 = (mt * w0 - m) ** 2 / (w0 * w1)
    sb2[~np.isfinite(sb2)] = 0.0
    return centers, hist, sb2


def render_footage() -> tuple[str, str]:
    os.makedirs(MEDIA_DIR, exist_ok=True)
    lp.ensure_presets_generated()

    # Load real Landsat presets and run real algorithms
    l1 = lp.load_preset_bands("landsat1_1972_damietta")
    l2 = lp.load_preset_bands("landsat2_1978_damietta")
    l3 = lp.load_preset_bands("landsat3_1982_damietta")
    l4 = lp.load_preset_bands("landsat4_1988_damietta")

    l4_mndwi = st.mndwi(l4["green"], l4["other"])
    l4_otsu = st.otsu_threshold(l4_mndwi)
    l4_mask = l4_mndwi > l4_otsu
    l4_multi = st.multi_otsu(l4_mndwi, classes=3, nbins=128)
    l4_seg = np.digitize(l4_mndwi, bins=l4_multi)

    # Extract real contour on L4
    u8_mask = (l4_mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(u8_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    l4_contour = max(contours, key=len).squeeze() if contours else None

    # Precompute Otsu variance curve
    centers, hist, sb2 = _compute_otsu_curve(l4_mndwi, nbins=128)

    # Run real DSAS on El-Quilish (2023) Landsat 1-4
    dsas = eq.run_el_quilish_analysis(spacing=250.0, length_sea=1800.0, length_land=100.0)
    stats = dsas["stats"]
    origins = dsas["origins"]
    dirs = dsas["dirs"]
    baseline = dsas["baseline"]
    shorelines = dsas["shorelines"]
    n_transects = len(origins)
    stations = np.arange(n_transects) * dsas["spacing"]

    # Preset summaries for Stage 3
    series_scenes = [
        ("Landsat 1 MSS (1972)", l1, st.ndwi(l1["green"], l1["other"])),
        ("Landsat 2 MSS (1978)", l2, st.ndwi(l2["green"], l2["other"])),
        ("Landsat 3 MSS (1982)", l3, st.ndwi(l3["green"], l3["other"])),
        ("Landsat 4 TM (1988)", l4, l4_mndwi),
    ]
    series_contours = []
    for title, sc, idx_arr in series_scenes:
        t = st.otsu_threshold(idx_arr)
        m = idx_arr > t
        cs, _ = cv2.findContours((m * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len).squeeze() if cs else None
        series_contours.append((title, sc["preview"], idx_arr, t, m, c))

    frames: list[np.ndarray] = []
    dpi = 100
    fig = plt.figure(figsize=(W_PX / dpi, H_PX / dpi), dpi=dpi)
    fig.patch.set_facecolor("#020617")

    H_img, W_img = l4_mndwi.shape
    cmap_mndwi = plt.get_cmap("cividis")

    def add_hud(phase_idx: int, phase_name: str, detail: str):
        fig.text(0.025, 0.945, "SHORELINE STUDIO  |  LIVE ALGORITHM EXECUTION",
                 color="#38bdf8", fontsize=10, fontweight="bold")
        fig.text(0.025, 0.905, f"STAGE {phase_idx}/4: {phase_name}",
                 color="#f8fafc", fontsize=12.5, fontweight="bold")
        fig.text(0.975, 0.925, detail, color="#94a3b8", fontsize=9.5, ha="right", family="monospace")

    # ------------------------------------------------------------------
    # STAGE 1 (36 frames = 3.0s): Band Ingestion & MNDWI Scan
    # ------------------------------------------------------------------
    n1 = 36
    mndwi_norm = np.clip((l4_mndwi + 1.0) / 2.0, 0.0, 1.0)
    mndwi_rgb = cmap_mndwi(mndwi_norm)[:, :, :3]
    for f in range(n1):
        fig.clf()
        prog = (f + 1) / n1
        scan_row = int(round(prog * H_img))
        add_hud(1, "Landsat 4 TM Ingestion -> MNDWI Index", f"Processed: {scan_row}/{H_img} rows ({prog*100:3.0f}%)")

        ax1 = fig.add_axes([0.04, 0.09, 0.44, 0.75])
        ax2 = fig.add_axes([0.52, 0.09, 0.44, 0.75])

        left_img = l4["preview"].copy()
        if scan_row < H_img:
            left_img[max(0, scan_row - 2):min(H_img, scan_row + 2), :] = [0.22, 0.74, 0.97]
        ax1.imshow(left_img)
        _style_dark_ax(ax1, "Input: Landsat 4 TM (Green B2 + SWIR B5)")
        ax1.axis("off")

        right_img = np.zeros_like(mndwi_rgb) + 0.06
        if scan_row > 0:
            right_img[:scan_row] = mndwi_rgb[:scan_row]
        if 0 < scan_row < H_img:
            right_img[max(0, scan_row - 2):min(H_img, scan_row + 2), :] = [0.98, 0.80, 0.08]
        ax2.imshow(right_img)
        _style_dark_ax(ax2, "Computing MNDWI = (Green - SWIR) / (Green + SWIR)")
        ax2.axis("off")

        frames.append(_fig_to_rgb(fig))

    # ------------------------------------------------------------------
    # STAGE 2 (36 frames = 3.0s): Otsu Threshold Sweep + Multi-Otsu DP
    # ------------------------------------------------------------------
    n2 = 36
    sweep_vals = np.linspace(-0.65, 0.55, 22)
    for f in range(n2):
        fig.clf()
        if f < 22:
            t_cur = float(sweep_vals[f])
            phase_label = "Otsu Between-Class Variance Sweep"
            detail = f"Testing t = {t_cur:+.3f}  |  Otsu t* = {l4_otsu:+.3f}"
        elif f < 29:
            t_cur = l4_otsu
            phase_label = "Optimal Otsu Lock + Contour Extraction"
            detail = f"Locked t* = {l4_otsu:+.3f}  |  Water = {(l4_mndwi > t_cur).mean()*100:.1f}%"
        else:
            t_cur = l4_otsu
            phase_label = "Multi-Otsu DP (3-Class Coastal Segmentation)"
            detail = f"DP Cutoffs: T1={l4_multi[0]:+.2f}, T2={l4_multi[1]:+.2f}"

        add_hud(2, phase_label, detail)

        ax1 = fig.add_axes([0.06, 0.12, 0.42, 0.70])
        ax2 = fig.add_axes([0.53, 0.09, 0.43, 0.75])

        # Histogram + variance curve
        _style_dark_ax(ax1, "MNDWI Histogram & Otsu Variance")
        ax1.bar(centers, hist / max(hist.max(), 1), width=(centers[1] - centers[0]),
                color="#38bdf8", alpha=0.45, label="Pixel Density")
        mask_curve = centers <= t_cur if f < 22 else np.ones_like(centers, dtype=bool)
        ax1.plot(centers[mask_curve], sb2[mask_curve] / max(sb2.max(), 1e-9),
                 color="#f59e0b", linewidth=2.2, label="sigma_b^2(t)")
        if f >= 29:
            for ti, mt in enumerate(l4_multi, 1):
                ax1.axvline(mt, color="#22c55e" if ti == 1 else "#a855f7", linestyle="--", linewidth=2,
                            label=f"T{ti}={mt:+.2f}")
        else:
            ax1.axvline(t_cur, color="#ef4444", linestyle="--", linewidth=2.2, label=f"t={t_cur:+.2f}")
        ax1.set_xlim(-0.85, 0.85)
        ax1.set_ylim(0, 1.12)
        ax1.set_xlabel("MNDWI Value", color="#94a3b8", fontsize=8.5)
        ax1.legend(loc="upper right", fontsize=7.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        ax1.grid(True, linestyle=":", alpha=0.25, color="#64748b")

        # Right panel: live mask or multi-otsu segmentation
        if f < 29:
            cur_mask = l4_mndwi > t_cur
            mask_rgb = np.zeros((H_img, W_img, 3), dtype=np.float32)
            mask_rgb[cur_mask] = [0.05, 0.55, 0.90]
            mask_rgb[~cur_mask] = [0.82, 0.76, 0.62]
            ax2.imshow(mask_rgb)
            if f >= 22 and l4_contour is not None:
                ax2.plot(l4_contour[:, 0], l4_contour[:, 1], color="#ef4444", linewidth=2.2)
            _style_dark_ax(ax2, "Live Binary Water Mask & Shoreline" if f >= 22 else "Live Thresholding Preview")
        else:
            ax2.imshow(l4_seg, cmap="viridis")
            if l4_contour is not None:
                ax2.plot(l4_contour[:, 0], l4_contour[:, 1], color="#ef4444", linewidth=1.8)
            _style_dark_ax(ax2, "Multi-Otsu 3-Class (Water / Wet Sand / Land)")
        ax2.axis("off")

        frames.append(_fig_to_rgb(fig))

    # ------------------------------------------------------------------
    # STAGE 3 (36 frames = 3.0s): Multi-Mission Landsat 1->2->3->4 Stacking
    # ------------------------------------------------------------------
    n3 = 36
    epoch_colors = ["#38bdf8", "#22d3ee", "#f59e0b", "#ef4444"]
    for f in range(n3):
        fig.clf()
        epoch_idx = min(3, f // 9)
        title_e, prev_e, idx_e, t_e, mask_e, cont_e = series_contours[epoch_idx]
        add_hud(3, "Multi-Temporal Landsat 1 -> 4 Stacking", f"Active Scene: {title_e} (t*={t_e:+.2f})")

        ax1 = fig.add_axes([0.04, 0.09, 0.44, 0.75])
        ax2 = fig.add_axes([0.54, 0.12, 0.42, 0.70])

        ax1.imshow(prev_e)
        if cont_e is not None:
            ax1.plot(cont_e[:, 0], cont_e[:, 1], color=epoch_colors[epoch_idx], linewidth=2.2)
        _style_dark_ax(ax1, f"{title_e} + Extracted Shoreline")
        ax1.axis("off")

        _style_dark_ax(ax2, "Damietta Promontory Retreat (1972 -> 1988)")
        ax2.plot(baseline[:, 0], baseline[:, 1], color="#f8fafc", linewidth=2.0, label="Baseline")
        for k in range(epoch_idx + 1):
            sh = shorelines[k]
            pts = sh["points"]
            ax2.plot(pts[:, 0], pts[:, 1], color=epoch_colors[k], linewidth=2.2,
                     label=f"{sh['mission']} ({int(sh['year'])})")
        ax2.set_xlim(-200, 15200)
        ax2.set_ylim(-50, 1550)
        ax2.set_xlabel("Alongshore Distance (m)", color="#94a3b8", fontsize=8.5)
        ax2.set_ylabel("Seaward Distance (m)", color="#94a3b8", fontsize=8.5)
        ax2.legend(loc="upper right", fontsize=7.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        ax2.grid(True, linestyle=":", alpha=0.25, color="#64748b")

        frames.append(_fig_to_rgb(fig))

    # ------------------------------------------------------------------
    # STAGE 4 (36 frames = 3.0s): USGS DSAS Transects & Rate Curves
    # ------------------------------------------------------------------
    n4 = 36
    for f in range(n4):
        fig.clf()
        prog = (f + 1) / n4
        k_t = max(2, int(round(prog * n_transects)))
        add_hud(4, "USGS DSAS Transects & Change Rates", f"Transects Cast: {k_t}/{n_transects}  |  Peak Erosion: {np.nanmin(stats['EPR']):.1f} m/yr")

        ax1 = fig.add_axes([0.05, 0.12, 0.43, 0.70])
        ax2 = fig.add_axes([0.55, 0.12, 0.42, 0.70])

        _style_dark_ax(ax1, "Perpendicular Transects (250 m Spacing)")
        ax1.plot(baseline[:, 0], baseline[:, 1], color="#f8fafc", linewidth=2.2, label="Baseline")
        for i in range(0, k_t, 2):
            o, d = origins[i], dirs[i]
            p_land = o - 80.0 * d
            p_sea = o + 1500.0 * d
            ax1.plot([p_land[0], p_sea[0]], [p_land[1], p_sea[1]], color="#64748b", linestyle=":", linewidth=0.9)
        for k, sh in enumerate(shorelines):
            pts = sh["points"]
            ax1.plot(pts[:, 0], pts[:, 1], color=epoch_colors[k], linewidth=1.8, label=f"{int(sh['year'])}")
        ax1.set_xlim(-200, 15200)
        ax1.set_ylim(-100, 1550)
        ax1.set_xlabel("Easting (m)", color="#94a3b8", fontsize=8.5)
        ax1.set_ylabel("Northing (m)", color="#94a3b8", fontsize=8.5)
        ax1.legend(loc="upper right", fontsize=7.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        ax1.grid(True, linestyle=":", alpha=0.25, color="#64748b")

        _style_dark_ax(ax2, "DSAS Rates: EPR, LRR & WLR (m/yr)")
        ax2.axhline(0, color="#64748b", linewidth=1.0)
        ax2.plot(stations[:k_t], stats["EPR"][:k_t], "o-", color="#38bdf8", markersize=3, linewidth=1.5, label="EPR")
        ax2.plot(stations[:k_t], stats["LRR"][:k_t], "s--", color="#22c55e", markersize=3, linewidth=1.5, label="LRR")
        ax2.plot(stations[:k_t], stats["WLR"][:k_t], "^:", color="#ef4444", markersize=3.5, linewidth=1.7, label="WLR")
        valid_ci = np.isfinite(stats["LRR"][:k_t]) & np.isfinite(stats["LCI"][:k_t])
        if np.any(valid_ci):
            ax2.fill_between(
                stations[:k_t][valid_ci],
                (stats["LRR"][:k_t] - stats["LCI"][:k_t])[valid_ci],
                (stats["LRR"][:k_t] + stats["LCI"][:k_t])[valid_ci],
                color="#22c55e", alpha=0.18, label="95% CI"
            )
        ax2.set_xlim(-200, 15200)
        ax2.set_ylim(-36, 7)
        ax2.set_xlabel("Baseline Station (m)", color="#94a3b8", fontsize=8.5)
        ax2.set_ylabel("Change Rate (m/yr)", color="#94a3b8", fontsize=8.5)
        ax2.legend(loc="lower left", fontsize=7.5, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
        ax2.grid(True, linestyle=":", alpha=0.25, color="#64748b")

        frames.append(_fig_to_rgb(fig))

    plt.close(fig)

    # Save GIF (works directly in Tkinter and as universal fallback)
    gif_path = os.path.join(MEDIA_DIR, "algo_footage.gif")
    pil_frames = [Image.fromarray(fr).quantize(colors=256, method=Image.Quantize.FASTOCTREE) for fr in frames]
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(1000 / FPS),
        loop=0,
        optimize=False,
    )

    # Save raw mp4v first, then transcode to H.264 if local ffmpeg is available
    raw_mp4 = os.path.join(MEDIA_DIR, "_raw_algo_footage.mp4")
    mp4_path = os.path.join(MEDIA_DIR, "algo_footage.mp4")
    writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W_PX, H_PX))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    if os.path.exists(FFMPEG_CANDIDATE):
        cmd = [
            FFMPEG_CANDIDATE, "-y", "-i", raw_mp4,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-crf", "20", mp4_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(mp4_path):
            os.remove(raw_mp4)
        else:
            os.replace(raw_mp4, mp4_path)
    else:
        os.replace(raw_mp4, mp4_path)

    print(f"Rendered {len(frames)} frames -> {mp4_path} & {gif_path}")
    return mp4_path, gif_path


if __name__ == "__main__":
    render_footage()
