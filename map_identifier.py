"""
map_identifier.py
-----------------
Smart Single-Image Map & Satellite Photo Identifier and Water/Shoreline Extractor.

Given any single RGB or grayscale map image (Google Maps / OpenStreetMap screenshot,
nautical chart, aerial/satellite true-color photo, or grayscale index image):
  1. Automatically identifies the image type:
       - "cartographic"    : vector/tile map (flat water & land polygons, sharp roads/labels)
       - "satellite_rgb"   : natural-color satellite or aerial coastal imagery
       - "grayscale_index" : single-band or grayscale intensity/index map
  2. Computes a tailored water-likelihood index in [-1.0, +1.0].
  3. Runs Otsu thresholding, Multi-Otsu DP segmentation, and morphological cleanup
     to extract a clean binary water mask and shoreline contour.
"""

from __future__ import annotations

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

import shoreline_tools as st


def _rgb_to_hsv_np(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..1] -> HSV (H in [0..360), S in [0..1], V in [0..1])."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    nonzero = delta > 1e-6
    mr = nonzero & (cmax == r)
    mg = nonzero & (cmax == g)
    mb = nonzero & (cmax == b)

    h[mr] = (60.0 * (((g[mr] - b[mr]) / delta[mr]) % 6.0))
    h[mg] = (60.0 * (((b[mg] - r[mg]) / delta[mg]) + 2.0))
    h[mb] = (60.0 * (((r[mb] - g[mb]) / delta[mb]) + 4.0))

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def identify_map_type(img: np.ndarray) -> dict:
    """
    Classify an uploaded image as 'cartographic', 'satellite_rgb', or 'grayscale_index'.
    Returns dict with 'map_type', 'label', 'confidence', and diagnostic metrics.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1):
        return {
            "map_type": "grayscale_index",
            "label": "Grayscale Map / Single-Band Image",
            "confidence": 0.95,
            "flat_ratio": 0.0,
            "blue_map_ratio": 0.0,
        }

    rgb = arr[:, :, :3]
    # Check if RGB channels are effectively identical (grayscale saved as RGB)
    channel_spread = np.mean(np.abs(rgb[:, :, 0] - rgb[:, :, 1]) + np.abs(rgb[:, :, 1] - rgb[:, :, 2]))
    if channel_spread < 0.01:
        return {
            "map_type": "grayscale_index",
            "label": "Grayscale Map / Single-Band Image",
            "confidence": 0.92,
            "flat_ratio": 0.0,
            "blue_map_ratio": 0.0,
        }

    # Measure flat-fill ratio (cartographic maps have large areas of nearly zero local gradient)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.hypot(gx, gy)
    flat_ratio = float(np.mean(grad < 0.008))

    # Measure characteristic cartographic water hues (OSM/Google Maps light blue/cyan)
    h, s, v = _rgb_to_hsv_np(rgb)
    blue_map_px = (h >= 175.0) & (h <= 245.0) & (s >= 0.14) & (v >= 0.45) & (rgb[:, :, 2] > rgb[:, :, 0] + 0.06)
    blue_map_ratio = float(np.mean(blue_map_px))

    # Measure bright near-white background typical of cartographic land/urban tiles
    bright_neutral = float(np.mean((s < 0.12) & (v > 0.78)))

    score_carto = 0.55 * flat_ratio + 0.30 * min(1.0, blue_map_ratio * 3.0) + 0.25 * min(1.0, bright_neutral * 2.5)
    if score_carto >= 0.42 or (flat_ratio > 0.55 and (blue_map_ratio > 0.05 or bright_neutral > 0.15)):
        conf = float(np.clip(0.55 + score_carto * 0.45, 0.55, 0.99))
        return {
            "map_type": "cartographic",
            "label": "Cartographic Vector / Tile Map (e.g., OSM / Google Maps)",
            "confidence": conf,
            "flat_ratio": flat_ratio,
            "blue_map_ratio": blue_map_ratio,
        }

    conf = float(np.clip(0.60 + (1.0 - flat_ratio) * 0.35, 0.60, 0.98))
    return {
        "map_type": "satellite_rgb",
        "label": "True-Color Satellite / Aerial Photo",
        "confidence": conf,
        "flat_ratio": flat_ratio,
        "blue_map_ratio": blue_map_ratio,
    }


def compute_map_water_index(img: np.ndarray, map_type: str = "auto") -> tuple[np.ndarray, dict]:
    """
    Compute a normalized water-likelihood index image in [-1.0, +1.0] from a single
    RGB or grayscale map/satellite image.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    info = identify_map_type(arr)
    mode = info["map_type"] if map_type == "auto" else map_type

    if mode == "grayscale_index":
        gray = arr if arr.ndim == 2 else arr[:, :, :3].mean(axis=2)
        idx = 1.0 - 2.0 * gray  # darker water -> positive, brighter land -> negative
        return np.clip(idx, -1.0, 1.0), {**info, "effective_mode": mode}

    rgb = arr[:, :, :3]
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    h, s, v = _rgb_to_hsv_np(rgb)

    if mode == "cartographic":
        # Cartographic water: blue dominates red, hue in cyan-blue [170..250], saturated
        br_diff = (b - r) / (b + r + 0.05)
        hue_score = np.exp(-((h - 210.0) / 32.0) ** 2) * np.clip((s - 0.08) / 0.25, 0.0, 1.0)
        # Penalize dark text/roads (low value) and pure white backgrounds
        not_dark = np.clip((v - 0.15) / 0.30, 0.0, 1.0)
        raw = (1.6 * br_diff + 1.1 * hue_score) * not_dark - 0.35
        idx = np.tanh(raw * 1.4)
        return np.clip(idx, -1.0, 1.0), {**info, "effective_mode": mode}

    # True-color satellite/aerial RGB proxy:
    # Open water has higher B+G relative to R, lower overall reflectance, and avoids bright green vegetation
    blue_red = (b - r) / (b + r + 0.08)
    green_red = (g - r) / (g + r + 0.08)
    # Suppress dense green vegetation where Green strongly exceeds both Blue and Red
    veg_penalty = np.maximum(0.0, g - np.maximum(b, r)) * 2.5
    # Dark water bonus (low luminance with blue >= red)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dark_water = np.clip((0.42 - lum) / 0.35, -0.5, 0.8) * np.where(b + 0.02 >= r, 1.0, 0.2)
    raw = 1.35 * blue_red + 0.55 * green_red + 0.65 * dark_water - veg_penalty
    idx = np.tanh(raw * 1.2)
    return np.clip(idx, -1.0, 1.0), {**info, "effective_mode": mode}


def analyze_single_map_image(img: np.ndarray, map_type: str = "auto", classes: int = 3) -> dict:
    """
    Full single-image map analysis pipeline:
      identify -> water index -> Otsu threshold -> clean mask -> Multi-Otsu -> contour.
    """
    water_index, info = compute_map_water_index(img, map_type=map_type)
    t_otsu = st.otsu_threshold(water_index)
    mask = water_index > t_otsu

    # Clean tiny map-label/road speckles on cartographic maps
    if CV2_AVAILABLE and info["effective_mode"] == "cartographic":
        k = np.ones((3, 3), np.uint8)
        m_u8 = (mask * 255).astype(np.uint8)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k, iterations=1)
        m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k, iterations=1)
        mask = m_u8 > 127

    multi_t = st.multi_otsu(water_index, classes=classes, nbins=128)
    segmented = np.digitize(water_index, bins=multi_t)

    contour = None
    if CV2_AVAILABLE:
        cs, _ = cv2.findContours((mask * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cs:
            longest = max(cs, key=len).squeeze()
            if longest.ndim == 2 and len(longest) > 10:
                contour = longest

    return {
        "info": info,
        "water_index": water_index,
        "otsu_threshold": t_otsu,
        "mask": mask,
        "multi_thresholds": multi_t,
        "segmented": segmented,
        "contour": contour,
    }
