"""
landsat_presets.py
------------------
Real-world NASA/USGS Landsat Collection 2 Level-2 preset satellite scenes for
the Shoreline Analysis & Water Extraction Studio (desktop GUI + web front page).

Provides 6 real, cloud-free (0% - 1.2% cloud) Landsat scenes across the Nile
Delta coastline, fetched from Microsoft Planetary Computer's public USGS
Landsat Collection 2 Level-2 archive and cached locally in `landsat_presets/`:
  1. Landsat 4 TM   (1988-01-11) - Damietta Promontory & Ras El-Bar
  2. Landsat 7 ETM+ (2002-09-30) - Damietta Promontory & Ras El-Bar
  3. Landsat 5 TM   (2005-07-12) - Damietta Promontory & Ras El-Bar
  4. Landsat 8 OLI  (2026-08-23) - Damietta Promontory & Ras El-Bar
  5. Landsat 4 TM   (1990-08-03) - Rosetta (Rashid) Promontory & Nile Mouth
  6. Landsat 9 OLI-2(2026-09-16) - Port Said, Suez Canal & Lake Manzala

Each preset caches calibrated Surface Reflectance bands (Green, NIR, SWIR1)
rescaled identically (DN 7273..25455 -> reflectance 0.00..0.50) plus a true-color
RGB preview image, and writes `web_presets.js` for zero-CORS standalone web use.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PRESETS_DIR = os.path.join(BASE_DIR, "landsat_presets")

SCENE_SIZE = (360, 240)  # (W, H)
RESCALE_SR = "7273,25455"  # Landsat C2 L2 DN for 0.00..0.50 surface reflectance
PC_CROP_BASE = "https://planetarycomputer.microsoft.com/api/data/v1/item/crop"


LANDSAT_CATALOG = [
    {
        "id": "real_l4_1988_damietta",
        "stac_item": "LT04_L2SP_176038_19880111_02_T1",
        "bbox": "31.74,31.43,31.94,31.56",
        "title": "Landsat 4 TM (1988) — Damietta Promontory [Real]",
        "mission": "Landsat 4",
        "sensor": "TM",
        "date": "1988-01-11",
        "year": 1988.03,
        "resolution_m": 30,
        "uncertainty_m": 6.0,
        "location": "Damietta Promontory & Ras El-Bar, Egypt",
        "bands": "B2 (Green), B4 (NIR), B5 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 4 TM scene (1988-01-11, 1% cloud). Captures Damietta Harbor, Nile outlet, and early Ras El-Bar coast.",
    },
    {
        "id": "real_l7_2002_damietta",
        "stac_item": "LE07_L2SP_176038_20020930_02_T1",
        "bbox": "31.74,31.43,31.94,31.56",
        "title": "Landsat 7 ETM+ (2002) — Damietta Promontory [Real]",
        "mission": "Landsat 7",
        "sensor": "ETM+",
        "date": "2002-09-30",
        "year": 2002.75,
        "resolution_m": 30,
        "uncertainty_m": 5.0,
        "location": "Damietta Promontory & Ras El-Bar, Egypt",
        "bands": "B2 (Green), B4 (NIR), B5 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 7 ETM+ pre-SLC-off scene (2002-09-30, 0% cloud) showing coastal seawalls and detached breakwaters.",
    },
    {
        "id": "real_l5_2005_damietta",
        "stac_item": "LT05_L2SP_176038_20050712_02_T1",
        "bbox": "31.74,31.43,31.94,31.56",
        "title": "Landsat 5 TM (2005) — Damietta Promontory [Real]",
        "mission": "Landsat 5",
        "sensor": "TM",
        "date": "2005-07-12",
        "year": 2005.53,
        "resolution_m": 30,
        "uncertainty_m": 5.0,
        "location": "Damietta Promontory & Ras El-Bar, Egypt",
        "bands": "B2 (Green), B4 (NIR), B5 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 5 TM scene (2005-07-12, 0% cloud) tracking shoreline evolution along the eastern Damietta spit.",
    },
    {
        "id": "real_l8_2026_damietta",
        "stac_item": "LC08_L2SP_176038_20260823_02_T1",
        "bbox": "31.74,31.43,31.94,31.56",
        "title": "Landsat 8 OLI (2026) — Damietta Promontory [Real]",
        "mission": "Landsat 8",
        "sensor": "OLI",
        "date": "2026-08-23",
        "year": 2026.64,
        "resolution_m": 30,
        "uncertainty_m": 3.0,
        "location": "Damietta Promontory & Ras El-Bar, Egypt",
        "bands": "B3 (Green), B5 (NIR), B6 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 8 OLI scene (2026-08-23, 0.5% cloud) showing modern urban expansion and stabilized Damietta coast.",
    },
    {
        "id": "real_l4_1990_rosetta",
        "stac_item": "LT04_L2SP_177038_19900803_02_T1",
        "bbox": "30.30,31.40,30.50,31.52",
        "title": "Landsat 4 TM (1990) — Rosetta Nile Mouth [Real]",
        "mission": "Landsat 4",
        "sensor": "TM",
        "date": "1990-08-03",
        "year": 1990.59,
        "resolution_m": 30,
        "uncertainty_m": 6.0,
        "location": "Rosetta (Rashid) Promontory, Egypt",
        "bands": "B2 (Green), B4 (NIR), B5 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 4 TM scene (1990-08-03, 0% cloud) capturing the curved Rosetta promontory and Nile river mouth.",
    },
    {
        "id": "real_l9_2026_manzala",
        "stac_item": "LC09_L2SP_176038_20260916_02_T1",
        "bbox": "32.16,31.20,32.36,31.33",
        "title": "Landsat 9 OLI-2 (2026) — Port Said & Manzala [Real]",
        "mission": "Landsat 9",
        "sensor": "OLI-2",
        "date": "2026-09-16",
        "year": 2026.71,
        "resolution_m": 30,
        "uncertainty_m": 3.0,
        "location": "Port Said, Suez Canal & Lake Manzala, Egypt",
        "bands": "B3 (Green), B5 (NIR), B6 (SWIR1)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "description": "Real USGS Landsat 9 OLI-2 scene (2026-09-16, 0.02% cloud) featuring urban Port Said, Suez Canal inlet, and Lake Manzala.",
    },
]


def _download_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ShorelineStudio/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_real_scene(meta: dict) -> dict:
    """Download true-color RGB + calibrated Green, NIR, SWIR1 bands for a real Landsat item."""
    item = meta["stac_item"]
    bbox = meta["bbox"]
    w, h = SCENE_SIZE

    url_rgb = (
        f"{PC_CROP_BASE}/{bbox}.png"
        f"?collection=landsat-c2-l2&item={item}&width={w}&height={h}"
        "&assets=red&assets=green&assets=blue"
        "&color_formula=gamma+RGB+2.7%2C+saturation+1.5%2C+sigmoidal+RGB+15+0.55"
    )
    rgb_img = Image.open(io.BytesIO(_download_bytes(url_rgb))).convert("RGB")

    bands = {}
    for b_key, asset in (("green", "green"), ("nir", "nir08"), ("swir", "swir16")):
        url_b = (
            f"{PC_CROP_BASE}/{bbox}.png"
            f"?collection=landsat-c2-l2&item={item}&width={w}&height={h}"
            f"&assets={asset}&rescale={RESCALE_SR}"
        )
        b_img = Image.open(io.BytesIO(_download_bytes(url_b))).convert("L")
        bands[b_key] = b_img

    return {"preview": rgb_img, **bands}


def ensure_presets_generated(force: bool = False) -> list[dict]:
    """
    Ensure all 6 real-world Landsat preset PNGs exist in `landsat_presets/`,
    downloading any missing scene from Planetary Computer, and write `web_presets.js`.
    """
    os.makedirs(PRESETS_DIR, exist_ok=True)
    web_js_path = os.path.join(PRESETS_DIR, "web_presets.js")

    enriched = []
    web_payload = []

    need_web_js = force or not os.path.exists(web_js_path)

    for meta in LANDSAT_CATALOG:
        pid = meta["id"]
        prev_path = os.path.join(PRESETS_DIR, f"{pid}_preview.png")
        green_path = os.path.join(PRESETS_DIR, f"{pid}_green.png")
        nir_path = os.path.join(PRESETS_DIR, f"{pid}_nir.png")
        swir_path = os.path.join(PRESETS_DIR, f"{pid}_swir.png")

        files_exist = all(os.path.exists(p) for p in (prev_path, green_path, nir_path, swir_path))
        if force or not files_exist:
            print(f"Fetching real USGS Landsat scene: {meta['stac_item']} ({meta['location']})...")
            scene = _fetch_real_scene(meta)
            scene["preview"].save(prev_path)
            scene["green"].save(green_path)
            scene["nir"].save(nir_path)
            scene["swir"].save(swir_path)
            need_web_js = True

        entry = dict(meta)
        entry["preview_path"] = prev_path
        entry["green_path"] = green_path
        entry["nir_path"] = nir_path
        entry["swir_path"] = swir_path
        entry["other_path"] = swir_path
        enriched.append(entry)

    if need_web_js:
        for entry in enriched:
            with open(entry["preview_path"], "rb") as f:
                prev_b64 = base64.b64encode(f.read()).decode("ascii")
            green_u8 = np.asarray(Image.open(entry["green_path"]).convert("L"), dtype=np.uint8)
            nir_u8 = np.asarray(Image.open(entry["nir_path"]).convert("L"), dtype=np.uint8)
            swir_u8 = np.asarray(Image.open(entry["swir_path"]).convert("L"), dtype=np.uint8)
            h, w = green_u8.shape

            meta_clean = {k: v for k, v in entry.items() if not k.endswith("_path")}
            web_payload.append({
                **meta_clean,
                "width": int(w),
                "height": int(h),
                "previewDataUrl": f"data:image/png;base64,{prev_b64}",
                "greenB64": base64.b64encode(green_u8.tobytes()).decode("ascii"),
                "nirB64": base64.b64encode(nir_u8.tobytes()).decode("ascii"),
                "swirB64": base64.b64encode(swir_u8.tobytes()).decode("ascii"),
                "otherB64": base64.b64encode(swir_u8.tobytes()).decode("ascii"),
            })

        with open(web_js_path, "w", encoding="utf-8") as f:
            f.write("// Auto-generated real USGS Landsat Collection 2 Level-2 preset data\n")
            f.write("window.LANDSAT_PRESETS = ")
            json.dump(web_payload, f)
            f.write(";\n")

    return enriched


def load_preset_bands(preset_id: str) -> dict:
    """
    Load the cached real Green, NIR, SWIR, and RGB preview PNG files from disk
    for a predetermined Landsat preset.
    """
    entries = ensure_presets_generated()
    meta = next((m for m in entries if m["id"] == preset_id), None)
    if meta is None:
        raise ValueError(f"Unknown Landsat preset: {preset_id}")

    green = np.asarray(Image.open(meta["green_path"]).convert("L"), dtype=np.float64) / 255.0
    nir = np.asarray(Image.open(meta["nir_path"]).convert("L"), dtype=np.float64) / 255.0
    swir = np.asarray(Image.open(meta["swir_path"]).convert("L"), dtype=np.float64) / 255.0
    preview = np.asarray(Image.open(meta["preview_path"]).convert("RGB"), dtype=np.float64) / 255.0

    return {
        "meta": meta,
        "green": green,
        "nir": nir,
        "swir": swir,
        "other": swir,
        "preview": preview,
    }


if __name__ == "__main__":
    items = ensure_presets_generated(force=True)
    print(f"Cached {len(items)} real-world Landsat presets in {PRESETS_DIR}:")
    for it in items:
        print(f"  - {it['title']} [{it['stac_item']}]")
