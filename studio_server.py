"""
studio_server.py
----------------
Local HTTP server & reusable STAC API client for Shoreline Analysis Studio.

Serves the standalone web front page (`front_page.html`, assets, media) AND
provides real-time endpoints so the Interactive World Map Picker can search
and fetch real NASA/USGS Landsat Collection 2 Level-2 scenes for any coastal
bounding box on Earth:
  - GET /api/health
  - GET /api/search_landsat?bbox=minLon,minLat,maxLon,maxLat&max_cloud=15
  - GET /api/fetch_scene?item=<STAC_ITEM_ID>&bbox=minLon,minLat,maxLon,maxLat
"""

from __future__ import annotations

import base64
import functools
import io
import json
import os
import socket
import threading
import urllib.parse
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STAC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
STAC_ITEM_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items"
PC_CROP_BASE = "https://planetarycomputer.microsoft.com/api/data/v1/item/crop"
RESCALE_SR = "7273,25455"
SCENE_SIZE = (360, 240)


def _point_in_ring(lon: float, lat: float, ring: list) -> bool:
    """Ray-casting point-in-polygon check for STAC GeoJSON footprints."""
    inside = False
    n = len(ring)
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        if ((y1 > lat) != (y2 > lat)) and (lon < (x2 - x1) * (lat - y1) / ((y2 - y1) or 1e-12) + x1):
            inside = not inside
    return inside


def _bbox_center_inside_geom(bbox: list[float], geom: dict | None) -> bool:
    if not geom:
        return True
    clon = (bbox[0] + bbox[2]) / 2.0
    clat = (bbox[1] + bbox[3]) / 2.0
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon" and coords:
        return _point_in_ring(clon, clat, coords[0])
    if gtype == "MultiPolygon" and coords:
        return any(_point_in_ring(clon, clat, poly[0]) for poly in coords if poly)
    return True


def _format_platform(plat: str) -> tuple[str, str]:
    mapping = {
        "landsat-4": ("Landsat 4", "TM"),
        "landsat-5": ("Landsat 5", "TM"),
        "landsat-7": ("Landsat 7", "ETM+"),
        "landsat-8": ("Landsat 8", "OLI"),
        "landsat-9": ("Landsat 9", "OLI-2"),
    }
    return mapping.get(plat, (plat.title(), "OLI"))


def search_landsat_scenes(bbox: list[float], max_cloud: float = 15.0, limit: int = 12) -> list[dict]:
    """Query Planetary Computer STAC for cloud-free Landsat C2 L2 scenes covering bbox."""
    body = {
        "collections": ["landsat-c2-l2"],
        "bbox": bbox,
        "query": {"eo:cloud_cover": {"lt": float(max_cloud)}},
        "limit": 35,
    }
    req = urllib.request.Request(
        STAC_SEARCH_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "ShorelineStudio/1.0"},
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    scenes = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        assets = feat.get("assets", {})
        if not all(k in assets for k in ("green", "nir08", "swir16", "red", "blue")):
            continue
        if not _bbox_center_inside_geom(bbox, feat.get("geometry")):
            continue
        plat = props.get("platform", "landsat-8")
        mission, sensor = _format_platform(plat)
        dt = props.get("datetime", "")[:10]
        # Skip post-2003 Landsat 7 SLC-off scenes unless very few options
        year = int(dt[:4]) if len(dt) >= 4 and dt[:4].isdigit() else 2020
        slc_off = (plat == "landsat-7" and year >= 2004)
        scenes.append({
            "id": feat["id"],
            "platform": plat,
            "mission": mission,
            "sensor": sensor,
            "date": dt,
            "year": year,
            "cloud_cover": round(float(props.get("eo:cloud_cover", 0.0)), 2),
            "wrs_path": props.get("landsat:wrs_path", ""),
            "wrs_row": props.get("landsat:wrs_row", ""),
            "slc_off": slc_off,
        })

    # Prefer non-SLC-off, then newest/lowest cloud
    scenes.sort(key=lambda s: (s["slc_off"], s["cloud_cover"], -s["year"]))
    return scenes[:limit]


def _download_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ShorelineStudio/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_landsat_scene_bands(item_id: str, bbox_str: str) -> dict:
    """
    Download true-color RGB preview + calibrated Green, NIR, and SWIR1 bands
    for a real Landsat STAC item & bbox string ('minLon,minLat,maxLon,maxLat').
    Returns a dict ready for both Python GUI (`numpy` arrays) and web JSON (`base64`).
    """
    w, h = SCENE_SIZE
    url_rgb = (
        f"{PC_CROP_BASE}/{bbox_str}.png"
        f"?collection=landsat-c2-l2&item={urllib.parse.quote(item_id)}&width={w}&height={h}"
        "&assets=red&assets=green&assets=blue"
        "&color_formula=gamma+RGB+2.7%2C+saturation+1.5%2C+sigmoidal+RGB+15+0.55"
    )
    rgb_raw = _download_bytes(url_rgb)
    rgb_rgba = Image.open(io.BytesIO(rgb_raw)).convert("RGBA")
    alpha_arr = np.asarray(rgb_rgba)[:, :, 3]
    nodata_pct = float(np.mean(alpha_arr == 0) * 100.0)
    rgb_img = rgb_rgba.convert("RGB")

    # Encode clean RGB PNG
    buf_prev = io.BytesIO()
    rgb_img.save(buf_prev, format="PNG")
    prev_b64 = base64.b64encode(buf_prev.getvalue()).decode("ascii")

    bands_u8 = {}
    for b_key, asset in (("green", "green"), ("nir", "nir08"), ("swir", "swir16")):
        url_b = (
            f"{PC_CROP_BASE}/{bbox_str}.png"
            f"?collection=landsat-c2-l2&item={urllib.parse.quote(item_id)}&width={w}&height={h}"
            f"&assets={asset}&rescale={RESCALE_SR}"
        )
        b_img = Image.open(io.BytesIO(_download_bytes(url_b))).convert("L")
        bands_u8[b_key] = np.asarray(b_img, dtype=np.uint8)

    # Fetch basic STAC properties for metadata
    mission, sensor, dt, cloud = "Landsat", "OLI", "", 0.0
    try:
        item_url = f"{STAC_ITEM_URL}/{urllib.parse.quote(item_id)}"
        it_meta = json.loads(_download_bytes(item_url, timeout=15).decode("utf-8"))
        props = it_meta.get("properties", {})
        mission, sensor = _format_platform(props.get("platform", "landsat-8"))
        dt = props.get("datetime", "")[:10]
        cloud = round(float(props.get("eo:cloud_cover", 0.0)), 2)
    except Exception:
        pass

    yr_num = float(dt[:4]) if len(dt) >= 4 and dt[:4].isdigit() else 2026.0
    return {
        "id": f"map_{item_id}",
        "stac_item": item_id,
        "bbox": bbox_str,
        "title": f"{mission} {sensor} ({dt or item_id[:16]}) — Map Selection",
        "mission": mission,
        "sensor": sensor,
        "date": dt,
        "year": yr_num,
        "resolution_m": 30,
        "uncertainty_m": 5.0 if sensor in ("TM", "ETM+") else 3.0,
        "cloud_cover": cloud,
        "nodata_pct": round(nodata_pct, 2),
        "location": f"Map Box ({bbox_str})",
        "bands": "Green, NIR (nir08), SWIR1 (swir16)",
        "recommended_index": "MNDWI",
        "has_swir": True,
        "is_real": True,
        "width": int(w),
        "height": int(h),
        "previewDataUrl": f"data:image/png;base64,{prev_b64}",
        "greenB64": base64.b64encode(bands_u8["green"].tobytes()).decode("ascii"),
        "nirB64": base64.b64encode(bands_u8["nir"].tobytes()).decode("ascii"),
        "swirB64": base64.b64encode(bands_u8["swir"].tobytes()).decode("ascii"),
        "otherB64": base64.b64encode(bands_u8["swir"].tobytes()).decode("ascii"),
        "_arrays": {
            "green": bands_u8["green"].astype(np.float64) / 255.0,
            "nir": bands_u8["nir"].astype(np.float64) / 255.0,
            "swir": bands_u8["swir"].astype(np.float64) / 255.0,
            "preview": np.asarray(rgb_img, dtype=np.float64) / 255.0,
        },
    }


class StudioRequestHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"ok": True, "mode": "full_backend"})
            return

        if parsed.path == "/api/search_landsat":
            qs = urllib.parse.parse_qs(parsed.query)
            bbox_raw = qs.get("bbox", [""])[0]
            max_cloud = float(qs.get("max_cloud", ["15"])[0])
            try:
                bbox = [float(x) for x in bbox_raw.split(",")]
                if len(bbox) != 4:
                    raise ValueError("bbox must be minLon,minLat,maxLon,maxLat")
                scenes = search_landsat_scenes(bbox, max_cloud=max_cloud)
                self._send_json(200, {"ok": True, "scenes": scenes, "bbox": bbox})
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if parsed.path == "/api/fetch_scene":
            qs = urllib.parse.parse_qs(parsed.query)
            item_id = qs.get("item", [""])[0].strip()
            bbox_str = qs.get("bbox", [""])[0].strip()
            try:
                if not item_id or not bbox_str:
                    raise ValueError("item and bbox parameters are required")
                res = fetch_landsat_scene_bands(item_id, bbox_str)
                res_json = {k: v for k, v in res.items() if k != "_arrays"}
                self._send_json(200, {"ok": True, "scene": res_json})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": str(e)})
            return

        super().do_GET()


def _is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_server_background(preferred_port: int = 8780) -> int:
    """Start Studio server in a daemon thread if not already running; return port."""
    if _is_port_open(preferred_port):
        return preferred_port

    port = preferred_port
    while _is_port_open(port) and port < preferred_port + 20:
        port += 1

    handler = functools.partial(StudioRequestHandler, directory=BASE_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return port


def main():
    port = 8780
    while _is_port_open(port) and port < 8800:
        port += 1
    handler = functools.partial(StudioRequestHandler, directory=BASE_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/front_page.html"
    print(f"Shoreline Studio Server running at {url}")
    print("Press Ctrl+C to stop.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
