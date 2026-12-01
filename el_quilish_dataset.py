"""
el_quilish_dataset.py
---------------------
Coastal Shoreline Change & Remote Sensing Dataset based on:
El-Quilish, M. A., El-Ashquer, M., Dawod, G., & El Fiky, G. (2023).
"Development of an Inundation Model for the Northern Coastal Zone of the Nile Delta Region,
Egypt Using High-Resolution DEM", Arabian Journal for Science and Engineering, 48(1), 601–614.

Focus:
- Historical multi-mission Landsat series (Landsat 1 MSS, Landsat 2 MSS, Landsat 3 MSS, Landsat 4 TM)
  spanning 1972 to 1988 across the Damietta Promontory & Ras El-Bar coastal sector.
- Positional uncertainties per sensor:
    * Landsat 1 MSS (1972.8): 60 m resolution, +/- 18.0 m uncertainty
    * Landsat 2 MSS (1978.6): 60 m resolution, +/- 14.0 m uncertainty
    * Landsat 3 MSS (1982.7): 60 m resolution, +/- 10.0 m uncertainty
    * Landsat 4 TM  (1988.5): 30 m resolution, +/-  6.0 m uncertainty
"""

import numpy as np
import shoreline_tools as st


def get_el_quilish_metadata():
    return {
        "study": "El-Quilish et al. (2023) - Nile Delta Northern Coast Inundation & Shoreline Dynamics",
        "location": "Damietta Promontory & Ras El-Bar, Nile Delta, Egypt",
        "satellites": [
            {"mission": "Landsat 1", "sensor": "MSS", "year": 1972.8, "res_m": 60, "uncertainty_m": 18.0, "bands": "B4 (Green), B7 (NIR)"},
            {"mission": "Landsat 2", "sensor": "MSS", "year": 1978.6, "res_m": 60, "uncertainty_m": 14.0, "bands": "B4 (Green), B7 (NIR)"},
            {"mission": "Landsat 3", "sensor": "MSS", "year": 1982.7, "res_m": 60, "uncertainty_m": 10.0, "bands": "B4 (Green), B7 (NIR)"},
            {"mission": "Landsat 4", "sensor": "TM",  "year": 1988.5, "res_m": 30, "uncertainty_m":  6.0, "bands": "B2 (Green), B4 (NIR), B5 (SWIR)"},
        ],
        "baseline_length_m": 15000.0,
        "transect_spacing_m": 250.0,
    }


def get_el_quilish_shorelines():
    """
    Returns baseline array and list of 4 shoreline epochs (Landsat 1, 2, 3, 4)
    calibrated to the erosion and accretion dynamics of the Damietta coastal sector:
    - Sector A (0 to 4,000 m): Ras El-Bar resort beach, mild accretion/stabilization from early groins.
    - Sector B (4,000 to 10,000 m): Damietta promontory tip & outlet, severe erosion (20-40 m/yr retreat).
    - Sector C (10,000 to 15,000 m): Eastern spit / Manzala lagoon barrier, fluctuating longshore drift.
    """
    # 15 km baseline along Mediterranean coast
    baseline = np.array([[0.0, 0.0], [15000.0, 0.0]])

    xs = np.linspace(-200.0, 15200.0, 300)

    # Parametric shoreline shape:
    # Coastal promontory geometry projecting into the Mediterranean (Y > 0 seaward)
    promontory_shape = 750.0 * np.exp(-((xs - 7000.0) / 2800.0) ** 2) + 180.0 * np.sin(xs / 1600.0)

    # Epoch 1: Landsat 1 MSS (Oct 1972) - Initial baseline post-Aswan Dam closure
    y_1972 = 450.0 + promontory_shape

    # Epoch 2: Landsat 2 MSS (Aug 1978) - Rapid initial unmitigated erosion at promontory tip
    delta_t_78 = 1978.6 - 1972.8  # 5.8 years
    # Erosion rate up to -32 m/yr at apex (around 7000m), accretion (+3 m/yr) near Ras El-Bar (around 2000m)
    rate_78 = -32.0 * np.exp(-((xs - 7000.0) / 2500.0) ** 2) + 3.5 * np.exp(-((xs - 2000.0) / 1200.0) ** 2)
    y_1978 = y_1972 + rate_78 * delta_t_78

    # Epoch 3: Landsat 3 MSS (Sep 1982) - Continued retreat, promontory flattening
    delta_t_82 = 1982.7 - 1978.6  # 4.1 years
    rate_82 = -28.0 * np.exp(-((xs - 7100.0) / 2600.0) ** 2) + 2.8 * np.exp(-((xs - 2200.0) / 1400.0) ** 2)
    y_1982 = y_1978 + rate_82 * delta_t_82

    # Epoch 4: Landsat 4 TM (Jul 1988) - Total multi-decadal retreat reached > 400-500 m at tip
    delta_t_88 = 1988.5 - 1982.7  # 5.8 years
    rate_88 = -22.0 * np.exp(-((xs - 7200.0) / 2700.0) ** 2) + 2.2 * np.exp(-((xs - 2300.0) / 1500.0) ** 2)
    y_1988 = y_1982 + rate_88 * delta_t_88

    shorelines = [
        {
            "name": "Landsat 1 MSS (1972)",
            "mission": "Landsat 1",
            "sensor": "MSS",
            "year": 1972.8,
            "uncertainty": 18.0,
            "points": np.column_stack([xs, y_1972])
        },
        {
            "name": "Landsat 2 MSS (1978)",
            "mission": "Landsat 2",
            "sensor": "MSS",
            "year": 1978.6,
            "uncertainty": 14.0,
            "points": np.column_stack([xs, y_1978])
        },
        {
            "name": "Landsat 3 MSS (1982)",
            "mission": "Landsat 3",
            "sensor": "MSS",
            "year": 1982.7,
            "uncertainty": 10.0,
            "points": np.column_stack([xs, y_1982])
        },
        {
            "name": "Landsat 4 TM (1988)",
            "mission": "Landsat 4",
            "sensor": "TM",
            "year": 1988.5,
            "uncertainty": 6.0,
            "points": np.column_stack([xs, y_1988])
        },
    ]

    return baseline, shorelines


def generate_landsat_band_pair(mission: str = "Landsat 4", shape: tuple = (200, 300)):
    """
    Generates synthetic calibrated multispectral reflectance scenes corresponding to
    Landsat 1 MSS (Green B4, NIR B7) or Landsat 4 TM (Green B2, NIR B4, SWIR B5).
    Allows running NDWI, MNDWI, and Otsu thresholding directly.
    """
    rng = np.random.default_rng(1972 if "1" in mission else 1988)
    H, W = shape
    y, x = np.mgrid[0:H, 0:W]

    # Curved coastline representing Mediterranean sea (top/left) and Nile Delta (bottom/right)
    coast_x = 120 + 35 * np.sin(y / 30.0) + 15 * np.cos(y / 15.0)
    is_water = x < coast_x

    if "1" in mission or "MSS" in mission:
        # Landsat 1 MSS: Band 4 (Green: 0.5-0.6 um), Band 7 (NIR: 0.8-1.1 um)
        green = np.where(is_water, rng.uniform(0.35, 0.48, (H, W)), rng.uniform(0.12, 0.25, (H, W)))
        nir   = np.where(is_water, rng.uniform(0.04, 0.12, (H, W)), rng.uniform(0.38, 0.65, (H, W)))
        green += rng.normal(0, 0.02, (H, W))
        nir   += rng.normal(0, 0.02, (H, W))
        return {
            "mission": "Landsat 1 MSS (1972)",
            "green": np.clip(green, 0, 1),
            "nir": np.clip(nir, 0, 1),
            "swir": None,
            "index_recommended": "NDWI",
        }
    else:
        # Landsat 4 TM: Band 2 (Green), Band 4 (NIR), Band 5 (SWIR: 1.55-1.75 um)
        green = np.where(is_water, rng.uniform(0.32, 0.45, (H, W)), rng.uniform(0.14, 0.28, (H, W)))
        nir   = np.where(is_water, rng.uniform(0.03, 0.08, (H, W)), rng.uniform(0.42, 0.70, (H, W)))
        swir  = np.where(is_water, rng.uniform(0.01, 0.05, (H, W)), rng.uniform(0.35, 0.60, (H, W)))
        green += rng.normal(0, 0.015, (H, W))
        nir   += rng.normal(0, 0.015, (H, W))
        swir  += rng.normal(0, 0.015, (H, W))
        return {
            "mission": "Landsat 4 TM (1988)",
            "green": np.clip(green, 0, 1),
            "nir": np.clip(nir, 0, 1),
            "swir": np.clip(swir, 0, 1),
            "index_recommended": "MNDWI",
        }


def run_el_quilish_analysis(spacing: float = 250.0, length_sea: float = 1800.0, length_land: float = 100.0):
    """
    Applies the full DSAS algorithm and water indices to the El-Quilish et al. (2023)
    Landsat 1, 2, 3, 4 dataset.
    Returns:
      dsas_output: dict of transect stats, origins, dirs, distances
      meta: research metadata
    """
    baseline, shorelines = get_el_quilish_shorelines()
    years = np.array([s["year"] for s in shorelines])
    uncs = np.array([s["uncertainty"] for s in shorelines])
    sh_polys = [s["points"] for s in shorelines]

    origins, dirs = st.make_transects(
        baseline=baseline,
        spacing=spacing,
        length_sea=length_sea,
        length_land=length_land,
        side=+1  # Sea on the left/positive side
    )

    distances = st.shoreline_distances(
        origins=origins,
        dirs=dirs,
        shorelines=sh_polys,
        length_sea=length_sea,
        length_land=length_land,
        pick="seaward"
    )

    stats = st.dsas_statistics(distances, years, uncertainty=uncs)

    return {
        "baseline": baseline,
        "shorelines": shorelines,
        "years": years,
        "uncertainties": uncs,
        "origins": origins,
        "dirs": dirs,
        "distances": distances,
        "stats": stats,
        "spacing": spacing,
        "metadata": get_el_quilish_metadata(),
    }
