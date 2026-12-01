# 🌊 Shoreline Analysis & Water Extraction Studio

A complete graphical desktop application and algorithmic toolkit for coastal remote sensing and shoreline change analysis.

## Features

### 1. 🌊 Water Indices & Otsu Water Masking
- **Indices Supported**:
  - **NDWI** (McFeeters, 1996): `(Green - NIR) / (Green + NIR)`
  - **MNDWI** (Xu, 2006): `(Green - SWIR) / (Green + SWIR)`
- **Thresholding**:
  - Automatic **Otsu** threshold calculation
  - Zero threshold (`t = 0.0`)
  - Interactive manual threshold slider with live preview
- **Visualization**:
  - Multi-band composite preview
  - Continuous index map with colormap
  - Pixel distribution histogram with threshold split line
  - Color-coded binary water mask overlay
- **Shoreline Vectorization**:
  - One-click automatic shoreline contour extraction directly from the water mask to pass into DSAS.

### 2. 📊 Multi-Otsu Multi-Class Image Segmentation
- Exact dynamic programming formulation $O(K \cdot L^2)$ for arbitrary $K \ge 2$ classes.
- Displays multi-class segmented image, original image, and histogram with all cutoffs.

### 3. 📐 USGS DSAS Shoreline Change Analysis
- **Transect Casting**:
  - Automatically casts perpendicular transects along any baseline polyline with user-defined spacing, seaward length, and landward length.
- **Ray-Polyline Intersections**:
  - Calculates baseline-to-shoreline distances for multiple survey years.
- **Full USGS DSAS Metrics**:
  - **SCE** (Shoreline Change Envelope): Maximum range of shoreline movement (m).
  - **NSM** (Net Shoreline Movement): Distance between the youngest and oldest shoreline (m).
  - **EPR** (End Point Rate): Annualized rate of change `NSM / Δt` (m/year).
  - **LRR** (Linear Regression Rate): Ordinary least squares trend across all survey dates (m/year).
  - **LCI**: 95% confidence interval for LRR.
  - **WLR** (Weighted Linear Regression): Uncertainty-weighted regression rate (`w = 1 / σ²`).
- **Interactive Outputs**:
  - Map view with baseline, transects, and multi-temporal shorelines
  - Change rate plots (EPR, LRR, WLR, 95% confidence envelope)
  - Interactive per-transect data table
  - One-click export to CSV

---

## How to Run

### Method 1: Interactive Web Front Page
Double click `launch_front_page.bat` (or open `front_page.html`) to view the real algorithm execution footage (`media/algo_footage.mp4` / `media/algo_footage.gif`) and run NDWI, MNDWI, Otsu, and Multi-Otsu live on any of the 6 predetermined Landsat presets in `landsat_presets/`.

### Method 2: Desktop Studio GUI (Double Click)
Double click `launch_ui.bat` in this folder. It opens directly onto the **Front Page & Live Showcase** tab with the real footage player and predetermined Landsat selector.

### Method 3: Command Line
Open PowerShell or Command Prompt in this folder and run:
```bash
python gui_app.py
```

### Regenerate Landsat Presets or Algorithm Footage
```bash
python landsat_presets.py
python render_algo_footage.py
```

### CLI Demo
To run the original command line demo:
```bash
python test.py
```

### 🌍 El-Quilish et al. (2023) Landsat 1, 2, 3, 4 Reproducibility Experiment
To run the complete automated research experiment:
```bash
python run_el_quilish_experiment.py
```
This generates:
- `el_quilish_2023_dsas_results.csv`: Per-transect rates across 61 stations (SCE, NSM, EPR, LRR, LCI, WLR).
- `el_quilish_2023_shorelines.csv`: Vector coordinates for Landsat 1 MSS (1972), Landsat 2 MSS (1978), Landsat 3 MSS (1982), and Landsat 4 TM (1988).
- `el_quilish_2023_analysis_plot.png`: High-resolution 3-panel visualization showing the Damietta promontory shoreline retreat, transect change rates, and satellite water extraction.
- In the GUI: Click the **"🌍 Load El-Quilish 2023 (Landsat 1-4)"** button on Tab 3, or **"🛰️ Load Landsat 4 TM Bands"** on Tab 1.
