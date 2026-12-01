"""
shoreline_tools.py
------------------
1. Otsu and multi-Otsu thresholding
2. Water indices: NDWI (McFeeters 1996) and MNDWI (Xu 2006)
3. DSAS-style shoreline change statistics (SCE, NSM, EPR, LRR, WLR)

Dependencies: numpy only  (matplotlib optional, for the demo)
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 1. OTSU / MULTI-OTSU
# ---------------------------------------------------------------------------
def _histogram(image: np.ndarray, nbins: int = 256):
    """Histogram of the finite pixels, returns (probabilities, bin_centers)."""
    data = image[np.isfinite(image)].ravel()
    hist, edges = np.histogram(data, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    prob = hist.astype(np.float64) / hist.sum()
    return prob, centers


def otsu_threshold(image: np.ndarray, nbins: int = 256) -> float:
    """
    Classic two-class Otsu: choose the threshold that maximises the
    between-class variance  sigma_b^2 = w0 * w1 * (mu0 - mu1)^2.
    """
    p, centers = _histogram(image, nbins)

    w0 = np.cumsum(p)                      # weight of class 0 (<= t)
    w1 = 1.0 - w0                          # weight of class 1 (> t)
    m = np.cumsum(p * centers)             # cumulative mean
    mt = m[-1]                             # global mean

    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mt * w0 - m) ** 2 / (w0 * w1)
    sigma_b2[~np.isfinite(sigma_b2)] = 0.0

    return float(centers[np.argmax(sigma_b2)])


def multi_otsu(image: np.ndarray, classes: int = 3, nbins: int = 256) -> list[float]:
    """
    Multi-level Otsu using dynamic programming (exact, any number of classes).

    Maximises the sum of  w_k * mu_k^2  over all partitions of the histogram
    into `classes` contiguous groups, which is equivalent to maximising the
    between-class variance.  Complexity O(classes * nbins^2).

    Returns `classes - 1` thresholds in ascending order.
    """
    if classes < 2:
        raise ValueError("classes must be >= 2")

    p, centers = _histogram(image, nbins)
    L = len(p)

    # prefix sums (P[i] = sum p[:i]) so that any segment is O(1)
    P = np.concatenate([[0.0], np.cumsum(p)])
    S = np.concatenate([[0.0], np.cumsum(p * centers)])

    # H[i, j] = (sum of p*x in bins i..j)^2 / (sum of p in bins i..j)
    H = np.zeros((L, L))
    for i in range(L):
        w = P[i + 1:L + 1] - P[i]
        s = S[i + 1:L + 1] - S[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            h = np.where(w > 0, s ** 2 / w, 0.0)
        H[i, i:] = h

    # DP: best[k, j] = best score splitting bins 0..j into k+1 classes
    best = np.full((classes, L), -np.inf)
    arg = np.zeros((classes, L), dtype=int)
    best[0] = H[0]
    for k in range(1, classes):
        for j in range(k, L):
            cand = best[k - 1, k - 1:j] + H[k:j + 1, j]
            idx = np.argmax(cand)
            best[k, j] = cand[idx]
            arg[k, j] = idx + k - 1          # last bin of the previous class

    # back-track thresholds
    thresholds = []
    j = L - 1
    for k in range(classes - 1, 0, -1):
        j = arg[k, j]
        thresholds.append(float(centers[j]))
    return sorted(thresholds)


# ---------------------------------------------------------------------------
# 2. WATER INDICES
# ---------------------------------------------------------------------------
def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / (a + b)
    out[~np.isfinite(out)] = np.nan
    return out


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """NDWI = (Green - NIR) / (Green + NIR)   (McFeeters, 1996)."""
    return _norm_diff(green, nir)


def mndwi(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """MNDWI = (Green - SWIR) / (Green + SWIR)   (Xu, 2006)."""
    return _norm_diff(green, swir)


def water_mask(index_img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Binary water mask from an index image (True = water)."""
    if method == "otsu":
        t = otsu_threshold(index_img)
    elif method == "zero":
        t = 0.0
    else:
        raise ValueError("method must be 'otsu' or 'zero'")
    return index_img > t


# ---------------------------------------------------------------------------
# 3. DSAS (Digital Shoreline Analysis System) - shoreline change statistics
# ---------------------------------------------------------------------------
def make_transects(baseline: np.ndarray, spacing: float, length_sea: float,
                   length_land: float = 0.0, side: int = 1):
    """
    Cast transects perpendicular to a baseline polyline.

    baseline : (N, 2) array of x, y (projected coordinates in metres)
    spacing  : distance between transects along the baseline
    side     : +1 = sea is on the left of the baseline direction, -1 = right
    Returns  : origins (T, 2) and unit directions (T, 2) pointing seaward.
               Distances along a transect are measured from the baseline,
               positive seaward, negative landward.
    """
    baseline = np.asarray(baseline, float)
    seg = np.diff(baseline, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])

    stations = np.arange(0.0, cum[-1] + 1e-9, spacing)
    origins, dirs = [], []
    for s in stations:
        i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        t = (s - cum[i]) / seg_len[i]
        origins.append(baseline[i] + t * seg[i])
        tangent = seg[i] / seg_len[i]
        dirs.append(side * np.array([-tangent[1], tangent[0]]))
    return np.array(origins), np.array(dirs)


def _ray_polyline_intersections(origin, direction, line, t_min, t_max):
    """All signed distances t where origin + t*direction crosses the polyline."""
    hits = []
    for a, b in zip(line[:-1], line[1:]):
        e = b - a
        denom = direction[0] * e[1] - direction[1] * e[0]
        if abs(denom) < 1e-12:
            continue                                  # parallel
        ao = a - origin
        t = (ao[0] * e[1] - ao[1] * e[0]) / denom     # along transect
        u = (ao[0] * direction[1] - ao[1] * direction[0]) / denom  # along segment
        if 0.0 <= u <= 1.0 and t_min <= t <= t_max:
            hits.append(t)
    return hits


def shoreline_distances(origins, dirs, shorelines, length_sea, length_land=0.0,
                        pick="seaward"):
    """
    Intersect every transect with every shoreline.

    shorelines : list of (N_i, 2) arrays
    pick       : 'seaward' (farthest seaward hit) or 'nearest' (closest to baseline)
    Returns    : (n_transects, n_shorelines) array, NaN where there is no hit.
    """
    D = np.full((len(origins), len(shorelines)), np.nan)
    for i, (o, d) in enumerate(zip(origins, dirs)):
        for j, sl in enumerate(shorelines):
            hits = _ray_polyline_intersections(o, d, np.asarray(sl, float),
                                               -length_land, length_sea)
            if hits:
                D[i, j] = max(hits) if pick == "seaward" else min(hits, key=abs)
    return D


def dsas_statistics(distances: np.ndarray, years: np.ndarray,
                    uncertainty: np.ndarray | float = 1.0, conf: float = 1.96):
    """
    Shoreline change statistics per transect (same definitions as USGS DSAS).

    distances   : (n_transects, n_shorelines) baseline-to-shoreline distance (m)
    years       : (n_shorelines,) decimal years
    uncertainty : positional uncertainty (m) per shoreline, scalar or array
    Returns dict of 1D arrays (length n_transects):
      SCE : Shoreline Change Envelope  (max - min distance)               [m]
      NSM : Net Shoreline Movement     (youngest - oldest)                [m]
      EPR : End Point Rate             NSM / elapsed time                 [m/yr]
      LRR : Linear Regression Rate     OLS slope of distance vs. time     [m/yr]
      LCI : 95 % confidence interval of LRR                               [m/yr]
      WLR : Weighted Linear Regression rate, weights = 1 / uncertainty^2  [m/yr]
    """
    years = np.asarray(years, float)
    unc = np.broadcast_to(np.asarray(uncertainty, float), years.shape)
    n_t = distances.shape[0]
    out = {k: np.full(n_t, np.nan) for k in ("SCE", "NSM", "EPR", "LRR", "LCI", "WLR")}

    for i in range(n_t):
        d = distances[i]
        ok = np.isfinite(d)
        if ok.sum() < 2:
            continue
        x, y, u = years[ok], d[ok], unc[ok]

        out["SCE"][i] = y.max() - y.min()

        oldest, youngest = np.argmin(x), np.argmax(x)
        nsm = y[youngest] - y[oldest]
        out["NSM"][i] = nsm
        out["EPR"][i] = nsm / (x[youngest] - x[oldest])

        # ordinary least squares
        xm, ym = x.mean(), y.mean()
        sxx = np.sum((x - xm) ** 2)
        slope = np.sum((x - xm) * (y - ym)) / sxx
        out["LRR"][i] = slope

        n = len(x)
        if n > 2:
            resid = y - (ym + slope * (x - xm))
            se = np.sqrt(np.sum(resid ** 2) / (n - 2) / sxx)
            # t critical (approx. for 95 %); falls back to z for large n
            try:
                from scipy import stats
                tcrit = stats.t.ppf(0.5 + 0.475, n - 2) if conf == 1.96 else conf
            except ImportError:
                tcrit = conf
            out["LCI"][i] = tcrit * se

        # weighted least squares
        w = 1.0 / np.maximum(u, 1e-9) ** 2
        xw, yw = np.average(x, weights=w), np.average(y, weights=w)
        out["WLR"][i] = np.sum(w * (x - xw) * (y - yw)) / np.sum(w * (x - xw) ** 2)

    return out


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # --- Otsu / multi-Otsu on a synthetic 3-class image
    img = np.concatenate([rng.normal(0.1, 0.05, 5000),
                          rng.normal(0.5, 0.05, 5000),
                          rng.normal(0.9, 0.05, 5000)]).reshape(150, 100)
    print("Otsu          :", round(otsu_threshold(img), 3))
    print("Multi-Otsu (3):", [round(t, 3) for t in multi_otsu(img, 3)])

    # --- Water index + Otsu on synthetic bands
    green = rng.uniform(0.05, 0.3, (100, 100))
    swir = rng.uniform(0.05, 0.3, (100, 100))
    green[:, :50] += 0.3          # "water" columns: high green, low SWIR
    swir[:, :50] *= 0.3
    m = mndwi(green, swir)
    print("MNDWI Otsu threshold:", round(otsu_threshold(m), 3),
          "| water fraction:", round(water_mask(m).mean(), 2))

    # --- DSAS on 4 synthetic shorelines retreating ~1 m/yr
    baseline = np.array([[0, 0], [1000, 0]])
    years = np.array([1990.0, 2000.0, 2010.0, 2020.0])
    xs = np.linspace(-50, 1050, 120)
    shorelines = [np.column_stack([xs, 200 - 1.0 * (yr - 1990) + 5 * np.sin(xs / 120)])
                  for yr in years]

    origins, dirs = make_transects(baseline, spacing=50, length_sea=400,
                                   length_land=50, side=+1)
    D = shoreline_distances(origins, dirs, shorelines, length_sea=400, length_land=50)
    stats_ = dsas_statistics(D, years, uncertainty=[10, 8, 5, 3])
    print("\nMean EPR: %.2f m/yr | LRR: %.2f m/yr | WLR: %.2f m/yr | SCE: %.1f m"
          % (np.nanmean(stats_["EPR"]), np.nanmean(stats_["LRR"]),
             np.nanmean(stats_["WLR"]), np.nanmean(stats_["SCE"])))