"""ESA WorldCover 2021 v200 land cover, converted to a 0-1 fuel proxy.

WorldCover is a 10 m land-cover map derived from Sentinel-1/2. It is NOT a fuel
load or fuel moisture map: the fuel weights below are illustrative teaching
values and must be justified/calibrated before any research use.
"""

from __future__ import annotations

import math

import numpy as np

from ..geo import Grid

WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")

CLASS_NAMES = {
    10: "tree cover", 20: "shrubland", 30: "grassland", 40: "cropland", 50: "built-up",
    60: "bare / sparse vegetation", 70: "snow and ice", 80: "permanent water bodies",
    90: "herbaceous wetland", 95: "mangroves", 100: "moss and lichen",
}

# Relative flammability proxy (0 = cannot burn, 1 = most flammable).
# Mediterranean garrigue/maquis (shrubland) and dry grass spread fastest.
FUEL_WEIGHTS = {10: 0.75, 20: 1.0, 30: 0.85, 40: 0.45, 50: 0.05, 60: 0.15, 70: 0.0,
                80: 0.0, 90: 0.2, 95: 0.3, 100: 0.1, 0: 0.0}


def worldcover_tile(lon: float, lat: float) -> str:
    """Name of the 3x3 degree WorldCover tile containing (lon, lat), e.g. N42E006."""
    la = int(math.floor(lat / 3.0) * 3)
    lo = int(math.floor(lon / 3.0) * 3)
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def fetch_worldcover(grid: Grid) -> np.ndarray:
    """Read WorldCover classes on ``grid`` (mode resampling) from the public COG."""
    import rasterio
    from rasterio.warp import Resampling, reproject

    west, south, east, north = grid.lonlat_bbox()
    tile = worldcover_tile((west + east) / 2, (south + north) / 2)
    out = np.zeros(grid.shape, dtype=np.uint8)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        with rasterio.open("/vsicurl/" + WORLDCOVER_URL.format(tile=tile)) as src:
            window = src.window(west - 0.01, south - 0.01, east + 0.01, north + 0.01)
            data = src.read(1, window=window)
            reproject(data, out, src_transform=src.window_transform(window), src_crs=src.crs,
                      dst_transform=grid.rasterio_transform(), dst_crs=f"EPSG:{grid.epsg}",
                      resampling=Resampling.mode)
    return out


def synthetic_landcover(grid: Grid, seed: int = 0) -> np.ndarray:
    """Offline fallback: smooth random patches of forest, shrubland, grass and crops."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=grid.shape), sigma=grid.n / 12)
    q = np.quantile(field, [0.1, 0.35, 0.65, 0.85])
    classes = np.select([field < q[0], field < q[1], field < q[2], field < q[3]], [40, 30, 20, 10], 10)
    return classes.astype(np.uint8)


def fuel_proxy(classes: np.ndarray, weights: dict[int, float] | None = None) -> np.ndarray:
    weights = weights or FUEL_WEIGHTS
    lut = np.zeros(256, dtype=float)
    for code, w in weights.items():
        lut[code] = w
    return lut[classes.astype(np.uint8)]


def class_shares(classes: np.ndarray) -> dict[str, float]:
    codes, counts = np.unique(classes, return_counts=True)
    return {CLASS_NAMES.get(int(c), str(c)): round(n / classes.size, 3) for c, n in zip(codes, counts)}
