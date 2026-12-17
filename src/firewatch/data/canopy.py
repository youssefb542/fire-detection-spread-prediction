"""Vegetation (canopy) height on the analysis grid.

Source: Meta & World Resources Institute "High Resolution Canopy Height Maps"
(Tolan et al., 2024, Remote Sensing of Environment), 1 m global canopy height
from Maxar imagery + GEDI LiDAR, CC BY 4.0, public Cloud-Optimized GeoTIFFs on
AWS (``s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm``),
tiled by Bing quadkey at zoom 9, EPSG:3857, uint8 metres.

It is a model estimate (mean absolute error of a few metres), from imagery of
about 2018-2020: it can miss recent clearings or burned areas.

Airborne LiDAR (IGN LiDAR HD in France) processed with Sylva, as in the
course notebook, would give tree-level heights; see README next steps.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import DATA_DIR
from ..geo import Grid

CHM_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{quadkey}.tif"

# Typical heights per WorldCover class, used only by the offline fallback.
FALLBACK_HEIGHT = {10: 12.0, 20: 2.0, 30: 0.5, 40: 0.5, 50: 0.0, 60: 0.2, 90: 0.5, 95: 8.0}


def quadkey(lon: float, lat: float, zoom: int = 9) -> str:
    """Bing Maps quadkey of the tile containing (lon, lat)."""
    s = math.sin(math.radians(lat))
    x = (lon + 180) / 360
    y = 0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)
    n = 2 ** zoom
    tx, ty = min(int(x * n), n - 1), min(int(y * n), n - 1)
    digits = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        digits.append(str((1 if tx & mask else 0) + (2 if ty & mask else 0)))
    return "".join(digits)


def fetch_canopy_height(grid: Grid) -> np.ndarray:
    """Mean canopy height (m) of each grid cell, from the 1 m Meta/WRI map (cached)."""
    import rasterio
    from rasterio.warp import Resampling, reproject, transform_bounds

    cache = DATA_DIR / "canopy" / f"chm_{grid.epsg}_{grid.x0:.0f}_{grid.y0:.0f}_{grid.cell:.0f}_{grid.n}.npy"
    if cache.exists():
        return np.load(cache)
    west, south, east, north = grid.lonlat_bbox()
    keys = {quadkey(lo, la) for lo in (west, east) for la in (south, north)}
    out = np.zeros(grid.shape, dtype=np.float32)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for key in sorted(keys):
            with rasterio.open("/vsicurl/" + CHM_URL.format(quadkey=key)) as src:
                l, b, r, t = transform_bounds(4326, src.crs, west, south, east, north)
                window = src.window(l - 60, b - 60, r + 60, t + 60).round_offsets().round_lengths()
                window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                data = src.read(1, window=window).astype(np.float32)
                part = np.full(grid.shape, np.nan, dtype=np.float32)
                reproject(data, part, src_transform=src.window_transform(window), src_crs=src.crs,
                          dst_transform=grid.rasterio_transform(), dst_crs=f"EPSG:{grid.epsg}",
                          resampling=Resampling.average, dst_nodata=np.nan)
                out = np.where(np.isfinite(part), part, out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    return out


def fallback_canopy_height(landcover: np.ndarray) -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for code, h in FALLBACK_HEIGHT.items():
        lut[code] = h
    return lut[landcover.astype(np.uint8)]
