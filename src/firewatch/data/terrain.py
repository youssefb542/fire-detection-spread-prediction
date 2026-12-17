"""Terrain: elevation and slope on the analysis grid.

Elevation comes from the Open-Meteo elevation API (Copernicus DEM GLO-90,
~90 m). It is sampled on a coarse lattice (to limit requests) and
interpolated bilinearly to the grid.
"""

from __future__ import annotations

import time

import numpy as np
from .http import request

from ..geo import Grid

ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"


def fetch_elevation(grid: Grid, step_cells: int = 6) -> np.ndarray:
    from scipy.interpolate import RegularGridInterpolator

    idx = np.unique(np.r_[np.arange(0, grid.n, step_cells), grid.n - 1])
    rows, cols = np.meshgrid(idx, idx, indexing="ij")
    x, y = grid.rc_to_xy(rows.ravel(), cols.ravel())
    lon, lat = grid.xy_to_lonlat(x, y)
    values = []
    for k in range(0, len(lon), 100):             # the API takes up to 100 points per call
        if k:
            time.sleep(1.0)
        r = request("GET", ELEVATION_URL, params=dict(
            latitude=",".join(f"{v:.5f}" for v in lat[k:k + 100]),
            longitude=",".join(f"{v:.5f}" for v in lon[k:k + 100])))
        r.raise_for_status()
        values += r.json()["elevation"]
    coarse = np.asarray(values, dtype=float).reshape(rows.shape)
    interp = RegularGridInterpolator((idx, idx), coarse)
    rr, cc = np.meshgrid(np.arange(grid.n), np.arange(grid.n), indexing="ij")
    return interp(np.stack([rr.ravel(), cc.ravel()], axis=1)).reshape(grid.shape)


def synthetic_elevation(grid: Grid, seed: int = 0, relief_m: float = 250.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed + 1)
    z = gaussian_filter(rng.normal(size=grid.shape), sigma=grid.n / 8)
    z = (z - z.min()) / (np.ptp(z) + 1e-9)
    return 100 + relief_m * z


def slope_aspect(elevation: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Slope (degrees) and the bearing of steepest ascent (degrees, 0 = north).

    Rows go north -> south, so the northward gradient is minus the row gradient.
    """
    dz_drow, dz_dcol = np.gradient(elevation, cell_m)
    dz_dx, dz_dy = dz_dcol, -dz_drow
    slope = np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy)))
    upslope = (np.rad2deg(np.arctan2(dz_dx, dz_dy)) + 360) % 360
    return slope, upslope
