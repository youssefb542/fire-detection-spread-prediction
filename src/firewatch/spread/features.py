"""Per-cell predictors available at observation time t.

Every predictor uses only information known at time t: the current burning
area, static layers, and the weather forecast for the horizon. Using weather
from the forecast window is legitimate (it is a forecast input); using the
fire state after t would be leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, uniform_filter

from ..data.weather import angstrom_index, dryness_factor
from ..geo import downwind_bearing
from .landscape import Landscape

FEATURES = [
    "dist_front_m", "log_dist_front", "downwind_align", "upslope_align", "wind_speed",
    "wind_x_align_over_dist", "fuel", "fuel_mean_250m", "canopy_h_m", "slope", "dryness", "angstrom",
    "burning_frac_250m", "front_size_cells", "road_dist_m", "horizon_h",
]


def horizon_weather(weather: pd.DataFrame, t_min: float, horizon_h: int) -> pd.DataFrame:
    h0 = int(t_min // 60)
    return weather.iloc[h0:h0 + max(horizon_h, 1)]


def cell_features(land: Landscape, burned: np.ndarray, weather: pd.DataFrame, t_min: float,
                  horizon_h: int, rows: np.ndarray | None = None, cols: np.ndarray | None = None) -> pd.DataFrame:
    """Feature table for the given cells (all unaffected cells if rows/cols are None)."""
    g = land.grid
    if rows is None:
        rows, cols = np.nonzero(~burned)
    w = horizon_weather(weather, t_min, horizon_h)
    # Vector-mean wind over the horizon (direction it comes FROM), mean speed and dryness.
    rad = np.deg2rad(w.wind_direction_10m.to_numpy())
    spd = w.wind_speed_10m.to_numpy()
    wind_from = (np.rad2deg(np.arctan2((spd * np.sin(rad)).mean(), (spd * np.cos(rad)).mean())) + 360) % 360
    wind_speed = float(spd.mean())
    temp, rh = float(w.temperature_2m.mean()), float(w.relative_humidity_2m.mean())
    dry = float(dryness_factor(temp, rh, float(w.precipitation.sum())))
    angs = float(angstrom_index(temp, rh))

    # Distance to the fire and the index of the nearest burned cell (exact EDT).
    dist, (ir, ic) = distance_transform_edt(~burned, return_indices=True)
    d = dist[rows, cols] * g.cell
    # Vector from the nearest burned cell to the target cell (east, north).
    dx = (cols - ic[rows, cols]) * g.cell
    dy = -(rows - ir[rows, cols]) * g.cell
    bearing = (np.rad2deg(np.arctan2(dx, dy)) + 360) % 360
    down = float(downwind_bearing(wind_from))
    align = np.cos(np.deg2rad(bearing - down))
    up_align = np.cos(np.deg2rad(bearing - land.upslope[rows, cols])) * np.sin(np.deg2rad(land.slope[rows, cols]))

    k = max(int(round(250 / g.cell)) * 2 + 1, 3)
    fuel_mean = uniform_filter(land.fuel, size=k, mode="nearest")
    burn_frac = uniform_filter(burned.astype(float), size=k, mode="nearest")

    return pd.DataFrame({
        "dist_front_m": d,
        "log_dist_front": np.log1p(d),
        "downwind_align": align,
        "upslope_align": up_align,
        "wind_speed": wind_speed,
        "wind_x_align_over_dist": wind_speed * align * horizon_h * 3600 / (d + g.cell),
        "fuel": land.fuel[rows, cols],
        "fuel_mean_250m": fuel_mean[rows, cols],
        "canopy_h_m": land.canopy_h[rows, cols],
        "slope": land.slope[rows, cols],
        "dryness": dry,
        "angstrom": angs,
        "burning_frac_250m": burn_frac[rows, cols],
        "front_size_cells": float(burned.sum()),
        "road_dist_m": land.road_dist[rows, cols],
        "horizon_h": float(horizon_h),
    })
