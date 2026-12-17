"""Hourly weather at a point: ERA5 reanalysis (past) or forecast, via Open-Meteo.

ERA5 (ECMWF / Copernicus C3S) has a ~0.25 deg (~25 km) grid: it describes the
regional weather, not the exact conditions at a roadside camera. The official
route is the Copernicus CDS API (see ``era5_cds``); its key is read from the
``CDSAPI_KEY`` environment variable and must never be written in the code.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from .http import request

VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "precipitation"]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def _hourly_frame(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.set_index("time")
    df.attrs["grid_lat"] = payload.get("latitude")
    df.attrs["grid_lon"] = payload.get("longitude")
    return df


def era5_point(lat: float, lon: float, start: str, end: str, timezone: str = "Europe/Paris",
               variables=VARS, cache_dir: Path | None = None) -> pd.DataFrame:
    """Hourly ERA5 series at the grid point nearest to (lat, lon).

    Wind speed in m/s; wind direction = where the wind comes FROM (degrees).
    Results are cached as CSV when ``cache_dir`` is given.
    """
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"era5_{lat:.3f}_{lon:.3f}_{start}_{end}.csv"
        if cache.exists():
            return pd.read_csv(cache, index_col="time", parse_dates=True)
    r = request("GET", ARCHIVE_URL, params=dict(
        latitude=lat, longitude=lon, start_date=start, end_date=end, hourly=",".join(variables),
        models="era5", wind_speed_unit="ms", timezone=timezone))
    r.raise_for_status()
    df = _hourly_frame(r.json())
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache)
    return df


def forecast_point(lat: float, lon: float, hours: int = 6, timezone: str = "Europe/Paris",
                   variables=VARS) -> pd.DataFrame:
    """Next ``hours`` hours of forecast weather (Open-Meteo best-match models)."""
    r = request("GET", FORECAST_URL, params=dict(
        latitude=lat, longitude=lon, hourly=",".join(variables), forecast_hours=hours,
        wind_speed_unit="ms", timezone=timezone))
    r.raise_for_status()
    return _hourly_frame(r.json())


def synthetic_weather(start: str, hours: int = 24, seed: int = 0) -> pd.DataFrame:
    """Offline fallback: a hot, dry, windy summer afternoon. Clearly not observed data."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=hours, freq="h")
    hour = t.hour.to_numpy()
    temp = 26 + 8 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 0.5, hours)
    rh = np.clip(45 - 20 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, hours), 10, 100)
    df = pd.DataFrame({
        "temperature_2m": temp,
        "relative_humidity_2m": rh,
        "wind_speed_10m": np.clip(7 + rng.normal(0, 1.0, hours), 0, None),
        "wind_direction_10m": (300 + rng.normal(0, 10, hours)) % 360,   # mistral-like north-westerly
        "precipitation": np.zeros(hours),
    }, index=pd.Index(t, name="time"))
    df.attrs["synthetic"] = True
    return df


def random_weather(rng: np.random.Generator, start: str = "2021-08-01T12:00", hours: int = 8) -> pd.DataFrame:
    """Random but plausible fire-season weather, used to diversify simulated fires."""
    base_dir = rng.uniform(0, 360)
    base_speed = rng.uniform(0.5, 12)
    t = pd.date_range(start, periods=hours, freq="h")
    df = pd.DataFrame({
        "temperature_2m": rng.uniform(18, 38) + rng.normal(0, 0.7, hours),
        "relative_humidity_2m": np.clip(rng.uniform(12, 70) + rng.normal(0, 3, hours), 5, 100),
        "wind_speed_10m": np.clip(base_speed + rng.normal(0, 1.0, hours), 0, None),
        "wind_direction_10m": (base_dir + np.cumsum(rng.normal(0, 8, hours))) % 360,
        "precipitation": np.zeros(hours),
    }, index=pd.Index(t, name="time"))
    return df


def angstrom_index(temperature_c, rh_pct):
    """Angström index I = RH/20 + (27 - T)/10. Lower = more fire-conducive.

    > 4 unlikely, 2.5-4 unfavourable, 2-2.5 favourable, < 2 very favourable.
    A simple teaching index: it ignores wind, accumulated rain and fuel.
    """
    return np.asarray(rh_pct) / 20.0 + (27.0 - np.asarray(temperature_c)) / 10.0


def angstrom_label(index: float) -> str:
    if index < 2.0:
        return "very favourable to fire"
    if index < 2.5:
        return "favourable"
    if index < 4.0:
        return "unfavourable"
    return "unlikely"


def dryness_factor(temperature_c, rh_pct, precip_mm=0.0):
    """Dimensionless dryness in [0.2, 1.6] derived from the Angström index.

    I = 4 (fire unlikely) maps to 0.4, I = 1 maps to ~1.3. Recent rain damps it.
    Teaching parameterisation, not a calibrated fuel-moisture model.
    """
    i = angstrom_index(temperature_c, rh_pct)
    w = 1.0 + 0.3 * (2.5 - i)
    w = w * np.exp(-0.5 * np.asarray(precip_mm))
    return np.clip(w, 0.2, 1.6)


def era5_cds(lat: float, lon: float, date: str, target: Path) -> Path:
    """Optional official download of ERA5 single levels through the CDS API.

    Needs ``pip install cdsapi netCDF4``, an account at cds.climate.copernicus.eu
    with the ERA5 licence accepted, and the personal key in ``CDSAPI_KEY``.
    """
    key = os.environ.get("CDSAPI_KEY")
    if not key:
        raise RuntimeError("Set the CDSAPI_KEY environment variable (never hard-code the key).")
    import cdsapi  # optional dependency

    y, m, d = date.split("-")
    client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=key)
    client.retrieve("reanalysis-era5-single-levels", {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature",
                     "2m_dewpoint_temperature", "total_precipitation"],
        "year": [y], "month": [m], "day": [d], "time": [f"{h:02d}:00" for h in range(24)],
        "area": [lat + 0.5, lon - 0.5, lat - 0.5, lon + 0.5],
        "data_format": "netcdf", "download_format": "unarchived"}, str(target))
    return target
