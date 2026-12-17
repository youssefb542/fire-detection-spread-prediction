"""Indicative fire-behaviour quantities: rate of spread, fireline intensity, flame length and height.

From an arrival-time field T (minutes) the local rate of spread is
R = 1 / |grad T| (the fire front moves normal to the iso-time lines).
Then, with Byram (1959):

    I = H * w * R            fireline intensity (kW/m)
    L = 0.0775 * I ** 0.46   flame length (m)

H = 18 000 kJ/kg (heat yield of vegetation fuels), w = fuel load consumed in
the flaming front (kg/m2), R in m/s. Flame height is the vertical extent of a
flame tilted by the wind; with Thomas (1963),
cos(tilt) ~ 0.7 (U / sqrt(g L)) ** -0.5 (capped at 1), H_f = L * cos(tilt).

These numbers are ORDERS OF MAGNITUDE for discussion: the fuel loads below
are typical literature values per land-cover class, not field measurements,
and the arrival times come from the (calibrated but simplified) simulator.
Byram's flame length formula was established for surface fires; crown fires
in tall maquis/forest (Byram I > ~4 000 kW/m) have flames that can reach
1-3 times the canopy height.
"""

from __future__ import annotations

import numpy as np

HEAT_YIELD_KJ_KG = 18000.0

# Fuel consumed by the flaming front (kg/m2, dry), per WorldCover class.
# Orders of magnitude for Mediterranean fuels (e.g. Scott & Burgan 2005 fuel
# models; garrigue/maquis 1.5-3 kg/m2, grass 0.2-0.5, forest litter+understory 1-2).
FUEL_LOAD_KG_M2 = {10: 1.5, 20: 2.0, 30: 0.4, 40: 0.3, 50: 0.0, 60: 0.1, 70: 0.0, 80: 0.0,
                   90: 0.3, 95: 1.0, 100: 0.05, 0: 0.0}

CROWN_FIRE_INTENSITY = 4000.0   # kW/m, typical threshold above which crowning is likely


def fuel_load(landcover: np.ndarray) -> np.ndarray:
    lut = np.zeros(256)
    for c, w in FUEL_LOAD_KG_M2.items():
        lut[c] = w
    return lut[landcover.astype(np.uint8)]


def rate_of_spread(arrival_min: np.ndarray, cell_m: float) -> np.ndarray:
    """Local rate of spread (m/s) from arrival times; NaN where the fire never arrived."""
    t = np.where(np.isfinite(arrival_min), arrival_min * 60.0, np.nan)
    gy, gx = np.gradient(t, cell_m)
    slowness = np.hypot(gx, gy)                    # s/m
    with np.errstate(divide="ignore", invalid="ignore"):
        ros = 1.0 / slowness
    ros[~np.isfinite(ros)] = np.nan
    return ros


def byram_intensity(ros_ms, load_kg_m2):
    return HEAT_YIELD_KJ_KG * np.asarray(load_kg_m2) * np.asarray(ros_ms)


def flame_length(intensity_kw_m):
    return 0.0775 * np.power(np.clip(intensity_kw_m, 0, None), 0.46)


def flame_height(length_m, wind_ms):
    """Vertical flame height (m): flame length reduced by wind tilt."""
    length_m = np.asarray(length_m, dtype=float)
    froude = np.asarray(wind_ms) / np.sqrt(9.81 * np.maximum(length_m, 0.1))
    cos_tilt = np.clip(0.7 / np.sqrt(np.maximum(froude, 1e-6)), 0.0, 1.0)
    return length_m * cos_tilt


def behaviour_summary(arrival_list, landcover: np.ndarray, canopy_h: np.ndarray, cell_m: float,
                      wind_ms: float, t_end_min: float) -> dict:
    """Summary over an ensemble of simulated arrival-time fields, for cells reached by t_end."""
    load = fuel_load(landcover)
    ros_all, i_all, l_all, h_all, crown, can = [], [], [], [], [], []
    for arr in arrival_list:
        a = np.where(arr <= t_end_min, arr, np.inf)
        ros = rate_of_spread(a, cell_m)
        m = np.isfinite(ros) & (load > 0)
        if not m.any():
            continue
        r = np.clip(ros[m], 0, 3.0)                 # caps gradient artefacts (3 m/s = 10.8 km/h)
        i = byram_intensity(r, load[m])
        L = flame_length(i)
        ros_all.append(r); i_all.append(i); l_all.append(L)
        h_all.append(flame_height(L, wind_ms))
        crown.append(np.mean(i > CROWN_FIRE_INTENSITY))
        can.append(canopy_h[m])
    if not ros_all:
        return {}
    cat = lambda v: np.concatenate(v)
    r, i, L, H = cat(ros_all), cat(i_all), cat(l_all), cat(h_all)
    return dict(
        ros_kmh_median=round(float(np.median(r)) * 3.6, 2), ros_kmh_p90=round(float(np.percentile(r, 90)) * 3.6, 2),
        intensity_kw_m_median=round(float(np.median(i))), intensity_kw_m_p90=round(float(np.percentile(i, 90))),
        flame_length_m_median=round(float(np.median(L)), 1), flame_length_m_p90=round(float(np.percentile(L, 90)), 1),
        flame_height_m_median=round(float(np.median(H)), 1), flame_height_m_p90=round(float(np.percentile(H, 90)), 1),
        crown_fire_share=round(float(np.mean(crown)), 2),
        canopy_h_m_median_burned=round(float(np.median(cat(can))), 1),
    )


def flame_length_map(arrival_list, landcover: np.ndarray, cell_m: float, t_end_min: float) -> np.ndarray:
    """Mean flame length (m) per cell over the ensemble members that reach it (NaN elsewhere)."""
    load = fuel_load(landcover)
    acc = np.zeros(landcover.shape); cnt = np.zeros(landcover.shape)
    for arr in arrival_list:
        a = np.where(arr <= t_end_min, arr, np.inf)
        ros = np.clip(rate_of_spread(a, cell_m), 0, 3.0)
        L = flame_length(byram_intensity(ros, load))
        m = np.isfinite(L) & (load > 0)
        acc[m] += L[m]; cnt[m] += 1
    with np.errstate(invalid="ignore"):
        return np.where(cnt > 0, acc / cnt, np.nan)
