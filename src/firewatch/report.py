"""Situation report: one observation + weather context + spread estimates.

Extends the "camera + ERA5" report of the course notebook 05 with the spread
estimates, while labelling what is observed and what is modelled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .coupling import SpreadEstimate
from .data.weather import angstrom_index, angstrom_label
from .detection.schema import Observation

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(bearing: float) -> str:
    return COMPASS[int((bearing + 22.5) // 45) % 8]


def weather_summary(weather: pd.DataFrame) -> dict:
    row = weather.iloc[0]
    goes = (float(row.wind_direction_10m) + 180) % 360
    i = float(angstrom_index(row.temperature_2m, row.relative_humidity_2m))
    return dict(temperature_c=round(float(row.temperature_2m), 1), rh_pct=round(float(row.relative_humidity_2m)),
                wind_ms=round(float(row.wind_speed_10m), 1), wind_from_deg=round(float(row.wind_direction_10m)),
                smoke_goes_to_deg=round(goes), smoke_goes_to=compass(goes), angstrom=round(i, 2),
                angstrom_label=angstrom_label(i), synthetic=bool(weather.attrs.get("synthetic", False)))


def text_report(obs: Observation, weather: pd.DataFrame, estimates: list[SpreadEstimate], cell_m: float,
                weather_source: str, behaviour: dict | None = None, landscape_sources: dict | None = None) -> str:
    w = weather_summary(weather)
    lines = ["=== OBSERVATION (Model 1, what the camera saw) ==="]
    lines.append(f"Time {obs.timestamp} | camera {obs.camera.camera_id} at {obs.camera.lat:.4f}, {obs.camera.lon:.4f}")
    lines.append(f"Detector {obs.model_version}, threshold {obs.conf_threshold}")
    for d in obs.detections:
        lines.append(f"  - {d.cls:5s} score {d.confidence:.2f} box {tuple(int(v) for v in d.box_xyxy)}")
    if not obs.detections:
        lines.append("  - nothing above threshold")
    lines.append(f"Geolocation method: {obs.geo_method}")
    if obs.scene:
        sc = obs.scene
        near = "n/a" if sc.get("fuel_near_fire") is None else f"{sc['fuel_near_fire']:.0%}"
        lines.append(f"Scene ({sc['method']}): forest {sc['forest_frac']:.0%} of the image, low vegetation "
                     f"{sc['low_vegetation_frac']:.0%}, vegetation around the fire box {near}")
    lines.append("")
    lines.append(f"=== WEATHER CONTEXT ({weather_source}) ===")
    lines.append(f"Temperature {w['temperature_c']} C | humidity {w['rh_pct']}% | wind {w['wind_ms']} m/s from {w['wind_from_deg']} deg")
    lines.append(f"Smoke and fire pushed towards {w['smoke_goes_to_deg']} deg ({w['smoke_goes_to']}), "
                 f"~{w['wind_ms'] * 3.6:.0f} km/h")
    lines.append(f"Angstrom index {w['angstrom']} -> {w['angstrom_label']}")
    if w["synthetic"]:
        lines.append("WARNING: synthetic weather (offline mode), not observed data")
    lines.append("")
    lines.append("=== SPREAD ESTIMATE (Model 2, possible future, conditional on a real fire) ===")
    for e in estimates:
        if e.status == "not_localised":
            lines.append(f"{e.horizon_h} h: not computed (detection not geolocated)")
            continue
        area_50 = float((e.probability >= 0.5).sum()) * cell_m ** 2 / 1e4
        area_20 = float((e.probability >= 0.2).sum()) * cell_m ** 2 / 1e4
        lines.append(f"{e.horizon_h} h: area with P>=0.5: {area_50:.0f} ha | P>=0.2: {area_20:.0f} ha "
                     f"| max P {np.max(e.probability):.2f} | status {e.status}")
    if estimates:
        lines.append(f"Position uncertainty of the start point: ~{estimates[0].position_sigma_m:.0f} m (1 sigma), "
                     f"{estimates[0].n_position_samples} Monte-Carlo positions")
        for note in estimates[0].notes:
            lines.append(f"note: {note}")
    if behaviour:
        lines.append("")
        lines.append("=== FIRE BEHAVIOUR (indicative, simulator ensemble + Byram 1959) ===")
        for h, b in behaviour.items():
            if not b:
                continue
            lines.append(f"{h} h: rate of spread median {b['ros_kmh_median']} km/h (p90 {b['ros_kmh_p90']}) | "
                         f"intensity median {b['intensity_kw_m_median']} kW/m (p90 {b['intensity_kw_m_p90']})")
            lines.append(f"     flame length median {b['flame_length_m_median']} m (p90 {b['flame_length_m_p90']}) | "
                         f"flame height median {b['flame_height_m_median']} m (p90 {b['flame_height_m_p90']}) | "
                         f"crown-fire share {b['crown_fire_share']:.0%} | vegetation height {b['canopy_h_m_median_burned']} m")
        lines.append("Orders of magnitude only: literature fuel loads per land-cover class, not field data.")
    if landscape_sources:
        lines.append(f"Layers: {landscape_sources}")
    lines.append("This is a research prototype, not an operational alert. Human confirmation required.")
    return "\n".join(lines)
