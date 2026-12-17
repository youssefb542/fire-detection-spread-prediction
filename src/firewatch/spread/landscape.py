"""The static layers of the study area, gathered on one grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import StudyArea
from ..geo import Grid


@dataclass
class Landscape:
    grid: Grid
    landcover: np.ndarray        # WorldCover class codes
    fuel: np.ndarray             # 0-1 fuel proxy (roads already lowered)
    elevation: np.ndarray        # metres
    canopy_h: np.ndarray         # mean vegetation height (m)
    slope: np.ndarray            # degrees
    upslope: np.ndarray          # bearing of steepest ascent (degrees)
    road_mask: np.ndarray        # cells on the road network
    road_dist: np.ndarray        # metres to the nearest road
    sources: dict = field(default_factory=dict)   # which layers are observed vs synthetic


def build_landscape(area: StudyArea, online: bool = True, road_fuel: float = 0.05, seed: int = 0,
                    verbose: bool = True) -> Landscape:
    """Assemble land cover, terrain and roads. Falls back to synthetic layers offline.

    Roads are a low-fuel teaching barrier: a road is not a guaranteed firebreak.
    """
    from ..data import canopy as cp
    from ..data import landcover as lc
    from ..data import roads_cameras as rc
    from ..data import terrain as tr

    grid = Grid.from_area(area)
    sources = {}

    def attempt(name, real, fallback):
        if online:
            try:
                out = real()
                sources[name] = "observed"
                return out
            except Exception as exc:  # network or service error -> documented fallback
                if verbose:
                    print(f"[landscape] {name}: online source failed ({exc.__class__.__name__}), using synthetic layer")
        sources[name] = "synthetic"
        return fallback()

    classes = attempt("landcover", lambda: lc.fetch_worldcover(grid), lambda: lc.synthetic_landcover(grid, seed))
    elevation = attempt("elevation", lambda: tr.fetch_elevation(grid), lambda: tr.synthetic_elevation(grid, seed))
    canopy_h = attempt("canopy_height", lambda: cp.fetch_canopy_height(grid),
                       lambda: cp.fallback_canopy_height(classes))
    roads = attempt("roads", lambda: rc.load_roads(grid), lambda: None)
    road_mask = rc.rasterize_roads(roads, grid)
    if roads is None:
        sources["roads"] = "none"

    fuel = lc.fuel_proxy(classes)
    fuel[road_mask] = np.minimum(fuel[road_mask], road_fuel)
    slope, upslope = tr.slope_aspect(elevation, grid.cell)
    road_dist = rc.distance_to_mask(road_mask, grid.cell)
    road_dist = np.where(np.isfinite(road_dist), road_dist, 5000.0)
    return Landscape(grid=grid, landcover=classes, fuel=fuel, elevation=elevation,
                     canopy_h=np.nan_to_num(canopy_h).astype(float), slope=slope,
                     upslope=upslope, road_mask=road_mask, road_dist=road_dist, sources=sources)


def synthetic_landscape(area: StudyArea, seed: int = 0) -> Landscape:
    return build_landscape(area, online=False, seed=seed, verbose=False)
