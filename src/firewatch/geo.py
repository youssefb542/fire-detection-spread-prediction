"""Coordinate systems, the analysis grid and wind conversions.

Web APIs speak WGS 84 longitude/latitude (EPSG:4326). Distances and raster
cells are computed in the local UTM zone, measured in metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import StudyArea


def utm_epsg(lon: float, lat: float) -> int:
    """EPSG code of the WGS 84 / UTM zone containing (lon, lat)."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def _transformers(epsg: int):
    from pyproj import Transformer

    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    return fwd, inv


@dataclass
class Grid:
    """Regular square grid. Row 0 is the northern edge, column 0 the western edge."""

    x0: float          # western edge (m, projected)
    y0: float          # northern edge (m, projected)
    cell: float        # cell size (m)
    n: int             # cells per side
    epsg: int

    @classmethod
    def from_area(cls, area: StudyArea) -> "Grid":
        epsg = utm_epsg(area.lon, area.lat)
        fwd, _ = _transformers(epsg)
        cx, cy = fwd.transform(area.lon, area.lat)
        half = area.n_cells * area.cell_m / 2
        return cls(x0=cx - half, y0=cy + half, cell=area.cell_m, n=area.n_cells, epsg=epsg)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.n)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in the projected CRS."""
        return (self.x0, self.y0 - self.n * self.cell, self.x0 + self.n * self.cell, self.y0)

    def cell_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Projected x and y of every cell centre, as two (n, n) arrays."""
        idx = (np.arange(self.n) + 0.5) * self.cell
        return np.meshgrid(self.x0 + idx, self.y0 - idx)

    def xy_to_rc(self, x, y):
        col = np.floor((np.asarray(x) - self.x0) / self.cell).astype(int)
        row = np.floor((self.y0 - np.asarray(y)) / self.cell).astype(int)
        return row, col

    def rc_to_xy(self, row, col):
        return self.x0 + (np.asarray(col) + 0.5) * self.cell, self.y0 - (np.asarray(row) + 0.5) * self.cell

    def lonlat_to_xy(self, lon, lat):
        fwd, _ = _transformers(self.epsg)
        return fwd.transform(lon, lat)

    def xy_to_lonlat(self, x, y):
        _, inv = _transformers(self.epsg)
        return inv.transform(x, y)

    def lonlat_to_rc(self, lon, lat):
        return self.xy_to_rc(*self.lonlat_to_xy(lon, lat))

    def lonlat_bbox(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) of the grid in degrees."""
        xmin, ymin, xmax, ymax = self.bounds
        lons, lats = self.xy_to_lonlat([xmin, xmax, xmin, xmax], [ymin, ymin, ymax, ymax])
        return min(lons), min(lats), max(lons), max(lats)

    def inside(self, row, col) -> np.ndarray:
        row, col = np.asarray(row), np.asarray(col)
        return (row >= 0) & (row < self.n) & (col >= 0) & (col < self.n)

    def rasterio_transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.x0, self.y0, self.cell, self.cell)


# --- wind --------------------------------------------------------------------

def wind_to_uv(speed, direction_from_deg):
    """Meteorological wind (direction it comes FROM) to u (east) / v (north) components.

    u = -V sin(theta), v = -V cos(theta). A wind from the north (0 deg) blows
    towards the south, so v < 0.
    """
    t = np.deg2rad(direction_from_deg)
    return -np.asarray(speed) * np.sin(t), -np.asarray(speed) * np.cos(t)


def downwind_bearing(direction_from_deg):
    """Bearing (0 = north, clockwise) towards which smoke and fire are pushed."""
    return (np.asarray(direction_from_deg) + 180.0) % 360.0


def bearing_deg(dx, dy):
    """Bearing of a displacement (dx east, dy north), 0 = north, clockwise."""
    return (np.rad2deg(np.arctan2(dx, dy)) + 360.0) % 360.0


def destination(x, y, bearing, distance):
    """Point reached from (x, y) after ``distance`` metres along ``bearing`` degrees."""
    b = np.deg2rad(bearing)
    return x + distance * np.sin(b), y + distance * np.cos(b)
