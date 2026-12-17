"""Roads and surveillance cameras around the study area.

Sources shared in the course:
- cameras: "Caméras de surveillance en France" (data.gouv.fr, extracted from
  OpenStreetMap), file ``data/surveillance-zone-france-from-openstreetmap.geojson``;
- roads: IGN ROUTE 500 (``TRONCON_ROUTE.shp``, Lambert-93, not updated since
  2019) or BD CARTO (up to date).

If the local files are missing, the same OpenStreetMap features are fetched
for the study area only through the public Overpass API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from .http import request

from ..config import DATA_DIR
from ..geo import Grid

OVERPASS_URLS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter"]
CAMERAS_FILE = DATA_DIR / "surveillance-zone-france-from-openstreetmap.geojson"
ROUTE500_GLOB = "ROUTE500*/**/RESEAU_ROUTIER/TRONCON_ROUTE.shp"
MAJOR_HIGHWAYS = "motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link"


def _bbox_str(grid: Grid) -> str:
    w, s, e, n = grid.lonlat_bbox()
    return f"{s},{w},{n},{e}"


def _overpass(query: str) -> dict:
    """Query the public Overpass mirrors in turn (they are often busy)."""
    last = None
    for url in OVERPASS_URLS:
        try:
            return request("POST", url, data={"data": query}, timeout=180, retries=2).json()
        except Exception as exc:  # try the next mirror
            last = exc
    raise last


def load_cameras(grid: Grid, path: Path = CAMERAS_FILE):
    """Surveillance cameras (points, EPSG:4326) inside the grid bounding box."""
    import geopandas as gpd
    from shapely.geometry import Point

    w, s, e, n = grid.lonlat_bbox()
    if Path(path).exists():
        gdf = gpd.read_file(path, bbox=(w, s, e, n)).to_crs(4326)
        gdf = gdf[gdf.geometry.geom_type == "Point"].copy()
        gdf["source"] = "data.gouv.fr (OSM extract)"
        return gdf
    q = (f'[out:json][timeout:60];(node["man_made"="surveillance"]({_bbox_str(grid)}););out body;')
    els = _overpass(q).get("elements", [])
    rows = [{"osm_id": el["id"], "camera_direction": el.get("tags", {}).get("camera:direction"),
             "surveillance_type": el.get("tags", {}).get("surveillance:type"),
             "geometry": Point(el["lon"], el["lat"])} for el in els]
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326) if rows else gpd.GeoDataFrame(
        {"geometry": []}, geometry="geometry", crs=4326)
    gdf["source"] = "OpenStreetMap (Overpass)"
    return gdf


def load_roads(grid: Grid, data_dir: Path = DATA_DIR):
    """Road segments (lines, EPSG:4326) inside the grid bounding box."""
    import geopandas as gpd
    from shapely.geometry import LineString

    w, s, e, n = grid.lonlat_bbox()
    cache = Path(data_dir) / "roads" / f"osm_roads_{w:.4f}_{s:.4f}_{e:.4f}_{n:.4f}.geojson"
    if cache.exists():
        return gpd.read_file(cache)
    shp = next(Path(data_dir).glob(ROUTE500_GLOB), None) if Path(data_dir).exists() else None
    if shp is not None:
        roads = gpd.read_file(shp, encoding="cp1252").to_crs(4326).cx[w:e, s:n]
        roads = roads[roads["NUM_ROUTE"].notnull()].copy() if "NUM_ROUTE" in roads else roads
        roads["source"] = "IGN ROUTE 500"
        return roads
    q = (f'[out:json][timeout:90];(way["highway"~"^({MAJOR_HIGHWAYS})$"]({_bbox_str(grid)}););out geom;')
    rows = []
    for el in _overpass(q).get("elements", []):
        pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
        if len(pts) >= 2:
            tags = el.get("tags", {})
            rows.append({"osm_id": el["id"], "highway": tags.get("highway"), "ref": tags.get("ref"),
                         "geometry": LineString(pts)})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=4326) if rows else gpd.GeoDataFrame(
        {"geometry": []}, geometry="geometry", crs=4326)
    gdf["source"] = "OpenStreetMap (Overpass)"
    if len(gdf):
        cache.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(cache, driver="GeoJSON")
    return gdf


def rasterize_roads(roads, grid: Grid, buffer_m: float = 10.0) -> np.ndarray:
    """Boolean mask of grid cells touched by the (buffered) road network."""
    from rasterio.features import rasterize

    if roads is None or len(roads) == 0:
        return np.zeros(grid.shape, dtype=bool)
    geoms = roads.to_crs(grid.epsg).geometry.buffer(buffer_m)
    mask = rasterize(((g, 1) for g in geoms if not g.is_empty), out_shape=grid.shape,
                     transform=grid.rasterio_transform(), fill=0, all_touched=True, dtype="uint8")
    return mask.astype(bool)


def distance_to_mask(mask: np.ndarray, cell_m: float) -> np.ndarray:
    """Euclidean distance (m) from every cell to the nearest True cell."""
    from scipy.ndimage import distance_transform_edt

    if not mask.any():
        return np.full(mask.shape, np.inf)
    return distance_transform_edt(~mask) * cell_m
