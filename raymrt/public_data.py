"""RayMRT inputs from public data, for any place: surface rasters, met forcing and a city station.

    site = area(point=(33.456, -112.054), size=1000)          # latitude, longitude; square of `size` m
    site = area(boundary="my_area.geojson", margin=150)       # or a polygon file (.shp, .gpkg, .geojson)
    static_rasters(site, "inputs/")                           # DSM, DEM, Trees, LandCover on a UTM grid (no account)
    era5_land(site, "2020-08-18", "2020-08-18", "met.csv", ee_project="...")
    city_station(site, "2020-08-16", "2020-08-18", "station.csv")

1. Surface rasters (``static_rasters``), no account needed, all read straight from open cloud storage:
   buildings and roads from Overture Maps (buildings merge OpenStreetMap, Microsoft and Google footprints;
   heights from OSM, national lidar where available, else from floors x 3 m, else the area's median),
   terrain USGS 3DEP 1/3" in the United States else Copernicus GLO-30, land cover ESA WorldCover 10 m 2021
   with Overture roads drawn over it, tree canopy height Meta's 1 m global map. Written on a UTM grid
   covering the area's box: DSM.tif (ground + buildings), DEM.tif, Trees.tif (canopy height above ground,
   0 without trees), LandCover.tif (RayMRT codes, model.LAND_COVER: 1 asphalt, 2 concrete, 3 bare soil,
   5 grass; 0 = model default: buildings, water, snow), Inside.tif (1 inside the boundary, 0 in the margin).
   Options read from Google Earth Engine (need an Earth Engine project): buildings="gba" or "overture+gba",
   GlobalBuildingAtlas polygons with heights for every building (Zhu et al. 2025, ESSD; 2.7 billion
   buildings; heights from 3 m maps, RMSE 1.5-8.9 m by continent; non-commercial licence), alone or to fill
   the Overture buildings that have no height; terrain_source="gem15", Google's GEM-15 v1.1 bare-earth DTM
   (15 m, from sub-metre stereo imagery; 60 S to 84 N without China, Russia, Mongolia; experimental).
2. Met forcing (``era5_land``): ERA5-Land hourly (0.1 deg) from Google Earth Engine, mean over the area
   (land cells only), as a RayMRT met CSV (met.read_met): time (UTC, end of each hour), ta, rh, wind (10 m),
   wind_direction, kdown, ldown (hourly means of the hour ending at `time`), pressure. Instantaneous fields
   are averaged over the two ends of the hour. Use TIME_LABEL = "end".
3. City station (``city_station``): air temperature and humidity of the nearest station with hourly
   reports (NOAA NCEI Integrated Surface Database, global; mostly airports), for met.from_station: forcing
   from outside the city (ERA5) misses the urban heat island (design_CN.md, "背景气温").

Licences differ by source (Overture buildings ODbL / CDLA by layer, ESA WorldCover CC BY 4.0, Copernicus
DEM free with attribution, USGS 3DEP public domain, Meta canopy height CC BY 4.0, ERA5-Land Copernicus licence, NOAA ISD public domain,
GlobalBuildingAtlas CC BY-NC 4.0 (non-commercial use only), GEM-15 CC BY 4.0 "This dataset is produced by Google"):
the manifest records what was used. Nothing here needs PyTorch.
"""

from __future__ import annotations

import io
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ERA5_LAND = "ECMWF/ERA5_LAND/HOURLY"
ISD_HISTORY = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
ISD_DATA = "https://www.ncei.noaa.gov/access/services/data/v1"
@dataclass
class Area:
    polygon: object            # shapely polygon, WGS84 (lon, lat)
    epsg: int                  # UTM zone of the centre
    margin: float              # m added around the boundary for the rasters

    @property
    def centre(self):
        c = self.polygon.centroid
        return c.y, c.x                                   # latitude, longitude

    def bounds_utm(self, res=1.0):
        """(left, bottom, right, top) of the raster grid in UTM, snapped to ``res``, margin included."""
        from pyproj import Transformer
        from shapely.ops import transform
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{self.epsg}", always_xy=True).transform
        left, bottom, right, top = transform(to_utm, self.polygon).bounds
        snap = lambda v, f: f(v / res) * res
        return (snap(left - self.margin, math.floor), snap(bottom - self.margin, math.floor),
                snap(right + self.margin, math.ceil), snap(top + self.margin, math.ceil))

    def rectangle_wgs84(self, res=1.0):
        """Corners (lon, lat) of the raster grid (west-south, west-north, east-north, east-south)."""
        from pyproj import Transformer
        left, bottom, right, top = self.bounds_utm(res)
        to_wgs = Transformer.from_crs(f"EPSG:{self.epsg}", "EPSG:4326", always_xy=True)
        xs, ys = to_wgs.transform([left, left, right, right], [bottom, top, top, bottom])
        west, east, south, north = min(xs), max(xs), min(ys), max(ys)
        return [(west, south), (west, north), (east, north), (east, south)]


def utm_epsg(longitude, latitude):
    zone = min(60, max(1, int(math.floor((longitude + 180) / 6)) + 1))
    return (32600 if latitude >= 0 else 32700) + zone


def area(point=None, size=1000.0, boundary=None, margin=0.0):
    """The study area: ``point`` (latitude, longitude) with a square of ``size`` m (or (width, height) m),
    or ``boundary``, a polygon file in any CRS (all features are joined). ``margin``: m of surroundings
    added around it in the rasters (buildings and trees outside still cast shadows inside)."""
    from shapely.geometry import box
    from shapely.ops import transform, unary_union
    from pyproj import Transformer
    if (point is None) == (boundary is None):
        raise ValueError("give either point or boundary")
    if boundary is not None:
        import geopandas as gpd
        frame = gpd.read_file(boundary)
        if frame.crs is None:
            raise ValueError(f"{boundary} has no CRS")
        polygon = unary_union(frame.to_crs("EPSG:4326").geometry.dropna())
        if polygon.is_empty:
            raise ValueError(f"{boundary} has no geometry")
    else:
        latitude, longitude = point
        width, height = (size, size) if np.isscalar(size) else size
        epsg = utm_epsg(longitude, latitude)
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        x, y = to_utm.transform(longitude, latitude)
        square = box(x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform
        polygon = transform(to_wgs, square)
    c = polygon.centroid
    return Area(polygon, utm_epsg(c.x, c.y), float(margin))


# =============================================================================
# 1. Surface rasters
# =============================================================================
WORLDCOVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
COPERNICUS_DEM = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
                  "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
USGS_3DEP = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{tile}/USGS_13_{tile}.tif"
META_TILES = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/tiles.geojson"
META_CHM = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm/{quadkey}.tif"
# ESA WorldCover classes -> RayMRT land-cover codes (model.LAND_COVER: 1 asphalt, 2 concrete, 3 bare soil,
# 5 grass; 0 = model default): trees, shrubs, crops and wetlands give grass under or instead of the canopy
# (the canopy itself comes from the tree height); built-up gives concrete (roads are drawn over it as asphalt)
WORLDCOVER_TO_RAYMRT = {10: 5, 20: 5, 30: 5, 40: 5, 50: 2, 60: 3, 70: 0, 80: 0, 90: 5, 95: 5, 100: 5}
# Overture road classes -> (paved width m, RayMRT code); footways etc. are concrete. Typical widths, assumed.
ROAD_WIDTH = {"motorway": (20.0, 1), "trunk": (16.0, 1), "primary": (14.0, 1), "secondary": (12.0, 1),
              "tertiary": (10.0, 1), "residential": (8.0, 1), "unclassified": (8.0, 1), "living_street": (6.0, 1),
              "service": (5.0, 1), "footway": (2.0, 2), "sidewalk": (2.0, 2), "pedestrian": (4.0, 2),
              "cycleway": (2.0, 2), "steps": (2.0, 2)}
# Google Earth Engine sources (need an Earth Engine project, as era5_land)
GBA = "projects/sat-io/open-datasets/GLOBAL_BUILDING_ATLAS"          # GlobalBuildingAtlas polygons, 5 x 5 deg tables
GEM15 = "projects/climate-and-sustainability/assets/gem-15_v1_1"     # Google GEM-15 v1.1, 15 m DSM and DTM
BUILDING_SOURCES = ("overture", "gba", "overture+gba")


def _ee(ee_project):
    import ee
    if not ee_project:
        raise ValueError("this source is read from Google Earth Engine: give ee_project")
    ee.Initialize(project=ee_project)
    return ee


def gba_tiles(west, south, east, north):
    """Names of the GlobalBuildingAtlas 5 x 5 degree tables covering the box (lon west, lat north, lon east,
    lat south of each tile, e.g. w115_n35_w110_n30)."""
    ew = lambda v: f"{'e' if v >= 0 else 'w'}{abs(v):03d}"
    ns = lambda v: f"{'n' if v >= 0 else 's'}{abs(v):02d}"
    names = []
    for s in range(int(math.floor(south / 5) * 5), int(math.floor(north / 5) * 5) + 1, 5):
        for w in range(int(math.floor(west / 5) * 5), int(math.floor(east / 5) * 5) + 1, 5):
            names.append(f"{ew(w)}_{ns(s + 5)}_{ew(w + 5)}_{ns(s)}")
    return names


def gba_buildings(site, res=1.0, ee_project=None, cache=None, log=print):
    """GlobalBuildingAtlas building polygons with heights (m; Zhu et al. 2025, from PlanetScope, 3 m height
    maps) in the raster box of ``site``, read from Google Earth Engine (WGS84 GeoDataFrame; column height,
    NaN where GBA has none)."""
    import geopandas as gpd
    rectangle = site.rectangle_wgs84(res)
    west, south, east, north = rectangle[0][0], rectangle[0][1], rectangle[2][0], rectangle[2][1]
    path = None if cache is None else Path(cache) / f"gba_{'_'.join(f'{v:.5f}' for v in (west, south, east, north))}.parquet"
    if path is not None and path.exists():
        return gpd.read_parquet(path)
    ee = _ee(ee_project)
    box = ee.Geometry.Rectangle([west, south, east, north])
    parts = []
    for name in gba_tiles(west, south, east, north):
        try:
            part = ee.data.computeFeatures({"expression": ee.FeatureCollection(f"{GBA}/{name}").filterBounds(box),
                                            "fileFormat": "GEOPANDAS_GEODATAFRAME"})
        except ee.EEException:                                   # no table there (ocean, no buildings)
            continue
        if len(part):
            parts.append(part)
    if parts:
        frame = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
        frame = frame[[c for c in ("id", "height", "source", "geometry") if c in frame.columns]]
        frame["height"] = pd.to_numeric(frame.get("height"), errors="coerce")
        frame.loc[~(frame.height > 0), "height"] = np.nan                  # -999 = no height
    else:
        frame = gpd.GeoDataFrame({"height": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    log(f"GlobalBuildingAtlas: {len(frame)} buildings")
    return frame


def gem15(site, grid, ee_project, band="dtm", block=1000):
    """A band of Google's GEM-15 v1.1 (15 m; dtm = bare earth, dsm = surface; m above the EGM2008 geoid) on
    ``grid``, read from Google Earth Engine at 15 m in the grid's CRS, then interpolated (bilinear). NaN
    where GEM-15 has no data (water, snow, low-texture surfaces; no coverage in China, Russia, Mongolia)."""
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    ee = _ee(ee_project)
    # nearest 15 m cell on our 15 m grid; no resample() on the mosaic: its default projection is 1 degree,
    # and bilinear there mixes cells kilometres apart (+170 m in Phoenix). Interpolation is done below.
    image = ee.ImageCollection(GEM15).select(band).mosaic().unmask(-9999)
    step, pad = 15.0, 45.0
    left, bottom, right, top = grid["bounds"]
    left, top = math.floor((left - pad) / step) * step, math.ceil((top + pad) / step) * step
    width, height = int(math.ceil((right + pad - left) / step)), int(math.ceil((top - bottom + pad) / step))
    coarse = np.full((height, width), np.nan, dtype="float32")
    for r in range(0, height, block):
        for c in range(0, width, block):
            h, w = min(block, height - r), min(block, width - c)
            values = ee.data.computePixels({"expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": {
                "dimensions": {"width": w, "height": h}, "crsCode": grid["crs"],
                "affineTransform": {"scaleX": step, "shearX": 0, "translateX": left + c * step,
                                    "shearY": 0, "scaleY": -step, "translateY": top - r * step}}})
            values = np.asarray(values[band] if values.dtype.names else values, dtype="float32")
            coarse[r:r + h, c:c + w] = np.where(values <= -9990, np.nan, values)
    out = np.full((grid["height"], grid["width"]), np.nan, dtype="float32")
    reproject(coarse, out, src_transform=from_origin(left, top, step, step), src_crs=grid["crs"], src_nodata=np.nan,
              dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=np.nan, resampling=Resampling.bilinear)
    return out


def overture(kind, site, res=1.0, cache=None, log=print):
    """Overture Maps features of ``kind`` ("building", "segment") in the raster box of ``site`` (WGS84
    GeoDataFrame). ``cache``: a folder where the download is kept as GeoParquet and reused."""
    import geopandas as gpd
    import shapely
    from overturemaps import core
    rectangle = site.rectangle_wgs84(res)
    bbox = (rectangle[0][0], rectangle[0][1], rectangle[2][0], rectangle[2][1])
    path = None if cache is None else Path(cache) / f"overture_{kind}_{'_'.join(f'{v:.5f}' for v in bbox)}.parquet"
    if path is not None and path.exists():
        return gpd.read_parquet(path)
    reader = core.record_batch_reader(kind, bbox=bbox, stac=True)
    table = reader.read_all() if reader is not None else None
    if table is None or table.num_rows == 0:
        frame = gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs="EPSG:4326")
    else:
        columns = [c for c in ("id", "height", "num_floors", "subtype", "class", "geometry") if c in table.column_names]
        data = table.select(columns).to_pandas()
        data["geometry"] = shapely.from_wkb(data.geometry.values)
        frame = gpd.GeoDataFrame(data, geometry="geometry", crs="EPSG:4326")
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    log(f"Overture {kind}: {len(frame)} features")
    return frame


def _read_remote(urls, grid, resampling, nodata=None):
    """Mosaic of the remote rasters ``urls`` (cloud-optimised GeoTIFFs) on ``grid``; only the needed window
    of each is read."""
    import rasterio
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import from_bounds
    out = np.full((grid["height"], grid["width"]), np.nan, dtype="float32")
    left, bottom, right, top = grid["bounds"]
    for url in urls:
        try:
            source = rasterio.open(f"/vsicurl/{url}")
        except Exception:                               # no tile there (ocean, no data)
            continue
        with source:
            box = transform_bounds(grid["crs"], source.crs, left, bottom, right, top, densify_pts=21)
            pad = 3 * max(abs(source.transform.a), abs(source.transform.e))
            window = from_bounds(box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad, source.transform)
            window = window.intersection(rasterio.windows.Window(0, 0, source.width, source.height))
            data = source.read(1, window=window, boundless=False).astype("float32")
            if (nodata if nodata is not None else source.nodata) is not None:
                data[data == (nodata if nodata is not None else source.nodata)] = np.nan
            part = np.full(out.shape, np.nan, dtype="float32")
            reproject(data, part, src_transform=source.window_transform(window), src_crs=source.crs, src_nodata=np.nan,
                      dst_transform=grid["transform"], dst_crs=grid["crs"], dst_nodata=np.nan, resampling=resampling)
        out = np.where(np.isnan(out), part, out)
    return out


def _degree_tiles(site, res, step):
    rectangle = site.rectangle_wgs84(res)
    west, south, east, north = rectangle[0][0], rectangle[0][1], rectangle[2][0], rectangle[2][1]
    lats = range(int(math.floor(south / step) * step), int(math.floor(north / step) * step) + 1, step)
    lons = range(int(math.floor(west / step) * step), int(math.floor(east / step) * step) + 1, step)
    return [(lat, lon) for lat in lats for lon in lons]


def terrain(site, grid, res=1.0, source="auto", ee_project=None, log=print):
    """Ground height (m) on ``grid``. ``source``: "auto" = USGS 3DEP 1/3 arc-second (about 10 m, bare earth)
    in the United States, else Copernicus GLO-30 (30 m; a surface model, so dense buildings and forests raise
    it a little); "usgs", "copernicus", or "gem15" = Google GEM-15 bare-earth DTM (15 m, Earth Engine; where
    it has no data the gaps are filled from "auto", and outside its coverage "auto" is used)."""
    from rasterio.enums import Resampling
    lat, lon = site.centre
    if source == "gem15":
        dem = gem15(site, grid, ee_project, "dtm")
        if np.isfinite(dem).mean() > 0.5:
            if np.isnan(dem).any():
                other, other_source = terrain(site, grid, res, "auto")
                offset = np.nanmedian(dem - other)                     # datum difference where both exist
                gaps = float(np.isnan(dem).mean())
                dem = np.where(np.isnan(dem), other + (offset if np.isfinite(offset) else 0.0), dem)
                return dem, f"Google GEM-15 v1.1 DTM ({gaps:.1%} of cells from {other_source})"
            return dem, "Google GEM-15 v1.1 DTM"
        log("GEM-15 has no data for most of the area: terrain from the default source")
        source = "auto"
    if source == "auto":
        source = "usgs" if (-170 <= lon <= -65 and 17 <= lat <= 72) else "copernicus"
    if source == "usgs":
        urls = [USGS_3DEP.format(tile=f"n{la + 1:02d}w{-lo:03d}") for la, lo in _degree_tiles(site, res, 1)]
        dem = _read_remote(urls, grid, Resampling.bilinear, nodata=-999999.0)
        if np.isfinite(dem).any():
            return dem, "USGS 3DEP 1/3 arc-second"
    urls = [COPERNICUS_DEM.format(ns="N" if la >= 0 else "S", lat=abs(la), ew="E" if lo >= 0 else "W", lon=abs(lo))
            for la, lo in _degree_tiles(site, res, 1)]
    return _read_remote(urls, grid, Resampling.bilinear), "Copernicus GLO-30"


def worldcover(site, grid, res=1.0):
    from rasterio.enums import Resampling
    urls = [WORLDCOVER.format(tile=f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
            for la, lo in _degree_tiles(site, res, 3)]
    return _read_remote(urls, grid, Resampling.nearest, nodata=0)


def meta_canopy(site, grid, res=1.0, cache=None):
    """Tree canopy height (m) of Meta's 1 m global map (Tolan et al. 2024), tiles from AWS Open Data."""
    from rasterio.enums import Resampling
    from shapely.geometry import box, shape
    index = None if cache is None else Path(cache) / "meta_chm_tiles.geojson"
    if index is not None and index.exists():
        tiles = json.loads(index.read_text())
    else:
        tiles = json.loads(_get(META_TILES))
        if index is not None:
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_text(json.dumps(tiles))
    rectangle = site.rectangle_wgs84(res)
    area_box = box(rectangle[0][0], rectangle[0][1], rectangle[2][0], rectangle[2][1])
    keys = [f["properties"]["tile"] for f in tiles["features"] if shape(f["geometry"]).intersects(area_box)]
    return _read_remote([META_CHM.format(quadkey=k) for k in keys], grid, Resampling.bilinear, nodata=255)


def overlap_heights(targets, sources, min_share=0.3):
    """Height of the ``sources`` polygon that covers the largest part of each ``targets`` polygon (same
    projected CRS), NaN where none covers at least ``min_share`` of it. Indexed like ``targets``."""
    import geopandas as gpd
    out = pd.Series(np.nan, index=targets.index)
    if not len(targets) or not len(sources):
        return out
    left = gpd.GeoDataFrame({"target": targets.index}, geometry=targets.geometry.values, crs=targets.crs)
    right = gpd.GeoDataFrame({"height": sources["height"].to_numpy()}, geometry=sources.geometry.values, crs=sources.crs)
    pieces = gpd.overlay(left, right, how="intersection", keep_geom_type=True)
    if not len(pieces):
        return out
    pieces["share"] = pieces.area.to_numpy() / targets.area.reindex(pieces.target).to_numpy()
    best = pieces.sort_values("share").groupby("target").last()
    best = best[best.share >= min_share]
    out[best.index] = best.height
    return out


def static_rasters(site, out_dir, res=1.0, building_height_default=None, min_tree_height=2.0,
                   buildings="overture", terrain_source="auto", ee_project=None, log=print, canopy_source=None):
    """DSM, DEM, Trees, LandCover and Inside GeoTIFFs of ``site`` in ``out_dir`` from public data (module
    docstring). Downloads are kept in out_dir/_downloads. Returns the paths.

    ``buildings``: "overture" (footprints and heights from Overture Maps), "gba" (footprints and heights from
    GlobalBuildingAtlas) or "overture+gba" (Overture footprints; a building without an Overture height or
    floor count takes the height of the GBA building it overlaps most). ``terrain_source``: see ``terrain``.
    Optional canopy_source(site, grid, res, cache) supplies a grid of canopy heights in metres.
    GBA and GEM-15 are read from Google Earth Engine (``ee_project``); the defaults need no account."""
    if buildings not in BUILDING_SOURCES:
        raise ValueError(f"buildings must be one of {BUILDING_SOURCES}")
    if (buildings != "overture" or terrain_source == "gem15") and not ee_project:
        raise ValueError("GlobalBuildingAtlas and GEM-15 are read from Google Earth Engine: give ee_project")
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from pyproj import Transformer
    from shapely.ops import transform
    out_dir = Path(out_dir)
    cache = out_dir / "_downloads"
    left, bottom, right, top = site.bounds_utm(res)
    width, height = int(round((right - left) / res)), int(round((top - bottom) / res))
    grid = {"crs": f"EPSG:{site.epsg}", "transform": from_origin(left, top, res, res), "width": width,
            "height": height, "bounds": (left, bottom, right, top)}
    to_utm = Transformer.from_crs("EPSG:4326", grid["crs"], always_xy=True).transform
    burn = lambda shapes, dtype="float32", fill=0: rasterize(shapes, out_shape=(height, width), transform=grid["transform"],
                                                             fill=fill, dtype=dtype, all_touched=False)

    dem, dem_source = terrain(site, grid, res, terrain_source, ee_project, log)
    if not np.isfinite(dem).any():
        raise RuntimeError("no terrain data for the area")
    if np.isnan(dem).any():
        from scipy.ndimage import distance_transform_edt
        dem = dem[tuple(distance_transform_edt(np.isnan(dem), return_distances=False, return_indices=True))]
    log(f"terrain {dem_source}: {np.nanmin(dem):.1f} to {np.nanmax(dem):.1f} m")

    building_set = buildings
    if buildings == "gba":
        buildings = gba_buildings(site, res, ee_project, cache, log).to_crs(grid["crs"]).reset_index(drop=True)
        known = buildings["height"] if len(buildings) else pd.Series(dtype=float)
        height_from = pd.Series(np.where(known.notna(), "gba", "fill"), index=known.index)
    else:
        buildings = overture("building", site, res, cache, log).to_crs(grid["crs"]).reset_index(drop=True)
        heights = pd.to_numeric(buildings.get("height"), errors="coerce") if len(buildings) else pd.Series(dtype=float)
        floors = pd.to_numeric(buildings.get("num_floors"), errors="coerce") if len(buildings) else pd.Series(dtype=float)
        known = heights.where(heights > 0, 3.0 * floors.where(floors > 0))
        height_from = pd.Series(np.where(heights > 0, "overture height", np.where(known.notna(), "overture floors", "fill")),
                                index=known.index)
        if building_set == "overture+gba" and known.isna().any():
            gba = gba_buildings(site, res, ee_project, cache, log).to_crs(grid["crs"])
            matched = overlap_heights(buildings[known.isna()], gba[gba.height.notna()])
            known = known.fillna(matched)
            height_from[matched.dropna().index] = "gba"
    fill = building_height_default or (float(known.median()) if known.notna().any() else 6.0)
    building_heights = known.fillna(fill).clip(lower=2.0)
    order = np.argsort(building_heights.to_numpy())                # taller buildings drawn last
    building = burn([(buildings.geometry.iloc[i], float(building_heights.iloc[i])) for i in order
                     if buildings.geometry.iloc[i] is not None and not buildings.geometry.iloc[i].is_empty])
    height_sources = {k: int(v) for k, v in height_from.value_counts().items()}
    log(f"buildings ({building_set}): {len(buildings)}; heights from {height_sources} (fill {fill:.1f} m)")

    canopy = np.nan_to_num((canopy_source or meta_canopy)(site, grid, res, cache), nan=0.0)
    canopy = np.where((canopy >= min_tree_height) & (building == 0), canopy, 0.0)

    cover = worldcover(site, grid, res)
    land = np.zeros((height, width), np.uint8)
    for code, raymrt_code in WORLDCOVER_TO_RAYMRT.items():
        land[cover == code] = raymrt_code
    segments = overture("segment", site, res, cache, log)
    if len(segments):
        roads = segments[segments.get("subtype").eq("road")].to_crs(grid["crs"]) if "subtype" in segments else segments
        for code in (2, 1):                                         # asphalt over concrete where both
            shapes = [(geometry.buffer(ROAD_WIDTH[c][0] / 2, cap_style=2), 1) for geometry, c in
                      zip(roads.geometry, roads["class"]) if c in ROAD_WIDTH and ROAD_WIDTH[c][1] == code]
            if shapes:
                land = np.where(burn(shapes, "uint8") == 1, code, land).astype(np.uint8)
    land[building > 0] = 0
    inside = burn([(transform(to_utm, site.polygon), 1)], "uint8")
    profile = {"driver": "GTiff", "height": height, "width": width, "count": 1, "crs": grid["crs"],
               "transform": grid["transform"], "compress": "deflate"}
    if width >= 256 and height >= 256:
        profile.update(tiled=True, blockxsize=256, blockysize=256)
    paths = {}
    for name, values, dtype in (("DSM", dem + building, "float32"), ("DEM", dem, "float32"),
                                ("Trees", canopy, "float32"), ("LandCover", land, "uint8"), ("Inside", inside, "uint8")):
        path = out_dir / f"{name}.tif"
        with rasterio.open(path, "w", **profile, dtype=dtype) as out:
            out.write(values.astype(dtype), 1)
        paths[name] = str(path)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "crs": grid["crs"],
                "bounds": [left, bottom, right, top], "resolution_m": res, "margin_m": site.margin,
                "sources": {"terrain": dem_source,
                            "buildings": {"overture": "Overture Maps (building)",
                                          "gba": "GlobalBuildingAtlas (Zhu et al. 2025; CC BY-NC 4.0)",
                                          "overture+gba": "Overture Maps footprints, missing heights from "
                                                          "GlobalBuildingAtlas (CC BY-NC 4.0)"}[building_set],
                            "roads": "Overture Maps (transportation segment)",
                            "land_cover": "ESA WorldCover 10 m 2021 v200",
                            "canopy_height": "Meta / WRI global canopy height 1 m (Tolan et al. 2024)"},
                "buildings": int(len(buildings)), "building_height_known_share": float(known.notna().mean()) if len(known) else 0.0,
                "building_height_sources": height_sources,
                "building_height_fill_m": fill, "building_cells": int((building > 0).sum()),
                "tree_cells": int((canopy > 0).sum()),
                "land_cover_cells": {int(k): int(v) for k, v in zip(*np.unique(land, return_counts=True))},
                "outputs": paths}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log(f"written {sorted(paths)} ({height} x {width})")
    return paths


# =============================================================================
# 2. Met forcing (ERA5-Land, Google Earth Engine)
# =============================================================================
def era5_land(site, start, end, out_csv, ee_project, buffer=6000.0, log=print):
    """Hourly ERA5-Land forcing of ``site`` from ``start`` to ``end`` (dates, inclusive, UTC days of the
    *local* dates are covered with a day to spare on both sides), written to ``out_csv`` (module docstring)."""
    import ee
    ee.Initialize(project=ee_project)
    lat, lon = site.centre
    region = ee.Geometry.Point([lon, lat]).buffer(max(buffer, 1.0))
    if site.polygon.area > 0:
        region = ee.Geometry.Polygon([list(site.polygon.exterior.coords)]).buffer(buffer) \
            if site.polygon.geom_type == "Polygon" else region
    bands = ["temperature_2m", "dewpoint_temperature_2m", "surface_pressure", "u_component_of_wind_10m",
             "v_component_of_wind_10m", "surface_solar_radiation_downwards_hourly",
             "surface_thermal_radiation_downwards_hourly"]
    first = pd.Timestamp(start) - pd.Timedelta(days=1)
    last = pd.Timestamp(end) + pd.Timedelta(days=2)
    rows = []
    for month_start in pd.date_range(first.normalize(), last, freq="7D"):
        month_end = min(month_start + pd.Timedelta(days=7), last)
        collection = ee.ImageCollection(ERA5_LAND).filterDate(month_start.isoformat(), month_end.isoformat()).select(bands)
        features = collection.map(lambda image: ee.Feature(None, image.reduceRegion(
            ee.Reducer.mean(), region, 11132)).set("t", image.date().millis()))
        for feature in features.getInfo()["features"]:
            rows.append(feature["properties"])
        log(f"ERA5-Land {month_start:%Y-%m-%d} to {month_end:%Y-%m-%d}: {len(rows)} hours so far")
    raw = pd.DataFrame(rows).dropna()
    if raw.empty:
        raise RuntimeError("ERA5-Land returned nothing for the area (open water only?)")
    raw["time"] = pd.to_datetime(raw.t, unit="ms", utc=True)
    raw = raw.sort_values("time").drop_duplicates("time").set_index("time")
    raw = raw.asfreq("h")
    mid = (raw + raw.shift(1)) / 2                                     # mean of the hour ending at the index
    ta = mid.temperature_2m - 273.15
    td = mid.dewpoint_temperature_2m - 273.15
    rh = np.clip(100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * ta / (243.04 + ta)), 1, 100)
    u, v = mid.u_component_of_wind_10m, mid.v_component_of_wind_10m
    out = pd.DataFrame({"time": raw.index, "ta": ta, "rh": rh, "wind": np.hypot(u, v),
                        "wind_direction": (np.degrees(np.arctan2(-u, -v)) + 360) % 360,
                        "kdown": np.maximum(raw.surface_solar_radiation_downwards_hourly / 3600.0, 0.0),
                        "ldown": raw.surface_thermal_radiation_downwards_hourly / 3600.0,
                        "pressure": mid.surface_pressure / 100.0}).dropna()
    out = out[(out.time >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(hours=14))
              & (out.time <= pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=38))]
    out["time"] = out.time.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(out_csv, index=False)
    Path(out_csv).with_suffix(".json").write_text(json.dumps({
        "source": ERA5_LAND, "region": f"area buffered by {buffer:g} m, mean of land cells", "time_label": "end",
        "time_zone": "UTC", "note": "kdown and ldown: means of the hour ending at time; ta, rh, wind: means of "
                                    "the two ends of that hour; wind at 10 m"}, indent=2))
    log(f"written {out_csv}: {len(out)} hours, ta {out.ta.min():.1f} to {out.ta.max():.1f} deg C")
    return out


# =============================================================================
# 3. City station (NOAA NCEI Integrated Surface Database)
# =============================================================================
def _get(url, params=None, timeout=120):
    import requests
    response = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "raymrt-public-data"})
    response.raise_for_status()
    return response.text


def stations_near(site, start, end, max_km=50.0, history=None):
    """ISD stations within ``max_km`` of the centre that report over the whole period, nearest first."""
    table = pd.read_csv(io.StringIO(history or _get(ISD_HISTORY)), dtype=str)
    table = table.dropna(subset=["LAT", "LON"])
    lat, lon = (table.LAT.astype(float), table.LON.astype(float))
    clat, clon = site.centre
    km = 6371.0 * 2 * np.arcsin(np.sqrt(np.sin(np.radians(lat - clat) / 2) ** 2 + np.cos(np.radians(clat))
                                        * np.cos(np.radians(lat)) * np.sin(np.radians(lon - clon) / 2) ** 2))
    table = table.assign(km=km, id=table.USAF + table.WBAN)
    begin, finish = pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d")
    table = table[(table.km <= max_km) & (table.BEGIN <= begin) & (table.END >= finish) & (table.USAF != "999999")]
    return table.sort_values("km")[["id", "STATION NAME", "ICAO", "LAT", "LON", "ELEV(M)", "km"]]


def _isd_value(column, scale=10.0):
    """ISD 'value,quality' strings -> float (NaN when missing or flagged erroneous)."""
    parts = column.astype(str).str.split(",", expand=True)
    value = pd.to_numeric(parts[0], errors="coerce")
    bad = value.abs() >= 9999
    if parts.shape[1] > 1:
        bad |= parts[1].isin(["2", "3", "6", "7"])
    return (value / scale).where(~bad)


def city_station(site, start, end, out_csv, max_km=50.0, min_coverage=0.9, log=print):
    """Air temperature and humidity of the nearest station with hourly data covering at least
    ``min_coverage`` of the hours from ``start`` to ``end`` (UTC dates, inclusive), for met.from_station.
    Writes ``out_csv`` (time UTC, ta, rh) and a .json next to it with the station."""
    candidates = stations_near(site, start, end, max_km)
    if candidates.empty:
        raise RuntimeError(f"no ISD station within {max_km} km")
    hours = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23), freq="h")
    for _, station in candidates.iterrows():
        text = _get(ISD_DATA, {"dataset": "global-hourly", "stations": station.id, "dataTypes": "TMP,DEW",
                               "startDate": f"{pd.Timestamp(start):%Y-%m-%d}T00:00:00",
                               "endDate": f"{pd.Timestamp(end):%Y-%m-%d}T23:59:59", "format": "csv"})
        data = pd.read_csv(io.StringIO(text))
        if data.empty or "TMP" not in data:
            log(f"{station['STATION NAME']} ({station.km:.1f} km): no data")
            continue
        data["time"] = pd.to_datetime(data.DATE, utc=True)
        data["ta"], data["td"] = _isd_value(data.TMP), _isd_value(data.DEW)
        data = data.dropna(subset=["ta"]).sort_values("time")
        hourly = data.set_index("time")[["ta", "td"]].resample("h").mean()
        coverage = hourly.ta.reindex(hours).notna().mean()
        log(f"{station['STATION NAME']} ({station.km:.1f} km): {coverage:.0%} of the hours")
        if coverage < min_coverage:
            continue
        ta, td = data.ta, data.td
        data["rh"] = np.clip(100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * ta / (243.04 + ta)), 1, 100)
        out = data[["time", "ta", "rh"]].assign(time=data.time.dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"))
        out = out.drop_duplicates("time")
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
        info = {"station": station["STATION NAME"], "isd_id": station.id, "icao": station.ICAO,
                "latitude": float(station.LAT), "longitude": float(station.LON), "distance_km": round(float(station.km), 2),
                "coverage": round(float(coverage), 3), "source": "NOAA NCEI Integrated Surface Database (global-hourly)"}
        Path(out_csv).with_suffix(".json").write_text(json.dumps(info, indent=2))
        log(f"written {out_csv}: {info['station']}, {info['distance_km']} km, {len(out)} reports")
        return info
    raise RuntimeError(f"no station within {max_km} km reports {min_coverage:.0%} of the hours")
