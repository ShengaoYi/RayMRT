"""Georeferenced rasters in and out.

``read_domain`` reads the surface rasters onto the grid of the DSM (a window
of it when ``bounds`` is given):

  dsm         surface height with buildings (m above datum), required
  dem         ground height (m); default: the DSM's lowest value everywhere
  trees       tree height above the ground (m), e.g. a canopy height map
  tree_base   crown base above the ground (m), optional (default: from the
              tree height, see build_scene)
  land_cover  integer codes of model.LAND_COVER (or the runner's table)
  albedo      ground / roof albedo (0-1), optional; NaN keeps the land-cover or default value
  buildings   per-building albedo, emissivity and materials of roofs and walls: footprints with
              attributes, or an id raster with building_table (CSV); see raymrt/buildings.py

Rasters on other grids are resampled to the DSM grid (bilinear for heights
and albedo, nearest for land cover). The DSM must be north-up with square
cells; its projected CRS defines x (east) and y (north).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.windows import from_bounds

from .geometry import Scene


@dataclass
class Domain:
    dsm: np.ndarray
    dem: np.ndarray
    transform: Affine
    crs: object
    trees: np.ndarray | None = None
    tree_base: np.ndarray | None = None
    land_cover: np.ndarray | None = None
    albedo: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    @property
    def res(self):
        return float(self.transform.a)

    @property
    def shape(self):
        return self.dsm.shape

    def xy_to_model(self, x, y):
        """Projected coordinates to model coordinates (m from the top-left corner, y down)."""
        return np.asarray(x, float) - self.transform.c, self.transform.f - np.asarray(y, float)

    def centre(self):
        rows, cols = self.shape
        return self.transform * (cols / 2, rows / 2)


def _read(path, window_bounds=None):
    with rasterio.open(path) as raster:
        window = None
        if window_bounds is not None:
            window = from_bounds(*window_bounds, raster.transform).round_offsets().round_lengths()
        data = raster.read(1, window=window, masked=True).astype(float).filled(np.nan)
        transform = raster.window_transform(window) if window is not None else raster.transform
        return data, transform, raster.crs


def _onto(path, transform, crs, shape, resampling):
    """``path`` resampled to the given grid (NaN where it has no data)."""
    with rasterio.open(path) as raster:
        t = raster.transform
        same = raster.crs == crs and t.b == 0 and t.d == 0 and t.a == transform.a and t.e == transform.e
        if same:
            col = (transform.c - raster.transform.c) / transform.a
            row = (transform.f - raster.transform.f) / transform.e
            if abs(col - round(col)) < 1e-6 and abs(row - round(row)) < 1e-6:       # same grid: a plain window
                window = rasterio.windows.Window(round(col), round(row), shape[1], shape[0])
                # Avoid GDAL virtual rasters for in-bounds reads, especially on Macs
                # with separate GDAL builds bundled by rasterio and vector readers.
                outside = (window.col_off < 0 or window.row_off < 0 or
                           window.col_off + window.width > raster.width or
                           window.row_off + window.height > raster.height)
                data = raster.read(1, window=window, masked=True, boundless=outside).astype(float)
                return data.filled(np.nan)
        out = np.full(shape, np.nan)
        source = raster.read(1, masked=True).astype(float).filled(np.nan)
        reproject(source, out, src_transform=raster.transform, src_crs=raster.crs, src_nodata=np.nan,
                  dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=resampling)
        return out


def read_domain(dsm, dem=None, trees=None, tree_base=None, land_cover=None, albedo=None, bounds=None,
                buildings=None, building_table=None, wall_material=None, wall_albedo=None):
    """Domain on the DSM grid. ``bounds``: (left, bottom, right, top) in the
    DSM's CRS to cut a window. ``buildings`` (and ``building_table``):
    per-building albedo, emissivity and materials, see raymrt/buildings.py.
    ``wall_material``, ``wall_albedo``: BMAT wall material codes and wall
    albedos on building cells (SOLWEIG-GPU inputs), see
    raymrt/bmat.py; resampled nearest."""
    height, transform, crs = _read(dsm, bounds)
    if crs is None or crs.is_geographic:
        raise ValueError("the DSM needs a projected CRS (metres)")
    if transform.b != 0 or transform.d != 0 or abs(transform.a + transform.e) > 1e-9 * abs(transform.a):
        raise ValueError("the DSM must be north-up with square cells")
    shape = height.shape
    onto = lambda path, how: None if path is None else _onto(path, transform, crs, shape, how)
    ground = onto(dem, Resampling.bilinear)
    if ground is None:
        ground = np.full(shape, np.nanmin(height))
    if np.isnan(ground).all():
        raise ValueError("the DEM has no data in the domain")
    ground = np.where(np.isnan(ground), np.nanmin(ground), ground)
    height = np.where(np.isnan(height), ground, height)
    cover = onto(land_cover, Resampling.nearest)
    cover = None if cover is None else np.where(np.isnan(cover), -1, cover).astype(np.int64)
    tree = onto(trees, Resampling.bilinear)
    tree = None if tree is None else np.nan_to_num(tree, nan=0.0)
    base = onto(tree_base, Resampling.bilinear)
    domain = Domain(height, ground, transform, crs, tree, base, cover, onto(albedo, Resampling.bilinear))
    if buildings is not None:
        from .buildings import read_buildings
        ids, table = read_buildings(buildings, building_table, transform, crs, shape,
                                    lambda path: onto(path, Resampling.nearest))
        domain.extra["building_ids"], domain.extra["building_table"] = ids, table
    for name, path in (("wall_material", wall_material), ("wall_albedo", wall_albedo)):
        if path is not None:
            domain.extra[name] = onto(path, Resampling.nearest)
    return domain


def build_scene(domain, building_threshold=2.0, min_tree_height=2.5, trunk_fraction=0.25, min_crown_base=2.0,
                leaf_area_density=1.0, extinction_coefficient=0.5, border="edge", slanted_walls=False,
                device="cpu", dtype=None):
    """Scene of the domain: buildings where DSM - DEM >= ``building_threshold``;
    tree crowns where the tree height >= ``min_tree_height`` (not on
    buildings), from the crown base (the tree_base raster, or
    max(trunk_fraction * height, min_crown_base), at most 0.5 m below the
    top) to the top. Heights are taken from the lowest ground point (the
    datum, returned with the scene)."""
    import torch
    dtype = torch.float64 if dtype is None else dtype
    datum = float(np.nanmin(domain.dem))
    ground = domain.dem - datum
    building = (domain.dsm - domain.dem) >= building_threshold
    height = np.where(building, domain.dsm - datum, ground)
    kwargs = {}
    if domain.trees is not None:
        tree = domain.trees
        crown = (tree >= min_tree_height) & ~building
        if crown.any():
            base = (domain.tree_base if domain.tree_base is not None
                    else np.maximum(trunk_fraction * tree, min_crown_base))
            base = np.minimum(np.nan_to_num(base, nan=min_crown_base), tree - 0.5)
            kwargs = {"canopy_top": np.where(crown, ground + tree, 0.0),
                      "canopy_base": np.where(crown, ground + base, 0.0),
                      "leaf_area_density": leaf_area_density, "extinction_coefficient": extinction_coefficient}
    scene = Scene(height, res=domain.res, building=building, border=border, slanted_walls=slanted_walls,
                  device=device, dtype=dtype, **kwargs)
    return scene, datum


def scene_key(scene, *settings):
    """Short hash of the scene geometry and ``settings`` (for cache file names)."""
    digest = hashlib.sha1()
    for name in ("height", "canopy_top_np", "canopy_base_np", "building_np"):
        value = getattr(scene, name, None)
        if value is not None:
            digest.update(np.ascontiguousarray(value.cpu().numpy() if hasattr(value, "cpu") else value).tobytes())
    digest.update(repr(settings).encode())
    return digest.hexdigest()[:12]


def write_raster(path, data, domain, descriptions=None, nodata=np.nan):
    """Write ``data`` (rows, cols) or (bands, rows, cols) as a float32
    GeoTIFF on the domain grid, with band descriptions."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 2:
        data = data[None]
    profile = {"driver": "GTiff", "height": data.shape[1], "width": data.shape[2], "count": data.shape[0],
               "dtype": "float32", "crs": domain.crs, "transform": domain.transform, "nodata": nodata,
               "compress": "deflate", "predictor": 3, "tiled": True, "blockxsize": 256, "blockysize": 256}
    if data.shape[1] < 256 or data.shape[2] < 256:
        profile.update(tiled=False)
        profile.pop("blockxsize"), profile.pop("blockysize")
    with rasterio.open(path, "w", **profile) as out:
        out.write(data)
        for band, text in enumerate(descriptions or [], start=1):
            out.set_band_description(band, str(text))
