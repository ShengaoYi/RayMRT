"""Large areas: run tile by tile and put the pieces together.

The area (the DSM, or ``bounds`` of it) is cut into square cores of
``core`` metres. Each core is run with a ``halo`` of surrounding city, so
that shadows, views and reflections from outside the core are there; only
the core's pedestrian maps are computed and kept. The halo is cut where the
input rasters end (there the scene continues the edge cells, border="edge").

Each tile gets its own sun position (its centre), wind (the diagnostic wind
field of the tile with its halo, or its TEB canyon wind) and caches. Tiles are
independent, so a job array can share them out (``task``, ``n_tasks``);
``mosaic`` then joins the tiles into one raster per variable.

How wide the halo must be: a shadow reaches height / tan(sun altitude)
(10 m at 45 deg, 57 m at 10 deg for a 10 m building), and a reflection or a
warm wall matters out to a few street widths. The check in design_CN.md
compares cores against a run of the whole area.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge

from .met import prepare_forcing
from .rasters import read_domain, write_raster
from .runner import run
from .solar import grid_convergence, to_lonlat



def plan_tiles(dsm, bounds=None, core=500.0, halo=150.0):
    """List of tiles: name, core bounds and padded bounds (left, bottom,
    right, top), on the DSM grid."""
    with rasterio.open(dsm) as raster:
        full = raster.bounds
        res = raster.transform.a
    left, bottom, right, top = bounds if bounds is not None else (full.left, full.bottom, full.right, full.top)
    snap = lambda v, origin: origin + round((v - origin) / res) * res
    left, right = snap(max(left, full.left), full.left), snap(min(right, full.right), full.left)
    top, bottom = snap(min(top, full.top), full.top), snap(max(bottom, full.bottom), full.top)
    step = round(core / res) * res
    tiles = []
    for i, y1 in enumerate(np.arange(top, bottom, -step)):
        for j, x0 in enumerate(np.arange(left, right, step)):
            x1, y0 = min(x0 + step, right), max(y1 - step, bottom)
            padded = (max(x0 - halo, full.left), max(y0 - halo, full.bottom),
                      min(x1 + halo, full.right), min(y1 + halo, full.top))
            tiles.append({"name": f"tile_r{i:03d}_c{j:03d}", "core": (x0, y0, x1, y1), "padded": padded})
    return tiles


def run_tile(tile, rasters, met, settings, out_dir, cache_dir=None, time_label="center", log=print):
    """Run one tile and write its core maps to ``out_dir / tiles / name``.
    ``rasters``: dict of read_domain arguments (dsm, dem, trees, ...);
    ``met``: met.read_met table."""
    folder = Path(out_dir) / "tiles" / tile["name"]
    if (folder / "done.json").exists():
        log(f"{tile['name']}: done before, skipped")
        return
    started = time.time()
    domain = read_domain(**rasters, bounds=tile["padded"])
    x0, y0, x1, y1 = tile["core"]
    c0 = round((x0 - domain.transform.c) / domain.res)
    r0 = round((domain.transform.f - y1) / domain.res)
    c1, r1 = c0 + round((x1 - x0) / domain.res), r0 + round((y1 - y0) / domain.res)
    x, y = domain.centre()
    lon, lat = to_lonlat(domain.crs, x, y)
    forcing = prepare_forcing(met, lat, lon, grid_convergence(domain.crs, x, y), time_label)
    result = run(domain, forcing, settings, None, cache_dir=cache_dir, window=(r0, r1, c0, c1),
                 log=lambda text: log(f"{tile['name']}: {text}"))
    core = domain.__class__(domain.dsm[r0:r1, c0:c1], domain.dem[r0:r1, c0:c1],
                            domain.transform * domain.transform.translation(c0, r0), domain.crs)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in result["maps"].items():
        write_raster(folder / f"{name}.tif", data[:, r0:r1, c0:c1], core, result["times"])
    write_raster(folder / "svf.tif", result["svf"][r0:r1, c0:c1], core, ["sky view factor at pedestrian height"])
    if result.get("solar") is not None:
        for name, data in result["solar"][0].items():
            write_raster(folder / f"{name}.tif", data[r0:r1, c0:c1], core, [name])
    with open(folder / "done.json", "w") as handle:
        json.dump({"seconds": time.time() - started, "core": tile["core"], "padded": tile["padded"],
                   "elements": int(result["scene"].n_elements), "times": result["times"]}, handle, indent=1)
    log(f"{tile['name']}: written, {time.time() - started:.0f} s")


def run_tiles(tiles, rasters, met, settings, out_dir, cache_dir=None, time_label="center", task=0, n_tasks=1,
              log=print):
    """Run the tiles of this task (every n_tasks-th, starting at ``task``)."""
    mine = tiles[task::n_tasks]
    log(f"task {task} of {n_tasks}: {len(mine)} of {len(tiles)} tiles")
    for tile in mine:
        run_tile(tile, rasters, met, settings, out_dir, cache_dir, time_label, log)


def mosaic(out_dir, names=None, log=print):
    """Join the tiles' core maps into ``out_dir / <name>.tif`` (``names``:
    default every map of the first finished tile); returns the number of tiles."""
    out_dir = Path(out_dir)
    folders = sorted(p for p in (out_dir / "tiles").glob("tile_*") if (p / "done.json").exists())
    if not folders:
        raise FileNotFoundError(f"no finished tiles in {out_dir / 'tiles'}")
    names = names or sorted(p.stem for p in folders[0].glob("*.tif"))
    for name in names:
        sources = [rasterio.open(folder / f"{name}.tif") for folder in folders]
        try:
            data, transform = merge(sources, nodata=np.nan)
            descriptions = sources[0].descriptions
            profile = sources[0].profile
        finally:
            for source in sources:
                source.close()
        profile.update(height=data.shape[1], width=data.shape[2], transform=transform, compress="deflate",
                       predictor=3, tiled=True, blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        with rasterio.open(out_dir / f"{name}.tif", "w", **profile) as out:
            out.write(data)
            for band, text in enumerate(descriptions, start=1):
                out.set_band_description(band, text or "")
        log(f"{name}.tif: {data.shape[2]} x {data.shape[1]} cells from {len(folders)} tiles")
    seconds = [json.load(open(f / "done.json"))["seconds"] for f in folders]
    pd.DataFrame({"tile": [f.name for f in folders], "seconds": seconds}).to_csv(out_dir / "tile_times.csv",
                                                                                   index=False)
    return len(folders)
