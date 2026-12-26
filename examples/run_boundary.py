"""Run the PyPI version of RayMRT over a polygon. See --help and the repository README."""
import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("boundary", type=Path, help="Polygon GeoJSON, GeoPackage or shapefile with a CRS")
    p.add_argument("--date", type=date.fromisoformat, required=True, help="First local calendar day YYYY-MM-DD")
    p.add_argument("--days", type=int, default=1)
    p.add_argument("--timezone", help="IANA zone, e.g. America/Phoenix. Auto from Open-Meteo, otherwise required")
    p.add_argument("--out", type=Path)
    p.add_argument("--buildings", choices=["overture", "gba", "overture+gba"], default="overture")
    p.add_argument("--height-fill", type=float, help="Fallback building height in metres")
    p.add_argument("--terrain", choices=["auto", "usgs", "copernicus", "gem15"], default="auto")
    p.add_argument("--canopy", default="meta", help="meta, none or a canopy-height GeoTIFF in metres")
    p.add_argument("--min-tree-height", type=float, default=2.)
    p.add_argument("--weather", default="open-meteo", help="open-meteo, era5-land or an hourly CSV")
    p.add_argument("--time-label", choices=["start", "center", "end"], default="center", help="CSV timestamps")
    p.add_argument("--ee-project", help="Earth Engine project ID for GBA, GEM-15 or ERA5-Land")
    p.add_argument("--resolution", type=float, default=1.)
    p.add_argument("--margin", type=float, default=150.)
    p.add_argument("--spinup-days", type=int, default=2)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--threads", type=int, help="CPU thread count")
    p.add_argument("--numba", action="store_true", help="Use accelerated CPU profile from RayMRT 1.1.0")
    p.add_argument("--comfort", action="store_true", help="Also compute UTCI, PET, SET* and WBGT")
    p.add_argument("--dry-run", action="store_true", help="Check boundary and grid size without downloading data")
    a = p.parse_args(argv)
    if a.days < 1 or a.spinup_days < 0 or a.resolution <= 0 or a.margin < 0 or a.min_tree_height < 0:
        p.error("Check days, spin-up, resolution, margin and minimum tree height")
    if a.height_fill is not None and a.height_fill <= 0:
        p.error("--height-fill must be positive")
    if a.threads is not None and a.threads < 1:
        p.error("--threads must be positive")
    if a.numba and (a.device == "cuda" or os.getenv("RAYMRT_LIB")):
        p.error("Use --numba in a CPU shell without RAYMRT_LIB")
    if a.numba:
        a.device = "cpu"
    if a.weather != "open-meteo" and not a.timezone:
        p.error("--timezone is required with ERA5-Land or a CSV")
    if (a.buildings != "overture" or a.terrain == "gem15" or a.weather == "era5-land") and not a.ee_project:
        p.error("This source requires --ee-project")
    if a.timezone:
        ZoneInfo(a.timezone)
    for name in [a.boundary, *([] if a.canopy in ("meta", "none") else [a.canopy]),
                 *([] if a.weather in ("open-meteo", "era5-land") else [a.weather])]:
        if not Path(name).is_file():
            p.error(f"File not found: {name}")
    a.out = a.out or Path(f"raymrt-{a.boundary.stem}-{a.date}")
    return a


def weather(a, site, folder):
    import pandas as pd
    from raymrt.met import read_met
    from raymrt import public_data

    last = a.date + timedelta(days=a.days - 1)
    dest = folder / "met.csv"
    if a.weather == "era5-land":
        public_data.era5_land(site, str(a.date), str(last), dest, a.ee_project)
        return read_met(dest, a.timezone), "end"
    if a.weather != "open-meteo":
        return read_met(a.weather, a.timezone), a.time_label

    import requests
    lat, lon = site.centre
    fields = dict(temperature_2m="ta", relative_humidity_2m="rh", wind_speed_10m="wind",
                  wind_direction_10m="wind_direction", shortwave_radiation="kdown")
    response = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": lat, "longitude": lon, "start_date": str(a.date - timedelta(days=1)),
        "end_date": str(last + timedelta(days=1)), "hourly": ",".join(fields),
        "wind_speed_unit": "ms", "timezone": a.timezone or "auto", "timeformat": "unixtime",
    }, timeout=90)
    response.raise_for_status()
    data = response.json()
    a.timezone = a.timezone or data["timezone"]
    frame = pd.DataFrame(data["hourly"]).rename(columns=fields)
    frame["time"] = pd.to_datetime(frame.time, unit="s", utc=True)
    # Shortwave is already the mean over the preceding hour.
    for col in ("ta", "rh", "wind"):
        frame[col] = frame[col].rolling(2).mean()
    frame.iloc[1:].to_csv(dest, index=False)
    return read_met(dest, a.timezone), "end"


def inputs(a, site, folder):
    from raymrt import public_data
    import numpy as np
    import rasterio
    from rasterio.warp import reproject, Resampling

    def canopy(site, grid, res, cache):
        values = np.zeros((grid["height"], grid["width"]), dtype="float32")
        if a.canopy == "none":
            return values
        with rasterio.open(a.canopy) as src:
            if not src.crs:
                raise ValueError("Canopy raster needs a CRS")
            reproject(rasterio.band(src, 1), values, dst_crs=grid["crs"], dst_transform=grid["transform"],
                      dst_nodata=np.nan, resampling=Resampling.nearest)
        if not np.isfinite(values).any():
            raise ValueError("Canopy raster does not cover the grid")
        if not np.isfinite(values).all():
            print("Warning: missing canopy heights will be treated as zero")
        return values

    # v1.1.0 calls meta_canopy directly. Override only for this single-process CLI.
    from functools import partial
    import inspect
    from overturemaps import core
    reader = core.record_batch_reader
    original = public_data.meta_canopy
    try:
        if "stac" in inspect.signature(reader).parameters:
            # Restrict remote Parquet reads to overlapping files on recent Overture clients.
            core.record_batch_reader = partial(reader, stac=True)
        if a.canopy != "meta":
            public_data.meta_canopy = canopy
        files = public_data.static_rasters(site, folder, res=a.resolution, buildings=a.buildings,
                                           terrain_source=a.terrain, ee_project=a.ee_project,
                                           building_height_default=a.height_fill, min_tree_height=a.min_tree_height)
    finally:
        public_data.meta_canopy = original
        core.record_batch_reader = reader
    manifest = folder / "manifest.json"
    info = json.loads(manifest.read_text())
    if a.canopy != "meta":
        info["sources"]["canopy_height"] = a.canopy
    info["sources"]["weather"] = a.weather
    info["run"] = {k: v for k, v in vars(a).items() if k != "ee_project"}
    manifest.write_text(json.dumps(info, default=str, indent=2))
    return files


def clip_tmrt(src, mask, dest):
    import numpy as np
    import rasterio
    from rasterio.windows import get_data_window
    with rasterio.open(src) as ds, rasterio.open(mask) as boundary:
        inside = boundary.read(1)
        if not inside.any():
            raise ValueError("No pixel centres inside polygon")
        window = get_data_window(inside, nodata=0)
        outside = boundary.read(1, window=window) == 0
        profile = ds.profile.copy()
        profile.update(width=int(window.width), height=int(window.height),
                       transform=ds.window_transform(window), nodata=np.nan)
        with rasterio.open(dest, "w", **profile) as target:
            for band in ds.indexes:
                array = ds.read(band, window=window, masked=True).filled(np.nan)
                array[outside] = np.nan
                target.write(array, band)
            target.descriptions = ds.descriptions


def main(argv=None):
    a = arguments(argv)
    if a.threads:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[var] = str(a.threads)
    if a.numba:
        os.environ["RAYMRT_CPU_TRACE"] = "numba"
        os.environ["RAYMRT_OPT"] = "columns,index,repeat,boundary,static,light,wind,lookup,dry,set_loop,solar_store,exchange_inputs"

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from raymrt import public_data
    from raymrt.device import pick_device, describe
    site = public_data.area(boundary=a.boundary, margin=a.margin)
    if site.polygon.geom_type not in ("Polygon", "MultiPolygon") or not site.polygon.is_valid:
        raise ValueError("Provide a valid polygon or multipolygon")
    l, b, r, t = site.bounds_utm(a.resolution)
    print(f"EPSG:{site.epsg}, {round((r-l)/a.resolution)} x {round((t-b)/a.resolution)} cells including margin")
    if a.dry_run:
        return
    a.device = pick_device(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
        torch.set_num_interop_threads(1)
    if a.numba:
        import numba  # fail before downloads if the extra is missing
    if a.device == "cpu" and os.getenv("RAYMRT_LIB"):
        raise ValueError("Unset RAYMRT_LIB before using the CPU profile")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(describe(a.device))
    from raymrt.met import prepare_forcing
    from raymrt.rasters import read_domain
    from raymrt.runner import Settings, run
    from raymrt.solar import grid_convergence, to_lonlat
    import numpy as np
    import pandas as pd

    a.out.mkdir(parents=True, exist_ok=False)
    folder = a.out / "inputs"
    folder.mkdir()
    met, label = weather(a, site, folder)
    crs, x, y = f"EPSG:{site.epsg}", (l+r)/2, (b+t)/2
    lon, lat = to_lonlat(crs, x, y)
    forcing = prepare_forcing(met, lat, lon, grid_convergence(crs, x, y), label)
    days = forcing.time_center.dt.tz_convert(a.timezone).dt.date
    stop = a.date + timedelta(days=a.days)
    forcing = forcing[(days >= a.date) & (days < stop)].reset_index(drop=True)
    hours = (pd.Timestamp(stop, tz=a.timezone) - pd.Timestamp(a.date, tz=a.timezone)).total_seconds()/3600
    if len(forcing) != hours or not (forcing.dt == 3600).all():
        raise ValueError("Provide complete hourly weather for the requested local dates")
    if not np.isfinite(forcing[["ta", "rh", "wind", "direct_normal", "diffuse", "sky_longwave"]]).all().all():
        raise ValueError("Missing weather values for the requested dates")
    files = inputs(a, site, folder)
    domain = read_domain(files["DSM"], files["DEM"], files["Trees"], land_cover=files["LandCover"])
    settings = Settings(device=a.device, timezone=a.timezone, precision="float32", spinup_days=a.spinup_days,
                        indices=["utci", "pet", "set", "wbgt"] if a.comfort else [], solar_maps=False)
    run(domain, forcing, settings, a.out / "maps")
    result = a.out / "tmrt_boundary.tif"
    clip_tmrt(a.out / "maps/tmrt.tif", files["Inside"], result)
    print(f"Saved {result} ({len(forcing)} hours in {a.timezone})")


if __name__ == "__main__":
    main()
