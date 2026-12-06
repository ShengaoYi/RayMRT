"""Example 2: run RayMRT on the inputs of example 1 (or on your own rasters and met file).

Writes GeoTIFF maps (one band per output hour) of Tmrt, the radiation components, surface temperature,
pedestrian wind and the thermal indices UTCI, PET, SET* and WBGT, plus sunshine and PV maps, to OUT.
On a GPU set DEVICE = "cuda". Run with no arguments.
"""

from pathlib import Path

from raymrt.device import describe, pick_device
from raymrt.met import from_station, prepare_forcing, read_met
from raymrt.rasters import read_domain
from raymrt.runner import Settings, run
from raymrt.solar import grid_convergence, to_lonlat

# ---------------------------------------------------------------------------- configuration
INPUTS = Path(__file__).parent / "outputs" / "phoenix_inputs"
DSM, DEM, TREES, LAND_COVER = (INPUTS / f"{n}.tif" for n in ("DSM", "DEM", "Trees", "LandCover"))
MET = INPUTS / "met.csv"            # time, ta, rh, wind and kdown (or kdir + kdiff); optional ldown, wind_direction
TIME_LABEL = "end"                  # the met time stamps mark the "start", "center" or "end" of each step
TIMEZONE = "America/Phoenix"        # for naive times in MET and for the output band names
STATION = INPUTS / "station.csv"    # city station air temperature (None: the MET air temperature)
OUT = Path(__file__).parent / "outputs" / "phoenix_run"
DEVICE = "auto"                     # "auto": a CUDA GPU when there is one
SETTINGS = dict(
    spinup_days=2,                  # the first day repeated before the run
    output_hours=[6, 9, 12, 15, 18, 21],
    stride=1,                       # pedestrian maps on every cell
    wind_model="teb",               # "teb" (v1.0) or "diagnostic" (wind field around buildings and trees)
    indices=["utci", "pet", "set", "wbgt"],
    precision="float32",
)
# ----------------------------------------------------------------------------

settings = Settings(**{**SETTINGS, "device": pick_device(DEVICE), "timezone": TIMEZONE})
print("running on", describe(settings.device))
domain = read_domain(DSM, DEM, TREES, land_cover=LAND_COVER)
x, y = domain.centre()
lon, lat = to_lonlat(domain.crs, x, y)
met = read_met(MET, TIMEZONE)
if STATION and Path(STATION).exists():
    met = from_station(met, STATION, TIMEZONE)
forcing = prepare_forcing(met, lat, lon, grid_convergence(domain.crs, x, y), TIME_LABEL)
run(domain, forcing, settings, OUT, cache_dir=OUT / "cache")
