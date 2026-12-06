"""Example 3: a whole city in tiles (each tile run with a halo of surrounding city; tiles can be shared
out over the tasks of a job array through SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT), then joined into
one GeoTIFF per variable. Run with no arguments, or as a job array on a GPU cluster.
"""

import os
from pathlib import Path

from raymrt.device import describe, pick_device
from raymrt.met import read_met
from raymrt.runner import Settings
from raymrt.tiles import mosaic, plan_tiles, run_tiles

# ---------------------------------------------------------------------------- configuration
INPUTS = Path(__file__).parent / "outputs" / "phoenix_inputs"
RASTERS = dict(dsm=INPUTS / "DSM.tif", dem=INPUTS / "DEM.tif", trees=INPUTS / "Trees.tif",
               land_cover=INPUTS / "LandCover.tif")
MET, TIME_LABEL, TIMEZONE = INPUTS / "met.csv", "end", "America/Phoenix"
CORE, HALO = 500.0, 150.0           # m: tile core and the surroundings computed with it
OUT = Path(__file__).parent / "outputs" / "phoenix_city"
SETTINGS = dict(spinup_days=2, output_hours=list(range(24)), wind_model="teb", indices=["utci"],
                precision="float32", device="auto")
# ----------------------------------------------------------------------------

settings = Settings(**{**SETTINGS, "device": pick_device(SETTINGS["device"]), "timezone": TIMEZONE})
print("running on", describe(settings.device))
task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
tiles = plan_tiles(RASTERS["dsm"], None, CORE, HALO)
run_tiles(tiles, RASTERS, read_met(MET, TIMEZONE), settings, OUT, None, TIME_LABEL, task, n_tasks)
if all((OUT / "tiles" / t["name"] / "done.json").exists() for t in tiles):
    mosaic(OUT)
