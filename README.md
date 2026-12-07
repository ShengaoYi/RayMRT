# RayMRT

GPU ray tracing of urban radiation, surface energy balance and mean radiant temperature (Tmrt) on
height rasters.

RayMRT takes the same inputs as raster models such as SOLWEIG (a DSM, a DEM, a tree-height raster and an
hourly met series) and computes, at 1 m and for whole cities:

- **radiation by ray tracing**: direct and diffuse shortwave and longwave between every ground, roof and
  wall element and the sky, with all reflections; tree crowns as a turbid medium (Beer–Lambert);
- **surface temperatures**: one-dimensional heat conduction in every ground, roof and wall element, with
  convection and, for grass, evapotranspiration, so that albedo and materials change surface temperatures;
- **the pedestrian**: Tmrt from the six-direction fluxes at 1.1 m, and the thermal indices UTCI, PET,
  SET* and WBGT;
- **optional**: a diagnostic (mass-consistent) wind field around buildings and trees, sunshine hours and
  PV yield of roofs and facades, per-building materials and albedo;
- **inputs for any place from public data** (`raymrt.public_data`): buildings and roads (Overture Maps,
  optionally GlobalBuildingAtlas heights), terrain (USGS 3DEP / Copernicus, optionally Google GEM-15),
  land cover (ESA WorldCover), tree height (Meta 1 m), forcing (ERA5-Land) and a city station's air
  temperature (NOAA ISD).

It runs on CPUs and CUDA GPUs (PyTorch). Large areas are split into tiles with a halo and joined again.

## Install

```
pip install torch            # the build for your CUDA version, or the CPU build
pip install -e ".[public]"   # from a clone of this repository; [public] adds the public-data inputs
```

## Use

The `examples/` folder has three scripts, each with a configuration block at the top:

1. `01_public_inputs.py`: rasters, forcing and a city station for any point or boundary file;
2. `02_run_area.py`: a run on an area: Tmrt, radiation, surface temperature and thermal-index maps;
3. `03_city_tiles.py`: a city in tiles, as a job array on a GPU cluster.

In code:

```python
from raymrt.met import prepare_forcing, read_met
from raymrt.rasters import read_domain
from raymrt.runner import Settings, run

domain = read_domain("DSM.tif", "DEM.tif", "Trees.tif", land_cover="LandCover.tif")
forcing = prepare_forcing(read_met("met.csv"), latitude, longitude, time_label="end")
run(domain, forcing, Settings(device="cuda"), "outputs/")
```

## Versions

- **1.0.0**: the version evaluated in the RayMRT paper (TEB canyon wind; radiation, surface energy balance,
  Tmrt).
- **1.1 (development)**: adds the diagnostic wind field, thermal indices, sunshine and PV maps,
  sun-angle-dependent albedo, per-building properties and the public-data inputs; all optional, with the
  1.0 behaviour by default except the thermal-index and solar maps that are now also written.

## Tests

`pytest` (about five minutes on a CPU). Tests that need data not distributed here are skipped.

## Citation and licence

RayMRT is free software under the GNU General Public License, version 3 or (at your option) any later
version (`LICENSE`). The paper describing RayMRT is in preparation; please cite it once available.
Third-party code and the licences of the public data are listed in `NOTICE.md`.
