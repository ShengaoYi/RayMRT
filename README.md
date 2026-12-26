# RayMRT

[Install from PyPI](https://pypi.org/project/raymrt/) · [Boundary quickstart](#from-a-boundary-to-a-map) · [Paper on arXiv](https://arxiv.org/abs/2612.39453) · [v1.1.1 on Zenodo](https://doi.org/10.5281/zenodo.25669535) · [Examples](https://github.com/ShengaoYi/RayMRT/tree/v1.1.1/examples/) · [Performance](#performance) · [Citation](#citation-and-licence)

RayMRT maps pedestrian mean radiant temperature (Tmrt) from building, terrain and
tree-height rasters and hourly weather data. It runs on CPUs and CUDA GPUs using
PyTorch. For city-scale mapping, neighboring tiles overlap so buildings and trees
outside a tile can shade its edges.

On a **1 km² Phoenix grid at 1 m resolution**, RayMRT produced 24 hourly Tmrt maps
in **20 s on a B200 MIG slice** or **142 s on 16 CPU threads** with the
[accelerated settings](#accelerated-execution) and no thermal spin-up.

## What RayMRT computes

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

## Install

Python 3.10 or newer is required. Install or upgrade the package, then run the
bundled Phoenix example. No separate script, boundary download or Earth Engine
account is needed. The demo fetches public data over the internet.

```sh
python -m pip install --upgrade raymrt
raymrt --version
raymrt demo
```

If your shell cannot find `raymrt`, use `python -m raymrt demo` with the same
Python interpreter you used for installation. For an offline check, run
`raymrt demo --dry-run`.

For NVIDIA GPUs, choose a [CUDA-enabled build of PyTorch](https://pytorch.org/get-started/locally/)
for your system. Check the environment with
`python -c "import raymrt, torch; print(raymrt.__version__, torch.cuda.is_available())"`.
The second value can be False on CPU machines, including Macs.

## From a boundary to a map

The demo runs 18 August 2020 on two CPU threads with Numba and a 10 m margin.
Open **`raymrt-demo/tmrt_boundary.tif`** in QGIS. Each band gives pedestrian Tmrt in °C
for one local hour, with the midpoint in its band description. The example
uses a small margin to keep the download and computation manageable. For a
study, check sensitivity to the margin and the input data before interpreting results.

For your own area, provide a polygon GeoJSON, GeoPackage or shapefile with a
coordinate system. Features are combined. Use a new output directory for each run.

```sh
raymrt run district.gpkg --date 2024-07-15 --dry-run
raymrt run district.gpkg --date 2024-07-15 --days 2 --out district-run
```

The dry run reports the UTM grid size without downloading anything. The second
command downloads data, builds a 1 m grid, repeats the first day twice for
thermal spin-up, runs the model, then masks and crops Tmrt to the boundary.
The default 150 m margin lets nearby trees and buildings cast shadows. The
entire bounding rectangle and margin must fit in memory. Start with a block
and use [tiling](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/examples/03_city_tiles.py) for large areas.

- **Outputs**. `inputs/manifest.json` records sources, height estimates and run
  settings. Inspect `inputs/DSM.tif`, `DEM.tif`, `Trees.tif`, `LandCover.tif` and
  `Inside.tif` for coverage. The original maps in `maps/` include the margin.
- **Compute**. The default selects CUDA when available, otherwise CPU. Use
  `--device cpu --numba --threads 8` for Numba, or `--device cuda` for CUDA
  PyTorch. The [optional native CUDA kernels](#accelerated-execution) require
  a separate build. Use `--comfort` for UTCI, PET, SET* and WBGT.
- **Timing**. All weather sources use the local calendar date. RayMRT looks up
  the zone offline at the polygon centroid and displays it before downloading.
  For areas crossing a time-zone boundary, check `--dry-run` and optionally
  override the zone with `--timezone Europe/Paris`. Change the grid with `--resolution 2`, the margin with
  `--margin 200` or spin-up with `--spinup-days 0`. See `raymrt run --help`.

### Choose input sources

| Input | Command option | Source or interpretation |
|---|---|---|
| Buildings | `--buildings overture` (default) | Overture Maps footprints and height, then 3 m per reported floor |
| Buildings | `--buildings gba` | GlobalBuildingAtlas footprints and heights via Earth Engine |
| Buildings | `--buildings overture+gba` | Keep Overture footprints and use overlapping GBA buildings to fill unresolved heights |
| Missing building heights | `--height-fill 6` | Set a final fallback in metres. Otherwise use the local median, or 6 m when no height is known |
| Tree canopy | `--canopy meta` (default) | Meta/WRI 1 m canopy height. Heights below `--min-tree-height 2` and trees on buildings are excluded |
| Tree canopy | `--canopy trees.tif` or `--canopy none` | Local canopy height above ground in metres, first band with CRS, or a treeless scenario. Missing pixels count as zero |
| Terrain | `--terrain auto`, `usgs`, `copernicus`, `gem15` | Auto tries USGS 3DEP in its US search region and falls back to Copernicus GLO-30. Google GEM-15 DTM requires Earth Engine |
| Land cover and roads | Automatic | ESA WorldCover 2021 and Overture Maps roads |
| Weather | `--weather open-meteo` (default) | [Open-Meteo Historical Weather](https://open-meteo.com/en/docs/historical-weather-api) at the polygon centroid. Use a historical date with complete data |
| Weather | `--weather era5-land` | ERA5-Land via Earth Engine |
| Weather | `--weather met.csv --time-label center` | Your hourly data. Labels can be `start`, `center` or `end` |

For CSV input, include complete hours with `time,ta,rh,wind,kdown` (timestamp,
°C, %, m/s, W/m²). Naive timestamps use the detected zone. UTC timestamps with explicit offsets avoid ambiguous local
times. The default weather route uses preceding-hour solar radiation and
averages consecutive temperature, humidity and wind-speed samples. RayMRT
estimates downward longwave radiation when unavailable. These defaults differ
from the paper's meteorological forcing. The [station example](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/examples/01_public_inputs.py)
also retrieves NOAA ISD observations.

For Earth Engine sources, first run `python -m pip install "raymrt[public]"`, then authenticate with
`python -c "import ee; ee.Authenticate()"` and pass your enabled project ID:

```sh
raymrt run district.geojson --date 2024-07-15 --ee-project YOUR_PROJECT --buildings overture+gba --terrain gem15 --weather era5-land --canopy trees.tif --out paris
```

Public downloads send location information to the selected providers. The
default weather request sends the centroid and dates to [Open-Meteo](https://open-meteo.com/).
Credit the providers and check their [terms](https://open-meteo.com/en/terms) and
[data licences](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/NOTICE.md). The free Open-Meteo API and GBA are for non-commercial use.
A 1 m grid does not imply that all input data have 1 m resolution or describe
the requested year. Verify local heights, coverage and time zones.

## Use your own rasters

For a fully local run, see [02_run_area.py](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/examples/02_run_area.py). Set the
input paths and timezone, and set `STATION = None` to keep your own air temperature.
The DSM should contain ground elevation plus building height. Supply tree height
above ground separately. The following example uses a projected grid in metres.

```python
from raymrt.device import pick_device
from raymrt.met import prepare_forcing, read_met
from raymrt.rasters import read_domain
from raymrt.runner import Settings, run
from raymrt.solar import grid_convergence, to_lonlat

zone = "America/Phoenix"
domain = read_domain("DSM.tif", "DEM.tif", "Trees.tif", land_cover="LandCover.tif")
x, y = domain.centre()
lon, lat = to_lonlat(domain.crs, x, y)
forcing = prepare_forcing(read_met("met.csv", zone), lat, lon,
                          grid_convergence(domain.crs, x, y), time_label="end")
run(domain, forcing, Settings(device=pick_device("auto"), timezone=zone), "outputs/")
```

## Performance

These timings use the 1.1.0 model and prepared inputs. They exclude public downloads.

Median end-to-end time in seconds for three separate processes per configuration.
Times include startup, input, geometry preparation, simulation and output.
Input staging and preliminary kernel compilation were excluded. Each run built
geometry from scratch. Ratios divide the comparison GPU time by the RayMRT GPU
time using unrounded medians.

| Phoenix workload | RayMRT GPU | CPU 16 threads | CPU 64 threads | Comparison GPU | Time ratio |
|---|---:|---:|---:|---:|---:|
| 1 km² · 24 h · Tmrt raster only | 20.02 | 141.91 | 130.85 | SOLWEIG-GPU · 199.15 | 9.95× |
| 1 km² · 24 h · multiple outputs | 27.33 | 159.28 | 145.46 | SOLWEIG-GPU · 201.72 | 7.38× |
| Garfield · 0.60 km² · 72 h | 24.10 | 90.60 | 87.92 | SOLWEIG-LEB · 1,045.35 | 43.37× |

- **1 km²**. Both models ran 24 hourly steps without spin-up. Limiting raster
  writes to Tmrt retained the other calculations. SOLWEIG-GPU still computed
  UTCI with its wall-temperature scheme disabled. RayMRT used transient heat
  conduction with thermal comfort indices disabled.
- **Garfield**. RayMRT advanced surface temperatures for 72 h and evaluated
  pedestrian radiation for the final 24 h. SOLWEIG-LEB used LAD-based canopy
  attenuation with leaf energy balance disabled and wrote all 72 hours.
  Its runtime includes approximately 395 s of preprocessing. The ratios compare
  workflows with different amounts of work and cannot isolate solver speed.
- **Hardware**. GPU runs shared the same hardware configuration, a single
  NVIDIA B200 MIG 2g.45gb slice. CPU runs used dual-socket AMD EPYC 9374F
  nodes, shared at 16 threads and dedicated at 64. Node allocation also
  affects the comparison. Peak CPU process memory stayed below 8.7 GiB.
- **Numerical agreement**. Across 4, 8, 16, 32 and 64 threads, maximum absolute
  Tmrt differences from the four-thread run were below 0.00003 K. CPU and
  GPU valid-cell masks matched. Maximum absolute CPU–GPU differences were
  0.0021 K on the 1 km² tile and 0.0118 K in Garfield.

## Versions

- **1.1.1** includes `raymrt run` and `raymrt demo`, a bundled example polygon,
  public-data readers and Numba in the base install. The physical solvers are
  unchanged from [1.1.0](https://doi.org/10.5281/zenodo.25669150).

- **1.1.0** packages the CPU and CUDA optimizations from development revision
  `3fcd60d2f7c64140e18a3132ce4d4d1ee92822c1` used for the revised paper timings.
  The version identifier and documentation differ from the development tree.
  The diagnostic wind field, thermal indices, solar maps, building properties and
  public-data tools are also included.
- **1.0.0** is the earlier archived implementation. It predates these optimizations.

## Accelerated execution

The default installation keeps the PyTorch path. Choose one profile in a fresh
shell **before importing RayMRT**. These examples use the installed PyPI package.
They select the kernels used for the timing experiments. The example scripts
have their own model settings and do not reproduce the paper workloads by default.

### CPU with Numba

```sh
python -m pip install --upgrade raymrt
unset RAYMRT_LIB
export RAYMRT_CPU_TRACE=numba
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 NUMBA_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export RAYMRT_OPT=columns,index,repeat,boundary,static,light,wind,lookup,dry,set_loop,solar_store,exchange_inputs
```

Choose thread counts within the available CPU allocation. For the CPU timings
we set PyTorch intra-op threads to the same count and inter-op threads to one
before running the model. The first call can include Numba compilation.
Set `NUMBA_CACHE_DIR` to a writable directory if the package location is read-only.

### CUDA on Linux

Use a CUDA-enabled PyTorch installation and a CUDA toolkit supporting the
target GPU. Compile on the target machine and
load only a library built from trusted source. The wheel includes the CUDA
source, not a platform-specific binary.

```sh
unset RAYMRT_CPU_TRACE
src=$(python -c 'from pathlib import Path; import raymrt; print(Path(raymrt.__file__).with_name("march.cu"))')
mkdir -p build
nvcc -std=c++17 -O3 --fmad=false --prec-div=true --ftz=false -arch=native -Xcompiler -fPIC -shared "$src" -o build/march.so
export RAYMRT_LIB="$PWD/build/march.so"
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RAYMRT_OPT=cuda_columns,index,repeat,static,cuda_light,pack,graph,cuda_static,coeff,surface,sensors,tm_gpu,small_ids,grid_rays,bounded,exchange_graph,pair,crown_bits,lw_tail,edge_columns,delta_exchange,solar_store,exchange_inputs,hit_ids,wide_surface,edge_guess,lw_codes,lw_rows,lw_update,layer_sweep,ray_blocks,ped_stream
```

For the boundary workflow, run `raymrt run district.geojson --date 2020-08-18 --device cuda --margin 10 --out gpu-demo` in this shell.

### Timing configuration

The paper used PyTorch 2.9.0 with Numba 0.67.0 on CPU and PyTorch 2.11.0
with CUDA 12.8 on GPU. Set the device to match the shell profile.

```python
import os
import torch
from raymrt.runner import Settings

device = "cuda" if os.environ.get("RAYMRT_LIB") else "cpu"
torch.use_deterministic_algorithms(True)
if device == "cpu":
    torch.set_num_threads(int(os.environ["NUMBA_NUM_THREADS"]))
    torch.set_num_interop_threads(1)
else:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

settings = Settings(
    device=device, precision="float32", wind_model="teb", indices=[],
    n_theta=8, n_phi=16, n_mu=16, n_phi_pedestrian=32, body="six",
    leaf_area_density=1.0, output_hours=list(range(24)),
    spinup_days=0, timezone="America/Phoenix",
)
```

The 1 km² Phoenix case ran 24 hourly steps without spin-up. The single-output
variant filtered raster writes to `tmrt.tif` while retaining the calculations.
Garfield used `spinup_days=2` and `solar_maps=False`, with hourly pedestrian
outputs for the final day. Input rasters, meteorology and third-party model
installations are separate from this package. Start a fresh shell or unset
`RAYMRT_OPT`, `RAYMRT_LIB` and `RAYMRT_CPU_TRACE` to return to the PyTorch path.

## Tests

`pytest` (about five minutes on a CPU). Tests that need data not distributed here are skipped.

## Citation and licence

If you use RayMRT, please cite the paper and the software version you ran.

**Paper**
Yi, S. (2026). RayMRT: A GPU-accelerated model for city-scale pedestrian mean radiant temperature mapping. *arXiv*, [2612.39453](https://arxiv.org/abs/2612.39453).

**Software**
Yi, S. (2026). RayMRT v1.1.1: GPU ray tracing of urban radiation, surface energy balance and mean radiant temperature [Computer software]. Zenodo. [10.5281/zenodo.25669535](https://doi.org/10.5281/zenodo.25669535).

[All versions](https://doi.org/10.5281/zenodo.24947869) · [Machine-readable citation](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/CITATION.cff)

RayMRT is distributed under the [GNU GPL v3.0 or later](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/LICENSE).
See [NOTICE.md](https://github.com/ShengaoYi/RayMRT/blob/v1.1.1/NOTICE.md) for third-party code and public data licences.
