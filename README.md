# RayMRT

[Paper on arXiv](https://arxiv.org/abs/2612.39453) · [v1.1.0 on Zenodo](https://doi.org/10.5281/zenodo.25669150) · [Examples](examples/) · [Performance](#performance) · [Citation](#citation-and-licence)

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

## Performance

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

- **1.1.0** packages the CPU and CUDA optimizations from development revision
  `3fcd60d2f7c64140e18a3132ce4d4d1ee92822c1` used for the revised paper timings.
  The version identifier and documentation differ from the development tree.
  The diagnostic wind field, thermal indices, solar maps, building properties and
  public-data tools are also included.
- **1.0.0** is the earlier archived implementation. It predates these optimizations.

## Accelerated execution

The default installation keeps the PyTorch path. Choose one profile in a fresh
shell **before importing RayMRT**. These examples use a source checkout.
They select the kernels used for the timing experiments. The example scripts
have their own model settings and do not reproduce the paper workloads by default.

### CPU with Numba

```sh
python -m pip install -e ".[cpu]"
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
target GPU. From the repository root, compile on the target machine and
load only a library built from trusted source. The wheel includes the CUDA
source, not a platform-specific binary.

```sh
unset RAYMRT_CPU_TRACE
mkdir -p build
nvcc -std=c++17 -O3 --fmad=false --prec-div=true --ftz=false -arch=native -Xcompiler -fPIC -shared raymrt/march.cu -o build/march.so
export RAYMRT_LIB="$PWD/build/march.so"
export OMP_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
export RAYMRT_OPT=cuda_columns,index,repeat,static,cuda_light,pack,graph,cuda_static,coeff,surface,sensors,tm_gpu,small_ids,grid_rays,bounded,exchange_graph,pair,crown_bits,lw_tail,edge_columns,delta_exchange,solar_store,exchange_inputs,hit_ids,wide_surface,edge_guess,lw_codes,lw_rows,lw_update,layer_sweep,ray_blocks,ped_stream
```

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
Yi, S. (2026). RayMRT v1.1.0: GPU ray tracing of urban radiation, surface energy balance and mean radiant temperature [Computer software]. Zenodo. [10.5281/zenodo.25669150](https://doi.org/10.5281/zenodo.25669150).

[All versions](https://doi.org/10.5281/zenodo.24947869) · [Machine-readable citation](CITATION.cff)

RayMRT is distributed under the [GNU GPL v3.0 or later](LICENSE).
See [NOTICE.md](NOTICE.md) for third-party code and public data licences.
