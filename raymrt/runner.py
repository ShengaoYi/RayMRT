"""Run RayMRT on a domain: rasters and a met time series in, georeferenced
Tmrt and radiation rasters out.

    domain = read_domain(dsm, dem, trees, land_cover=...)
    forcing = prepare_forcing(read_met(csv, timezone), lat, lon, azimuth_offset)
    result = run(domain, forcing, Settings(...), out_dir)

Per output step (one band per step, named by local time):
  tmrt.tif       mean radiant temperature at ``pedestrian_height`` (deg C)
  kdown.tif      shortwave from above on a horizontal sensor (direct + diffuse + reflected)
  kup.tif, ldown.tif, lup.tif   the other vertical sensors
  lside.tif      mean of the four lateral longwave sensors
  sunlit.tif     share of the direct beam reaching the pedestrian
  tsurf.tif      temperature of the top surface of every cell (ground or roof)
  wind.tif       wind speed at ``pedestrian_height`` (m/s)
  utci.tif, pet.tif, set.tif, wbgt.tif   thermal indices (deg C; Settings.indices, raymrt/comfort.py)
and once: svf.tif, the sky view factor of an upward horizontal sensor at
pedestrian height (cosine-weighted; tree crowns count by the light they pass).
Building cells and cells skipped by ``stride`` are NaN in the pedestrian maps.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ._perf import OPT
from ._geometry_cache import GeometryCache, geometry_key

from . import comfort
from .body import mean_radiant_temperature
from .convection import jurges, teb_canyon_wind, urban_morphology
from .geometry import GROUND
from .bmat import wall_kwargs
from .buildings import building_kwargs
from .model import BRICK, CONCRETE_ROOF, LAND_COVER, SurfaceModel, land_cover
from .pedestrian import Pedestrians
from .rasters import build_scene, scene_key, write_raster
from .visibility import Visibility, build_visibility
from .wind import coupling as wind_coupling


@dataclass
class Settings:
    n_theta: int = 8                    # surface directions: n_theta x n_phi
    n_phi: int = 16
    n_mu: int = 16                      # pedestrian directions: n_mu x n_phi_pedestrian
    n_phi_pedestrian: int = 32
    pedestrian_height: float = 1.1
    stride: int = 1                     # pedestrian maps on every stride-th cell (in both directions)
    body: str = "six"                   # "six" (MaRTy / ISO weights), "cylinder" (SOLWEIG), "sphere"
    abs_k: float = 0.7
    abs_l: float = 0.97
    spinup_days: int = 2                # the first day of forcing run this many times first
    output_hours: list | None = None    # local hours (0-23) to write; None: every step
    building_threshold: float = 2.0
    min_tree_height: float = 2.5
    trunk_fraction: float = 0.25
    min_crown_base: float = 2.0
    leaf_area_density: float = 1.0
    extinction_coefficient: float = 0.5
    slanted_walls: bool = False
    anisotropic_sky: bool = False
    # Wind near the surfaces (convection) and at the pedestrian (thermal indices):
    #   "diagnostic": mass-consistent wind field around the buildings and trees (raymrt/wind, docs/wind_CN.md),
    #                 one value per surface element and per cell; needs the met column wind_direction
    #                 (without it the run falls back to "teb");
    #   "teb":        one canyon wind for the whole domain (TEB, Masson 2000).
    wind_model: str = "teb"                   # v1.0 (paper 1): TEB; the diagnostic wind is for the coupled version
    wind_directions: int = 16                 # table directions; only those a run needs are solved
    wind_resolution: float = 2.0              # m; the wind grid merges raster cells up to about this size
    wind_reference_height: float = 10.0       # height of the met wind above the ground (diagnostic model)
    wind_height_above_roofs: float = 10.0     # height of the met wind above the mean roof (TEB canyon wind)
    # Daytime convective gusts added to the diagnostic wind, U_eff = sqrt(U^2 + (gust_beta w*)^2), w* from the
    # model's own sensible heat flux of the step before. gust_beta = 0.5 was fitted to the COPE transects
    # (Phoenix) and has not been tested elsewhere: off by default.
    wind_gusts: bool = False
    gust_beta: float = 0.5
    boundary_layer_height: float = 1500.0     # m, for w*
    # Thermal indices written as maps and in points.csv: any of "utci", "pet", "set", "wbgt"
    indices: list = field(default_factory=lambda: ["utci", "pet", "set", "wbgt"])
    pet_person: dict = field(default_factory=lambda: {"age": 35.0, "sex": "male", "weight": 75.0, "height": 1.75,
                                                      "activity": 80.0, "clo": 0.9})
    set_person: dict = field(default_factory=lambda: {"met": 1.2, "clo": 0.5})
    pressure: float | None = None             # Pa; None: standard atmosphere at the height of the DEM
    # Sunshine and solar energy maps over the whole run (raymrt/solar_energy.py): insolation, sunshine hours,
    # facade insolation, PV yield of roofs and facades
    solar_maps: bool = True
    pv: dict | None = None                    # efficiency, temperature_coefficient, noct, performance_ratio
    albedo: dict = field(default_factory=lambda: {"ground": 0.15, "roof": 0.15, "wall": 0.20, "tree": 0.20})
    # Albedo of ground and roofs for the direct beam rising as the sun gets lower (Briegleb et al. 1986):
    # a(mu) = a (1 + 2 d mu_ref) / (1 + 2 d mu); d = 0.4 typical of land surfaces, 0 = off. The albedos above
    # then hold at mu_ref (sine of the sun's altitude; 0.9 = summer midday, when albedos are usually measured)
    albedo_angular: float = 0.0
    albedo_reference_cosine: float = 0.9
    emissivity: dict = field(default_factory=lambda: {"ground": 0.95, "roof": 0.95, "wall": 0.90, "tree": 0.97})
    layers: dict | None = None          # constructions per kind (model defaults when None)
    cells: dict | None = None
    t_in: float = 26.0
    h_in: float = 8.0
    land_cover_table: dict | None = None      # default model.LAND_COVER
    building_materials: dict | None = None    # {"wall": {name: layers}, "roof": {...}} added to buildings.MATERIALS
    # BMAT walls (SOLWEIG-GPU inputs, raymrt/bmat.py): used when read_domain got wall_material or
    # wall_albedo, or when wall_scenario gives uniform_albedo. wall_materials: JSON path or {code: properties}
    # (config/bmat_materials.json); wall_scenario: uniform_albedo, albedo_offset, albedo_floor, albedo_max;
    # wall_backing: layers put behind every material (None: the material layer alone)
    wall_materials: str | dict | None = None
    default_wall_material: int = 100
    wall_scenario: dict | None = None
    wall_backing: list | None = None
    soil_water: float = 1.0             # relative extractable water of grass (1 field capacity, 0 wilting point)
    max_substep: float = 600.0
    newton_iterations: int = 2
    sun_samples: int = 4
    tolerance: float = 0.2              # W m-2, shortwave and longwave reflections
    point_chunk: int = 20000            # pedestrian points per batch (memory)
    precision: str = "float64"          # "float32": half the memory, faster on GPUs; see design_CN.md
    device: str = "cpu"
    timezone: str = "UTC"               # for band names and output_hours
    crown_scattering: float | None = None  # opt-in isotropic volume exchange, fixed leaf T = Ta


def _model_kwargs(domain, scene, settings):
    kwargs = {"albedo": settings.albedo, "emissivity": settings.emissivity}
    if settings.layers:
        kwargs["layers"] = dict(settings.layers)
    if domain.land_cover is not None:
        building = (scene.kind[:scene.n_top] != GROUND).reshape(scene.rows, scene.cols).cpu().numpy()
        cover = np.where(building, -1, domain.land_cover)         # roofs keep the roof settings
        extra = land_cover(cover, settings.land_cover_table or LAND_COVER, rew=settings.soil_water)
        layers = kwargs.get("layers", {})
        if isinstance(layers.get("ground"), dict):
            extra["layers"]["ground"] = {**extra["layers"]["ground"], **layers["ground"]}
        elif layers.get("ground") is not None:
            extra["layers"]["ground"]["default"] = layers["ground"]
        kwargs["layers"] = {**layers, **extra.pop("layers")}
        kwargs.update(extra)
    if domain.albedo is not None:
        top = kwargs.setdefault("albedo_rasters", {}).get("top")
        given = domain.albedo if top is None else np.where(np.isnan(domain.albedo), top, domain.albedo)
        kwargs["albedo_rasters"]["top"] = given
    if "building_ids" in domain.extra:                 # per-building properties win on building cells
        building = (scene.kind[:scene.n_top] != GROUND).reshape(scene.rows, scene.cols).cpu().numpy()
        extra, summary = building_kwargs(domain.extra["building_ids"], domain.extra["building_table"], building,
                                         settings.building_materials)
        for name in ("albedo_rasters", "emissivity_rasters"):
            for key, new in extra.get(name, {}).items():
                old = kwargs.setdefault(name, {}).get(key)
                kwargs[name][key] = new if old is None else np.where(np.isnan(new), old, new)
        for key, new in extra.get("material_rasters", {}).items():
            old = kwargs.setdefault("material_rasters", {}).get(key)
            kwargs["material_rasters"][key] = new if old is None else np.where(new >= 0, new, old)
        layers = kwargs.setdefault("layers", {})
        for part, constructions in extra.get("layers", {}).items():
            default = layers.get(part) or {"wall": BRICK, "roof": CONCRETE_ROOF}[part]
            default = default if isinstance(default, dict) else {"default": default}
            layers[part] = {**default, **constructions}
        kwargs["_building_summary"] = summary
    scenario = dict(settings.wall_scenario or {})
    if "wall_material" in domain.extra or "wall_albedo" in domain.extra or scenario.get("uniform_albedo") is not None:
        building = (scene.kind[:scene.n_top] != GROUND).reshape(scene.rows, scene.cols).cpu().numpy()
        extra, summary = wall_kwargs(building, domain.extra.get("wall_material"), domain.extra.get("wall_albedo"),
                                     settings.wall_materials, settings.default_wall_material,
                                     backing=settings.wall_backing, **scenario)
        for name in ("albedo_rasters", "emissivity_rasters", "material_rasters"):   # BMAT wins on the walls
            kwargs.setdefault(name, {})["wall"] = extra[name]["wall"]
        kwargs.setdefault("layers", {})["wall"] = extra["layers"]["wall"]
        kwargs["_wall_summary"] = summary
    return kwargs


def _visibility(scene, settings, cache_dir):
    if cache_dir is None:
        return build_visibility(scene, settings.n_theta, settings.n_phi)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = scene_key(scene, settings.precision, settings.n_theta, settings.n_phi, settings.leaf_area_density,
                    settings.extinction_coefficient, settings.slanted_walls)
    path = cache_dir / f"visibility_{key}.npz"
    if path.exists():
        data = np.load(path)
        if "crown" in data.files:
            return Visibility.load(path, scene.device)
        return torch.as_tensor(data["target"], device=scene.device)
    table = build_visibility(scene, settings.n_theta, settings.n_phi)
    if isinstance(table, Visibility):
        table.save(path)
    else:
        np.savez(path, target=table.cpu().numpy())
    return table


def _canyon_wind_factor(domain, settings):
    try:
        shape = urban_morphology(domain.dsm, domain.dem, domain.res, settings.building_threshold)
    except ValueError:                       # no buildings: the met wind as it is
        return 1.0, None
    factor = float(teb_canyon_wind(1.0, settings.wind_height_above_roofs, shape["building_height"],
                                   shape["aspect_ratio"]))
    return factor, shape


WIND_TABLE_VERSION = "2026-12-05 tree wake"   # change when raymrt/wind changes its fields (old cache files are not reused)


def _scene_wind(domain, scene, datum, forcing, settings, cache_dir, log):
    """The diagnostic wind table of the run, or None (TEB canyon wind)."""
    if settings.wind_model == "teb":
        return None
    if settings.wind_model != "diagnostic":
        raise ValueError("wind_model must be 'diagnostic' or 'teb'")
    if "wind_direction_grid" not in forcing or forcing.wind_direction_grid.isna().any():
        log("no wind direction in the met data: TEB canyon wind instead of the diagnostic wind field")
        return None
    from .wind.table import SceneWind
    building = (domain.dsm - domain.dem) >= settings.building_threshold
    height = np.where(building, domain.dsm - domain.dem, 0.0)
    trees = None
    if domain.trees is not None:
        trees = np.where((np.nan_to_num(domain.trees) >= settings.min_tree_height) & ~building, domain.trees, 0.0)
    cache = None
    if cache_dir is not None:
        key = scene_key(scene, "wind", WIND_TABLE_VERSION, settings.precision, settings.wind_resolution, settings.wind_reference_height,
                        settings.pedestrian_height, settings.trunk_fraction, settings.min_crown_base)
        cache = Path(cache_dir) / f"wind_{key}"
    wind = SceneWind(scene, height, trees, domain.dem - datum, settings.wind_directions, settings.wind_resolution,
                     settings.wind_reference_height, settings.pedestrian_height, settings.trunk_fraction,
                     settings.min_crown_base, cache=cache, log=log)
    wind.ensure(forcing.wind_direction_grid.to_numpy())
    return wind


def _pressure(domain, settings):
    if settings.pressure is not None:
        return float(settings.pressure)
    elevation = float(np.clip(np.nanmean(domain.dem), -500.0, 6000.0))
    return 101325.0 * (1.0 - 2.25577e-5 * elevation) ** 5.25588


def _indices(settings, pressure, ta, rh, wind, tmrt, k, lw, direct_normal, altitude, azimuth, lit):
    """Thermal indices at the pedestrian points: dict name -> values."""
    out = {}
    for name in settings.indices:
        if name == "utci":
            out[name] = comfort.utci(ta, tmrt, comfort.wind_at_10m(wind, settings.pedestrian_height), rh)
        elif name == "pet":
            person = dict(settings.pet_person)
            out[name] = comfort.pet(ta, tmrt, wind, rh, person.pop("activity"), person.pop("clo"), pressure=pressure,
                                    **person)
        elif name == "set":
            out[name] = comfort.set_star(ta, tmrt, wind, rh, pressure=pressure, **settings.set_person)
        elif name == "wbgt":          # the globe and the wick see the same radiation with their own absorptivities
            sun = (direct_normal, altitude, azimuth, lit)
            globe = comfort.globe_temperature(ta, mean_radiant_temperature(k, lw, *sun, "sphere", 0.95, 0.95), wind)
            wick = comfort.natural_wet_bulb(ta, mean_radiant_temperature(k, lw, *sun, "cylinder", 0.6, 0.95), wind,
                                            rh, pressure)
            out[name] = comfort.wbgt(ta, globe, wick)
        else:
            raise ValueError(f"unknown index {name!r}; known: utci, pet, set, wbgt")
    return out


def _setup_solar_cache(model):
    """Scope repeated shortwave to a single solve with immutable surface optics."""
    scene = model.scene
    if scene.n_elements <= 250_000:
        model._repeat_sw = {}
    elif "solar_store" in OPT and not model.volume_crowns:
        # Direct, incident, absorbed and reflected arrays. Reserve room for
        # graph capture and pedestrians. Never evict earlier daylight hours.
        budget = 2 * 1024**3
        if torch.device(scene.device).type == "cuda":
            free, _ = torch.cuda.mem_get_info(scene.device)
            reserved = torch.cuda.memory_reserved(scene.device)
            live = torch.cuda.memory_allocated(scene.device)
            budget = min(budget, max(0, free + reserved - live - 6 * 1024**3))
        per_hour = 4 * scene.n_elements * torch.empty((), dtype=scene.dtype).element_size()
        model._repeat_limit = min(24, budget // per_hour)
        model._repeat_sw = {}


def _spinup(forcing, days):
    """The first day of ``forcing`` repeated ``days`` times, then all of it.
    Returns the steps and a flag per step: True for the real (not spin-up) steps."""
    if days <= 0:
        return forcing, np.ones(len(forcing), bool)
    first = forcing[forcing.time < forcing.time.iloc[0] + pd.Timedelta(days=1)]
    steps = pd.concat([first] * days + [forcing], ignore_index=True)
    return steps, np.r_[np.zeros(len(first) * days, bool), np.ones(len(forcing), bool)]


def run(domain, forcing, settings=None, out_dir=None, points=None, cache_dir=None, log=print, window=None,
        on_step=None, geometry_cache=None):
    """Run the surface model through ``forcing`` (met.prepare_forcing) and
    write the rasters to ``out_dir`` (None: nothing written). ``points``:
    optional (N, 2) projected x, y; their series go to points.csv.
    Returns a dict with the maps (numpy, (steps, rows, cols)), the band
    times and the point table. ``window``: (row0, row1, col0, col1), the
    cells that get pedestrian maps (default all; tiles use their core).
    ``on_step(model, local_time)``: optional, called after every step past
    the spin-up (e.g. to keep wall temperatures). Pass the same GeometryCache
    to sequential runs to retain surface and gridded pedestrian visibility.
    GeometryCache(directory=path) also reuses snapshots from a trusted local directory.
    Callbacks bypass it unless GeometryCache(readonly_callbacks=True) explicitly
    promises read-only geometry access. Never mutate cached tensors via NumPy,
    .data or native pointers. Forcing and heat profiles always restart."""
    settings = settings or Settings()
    started = time.time()
    scene, datum = build_scene(domain, settings.building_threshold, settings.min_tree_height,
                               settings.trunk_fraction, settings.min_crown_base, settings.leaf_area_density,
                               settings.extinction_coefficient, slanted_walls=settings.slanted_walls,
                               device=settings.device, dtype=getattr(torch, settings.precision))
    volume = settings.crown_scattering is not None and scene.n_tree > 0
    # Inference tensors lack version counters. Never cache their storage.
    if volume or torch.is_inference_mode_enabled() or (
            on_step is not None and not getattr(geometry_cache, "readonly_callbacks", False)):
        geometry_cache = None
    if getattr(geometry_cache, "directory", None) is not None:
        # Never populate a versioned snapshot from a legacy visibility file.
        visibility_dir = None
    else:
        visibility_dir = cache_dir
    if geometry_cache is None:
        table = None if volume else _visibility(scene, settings, cache_dir)
    else:
        table = geometry_cache.visibility(geometry_key(domain, scene, settings),
                                          lambda: _visibility(scene, settings, visibility_dir))
    log(f"scene {scene.rows} x {scene.cols} cells of {domain.res:g} m: {scene.n_elements} elements "
        f"({scene.n_wall} wall, {scene.n_tree} tree); visibility {time.time() - started:.0f} s")
    model_kwargs = _model_kwargs(domain, scene, settings)
    building_summary = model_kwargs.pop("_building_summary", None)
    wall_summary = model_kwargs.pop("_wall_summary", None)
    model = SurfaceModel(scene, settings.n_theta, settings.n_phi, cells=settings.cells, h_in=settings.h_in,
                         t_in=settings.t_in, table=table, shortwave_tolerance=settings.tolerance,
                         longwave_tolerance=settings.tolerance, max_substep=settings.max_substep,
                         newton_iterations=settings.newton_iterations, sun_samples=settings.sun_samples,
                         direct_cache={}, anisotropic_sky=settings.anisotropic_sky,
                         crown_scattering=settings.crown_scattering,
                         albedo_angular=settings.albedo_angular,
                         albedo_reference_cosine=settings.albedo_reference_cosine, **model_kwargs)
    if volume:
        log(f"crown exchange {time.time() - started:.1f} s: {model.radiation.diagnostics}")
    elif "repeat" in OPT and settings.spinup_days and on_step is None:
        _setup_solar_cache(model)
    if building_summary:
        log("per-building properties: {buildings_in_domain} buildings of the table in the domain, "
            "{cells_with_properties} of {building_cells} building cells covered".format(**building_summary))
    if wall_summary:
        log("BMAT walls: {labelled_cells} of {building_cells} building cells labelled, {albedo_override_cells} with "
            "their own albedo, mean wall albedo {mean_wall_albedo:.3f}; cells by material {cells_by_material}"
            .format(**wall_summary) + (f"; unknown codes (default used) {wall_summary['unknown_codes']}"
                                        if wall_summary["unknown_codes"] else ""))
    wind_factor, shape = _canyon_wind_factor(domain, settings)
    scene_wind = _scene_wind(domain, scene, datum, forcing, settings, cache_dir, log)
    if shape and scene_wind is None:
        log(f"mean building height {shape['building_height']:.1f} m, H/W {shape['aspect_ratio']:.2f}: "
            f"canyon wind = {wind_factor:.2f} x met wind")
    gusts = settings.wind_gusts and scene_wind is not None
    if settings.wind_gusts and scene_wind is None:
        log("wind_gusts is for the diagnostic wind (gust_beta was fitted with it): not applied to the TEB wind")
    pressure = _pressure(domain, settings)

    # pedestrian points: ground cells on the stride grid, in batches
    ground = (scene.kind[:scene.n_top] == GROUND).reshape(scene.rows, scene.cols).cpu().numpy()
    pick = np.zeros_like(ground)
    pick[settings.stride // 2::settings.stride, settings.stride // 2::settings.stride] = True
    if window is not None:
        inside = np.zeros_like(pick)
        inside[window[0]:window[1], window[2]:window[3]] = True
        pick &= inside
    rows, cols = np.nonzero(ground & pick)
    xy = np.column_stack([(cols + 0.5) * domain.res, (rows + 0.5) * domain.res])
    walker_args = (settings.pedestrian_height, settings.n_mu, settings.n_phi_pedestrian)
    started = time.time()
    def build_batches():
        return [Pedestrians(scene, xy[s:s + settings.point_chunk], *walker_args, volume_crowns=volume)
                for s in range(0, len(xy), settings.point_chunk)]
    batches = (build_batches() if geometry_cache is None else
               geometry_cache.pedestrians(scene, xy, walker_args, settings.point_chunk, build_batches))
    point_walkers = None
    if points is not None:
        px, py = domain.xy_to_model(np.asarray(points)[:, 0], np.asarray(points)[:, 1])
        point_walkers = Pedestrians(scene, np.column_stack([px, py]), *walker_args, volume_crowns=volume)
    log(f"{len(xy)} pedestrian points ({settings.n_mu * settings.n_phi_pedestrian} directions): "
        f"{time.time() - started:.0f} s")

    steps, real = _spinup(forcing, settings.spinup_days)
    local = forcing.time_center.dt.tz_convert(settings.timezone)
    write = np.ones(len(forcing), bool) if settings.output_hours is None else local.dt.hour.isin(
        settings.output_hours).to_numpy()
    n_out = int(write.sum())
    names = ["tmrt", "kdown", "kup", "ldown", "lup", "lside", "sunlit", "wind"] + list(settings.indices)
    maps = {name: np.full((n_out, scene.rows, scene.cols), np.nan, np.float32) for name in names + ["tsurf"]}
    if point_walkers is not None:
        point_rows_, point_cols_ = (np.clip(np.floor(v / domain.res).astype(int), 0, n - 1)
                                    for v, n in ((py, scene.rows), (px, scene.cols)))
    tops = slice(0, scene.n_top)
    solar = None
    if settings.solar_maps:
        from .solar_energy import SolarAccumulator
        solar = SolarAccumulator(model, settings.pv)
    heat_flux, w_star, used = 0.0, 0.0, []          # sensible heat flux of the step before (W m-2), w* (m/s)
    point_rows = []
    model.temperature = torch.full((scene.n_elements,), float(steps.ta.iloc[:24].mean()), dtype=scene.dtype,
                                   device=scene.device)
    for _, solver in model.parts.values():
        solver.reset(float(steps.ta.iloc[:24].mean()))
    started, band, real_index = time.time(), 0, 0
    for i, step in enumerate(steps.itertuples()):
        if scene_wind is None:
            element_wind = cell_wind = wind_factor * step.wind
            h_out = float(jurges(element_wind))
        else:
            element_wind, cell_wind = scene_wind.at(step.wind, step.wind_direction_grid)
            if gusts:
                w_star = wind_coupling.convective_velocity(heat_flux, step.ta, settings.boundary_layer_height,
                                                           pressure)
                element_wind = wind_coupling.effective_wind(element_wind, w_star, settings.gust_beta)
                cell_wind = wind_coupling.effective_wind(cell_wind, w_star, settings.gust_beta)
            h_out = torch.as_tensor(jurges(element_wind), dtype=scene.dtype, device=scene.device)
        if hasattr(model, "_repeat_sw") and real[i] and step.time >= forcing.time.iloc[0] + pd.Timedelta(days=1):
            del model._repeat_sw
        model.step(step.dt, step.altitude, step.azimuth, step.direct_normal, step.diffuse, step.ta,
                   step.sky_longwave, h_out=h_out, day_of_year=step.day_of_year, relative_humidity=step.rh)
        h_top = h_out[tops] if torch.is_tensor(h_out) else h_out
        heat_flux = float((h_top * (model.temperature[tops] - step.ta)).mean())
        if not real[i]:
            continue
        index, real_index = real_index, real_index + 1
        if on_step is not None:
            on_step(model, local.iloc[index])
        if solar is not None:
            solar.add(step.dt, step.altitude, step.azimuth, step.direct_normal, step.ta)
        used.append({"wind_at_surfaces": float(np.mean(element_wind)), "heat_flux": heat_flux, "w_star": w_star})
        wind_at = (lambda r, c: np.full(len(r), cell_wind)) if np.ndim(cell_wind) == 0 else (
            lambda r, c: cell_wind[r, c].astype(float))
        sun = (step.direct_normal, step.altitude, step.azimuth)
        if point_walkers is not None:
            k, lw, lit = point_walkers.from_model(model.fluxes)
            tm = mean_radiant_temperature(k, lw, step.direct_normal, step.altitude, step.azimuth, lit,
                                          settings.body, settings.abs_k, settings.abs_l)
            direct = step.direct_normal * max(math.sin(math.radians(step.altitude)), 0.0) * lit
            speed = wind_at(point_rows_, point_cols_)
            index_values = _indices(settings, pressure, step.ta, step.rh, speed, tm, k, lw, *sun, lit)
            for p in range(len(tm)):
                point_rows.append({"time": local.iloc[index], "point": p, "tmrt": tm[p], "kdown": k[p, 0] + direct[p],
                                   "kup": k[p, 1], "ldown": lw[p, 0], "lup": lw[p, 1],
                                   "lside": lw[p, 2:6].mean(), "sunlit": lit[p], "wind": speed[p],
                                   **{name: value[p] for name, value in index_values.items()}})
        if not write[index]:
            continue
        maps["tsurf"][band] = model.temperature[:scene.n_top].reshape(scene.rows, scene.cols).cpu().numpy()
        start = 0
        six = None
        if (not volume and {"tm_gpu", "pack"} <= OPT and "separate" not in OPT and scene.device.type == "cuda"
                and settings.body == "six" and "wbgt" not in settings.indices):
            six = settings.abs_k, settings.abs_l
        # Keep the original per-chunk path for default settings and volume crowns.
        values = (Pedestrians.batched(batches, model.fluxes, six=six)
                  if OPT and not volume else (w.from_model(model.fluxes) for w in batches))
        for walkers, result in zip(batches, values):
            if six is None:
                k, lw, lit = result
                tm = mean_radiant_temperature(k, lw, *sun, lit, settings.body, settings.abs_k, settings.abs_l)
                lateral = lw[:, 2:6].mean(axis=1)
            else:
                k, lw, lit, tm, lateral = result
            direct = step.direct_normal * max(math.sin(math.radians(step.altitude)), 0.0) * lit
            r, c = rows[start:start + walkers.n_points], cols[start:start + walkers.n_points]
            speed = wind_at(r, c)
            index_values = _indices(settings, pressure, step.ta, step.rh, speed, tm, k, lw, *sun, lit)
            for name, value in (("tmrt", tm), ("kdown", k[:, 0] + direct), ("kup", k[:, 1]), ("ldown", lw[:, 0]),
                                ("lup", lw[:, 1]), ("lside", lateral), ("sunlit", lit),
                                ("wind", speed), *index_values.items()):
                maps[name][band, r, c] = value
            start += walkers.n_points
        band += 1
        text = "".join(f", {name.upper()} {np.nanmean(maps[name][band - 1]):.1f}" for name in settings.indices)
        log(f"  {local.iloc[index]:%Y-%m-%d %H:%M}: Tmrt {np.nanmean(maps['tmrt'][band - 1]):.1f}{text} deg C, "
            f"wind {np.nanmean(maps['wind'][band - 1]):.2f} m/s (means of the domain); {time.time() - started:.0f} s")

    svf = np.full((scene.rows, scene.cols), np.nan, np.float32)
    start = 0
    for walkers in batches:
        uniform_sky = walkers.fluxes(torch.zeros(scene.n_elements, dtype=scene.dtype, device=scene.device),
                                     0.0, sky_horizontal=1.0)[:, 0]
        svf[rows[start:start + walkers.n_points], cols[start:start + walkers.n_points]] = uniform_sky.cpu().numpy()
        start += walkers.n_points
    times = [f"{t:%Y-%m-%d %H:%M %Z}" for t in local[write]]
    table = pd.DataFrame(point_rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, data in maps.items():
            write_raster(out_dir / f"{name}.tif", data, domain, times)
        write_raster(out_dir / "svf.tif", svf, domain, ["sky view factor of an upward sensor at pedestrian height"])
        if len(table):
            table.to_csv(out_dir / "points.csv", index=False)
        if solar is not None:
            period = f"{local.iloc[0]:%Y-%m-%d %H:%M} to {local.iloc[-1]:%Y-%m-%d %H:%M} {local.iloc[0]:%Z}"
            summary = solar.write(out_dir, domain, period, write_raster)
            log("solar: roofs {roof_specific_yield_kwh_per_kwp:.2f} kWh/kWp, facades "
                "{facade_specific_yield_kwh_per_kwp:.2f} kWh/kWp, ground sunshine {ground_mean_sunshine_hours:.1f} h "
                "over {hours:.0f} h".format(**summary))
        forcing.drop(columns=["time", "time_center"]).assign(
            time_local=local.astype(str), heat_index=comfort.heat_index(forcing.ta, forcing.rh),
            humidex=comfort.humidex(forcing.ta, forcing.rh), **pd.DataFrame(used).to_dict("list")).to_csv(
            out_dir / "forcing_used.csv", index=False)
        with open(out_dir / "settings.json", "w") as handle:
            json.dump({**asdict(settings), "datum_m": datum, "canyon_wind_factor": wind_factor,
                       "morphology": shape, "pressure_pa": pressure,
                       "wind_used": "teb" if scene_wind is None else "diagnostic",
                       "wind_z0_m": None if scene_wind is None else scene_wind.z0}, handle, indent=2, default=str)
        log(f"written to {out_dir}")
    return {"maps": maps, "svf": svf, "times": times, "points": table, "scene": scene,
            "solar": None if solar is None else solar.maps()}
