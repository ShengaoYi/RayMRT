"""Surface temperatures: radiation on the visibility table coupled with 1-D
heat conduction and convection in every surface element.

Each element (ground cell, roof cell, wall voxel) carries a temperature
profile (conduction.WallConduction). One forcing step:

1. shortwave: direct beam + sky + all reflections  -> absorbed shortwave;
2. longwave from the surface temperatures at the start of the step
   (emission + reflections + sky)                    -> incoming longwave;
3. conduction advances every profile with these two fluxes held constant,
   the element's own emission and convection being implicit in the solver.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .conduction import WallConduction
from ._perf import OPT
from .geometry import GROUND, ROOF, TREE, WALL
from .radiation import Radiation
from .sky import PerezSky
from .visibility import build_visibility

BRICK = [{"thickness": 0.30, "conductivity": 0.84, "density": 1700.0, "specific_heat": 800.0}]
PAVED_GROUND = [{"thickness": 1.0, "conductivity": 1.2, "density": 2100.0, "specific_heat": 900.0}]
CONCRETE_ROOF = [{"thickness": 0.20, "conductivity": 1.7, "density": 2300.0, "specific_heat": 880.0}]
KIND_NAME = {GROUND: "ground", ROOF: "roof", WALL: "wall"}


class SurfaceModel:
    """Per-surface properties from rasters (optional): ``albedo_rasters`` and
    ``emissivity_rasters`` are dicts with "top" and / or "wall", 2-D arrays of
    the scene's shape. "top" gives the value of every cell's ground or roof;
    "wall" gives, on building cells, the value of that cell's walls (so a
    building, or one facade of it, can have its own value). NaN cells keep
    the value of their kind from ``albedo`` / ``emissivity``.

    Constructions per cell: ``layers[kind]`` is either one construction (a
    list of layers, outside first) or a dict {code: construction}, with the
    entry "default" for cells without a code. ``material_rasters`` = {"top":
    integer raster, "wall": integer raster} gives the code of every cell's
    ground or roof ("top") and of the walls of every building cell ("wall");
    -1 means "default". See ``land_cover`` for a land-cover table.

    ``albedo``, ``emissivity``, ``layers``, ``cells``: dicts keyed by
    "ground", "roof", "wall". ``h_out``: convective coefficient (W m-2 K-1).
    Walls and roofs have a room at ``t_in`` behind them (coefficient
    ``h_in``); the bottom of the ground is adiabatic.

    crown_scattering: set a single-scattering albedo in [0,1] to opt into
    reciprocal volume exchange and fluxes["crown"] in W per column.
    None retains the following legacy tree treatment. Crowns dim every
    ray that crosses them (Beer-Lambert, set by the
    scene's leaf area density), for the direct beam, the sky, and the short-
    and longwave from other surfaces alike; this part is verified against
    exact transmittances. The blocked share of a ray sees the foliage instead:
    leaves at air temperature emitting with ``emissivity["tree"]``, and
    scattering ``albedo["tree"]`` of what the top of the crown receives
    towards viewers above or beside it and ``crown_underside_scatter`` of it
    towards viewers below. This scattering is a simple closure, not verified.

    ``evaporation``: {ground material code: {"rew": relative extractable
    soil water, default 1, "rew_critical": stress threshold, default 0.4}}.
    Ground cells with these codes (grass) lose
    latent heat (conduction.WallConduction.set_evaporation), and ``step``
    then needs ``relative_humidity``. land_cover() sets it for grass."""

    def __init__(self, scene, n_theta=8, n_phi=32, albedo=None, emissivity=None, layers=None, cells=None,
                 h_out=10.0, h_in=8.0, t_in=24.0, max_substep=300.0, table=None, crown_underside_scatter=0.05,
                 shortwave_tolerance=0.01, longwave_tolerance=0.01,
                 newton_iterations=3, sun_samples=16, direct_cache=None, anisotropic_sky=False,
                 albedo_rasters=None, emissivity_rasters=None, material_rasters=None, element_materials=None,
                 evaporation=None, albedo_angular=0.0, albedo_reference_cosine=0.9,
                 crown_scattering=None):
        """``direct_cache``: a dict; the sunlit pattern of every sun position
        met is kept in it and reused (repeated days, several runs on the same
        scene). ``sun_samples``: points per element for the sunlit fraction.
        ``albedo_angular``: d of the albedo of ground and roofs for the direct
        beam, a(mu) = a (1 + 2 d mu_ref) / (1 + 2 d mu), mu the cosine of the
        sun's incidence (Briegleb et al. 1986, d = 0.4 for land surfaces):
        flat surfaces reflect more of a low sun; the given albedos hold at
        mu = ``albedo_reference_cosine`` (0.9: a summer midday measurement).
        0 (default): the albedo does not depend on the sun."""
        self.albedo_angular, self.albedo_reference_cosine = float(albedo_angular), float(albedo_reference_cosine)
        self.scene = scene
        pick = lambda given, default: {**default, **(given or {})}
        albedo = pick(albedo, {"ground": 0.15, "roof": 0.15, "wall": 0.20, "tree": 0.20})
        emissivity = pick(emissivity, {"ground": 0.95, "roof": 0.95, "wall": 0.90, "tree": 0.97})
        self.shortwave_tolerance, self.longwave_tolerance = shortwave_tolerance, longwave_tolerance
        self.sun_samples, self.direct_cache = int(sun_samples), direct_cache
        self.anisotropic_sky = bool(anisotropic_sky)      # Perez sky radiance instead of an isotropic sky
        layers = pick(layers, {"ground": PAVED_GROUND, "roof": CONCRETE_ROOF, "wall": BRICK})
        cells = pick(cells, {"ground": 14, "roof": 12, "wall": 12})
        self.albedo = scene.element_values(albedo["ground"], albedo["roof"], albedo["wall"], albedo["tree"],
                                           crown_underside_scatter)
        self.emissivity = scene.element_values(emissivity["ground"], emissivity["roof"], emissivity["wall"],
                                               emissivity["tree"])
        for values, rasters, name in ((self.albedo, albedo_rasters, "albedo"),
                                      (self.emissivity, emissivity_rasters, "emissivity")):
            if rasters:
                unknown = set(rasters) - {"top", "wall"}
                if unknown:
                    raise ValueError(f"{name}_rasters keys must be 'top' and 'wall', not {sorted(unknown)}")
                scene.apply_rasters(values, rasters.get("top"), rasters.get("wall"))
                if bool(((values < 0) | (values > 1)).any()):
                    raise ValueError(f"{name} raster values must be between 0 and 1")
        self.is_tree = scene.kind == TREE
        self.exterior_albedo, self.exterior_emissivity = albedo["ground"], emissivity["ground"]
        self.volume_crowns = crown_scattering is not None and scene.n_tree > 0
        if self.volume_crowns:
            from .crown_radiation import CrownRadiation
            if table is not None:
                raise ValueError("volume crowns cannot use a first-hit visibility table")
            if not 0 <= crown_scattering <= 1:
                raise ValueError("expected single scattering albedo in [0,1]")
            self.albedo[self.is_tree] = crown_scattering
            self.radiation = CrownRadiation(scene, n_theta, n_phi, self.anisotropic_sky)
        else:
            if table is None:
                table = build_visibility(scene, n_theta, n_phi)
            self.radiation = Radiation(scene, table, n_theta, n_phi)
        self.h_out = h_out
        self.parts = {}
        codes = torch.full((scene.n_elements,), -1.0, dtype=scene.dtype, device=scene.device)
        if material_rasters:
            unknown = set(material_rasters) - {"top", "wall"}
            if unknown:
                raise ValueError(f"material_rasters keys must be 'top' and 'wall', not {sorted(unknown)}")
            as_float = lambda r: None if r is None else np.where(np.asarray(r) < 0, np.nan, np.asarray(r, float))
            scene.apply_rasters(codes, as_float(material_rasters.get("top")), as_float(material_rasters.get("wall")))
        if element_materials is not None:      # material code per element (e.g. walls by height); -1: default
            given = torch.as_tensor(np.asarray(element_materials), dtype=scene.dtype, device=scene.device)
            if given.shape != codes.shape:
                raise ValueError("element_materials needs one code per element")
            codes = torch.where(given >= 0, given, codes)
        self.material_code = codes.long()
        for kind, name in KIND_NAME.items():
            ids = (scene.kind == kind).nonzero(as_tuple=True)[0]
            if ids.numel() == 0:
                continue
            given = layers[name]
            constructions = ({-1 if key == "default" else int(key): value for key, value in given.items()}
                             if isinstance(given, dict) else {-1: given})
            classes = self.material_code[ids]
            missing = set(torch.unique(classes).tolist()) - set(constructions)
            if missing:
                raise ValueError(f"no {name} construction for material codes {sorted(missing)}")
            solver = WallConduction.from_layers(constructions, classes, self.emissivity[ids], n_cells=cells[name],
                                                dtype=scene.dtype, h_out=h_out,
                                                h_in=0.0 if kind == GROUND else h_in, t_in=t_in,
                                                max_substep=max_substep, newton_iterations=newton_iterations)
            if kind == GROUND and evaporation:
                wet = torch.zeros(ids.numel(), dtype=torch.bool, device=scene.device)
                rew = torch.ones(ids.numel(), dtype=scene.dtype, device=scene.device)
                critical = torch.full_like(rew, 0.4)
                for code, options in evaporation.items():
                    here = classes == int(code)
                    wet |= here
                    rew[here] = float((options or {}).get("rew", 1.0))
                    threshold = float((options or {}).get("rew_critical", 0.4))
                    if not 0 < threshold <= 1:
                        raise ValueError("rew_critical must be in (0, 1]")
                    critical[here] = threshold
                solver.set_evaporation(wet, rew, rew_critical=critical)
            self.parts[kind] = (ids, solver)
        self.temperature = None
        self.fluxes = {}

    def _beam_pattern(self, altitude, azimuth):
        """Sunlit fraction times the cosine of incidence, per element."""
        key = (round(float(altitude), 3), round(float(azimuth), 3))
        if self.volume_crowns:
            key = ("volume", id(self.scene), self.sun_samples, float(altitude), float(azimuth))
        if self.direct_cache is not None and key in self.direct_cache:
            return self.direct_cache[key].to(self.scene.dtype)
        if self.volume_crowns:
            pattern = self.radiation.beam_pattern(altitude, azimuth, self.sun_samples)
        else:
            lit, cosine = self.radiation.sunlit(altitude, azimuth, self.sun_samples)
            pattern = lit * cosine
        if self.direct_cache is not None:
            if self.volume_crowns and len(self.direct_cache) >= 24:
                self.direct_cache.pop(next(iter(self.direct_cache)))
            self.direct_cache[key] = pattern if self.volume_crowns else pattern.to(torch.float32)
        return pattern

    def shortwave_step(self, altitude, azimuth, direct_normal, diffuse_horizontal, day_of_year,
                       albedo=None, beam_albedo=None):
        """Compute radiation once, also for iterative indoor solves. Optional
        effective albedos include sub-grid glazing. Incident minus reflected
        then includes transmitted solar, which the caller must separate."""
        scene, rad = self.scene, self.radiation
        zeros = torch.zeros(scene.n_elements, dtype=scene.dtype, device=scene.device)
        albedo = self.albedo if albedo is None else albedo
        sky_shortwave = zeros
        sky_radiance = None
        if altitude > 0 and (direct_normal > 0 or diffuse_horizontal > 0):
            direct = direct_normal * self._beam_pattern(altitude, azimuth)
            open_ground = direct_normal * math.sin(math.radians(altitude)) + diffuse_horizontal
            if self.anisotropic_sky and diffuse_horizontal > 0:
                if day_of_year is None:
                    raise ValueError("anisotropic_sky needs day_of_year")
                sky_radiance = PerezSky(direct_normal, diffuse_horizontal, altitude, azimuth, day_of_year)
                sky_shortwave = rad.sky_irradiance(radiance=sky_radiance)
            else:
                sky_shortwave = rad.sky_irradiance(diffuse_horizontal)
            direct_albedo = beam_albedo
            if self.albedo_angular > 0:                    # ground and roofs: the beam's incidence is the sun's altitude
                d, mu = self.albedo_angular, max(math.sin(math.radians(altitude)), 0.05)
                factor = (1 + 2 * d * self.albedo_reference_cosine) / (1 + 2 * d * mu)
                direct_albedo = (albedo if beam_albedo is None else beam_albedo).clone()
                direct_albedo[:scene.n_top] = (self.albedo[:scene.n_top] * factor).clamp(max=0.95)
            shortwave = rad.shortwave(albedo, direct, sky_shortwave,
                                      self.exterior_albedo, open_ground, tolerance=self.shortwave_tolerance,
                                      direct_albedo=direct_albedo)
        else:
            direct, shortwave = zeros, {"absorbed": zeros, "incident": zeros, "radiosity": zeros,
                                        "exterior_radiosity": 0.0}
        return direct, sky_shortwave, shortwave, sky_radiance

    def diagnostic_longwave(self):
        """Re-evaluate LW with accepted solid and leaf T, without advancing.
        Keep this instantaneous solution separate from the step energy ledger.
        """
        if not self.fluxes:
            raise RuntimeError("step must precede diagnostic_longwave")
        sky = self.fluxes["forcing"]["sky_longwave"]
        ground = self.scene.kind == GROUND
        return self.radiation.longwave(
            self.emissivity, self.temperature, self.radiation.sky_irradiance(sky),
            self.exterior_emissivity, float(self.temperature[ground].mean()), sky,
            tolerance=self.longwave_tolerance)

    def step(self, dt, altitude, azimuth, direct_normal, diffuse_horizontal, air_temperature, sky_longwave,
             h_out=None, day_of_year=None, relative_humidity=None, leaf_temperature=None, leaf_forcing=None):
        """Optional leaf_temperature (°C) or leaf_forcing (leaves.solve_crowns)
        in volume mode. Radiation uses pre-advance solid T and current leaf T.
        Advance by ``dt`` seconds; returns the surface temperatures (deg C).
        ``h_out`` overrides the convective coefficient for this step: a
        number, or a tensor with one value per element (e.g. from a wind field).
        ``day_of_year`` is needed with ``anisotropic_sky``."""
        scene, rad = self.scene, self.radiation
        if self.temperature is None:
            self.temperature = torch.full((scene.n_elements,), float(air_temperature), dtype=scene.dtype,
                                          device=scene.device)
        if leaf_temperature is not None or leaf_forcing is not None:
            if not self.volume_crowns or (leaf_temperature is not None and leaf_forcing is not None):
                raise ValueError("choose one leaf boundary in volume mode")
        if leaf_temperature is None:
            self.temperature[self.is_tree] = float(air_temperature)
        else:
            leaf = torch.as_tensor(leaf_temperature, device=scene.device, dtype=scene.dtype).expand(scene.n_tree)
            if not torch.isfinite(leaf).all():
                raise ValueError("nonfinite leaf temperature")
            self.temperature[self.is_tree] = leaf.repeat_interleave(2)
        cache = None if self.volume_crowns else getattr(self, "_repeat_sw", None)
        sw_key = (altitude, azimuth, direct_normal, diffuse_horizontal, day_of_year)
        if cache is not None and sw_key in cache:
            direct, shortwave, sky_radiance = cache[sw_key]
        else:
            # FP64 direct patterns are rounded on cache hits. Reuse only like-for-like.
            beam_key = (round(float(altitude), 3), round(float(azimuth), 3))
            can_store = cache is not None and altitude > 0 and (
                scene.dtype == torch.float32 or beam_key in self.direct_cache)
            direct, sky_sw, shortwave, sky_radiance = self.shortwave_step(*sw_key)
            if can_store and len(cache) < getattr(self, "_repeat_limit", 24):
                cache[sw_key] = direct, shortwave, sky_radiance
        # Use the same ordered ground ids already computed for the conduction solver.
        if "cuda_static" in OPT and self.temperature.is_cuda and GROUND in self.parts:
            ground = self.parts[GROUND][0]
        else:
            ground = scene.kind == GROUND
        sky_lw = rad.sky_irradiance(sky_longwave)
        exterior_t = float(self.temperature[ground].mean())

        def longwave_at(temperature):
            return rad.longwave(self.emissivity, temperature, sky_lw, self.exterior_emissivity,
                                exterior_t, sky_longwave, tolerance=self.longwave_tolerance)

        if leaf_forcing is not None:
            from .leaves import solve_crowns
            self.temperature, longwave, leaf_fluxes = solve_crowns(
                rad, self.temperature, self.emissivity, shortwave, longwave_at, dt, air_temperature, **leaf_forcing)
        else:
            longwave = longwave_at(self.temperature)
        if self.volume_crowns:
            crown = rad.column_budget(direct, shortwave, longwave, self.emissivity, self.temperature)
            crown["leaf_temperature_C"] = self.temperature[scene.tree_start::2].clone()
            if leaf_forcing is not None:
                crown.update(leaf_fluxes)
        new = self.temperature.clone()
        vapour = None
        if relative_humidity is not None:              # kPa, for evaporating ground (grass)
            ta = float(air_temperature)
            vapour = float(relative_humidity) / 100.0 * 0.6108 * math.exp(17.27 * ta / (ta + 237.3))
        per_element = torch.is_tensor(h_out) and h_out.dim() == 1      # one coefficient per element (wind field)
        for ids, solver in self.parts.values():
            h = h_out[ids] if per_element else h_out
            new[ids] = solver.advance(dt, shortwave["absorbed"][ids], longwave["incident"][ids], air_temperature,
                                      h_out=h, vapour_pressure=vapour, daytime=altitude > 0)
        self.temperature = new
        self.fluxes = {"direct": direct, "shortwave_absorbed": shortwave["absorbed"],
                       "shortwave_incident": shortwave["incident"],
                       "shortwave_radiosity": shortwave["radiosity"], "longwave_incident": longwave["incident"],
                       "longwave_radiosity": longwave["radiosity"],
                       "shortwave_exterior": shortwave["exterior_radiosity"],
                       "longwave_exterior": longwave["exterior_radiosity"],
                       "forcing": {"altitude": altitude, "azimuth": azimuth, "direct_normal": direct_normal,
                                   "diffuse_horizontal": diffuse_horizontal if altitude > 0 else 0.0,
                                   "sky_longwave": sky_longwave, "sky_radiance": sky_radiance}}
        if self.volume_crowns:
            self.fluxes["crown"] = crown
            self.fluxes["sw_budget"] = rad.shortwave_budget(self.albedo, direct, sky_sw, shortwave)
            self.fluxes["lw_budget"] = rad.boundary_budget(sky_lw, longwave)
        return new


# =============================================================================
# Land cover
# =============================================================================
ASPHALT = [{"thickness": 0.10, "conductivity": 1.0, "density": 2200.0, "specific_heat": 920.0},
           {"thickness": 0.25, "conductivity": 1.3, "density": 2100.0, "specific_heat": 900.0},
           {"thickness": 0.80, "conductivity": 1.2, "density": 1800.0, "specific_heat": 1100.0}]
CONCRETE = [{"thickness": 0.12, "conductivity": 1.7, "density": 2300.0, "specific_heat": 880.0},
            {"thickness": 0.20, "conductivity": 1.3, "density": 2100.0, "specific_heat": 900.0},
            {"thickness": 0.80, "conductivity": 1.2, "density": 1800.0, "specific_heat": 1100.0}]
DRY_SOIL = [{"thickness": 1.10, "conductivity": 0.6, "density": 1500.0, "specific_heat": 900.0}]
GRAVEL = [{"thickness": 0.08, "conductivity": 0.7, "density": 1700.0, "specific_heat": 850.0},
          {"thickness": 1.00, "conductivity": 0.6, "density": 1500.0, "specific_heat": 900.0}]
MOIST_SOIL = [{"thickness": 1.00, "conductivity": 1.2, "density": 1800.0, "specific_heat": 1100.0}]
# code: (name, albedo, emissivity, construction). Values are typical, not surveyed. Grass (5) evaporates
# (land_cover's ``evaporating``; latent heat in conduction.WallConduction) over moist soil.
LAND_COVER = {1: ("asphalt", 0.12, 0.95, ASPHALT), 2: ("concrete", 0.30, 0.94, CONCRETE),
              3: ("bare soil", 0.25, 0.94, DRY_SOIL), 4: ("gravel", 0.30, 0.93, GRAVEL),
              5: ("grass", 0.22, 0.97, MOIST_SOIL)}


def land_cover(cover, table=None, evaporating=(5,), rew=1.0, rew_critical=0.4):
    """Turn a land-cover raster (integer codes of ``table``, default
    LAND_COVER; other values keep the model defaults) into the keyword
    arguments of SurfaceModel for the ground: albedo, emissivity and material
    rasters ("top") and the ground constructions, and ``evaporation`` for the
    codes in ``evaporating`` (grass) with relative extractable soil water
    ``rew`` (1: field capacity; 0: wilting point). Below ``rew_critical``, the
    surface conductance scales with rew / rew_critical. Merge settings,
    e.g. SurfaceModel(scene, **land_cover(cover), ...). The model's
    step then needs relative_humidity."""
    table = LAND_COVER if table is None else table
    cover = np.asarray(cover)
    albedo, emissivity = np.full(cover.shape, np.nan), np.full(cover.shape, np.nan)
    material = np.full(cover.shape, -1, dtype=np.int64)
    for code, (_, a, e, _) in table.items():
        here = cover == code
        albedo[here], emissivity[here], material[here] = a, e, code
    constructions = {"default": PAVED_GROUND, **{code: entry[3] for code, entry in table.items()}}
    wet = {code: {"rew": rew, "rew_critical": rew_critical}
           for code in evaporating if code in table and bool((cover == code).any())}
    return {"evaporation": wet, "albedo_rasters": {"top": albedo}, "emissivity_rasters": {"top": emissivity},
            "material_rasters": {"top": material}, "layers": {"ground": constructions}}
