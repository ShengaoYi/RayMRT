"""Per-building wall materials and albedos from BMAT for the SOLWEIG-GPU wall scheme.

    wall_material   raster, on building cells the BMAT material code of the
                    building (100 brick, 101 concrete, 102 wood, 103 stone,
                    104 stucco, 105 tile, 106 metal, 107 glass, 108 other);
                    0 or NaN = no label (the default material is used)
    wall_albedo     raster, on building cells the facade albedo of the
                    building; used where 0 < value <= 1 (NaN or 0 = keep the
                    albedo of the material)
    materials JSON  {code: {albedo, emissivity, specific_heat, conductivity,
                    density, thickness, ...}} (config/bmat_materials.json);
                    entries add to or override DEFAULT_MATERIALS

Rules, as in the SOLWEIG port:
- every wall takes the values of the building it belongs to (RayMRT: the
  higher of the two cells it stands between; SOLWEIG: the highest
  8-neighbour, the same owner on ordinary facades);
- walls of buildings without a label get ``default_material`` (100);
- scenario options, applied in this order to every wall:
  ``uniform_albedo`` replaces all albedos; ``albedo_offset`` is added;
  ``albedo_floor`` is a minimum; the result is clipped to [0, ``albedo_max``]
  (0.90); offset / floor / cap only act when an offset or a floor is given.

Only the walls change: roofs and ground keep their settings.

Construction: each material is one layer of its ``thickness`` with its
thermal properties, with the room behind it (h_in, t_in) as for every RayMRT
wall. SOLWEIG's wall scheme instead heats a semi-infinite slab whose
``thickness`` sets the time scale; the thin layers of BMAT (stucco 2.5 cm,
tile 1 cm, glass 1.2 cm) therefore carry little heat in RayMRT. Pass
``backing`` (a list of layers, e.g. buildings.MATERIALS["wall"]["brick"]) to
put a common wall behind every material instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# UMEP values (Wallenberg et al., parametersforsolweig.json), as in solweig_gpu.wall_scheme
DEFAULT_MATERIALS = {
    100: {"name": "brick", "albedo": 0.20, "emissivity": 0.90, "specific_heat": 800.0, "conductivity": 0.84,
          "density": 1700.0, "thickness": 0.10},
    101: {"name": "concrete", "albedo": 0.20, "emissivity": 0.90, "specific_heat": 840.0, "conductivity": 1.70,
          "density": 2200.0, "thickness": 0.20},
    102: {"name": "wood", "albedo": 0.20, "emissivity": 0.90, "specific_heat": 1880.0, "conductivity": 0.17,
          "density": 700.0, "thickness": 0.03},
}
REQUIRED = ("albedo", "emissivity", "specific_heat", "conductivity", "density", "thickness")
CODE_OFFSET = 1000          # internal material codes (keeps clear of buildings.py and land-cover codes)


def load_materials(path=None):
    """{code: properties}; ``path``: JSON file (or dict) adding / overriding codes."""
    table = {code: dict(props) for code, props in DEFAULT_MATERIALS.items()}
    if path is not None:
        loaded = path if isinstance(path, dict) else json.loads(Path(path).read_text(encoding="utf-8"))
        for code, props in loaded.items():
            table.setdefault(int(code), {}).update(props)
    for code, props in table.items():
        missing = [key for key in REQUIRED if key not in props]
        if missing:
            raise ValueError(f"wall material {code} lacks {missing}")
        for key in ("albedo", "emissivity"):
            if not 0 <= float(props[key]) <= 1:
                raise ValueError(f"wall material {code}: {key} must be between 0 and 1")
    return table


def construction(props, backing=None):
    layer = {key: float(props[key]) for key in ("thickness", "conductivity", "density", "specific_heat")}
    return [layer] + [dict(b) for b in (backing or [])]


def wall_kwargs(building, material=None, albedo=None, materials=None, default_material=100, uniform_albedo=None,
                albedo_offset=None, albedo_floor=None, albedo_max=0.90, backing=None):
    """Keyword arguments of SurfaceModel for the walls: albedo, emissivity and
    material rasters ("wall") and the wall constructions by code.
    ``building``: the scene's building mask; ``material`` / ``albedo``:
    rasters on the scene grid (or None); ``materials``: load_materials() or
    a path. Returns (kwargs, summary)."""
    table = materials if isinstance(materials, dict) and all(isinstance(k, int) for k in materials) \
        else load_materials(materials)
    if int(default_material) not in table:
        raise ValueError(f"default_material {default_material} is not in the material table")
    building = np.asarray(building, bool)
    code = np.full(building.shape, int(default_material), dtype=np.int64)
    labelled = np.zeros(building.shape, bool)
    if material is not None:
        given = np.nan_to_num(np.asarray(material, float), nan=0.0).round().astype(np.int64)
        known = np.isin(given, list(table)) & building
        unknown = sorted(set(np.unique(given[building & (given > 0) & ~known]).tolist()))
        code = np.where(known, given, code)
        labelled = known
    else:
        unknown = []
    lookup = lambda key: np.vectorize(lambda c: float(table[int(c)][key]), otypes=[float])(code)
    wall_albedo = lookup("albedo")
    overridden = np.zeros(building.shape, bool)
    if albedo is not None:
        given = np.asarray(albedo, float)
        overridden = building & np.isfinite(given) & (given > 0) & (given <= 1)
        wall_albedo = np.where(overridden, given, wall_albedo)
    if uniform_albedo is not None:
        wall_albedo = np.full(building.shape, float(uniform_albedo))
    if albedo_offset or albedo_floor is not None:
        wall_albedo = wall_albedo + float(albedo_offset or 0.0)
        if albedo_floor is not None:
            wall_albedo = np.maximum(wall_albedo, float(albedo_floor))
        wall_albedo = np.clip(wall_albedo, 0.0, float(albedo_max))
    if ((wall_albedo < 0) | (wall_albedo > 1)).any():
        raise ValueError("wall albedo outside 0-1")
    used = sorted(set(np.unique(code[building]).tolist()))
    kwargs = {"albedo_rasters": {"wall": np.where(building, wall_albedo, np.nan)},
              "emissivity_rasters": {"wall": np.where(building, lookup("emissivity"), np.nan)},
              "material_rasters": {"wall": np.where(building, code + CODE_OFFSET, -1)},
              "layers": {"wall": {c + CODE_OFFSET: construction(table[c], backing) for c in used}}}
    cells = int(building.sum())
    summary = {"building_cells": cells, "labelled_cells": int(labelled.sum()),
               "albedo_override_cells": int(overridden.sum()), "unknown_codes": unknown,
               "cells_by_material": {table[c].get("name", str(c)): int((code[building] == c).sum()) for c in used},
               "mean_wall_albedo": float(wall_albedo[building].mean()) if cells else float("nan")}
    return kwargs, summary
