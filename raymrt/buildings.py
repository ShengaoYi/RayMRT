"""Per-building surface properties: albedo, emissivity and construction of
the roof and the walls of every building, from a table.

Two ways to give them (rasters.read_domain, arguments ``buildings`` and
``building_table``):

1. A vector file of building footprints (GeoPackage, shapefile, GeoJSON; read
   with geopandas) whose attribute table has the property columns:
       read_domain(dsm, ..., buildings="footprints.gpkg")
2. A raster of building ids on any grid plus a CSV with one row per id:
       read_domain(dsm, ..., buildings="building_id.tif", building_table="buildings.csv")
   The CSV needs the column ``building_id``.

Property columns (all optional; an empty cell or a missing column keeps the
model default for that building):

    roof_albedo, wall_albedo            0-1
    roof_emissivity, wall_emissivity    0-1
    roof_material, wall_material        a name of MATERIALS (or of the table
                                        given as Settings.building_materials)

Only cells that are buildings in the scene (DSM - DEM above the threshold)
take these values; a footprint that covers ground does not change the ground.
A wall belongs to the higher of the two cells it stands between, so every
facade takes the properties of its own building.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Constructions, outside first (thickness m, conductivity W m-1 K-1, density kg m-3, specific heat J kg-1 K-1).
# Typical values, not surveyed.
_INSULATION = {"thickness": 0.10, "conductivity": 0.04, "density": 30.0, "specific_heat": 1000.0}
_GYPSUM = {"thickness": 0.013, "conductivity": 0.16, "density": 800.0, "specific_heat": 1090.0}
MATERIALS = {
    "wall": {
        "brick": [{"thickness": 0.30, "conductivity": 0.84, "density": 1700.0, "specific_heat": 800.0}],
        "concrete": [{"thickness": 0.20, "conductivity": 1.7, "density": 2300.0, "specific_heat": 880.0}],
        "stucco_insulated": [{"thickness": 0.025, "conductivity": 0.70, "density": 1850.0, "specific_heat": 840.0},
                             dict(_INSULATION, thickness=0.09), _GYPSUM],
        "wood_insulated": [{"thickness": 0.022, "conductivity": 0.17, "density": 700.0, "specific_heat": 1870.0},
                           _INSULATION, _GYPSUM],
        "glass": [{"thickness": 0.010, "conductivity": 1.0, "density": 2500.0, "specific_heat": 840.0}],
    },
    "roof": {
        "concrete": [{"thickness": 0.20, "conductivity": 1.7, "density": 2300.0, "specific_heat": 880.0}],
        "concrete_insulated": [{"thickness": 0.01, "conductivity": 0.17, "density": 1100.0, "specific_heat": 1000.0},
                               _INSULATION,
                               {"thickness": 0.15, "conductivity": 1.7, "density": 2300.0, "specific_heat": 880.0}],
        "shingle_insulated": [{"thickness": 0.02, "conductivity": 0.15, "density": 700.0, "specific_heat": 1300.0},
                              dict(_INSULATION, thickness=0.15)],
        "metal_insulated": [{"thickness": 0.005, "conductivity": 45.0, "density": 7800.0, "specific_heat": 480.0},
                            _INSULATION],
    },
}
COLUMNS = ["roof_albedo", "wall_albedo", "roof_emissivity", "wall_emissivity", "roof_material", "wall_material"]
FIRST_CODE = 100            # material codes of buildings (land-cover codes of the ground stay below)


def read_buildings(buildings, building_table, transform, crs, shape, onto):
    """Building-id raster (0: none) on the domain grid and the table indexed
    by id. ``onto(path)``: resamples a raster to the grid (nearest)."""
    if building_table is not None:
        ids = np.nan_to_num(onto(buildings), nan=0.0).astype(np.int64)
        table = pd.read_csv(building_table)
        if "building_id" not in table:
            raise ValueError("the building table needs the column building_id")
        table = table.set_index("building_id")
    else:
        import geopandas as gpd
        from rasterio.features import rasterize
        footprints = gpd.read_file(buildings).to_crs(crs)
        footprints = footprints[footprints.geometry.notna() & ~footprints.geometry.is_empty].reset_index(drop=True)
        footprints.index = footprints.index + 1                              # id 0 = no building
        pairs = [(geometry, int(i)) for i, geometry in footprints.geometry.items()]
        ids = rasterize(pairs, out_shape=shape, transform=transform, fill=0, dtype="int32").astype(np.int64)
        table = pd.DataFrame(footprints.drop(columns="geometry"))
    unknown = [c for c in table.columns if c.endswith(("_albedo", "_emissivity", "_material")) and c not in COLUMNS]
    if unknown:
        raise ValueError(f"unknown property columns {unknown}; known: {COLUMNS}")
    return ids, table[[c for c in COLUMNS if c in table.columns]]


def building_kwargs(ids, table, building, materials=None):
    """Keyword arguments of SurfaceModel from the id raster, the table and
    the scene's building mask: albedo, emissivity and material rasters ("top"
    on roofs, "wall") and the roof and wall constructions by code. Returns
    (kwargs, summary); cells without a value are NaN (-1 for materials)."""
    library = {kind: {**MATERIALS[kind], **(materials or {}).get(kind, {})} for kind in ("wall", "roof")}
    ids = np.where(building, ids, 0)
    known = np.isin(ids, table.index.to_numpy()) & (ids > 0)
    lookup = pd.Series(np.arange(len(table)), index=table.index)
    row = np.where(known, lookup.reindex(ids.ravel()).fillna(0).to_numpy().reshape(ids.shape), 0).astype(int)
    out = {"albedo_rasters": {}, "emissivity_rasters": {}, "material_rasters": {}, "layers": {}}
    for part, key in (("roof", "top"), ("wall", "wall")):
        for prop in ("albedo", "emissivity"):
            column = f"{part}_{prop}"
            if column in table:
                values = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
                if np.nanmin(values, initial=0.0) < 0 or np.nanmax(values, initial=1.0) > 1:
                    raise ValueError(f"{column} must be between 0 and 1")
                out[f"{prop}_rasters"][key] = np.where(known, values[row], np.nan)
        column = f"{part}_material"
        if column in table:
            names = [None if pd.isna(n) else n for n in table[column]]          # pandas 3 strings: NaN, not None
            used = sorted({str(n).strip() for n in names if n is not None and str(n).strip()})
            missing = [n for n in used if n not in library[part]]
            if missing:
                raise ValueError(f"unknown {part} materials {missing}; known: {sorted(library[part])}")
            code = {name: FIRST_CODE + i for i, name in enumerate(used)}
            per_row = np.array([code.get(str(n).strip(), -1) if n is not None else -1 for n in names])
            out["material_rasters"][key] = np.where(known, per_row[row], -1)
            out["layers"][part] = {code[name]: library[part][name] for name in used}
    summary = {"buildings_in_table": int(len(table)), "buildings_in_domain": int(np.unique(ids[known]).size),
               "building_cells": int(building.sum()), "cells_with_properties": int(known.sum())}
    return {k: v for k, v in out.items() if v}, summary
