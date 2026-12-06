"""Per-building albedo, emissivity and materials from a table (raymrt/buildings.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raymrt.buildings import MATERIALS  # noqa: E402
from raymrt.geometry import ROOF, WALL  # noqa: E402
from raymrt.met import prepare_forcing, read_met  # noqa: E402
from raymrt.rasters import build_scene, read_domain  # noqa: E402
from raymrt.runner import Settings, _model_kwargs, run  # noqa: E402
from raymrt.model import SurfaceModel  # noqa: E402

CRS = "EPSG:32612"
TRANSFORM = from_origin(400000.0, 3700000.0, 1.0, 1.0)


def _write(path, data, dtype="float32"):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1, dtype=dtype,
                       crs=CRS, transform=TRANSFORM, nodata=0 if dtype != "float32" else -9999) as out:
        out.write(data.astype(dtype), 1)


def _files(folder):
    """Two 8 m blocks, west (id 1) and east (id 2), 10 m apart."""
    dem = np.full((30, 40), 100.0)
    dsm = dem.copy()
    dsm[10:20, 5:15] += 8.0
    dsm[10:20, 25:35] += 8.0
    ids = np.zeros((30, 40))
    ids[8:22, 3:17] = 1                       # footprints a little larger than the blocks: must not touch the ground
    ids[8:22, 23:37] = 2
    _write(folder / "dsm.tif", dsm)
    _write(folder / "dem.tif", dem)
    _write(folder / "ids.tif", ids, "int32")
    pd.DataFrame({"building_id": [1, 2, 7], "roof_albedo": [0.70, None, 0.5], "wall_albedo": [0.60, 0.10, 0.5],
                  "wall_emissivity": [None, 0.80, 0.9], "roof_material": ["metal_insulated", "concrete", None],
                  "wall_material": ["wood_insulated", None, None]}).to_csv(folder / "buildings.csv", index=False)
    return folder / "dsm.tif", folder / "dem.tif", folder / "ids.tif", folder / "buildings.csv"


def _model(domain):
    scene, _ = build_scene(domain)
    kwargs = _model_kwargs(domain, scene, Settings())
    summary = kwargs.pop("_building_summary")
    return scene, SurfaceModel(scene, 4, 8, **kwargs), summary


def test_table_values_land_on_the_right_buildings(tmp_path):
    dsm, dem, ids, table = _files(tmp_path)
    scene, model, summary = _model(read_domain(dsm, dem, buildings=ids, building_table=table))
    assert summary["buildings_in_domain"] == 2 and summary["cells_with_properties"] == summary["building_cells"] == 200
    top = lambda values: values[:scene.n_top].reshape(scene.rows, scene.cols).cpu().numpy()
    albedo = top(model.albedo)
    assert np.allclose(albedo[10:20, 5:15], 0.70) and np.allclose(albedo[10:20, 25:35], 0.15)     # empty cell: default
    assert np.allclose(albedo[9, 4], 0.15) and np.allclose(albedo[15, 20], 0.15)                  # ground untouched
    wall = scene.kind == WALL
    west = wall & (scene.centre[:, 0] < 20)
    assert bool(west.any()) and bool((wall & ~west).any())
    assert np.allclose(model.albedo[west].cpu(), 0.60) and np.allclose(model.albedo[wall & ~west].cpu(), 0.10)
    assert np.allclose(model.emissivity[west].cpu(), 0.90) and np.allclose(model.emissivity[wall & ~west].cpu(), 0.80)
    codes = model.material_code
    assert len(set(codes[west].tolist())) == 1 and int(codes[west][0]) >= 100            # wood_insulated
    assert set(codes[wall & ~west].tolist()) == {-1}                                     # default wall
    roof = scene.kind == ROOF
    assert len(set(codes[roof].tolist())) == 2                                           # metal, concrete


def test_footprints_with_attributes_give_the_same(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    dsm, dem, ids, table = _files(tmp_path)
    frame = gpd.GeoDataFrame({"roof_albedo": [0.70, None], "wall_albedo": [0.60, 0.10],
                              "wall_emissivity": [None, 0.80], "roof_material": ["metal_insulated", "concrete"],
                              "wall_material": ["wood_insulated", None], "name": ["a", "b"]},
                             geometry=[box(400003, 3699978, 400017, 3699992), box(400023, 3699978, 400037, 3699992)],
                             crs=CRS)
    frame.to_file(tmp_path / "footprints.gpkg", driver="GPKG")
    _, from_table, _ = _model(read_domain(dsm, dem, buildings=ids, building_table=table))
    _, from_vector, _ = _model(read_domain(dsm, dem, buildings=tmp_path / "footprints.gpkg"))
    assert np.allclose(from_table.albedo.cpu(), from_vector.albedo.cpu())
    assert np.allclose(from_table.emissivity.cpu(), from_vector.emissivity.cpu())
    assert (from_table.material_code == from_vector.material_code).all()


def test_unknown_material_is_an_error_and_a_white_roof_is_cooler(tmp_path):
    dsm, dem, ids, table = _files(tmp_path)
    bad = pd.read_csv(table)
    bad.loc[0, "wall_material"] = "marble"
    bad.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="unknown wall materials"):
        _model(read_domain(dsm, dem, buildings=ids, building_table=tmp_path / "bad.csv"))
    assert "brick" in MATERIALS["wall"] and "concrete" in MATERIALS["roof"]
    # the same roof construction on both, only the albedo differs
    pd.DataFrame({"building_id": [1, 2], "roof_albedo": [0.70, 0.10],
                  "roof_material": ["concrete", "concrete"]}).to_csv(tmp_path / "roofs.csv", index=False)
    hours = np.arange(24) + 0.5
    pd.DataFrame({"time": pd.date_range("2020-08-18 00:30", periods=24, freq="h").strftime("%Y-%m-%d %H:%M"),
                  "ta": 32.0, "rh": 25.0, "wind": 2.0,
                  "kdown": np.clip(1000 * np.sin(np.pi * (hours - 5.5) / 14), 0, None)}).to_csv(tmp_path / "met.csv",
                                                                                               index=False)
    domain = read_domain(dsm, dem, buildings=ids, building_table=tmp_path / "roofs.csv")
    forcing = prepare_forcing(read_met(tmp_path / "met.csv", "America/Phoenix"), 33.45, -112.07)
    settings = Settings(n_theta=4, n_phi=8, n_mu=8, n_phi_pedestrian=16, spinup_days=0, output_hours=[13],
                        timezone="America/Phoenix", stride=4)
    lines = []
    result = run(domain, forcing, settings, log=lines.append)
    assert any("per-building properties: 2 buildings" in line for line in lines)
    roof = result["maps"]["tsurf"][0]
    assert roof[15, 10] < roof[15, 30] - 8.0                                # white roof at 13 h
