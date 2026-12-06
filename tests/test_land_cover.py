"""Constructions per cell from a material / land-cover raster."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.geometry import GROUND, Scene  # noqa: E402
from raymrt.model import SurfaceModel, land_cover  # noqa: E402


def street():
    height = np.zeros((20, 30))
    height[:, 0:6], height[:, 24:30] = 8.0, 8.0
    return Scene(height)


def test_land_cover_gives_each_cell_its_material():
    scene = street()
    cover = np.zeros((20, 30), dtype=int)
    cover[:, 6:9], cover[:, 9:21], cover[:, 21:24] = 2, 1, 5          # sidewalk, road, grass verge
    model = SurfaceModel(scene, 4, 8, **land_cover(cover))
    top = model.albedo[:scene.n_top].reshape(20, 30)
    assert torch.allclose(top[:, 7], torch.tensor(0.30, dtype=scene.dtype))
    assert torch.allclose(top[:, 15], torch.tensor(0.12, dtype=scene.dtype))
    assert torch.allclose(top[:, 22], torch.tensor(0.22, dtype=scene.dtype))
    assert float(top[5, 2]) == 0.15                                      # roofs keep the default
    ids, solver = model.parts[GROUND]
    codes = model.material_code[ids]
    assert set(torch.unique(codes).tolist()) == {1, 2, 5}
    # the constructions differ: heat capacity of the outermost cells
    capacity = lambda code: float(solver.capacity[codes == code][:, 0].mean())
    assert capacity(1) != capacity(2) != capacity(5)


def test_concrete_stays_cooler_than_asphalt_in_the_sun():
    scene = Scene(np.zeros((10, 20)))
    cover = np.ones((10, 20), dtype=int)
    cover[:, 10:] = 2
    model = SurfaceModel(scene, 4, 8, **land_cover(cover))
    for hour in range(6):
        model.step(1800.0, 60.0, 180.0, 800.0, 120.0, 30.0, 380.0)
    t = model.temperature[:scene.n_top].reshape(10, 20)
    assert float(t[5, 3]) > float(t[5, 16]) + 3.0


def test_unknown_codes_are_refused():
    scene = street()
    with pytest.raises(ValueError):
        SurfaceModel(scene, 4, 8, material_rasters={"top": np.full((20, 30), 7)})


def test_convection_per_element():
    """h_out as one value per element: a uniform tensor equals the number;
    a larger value on the walls cools only the walls in the sun."""
    import torch
    from raymrt.geometry import WALL, Scene
    from raymrt.model import SurfaceModel
    height = np.zeros((12, 12))
    height[4:8, 4:8] = 6.0
    scene = Scene(height, building=height > 0)
    runs = {}
    for name in ("number", "uniform", "walls"):
        model = SurfaceModel(scene, 4, 8)
        h = {"number": 10.0, "uniform": torch.full((scene.n_elements,), 10.0, dtype=scene.dtype),
             "walls": torch.where(scene.kind == WALL, 30.0, 10.0).to(scene.dtype)}[name]
        for _ in range(4):
            model.step(900.0, 50.0, 180.0, 800.0, 100.0, 25.0, 380.0, h_out=h)
        runs[name] = model.temperature.clone()
    assert torch.allclose(runs["number"], runs["uniform"])
    wall = scene.kind == WALL
    assert runs["walls"][wall].mean() < runs["number"][wall].mean() - 0.5
    assert torch.allclose(runs["walls"][~wall], runs["number"][~wall], atol=0.5)
