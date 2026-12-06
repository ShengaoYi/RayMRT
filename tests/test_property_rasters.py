"""Albedo and emissivity per building from rasters."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.geometry import GROUND, ROOF, WALL, Scene  # noqa: E402
from raymrt.model import SurfaceModel  # noqa: E402


def two_buildings():
    height = np.zeros((30, 40))
    height[10:20, 5:15], height[10:20, 25:35] = 8.0, 12.0
    return Scene(height)


def test_each_building_gets_its_own_values():
    scene = two_buildings()
    wall = np.full((30, 40), np.nan)
    wall[10:20, 5:15] = 0.6                                   # the left building only
    top = np.full((30, 40), np.nan)
    top[10:20, 25:35], top[0:5, :] = 0.7, 0.3                 # the right roof, and a strip of ground
    model = SurfaceModel(scene, 4, 8, albedo={"wall": 0.2, "roof": 0.15, "ground": 0.15},
                         albedo_rasters={"top": top, "wall": wall}, emissivity_rasters={"wall": np.where(wall > 0, 0.8, np.nan)})
    left = torch.as_tensor(scene.wall_col < 20)
    walls = model.albedo[scene.n_top:scene.tree_start]
    assert torch.all(walls[left] == 0.6) and torch.all(walls[~left] == 0.2)
    tops = model.albedo[:scene.n_top].reshape(30, 40)
    assert torch.all(tops[10:20, 25:35] == 0.7) and torch.all(tops[10:20, 5:15] == 0.15)
    assert torch.all(tops[0:5] == 0.3) and float(tops[25, 20]) == 0.15
    emissivity = model.emissivity[scene.n_top:scene.tree_start]
    assert torch.all(emissivity[left] == 0.8) and torch.all(emissivity[~left] == 0.9)
    # the conduction solver of the walls uses the same emissivities
    assert torch.equal(model.parts[WALL][1].emissivity, emissivity)
    assert set(model.parts) == {GROUND, ROOF, WALL}


def test_uniform_rasters_equal_scalars_and_brighter_walls_absorb_less():
    scene = two_buildings()
    args = (1200.0, 50.0, 140.0, 800.0, 120.0, 30.0, 380.0)
    plain = SurfaceModel(scene, 4, 8, albedo={"wall": 0.5})
    same = SurfaceModel(scene, 4, 8, albedo_rasters={"wall": np.full((30, 40), 0.5)}, table=plain.radiation.table)
    assert torch.equal(plain.step(*args), same.step(*args))
    wall = np.full((30, 40), np.nan)
    wall[10:20, 5:15] = 0.8
    bright = SurfaceModel(scene, 4, 8, albedo={"wall": 0.5}, albedo_rasters={"wall": wall}, table=plain.radiation.table)
    bright.step(*args)
    left = torch.as_tensor(scene.wall_col < 20)
    absorbed = lambda m: m.fluxes["shortwave_absorbed"][scene.n_top:scene.tree_start]
    assert float(absorbed(bright)[left].mean()) < 0.5 * float(absorbed(plain)[left].mean())


def test_bad_rasters_are_refused():
    scene = two_buildings()
    with pytest.raises(ValueError):
        SurfaceModel(scene, 4, 8, albedo_rasters={"top": np.zeros((3, 3))})
    with pytest.raises(ValueError):
        SurfaceModel(scene, 4, 8, albedo_rasters={"roof": np.zeros((30, 40))})
    with pytest.raises(ValueError):
        SurfaceModel(scene, 4, 8, albedo_rasters={"wall": np.full((30, 40), 1.4)})
