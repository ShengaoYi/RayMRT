"""Wind step 6: the coupling helpers (element wind, linearity, UTCI wind, free-convection floor)."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.geometry import FACE_NEIGHBOUR, GROUND, WALL, Scene  # noqa: E402
from raymrt.wind import WindGrid, balance, power_law, zone_field  # noqa: E402
from raymrt.wind.coupling import (WindTable, centre_speed, convective_coefficient, convective_velocity,  # noqa: E402
                                  effective_wind, element_speed, utci_wind)


def block_scene():
    h = np.zeros((40, 60))
    h[15:25, 25:35] = 9.0
    return h, Scene(h, res=1.0)


def test_field_is_linear_in_reference_wind():
    h, _ = block_scene()
    grid = WindGrid(h, 1.0)
    fields = []
    for v in (1.0, 3.0):
        u, vv, w, _ = balance(grid, *zone_field(grid, power_law(v, 10.0, 0.2), 250.0)[:3], tol=1e-11)
        fields.append(centre_speed(grid, u, vv, w))
    ok = np.isfinite(fields[0])
    assert np.max(np.abs(fields[1][ok] - 3 * fields[0][ok])) < 1e-8


def test_every_element_gets_a_wind_and_walls_look_into_the_air():
    h, scene = block_scene()
    grid = WindGrid(h, 1.0)
    u, v, w, _ = balance(grid, *zone_field(grid, power_law(2.0, 10.0, 0.2), 270.0)[:3])
    field = centre_speed(grid, u, v, w)
    speed = element_speed(scene, grid, field)
    assert np.all(np.isfinite(speed)) and np.all(speed >= 0)
    walls = np.nonzero(scene.kind_np == WALL)[0] - scene.n_top
    off = np.array(FACE_NEIGHBOUR)[scene.wall_face[walls]]
    across = h[scene.wall_row[walls] + off[:, 0], scene.wall_col[walls] + off[:, 1]]
    assert np.all(across < scene.wall_z_lo[walls] + 1e-9)          # the sampled cell is air at that height
    far = 0                                                         # an upstream ground cell, far from the block
    expected = float(power_law(2.0, 10.0, 0.2)(np.array([1.5]))[0])
    assert scene.kind_np[far] == GROUND and abs(speed[far] - expected) < 0.15 * expected


def test_table_scales_and_interpolates():
    h, scene = block_scene()
    table = WindTable(scene, h, lambda v: power_law(v, 10.0, 0.2), directions=4, tol=1e-10)
    el, _ = table.at(2.5, 90.0)
    assert np.allclose(el, 2.5 * table.element[1])
    mid, _ = table.at(1.0, 45.0)
    assert np.allclose(mid, 0.5 * (table.element[0] + table.element[1]))


def test_utci_wind_and_free_convection_floor():
    assert abs(utci_wind(1.0) - math.log(1000) / math.log(170)) < 1e-12
    assert utci_wind(0.1) == 0.5
    h = convective_coefficient(np.array([0.0, 0.0, 3.0]), np.array([27.0, 27.0, 27.0]),
                               np.array([GROUND, WALL, GROUND]), floor="free")
    assert np.isclose(h[0], max(5.8, 1.52 * 3.0)) and np.isclose(h[1], max(5.8, 1.31 * 3.0))
    assert np.isclose(h[2], 5.8 + 4.1 * 3.0)


def test_convective_gusts():
    assert convective_velocity(-50.0, 30.0) == 0.0                      # no gusts when the surface cools the air
    w = convective_velocity(200.0, 40.0, 1500.0)
    rho_cp = 97000.0 / (287.05 * 313.15) * 1005.0
    assert abs(w - (9.81 / 313.15 * 200.0 / rho_cp * 1500.0) ** (1 / 3)) < 1e-12 and 1.5 < w < 2.5
    assert np.allclose(effective_wind(np.array([0.0, 3.0]), 2.0, 0.8), [1.6, math.hypot(3.0, 1.6)])
    assert np.allclose(effective_wind(np.array([1.0]), 0.0), [1.0])
