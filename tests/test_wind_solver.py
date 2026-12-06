"""Wind steps 1-2: the mass-consistent solver against exact answers."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.wind import WindGrid, balance, initial_field, uniform  # noqa: E402
from raymrt.wind import checks  # noqa: E402
from raymrt.wind.profiles import components  # noqa: E402


def test_directions_follow_raster_convention():
    u, v = components(270.0)          # westerly: towards +x (east)
    assert abs(u - 1) < 1e-12 and abs(v) < 1e-12
    u, v = components(0.0)            # northerly: towards the south, +y
    assert abs(u) < 1e-12 and abs(v - 1) < 1e-12


def test_flat_ground_keeps_profile():
    assert checks.check_no_buildings()["max |change| (m/s)"] == 0.0


def test_balanced_field_has_no_divergence():
    row = checks.check_divergence(n=60, tols=(1e-9,))[0]
    assert row["max |div| before (1/s)"] > 1.0
    assert row["max |div| after (1/s)"] < 1e-7


def test_solid_faces_are_closed():
    h = np.zeros((30, 30))
    h[10:20, 10:20] = 8.0
    grid = WindGrid(h, 1.0)
    u, v, w, _ = balance(grid, *initial_field(grid, uniform(3.0), 300.0))
    ox, oy, oz = grid.open_np
    assert np.all(u.numpy()[~ox] == 0) and np.all(v.numpy()[~oy] == 0) and np.all(w.numpy()[~oz] == 0)
    assert np.all(w.numpy()[0] == 0)                       # ground


def test_solution_minimises_functional():
    for row in checks.check_variational(ratios=(0.1, 1.0, 10.0), n=40):
        assert abs(row["cos(change, test field)"]) < 1e-8
        assert row["smallest rise of E when perturbed"] > 0


def test_ratio_is_a_vertical_stretch():
    out = checks.check_ratio_scaling(ratio=4.0)
    assert out["max |u_r - u_1|"] < 1e-9 * out["max |u|"]
    assert out["max |w_r - sqrt(r) w_1|"] < 1e-9 * out["max |u|"]


def test_larger_ratio_sends_more_air_over():
    rows = checks.wall_table(ratios=(0.1, 1.0, 10.0))
    over = [r["share over the top"] for r in rows]
    assert over[0] < over[1] < over[2]


def test_hemisphere_matches_potential_flow():
    out = checks.check_hemisphere(radius_cells=6, domain_radii=5.0)
    assert out["rms error u (U)"] < 0.02 and out["rms error w (U)"] < 0.02
