"""Wind step 3: empirical zones follow the URock rules."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.wind import checks_zones  # noqa: E402


def test_zone_lengths_match_formulas_to_a_cell():
    for row in checks_zones.check_zone_sizes():
        for key in ("Lf", "Lr", "Lw"):
            assert abs(row[f"{key} code"] - row[f"{key} formula"]) < 1e-9
            assert abs(row[f"{key} on raster"] - row[f"{key} formula"]) <= 1.0, (row["case"], key)
        assert abs(row["Hcm on raster"] - row["Hcm formula"]) <= 1.0


def test_wind_factors_match_formulas():
    for row in checks_zones.check_wind_factors():
        assert row["max |along - formula| (m/s)"] < 1e-9, row
        assert row["max |w - formula| (m/s)"] < 1e-9, row


def test_turning_raster_and_wind_together():
    for row in checks_zones.check_rotation():
        assert row["max |speed difference| (m/s)"] < 1e-9
        assert row["cells with a different zone"] == 0


def test_street_canyon_recirculates():
    rows = checks_zones.check_canyon(directions=(270.0, 240.0))
    for row in rows:
        assert row["canyon cells"] > 0
        assert row["balanced: w near upwind wall"] > 0 > row["balanced: w near downwind wall"]
        assert row["balanced: u at 1.5 m, mid-canyon"] < 0
    assert rows[0]["max |along - formula| (initial)"] < 1e-9
    assert rows[1]["max |along - formula| (initial)"] < 0.05       # oblique: strips of res/4


def test_profiles_and_morphology():
    rows = {r["check"]: r["value"] for r in checks_zones.check_profiles()}
    assert rows["Hanna-Britter continuity at lambda_f = 0.05"] < 1e-6
    assert rows["Hanna-Britter continuity at lambda_f = 0.15"] < 1e-6
    assert rows["urban profile jump at H_r (m/s)"] < 1e-9
    assert abs(rows["lambda_f of 6 x 6 cubes (exact 0.25)"] - 0.25) < 1e-12
    assert abs(rows["H_r of the cubes (exact 10)"] - 10) < 1e-9


def test_vegetation_factor():
    for row in checks_zones.check_vegetation():
        assert np.isclose(row["built-up: code"], row["built-up: formula"])
        assert np.isclose(row["open: code"], row["open: formula"])


def test_tree_wake():
    """Behind a tree the wind is reduced by the QES isolated-tree deficit, and only there."""
    from raymrt.wind import WindGrid, power_law, zone_field
    from raymrt.wind.zones import TREE_WAKE_USTAR, tree_wake

    ny, nx, H = 41, 140, 8.0
    top = np.zeros((ny, nx))
    top[19:22, 20:23] = H                                              # a 3 m x 3 m crown, wind from the west
    z = np.arange(0.5, 20.0, 1.0)
    f = tree_wake(z, top, top > 0, 1.0, 1.0, 0.0)
    k = 3                                                              # z = 3.5 m, close to the wake centre H / 2
    assert np.all(f[:, :, :20] == 1.0) and np.all(f[:, 19:22, 20:23] == 1.0)     # upwind and the crown itself
    origin = 23.0 - 0.5 * min(3.0, H)
    for col, tol in ((24, 1e-12), (60, 1e-12), (100, 1e-12)):
        xh = (col + 0.5 - origin) / H
        c = TREE_WAKE_USTAR * (9.33 - 0.63 * xh if xh < 7.77 else 90.68 * xh ** -1.48)
        B = 0.05 * xh + 2.12 if xh < 7.77 else 1.70 * xh ** 0.19
        q = ((z[k] - 0.5 * H) / ((B - 1.15) * H)) ** 2
        assert abs(f[k, 20, col] - (1 - c * np.exp(-q / 0.083))) < tol
    assert 0.5 < f[k, 20, 24] < 0.56 and f[k, 20, 24] < f[k, 20, 60] < f[k, 20, 100] < 1   # recovers downwind
    assert np.all(f[:, :, int(origin + 11 * H) + 2:] == 1.0)           # nothing beyond 11 tree heights
    assert np.all(f[z > 1.4 * H] == 1.0) and f.min() > 0.5
    two = top.copy()
    two[19:22, 30:33] = H                                              # a second tree in the wake of the first
    f2 = tree_wake(z, two, two > 0, 1.0, 1.0, 0.0)
    assert f2.min() >= f.min() - 1e-12                                 # overlapping wakes: the larger deficit, not the product
    grid = WindGrid(np.zeros((ny, nx)), 1.0)
    args = dict(canopy_top=top, canopy_base=np.where(top > 0, 2.0, 0.0), z0=0.05)
    with_wake = zone_field(grid, power_law(3.0, 10.0, 0.2), 270.0, **args)[3]["along"]
    without = zone_field(grid, power_law(3.0, 10.0, 0.2), 270.0, zones=(), **args)[3]["along"]
    assert np.allclose(with_wake, without * tree_wake(grid.z_np, top, top > 0, 1.0, 1.0, 0.0))


def test_channel_flow_splits_at_a_t_junction():
    """Optional "channel" zone: a street along the wind ends at a long block across it;
    in the cross street in front of that block the wind turns along the street, away from the jet."""
    from raymrt.wind import WindGrid, power_law, zone_field
    h = np.zeros((80, 90))
    h[10:34, 20:40] = 10.0                       # two upstream blocks with a 12 m street between them (rows 34-45)
    h[46:70, 20:40] = 10.0
    h[5:75, 50:60] = 10.0                        # the long block across the wind, 10 m behind them
    grid = WindGrid(h, 1.0)
    prof = power_law(3.0, 10.0, 0.2)
    base = zone_field(grid, prof, 270.0)[3]
    ch = zone_field(grid, prof, 270.0, zones=("displacement", "vortex", "cavity", "wake", "rooftop", "canyon",
                                             "channel"))[3]
    canyon = base["zone"] == 6
    same = ~canyon
    assert np.array_equal(base["cross"][same], ch["cross"][same])        # only canyon cells change
    assert np.array_equal(base["along"], ch["along"]) and np.array_equal(base["zone"], ch["zone"])
    k = 2                                                                 # z = 2.5 m
    north = ch["cross"][k, 20:30, 41:49]                                  # cross street in front of the north block
    south = ch["cross"][k, 50:60, 41:49]
    # wind from the west: e_perp = (-cv, cu) points north on the raster (row 0 north) ... the jet comes in at rows 34-45
    assert np.sign(north[np.abs(north) > 1e-6]).mean() == -np.sign(south[np.abs(south) > 1e-6]).mean()
    assert np.abs(north).max() > 0.3 * float(prof(np.array([2.5]))[0])
