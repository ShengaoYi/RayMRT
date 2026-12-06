"""Step 2: radiation on the visibility table against exact solutions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.verification import CanyonCase, step2_budget  # noqa: E402


def test_canyon_matches_exact_strip_solution():
    case = CanyonCase(height=12.0)                    # H/W = 1, 256 directions
    shortwave = case.shortwave(wall_albedo=0.6, altitude=60.0, azimuth=90.0)
    for bias, rmse, mean in case.errors(shortwave["absorbed"]).values():
        assert abs(bias) < 3.0 and rmse < 10.0        # W m-2, of some hundred
    longwave = case.longwave()
    for bias, rmse, mean in case.errors(longwave["incident"]).values():
        assert abs(bias) < 2.0 and rmse < 3.0         # W m-2, of about 500


def test_power_is_conserved_on_a_random_block():
    budget = step2_budget()
    assert abs(budget["residual / arriving"]) < 0.005
    assert abs(budget["direct power / (I sin(alt) * area)"] - 1) < 0.01
    assert budget["isothermal longwave: max |net| (W m-2)"] < 1e-3
