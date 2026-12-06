"""Step 4: pedestrian sensor fluxes and Tmrt against the exact canyon reference."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.body import mean_radiant_temperature  # noqa: E402
from raymrt.pedestrian import sensor_weights  # noqa: E402
from raymrt.verification import BODIES, CanyonCase, step4_points, step4_static  # noqa: E402


def test_sensor_weights_integrate_a_uniform_field_exactly():
    assert np.allclose(sensor_weights(16, 32).sum(dim=0).numpy(), np.pi, atol=1e-12)


def test_uniform_enclosure_gives_its_own_temperature():
    flux = np.full((1, 7), 5.67051e-8 * 300.0 ** 4)             # black surroundings at 300 K, no sun
    for body in BODIES:
        assert abs(mean_radiant_temperature(0 * flux, flux, 0.0, 0.0, 0.0, [0.0], body)[0] - 26.85) < 1e-9


def test_canyon_pedestrians_match_exact_reference():
    case = CanyonCase(height=12.0, length_factor=20)
    result = step4_static(case, wall_albedo=0.6, altitude=60.0, azimuth=90.0, pedestrians=step4_points(case))
    assert np.array_equal(*result["sunlit"])
    for wave in ("shortwave", "longwave"):
        model, exact = result[wave]
        assert np.abs(model - exact).max() < 6.0                 # W m-2, each sensor at each point
    for body in BODIES:
        model, exact = result[f"tmrt_{body}"]
        assert np.abs(model - exact).max() < 0.5                 # K
