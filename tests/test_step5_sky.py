"""Step 5: the anisotropic (Perez) sky."""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt.sky import PerezSky  # noqa: E402
from raymrt.verification import CanyonCase, step4_points, step5_open_ground, step5_static  # noqa: E402


def test_sky_is_scaled_to_the_diffuse_horizontal_irradiance_and_peaks_at_the_sun():
    sky = PerezSky(800.0, 120.0, 60.0, 180.0, 197)
    mu = (np.arange(600) + 0.5) / 600
    phi = (np.arange(1200) + 0.5) / 1200 * 2 * np.pi
    sin_t = np.sqrt(1 - mu ** 2)[:, None]
    grid = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), np.broadcast_to(mu[:, None], (600, 1200))], axis=-1)
    horizontal = (sky(grid) * mu[:, None]).sum() * (1 / 600) * (2 * np.pi / 1200)
    assert abs(horizontal / 120.0 - 1) < 1e-3
    alt = math.radians(60.0)
    towards = np.array([[0.0, math.cos(alt), math.sin(alt)]])            # the sun is in the south (+y)
    away = np.array([[0.0, -math.cos(alt), math.sin(alt)]])
    assert sky(towards)[0] > 5 * sky(away)[0]
    assert sky(np.array([[0.0, 0.0, -1.0]]))[0] == 0.0


def test_open_ground_receives_the_diffuse_irradiance():
    assert max(abs(v) for v in step5_open_ground().values()) < 0.02


def test_canyon_with_perez_sky_matches_reference():
    case = CanyonCase(height=12.0, length_factor=20)
    result = step5_static(case, 0.6, 35.0, 120.0, step4_points(case))
    model, exact = result["absorbed"]
    for strips in case.exact.groups.values():
        assert abs((model - exact)[strips].mean()) < 3.0 and np.abs(model - exact)[strips].max() < 10.0
    # the anisotropy matters here: the wall facing the sun gains
    assert (exact - result["isotropic"][0])[case.exact.groups["wall A"]].mean() > 5.0
    model, exact = result["sensors"]
    assert np.abs(model - exact).max() < 8.0
