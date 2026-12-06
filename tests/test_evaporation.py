"""Latent heat of grass (conduction.WallConduction.set_evaporation)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from raymrt.conduction import GAMMA, RHO_CP, SBC, WallConduction, saturation_vapour_pressure  # noqa: E402
from raymrt.geometry import Scene  # noqa: E402
from raymrt.model import MOIST_SOIL, SurfaceModel, land_cover  # noqa: E402


def soil(n=3):
    return WallConduction.from_layers({0: MOIST_SOIL}, torch.zeros(n, dtype=torch.long), 0.95,
                                      dtype=torch.float64, h_out=12.0, h_in=0.0, max_substep=300.0,
                                      newton_iterations=6)


def test_energy_closes_and_follows_the_resistance_form():
    wall = soil(3)
    wall.set_evaporation(torch.tensor([False, True, True]), rew=torch.tensor([1.0, 1.0, 0.2]))
    wall.reset(25.0)
    ta, ea = 30.0, 1.2
    for _ in range(400):                          # 100 h of the same forcing: steady state
        t0 = wall.advance(900.0, 600.0, 380.0, ta, vapour_pressure=ea, daytime=True)
    t = t0.double()
    es, _ = saturation_vapour_pressure(t)
    r_a = RHO_CP / 12.0
    r_s = torch.tensor([np.inf, 50.0, 50.0 / 0.5])
    expected = torch.where(torch.isfinite(r_s), RHO_CP / GAMMA * (es - ea) / (r_a + r_s), torch.zeros(3))
    assert torch.allclose(wall.latent, expected, rtol=1e-3, atol=0.05)
    balance = 600.0 + 0.95 * 380.0 - 0.95 * SBC * (t + 273.15) ** 4 - 12.0 * (t - ta) - wall.latent - wall.conducted_in
    assert balance.abs().max() < 1.0                       # W m-2 (adiabatic bottom: conduction -> 0)
    assert t[0] > t[2] > t[1] + 2.0                         # dry > half-dry > wet
    assert 150 < wall.latent[1] < 600


def test_grass_is_cooler_and_needs_humidity():
    height = np.zeros((10, 10))
    scene = Scene(height)
    cover = np.ones((10, 10))
    cover[:, 5:] = 5                                        # grass on the east half
    kwargs = land_cover(cover)
    assert set(kwargs["evaporation"]) == {5}
    model = SurfaceModel(scene, 4, 8, **kwargs)
    with pytest.raises(ValueError, match="vapour pressure"):
        model.step(3600.0, 60.0, 180.0, 800.0, 100.0, 30.0, 380.0, h_out=12.0)
    model = SurfaceModel(scene, 4, 8, **kwargs)
    dry = SurfaceModel(scene, 4, 8, **{**kwargs, "evaporation": {}})
    for m in (model, dry):
        for _ in range(6):
            m.step(3600.0, 60.0, 180.0, 800.0, 100.0, 30.0, 380.0, h_out=12.0, relative_humidity=30.0)
    wet_grass = float(model.temperature[:100].reshape(10, 10)[:, 5:].mean())
    dry_grass = float(dry.temperature[:100].reshape(10, 10)[:, 5:].mean())
    asphalt = float(model.temperature[:100].reshape(10, 10)[:, :5].mean())
    assert wet_grass < dry_grass - 5.0 and wet_grass < asphalt - 5.0
    assert abs(float(dry.temperature[:100].reshape(10, 10)[:, :5].mean()) - asphalt) < 0.01   # asphalt unaffected
