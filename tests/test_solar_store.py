"""Validate cache capacity and exact reuse without large allocations or a GPU."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
import pytest

from raymrt import runner
from raymrt.geometry import Scene
from raymrt.model import SurfaceModel


def test_large_opt_in_and_memory_guard(monkeypatch):
    scene = SimpleNamespace(n_elements=7524727, dtype=torch.float32, device='cuda:0')
    model = SimpleNamespace(scene=scene, volume_crowns=False)
    monkeypatch.setattr(runner, 'OPT', {'repeat'})
    runner._setup_solar_cache(model)
    assert not hasattr(model, '_repeat_sw')
    monkeypatch.setattr(runner, 'OPT', {'repeat', 'solar_store'})
    for name in ('memory_allocated', 'memory_reserved'):
        monkeypatch.setattr(torch.cuda, name, lambda device: 0)
    for free, limit in ((5, 0), (7, 8), (12, 17)):
        monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (free << 30, 45 << 30))
        runner._setup_solar_cache(model)
        assert model._repeat_limit == limit and not model._repeat_sw
        model._repeat_sw['old'] = 1
    volume = SimpleNamespace(scene=scene, volume_crowns=True)
    runner._setup_solar_cache(volume)
    assert not hasattr(volume, '_repeat_sw')


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('limit', [0, 1, 24])
def test_repeat_matches_recomputed_fluxes(dtype, limit):
    height = np.zeros((8, 8))
    height[3:5, 3:5] = 4
    scene = Scene(height, res=1.0, dtype=dtype)
    a, b = [SurfaceModel(scene, 4, 8, direct_cache={}, albedo_angular=0.4,
                         anisotropic_sky=True) for _ in range(2)]
    b._repeat_limit = limit
    b._repeat_sw = {}
    b.shortwave_step = Mock(wraps=b.shortwave_step)
    for _ in range(3):
        for beam in (800., 550.):
            for model in (a, b):
                model.step(600., 55., 180., beam, 100., 30., 400., day_of_year=185)
            assert torch.equal(a.temperature, b.temperature)
            for key, value in a.fluxes.items():
                if torch.is_tensor(value):
                    assert torch.equal(value, b.fluxes[key]), key
            assert len(b._repeat_sw) <= limit
    expected = 6 - min(limit, 2) * 2
    # FP64 stores only after its first beam-pattern cache hit.
    assert b.shortwave_step.call_count == expected + int(dtype == torch.float64 and limit > 1)
