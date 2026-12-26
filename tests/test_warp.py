"""Exercise native target lookup with CPU compilation and both precision modes."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
import torch

from raymrt.geometry import Scene
from raymrt.rays import sphere_directions
from raymrt import visibility


@pytest.fixture(scope='module')
def host_lib(tmp_path_factory):
    compiler = shutil.which('clang++') or shutil.which('g++')
    if compiler is None:
        pytest.skip("C++17 compiler unavailable")
    source = Path(__file__).resolve().parents[1] / 'raymrt' / 'march.cu'
    lib = tmp_path_factory.mktemp('ray') / 'march.so'
    subprocess.run([compiler, '-x', 'c++', '-std=c++17', '-O3', '-ffp-contract=off',
                    '-fPIC', '-shared', str(source), '-o', str(lib)], check=True)
    return str(lib)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('voxel', [1., .75])
@pytest.mark.parametrize('grid', [False, True])
def test_target_ids(host_lib, monkeypatch, dtype, voxel, grid):
    monkeypatch.setenv('RAYMRT_LIB', host_lib)
    h = np.zeros((9, 10))
    h[:, 6:8] = 5
    h[3, 2] = .25
    top = np.zeros_like(h)
    top[2:7, 3:5] = 4
    scene = Scene(h, dtype=dtype, voxel=voxel, canopy_top=top, canopy_base=top / 4)
    p = torch.tensor([[1.5, 4.5, z] for z in (-.1, 0., .5, 1., 2.999999, 3., 4., 5., 6.)], dtype=dtype)
    axes = torch.eye(3, dtype=dtype)
    d = torch.cat([sphere_directions(16, 32, dtype), axes, -axes])
    rays = (p, d) if grid else (p.repeat_interleave(len(d), 0), d.repeat(len(p), 1))
    monkeypatch.setattr(visibility, 'OPT', set())
    expected = visibility.targets_along(scene, *rays, grid=grid, crowns=True)
    assert all((expected[0] == sentinel).any() for sentinel in (-2, -1))
    assert (expected[0] >= scene.n_top).any() and (expected[1] >= scene.tree_start).any()
    monkeypatch.setattr(visibility, 'OPT', {'hit_ids'})
    actual = visibility.targets_along(scene, *rays, grid=grid, crowns=True)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    assert torch.equal(visibility.targets_along(scene, *rays, grid=grid), expected[0])
