import numpy as np
import pytest
import torch
from raymrt.geometry import Scene
from raymrt.rays import trace, sun_direction
from raymrt.pedestrian import Pedestrians


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('res', [1., 0.7])
def test_ray_outputs(dtype, res, monkeypatch):
    pytest.importorskip("numba")
    rng = np.random.default_rng(29)
    h = rng.choice([0., 0., 0., 3.5, 6.], (27, 31))
    top = rng.uniform(3, 8, h.shape)
    sc = Scene(h, res=res, dtype=dtype, canopy_top=top, canopy_base=top*0.4)
    xyz = torch.tensor(rng.uniform([-1,-1,0], [31*res+1,27*res+1,10], (5000,3)), dtype=dtype)
    vec = torch.tensor(rng.normal(size=xyz.shape), dtype=dtype)
    vec /= vec.norm(dim=1,keepdim=True)
    vec[:4] = torch.tensor([[0,0,1],[0,0,-1],[1,0,0],[1,1,0]])
    xyz[:4] = torch.tensor([1.,1.,2.])
    for d in [vec, sun_direction(3, 255, dtype).expand_as(xyz)]:
        monkeypatch.setenv("RAYMRT_CPU_TRACE", "torch")
        ref = trace(sc, xyz, d, True)
        monkeypatch.setenv("RAYMRT_CPU_TRACE", "numba")
        for x,y in zip(ref, trace(sc,xyz,d,True)):
            assert torch.equal(x,y), (x.dtype, (x!=y).sum())


def test_direct_groups():
    sc = Scene(np.zeros((8,8)))
    ws = [Pedestrians(sc, [[i+.5,1.5]], n_mu=4,n_phi=8) for i in range(5)]
    rs = torch.arange(sc.n_elements,dtype=sc.dtype)
    for alt in [-1, 4]:
        f = dict(shortwave_radiosity=rs, shortwave_exterior=3.,longwave_radiosity=rs+5,
                 longwave_exterior=9.,forcing=dict(altitude=alt,azimuth=250,diffuse_horizontal=40.,sky_longwave=370.))
        result = list(Pedestrians.batched(ws,f,max_direct=2))
        assert len(result) == len(ws)
        for w, values in zip(ws,result):
            for x,y in zip(w.from_model(f),values):
                np.testing.assert_array_equal(x,y)
