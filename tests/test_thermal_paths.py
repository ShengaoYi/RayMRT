"""The graph's node-major schedule should match the reference even for a single iteration."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from raymrt import conduction, _layers
from raymrt.pedestrian import _ready


@pytest.mark.parametrize("dtype", [torch.float32,torch.float64])
@pytest.mark.parametrize("cells", [12,14])
@pytest.mark.parametrize("iterations", [1,2,4])
def test_layer_schedule(monkeypatch, dtype, cells, iterations):
    # Replace just the device primitive with the reference Thomas operator.
    def sweep(old,cd,diag,g,d0,r0,inside,surface):
        a, c = torch.zeros_like(old), torch.zeros_like(old)
        a[1:], c[:-1] = -g, -g
        rhs = cd * old
        rhs[0] = r0
        rhs[-1] += inside
        b = diag.clone()
        b[0] = d0
        out = conduction._thomas(a.T,b.T,c.T,rhs.T)
        return out[:,0] if surface else out.T.contiguous()
    monkeypatch.setattr(_layers,'solve',sweep)
    monkeypatch.setattr(conduction,'OPT',{'coeff'})
    rng = torch.Generator().manual_seed(904)
    def sample(*shape):
        return torch.rand(shape,dtype=dtype,generator=rng)
    solver = conduction.WallConduction(.01+.1*sample(17,cells),.2+sample(17,cells),
        1e6*(1+sample(17,cells)),.8+.15*sample(17),newton_iterations=iterations)
    solver.reset(25.)
    for dt in (300., 900., 600.):
        old = solver.temperature.T.contiguous()
        k,l,ta = 500*sample(17),400*sample(17),35*sample(17)
        solver.advance(dt,k,l,ta)
        cd,_,_,diag = solver._coeff
        args = (solver.h_in,old,cd.T.contiguous(),diag.T.contiguous(),solver.conductance.T.contiguous(),
                solver.emissivity,k+solver.emissivity*l,solver.h_out,ta,solver.t_in)
        actual = _layers.advance(args,int(dt/300),iterations)
        expected = solver.temperature,solver.conducted_in,solver.inner_flux,solver.latent
        assert all(torch.equal(a,b) for a,b in zip(actual,expected))


def test_ready_preserves_tail_and_outputs():
    maps = np.arange(48).reshape(8,6)
    tm = np.arange(8)+25
    group = [SimpleNamespace(n_points=n) for n in (3,4,1)]
    parts = list(_ready(group,lambda: (maps,tm)))
    assert [len(t[3]) for t in parts] == [3,4,1]
    for i,ref in enumerate((maps[:,:2],maps[:,2:4],maps[:,4],tm,maps[:,5])):
        assert np.array_equal(np.concatenate([item[i] for item in parts]),ref)
