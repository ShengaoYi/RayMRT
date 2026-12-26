import pytest
import torch
from raymrt import _exchange


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("limit,tol",[(1,0.),(4,0.),(5,0.),(13,0.),(20,0.08),(20,0.002)])
def test_tail_first_converged(monkeypatch,dtype,limit,tol):
    class View:
        calls=0
        def _gather_extended(self,values):
            self.calls+=1
            return values[2:]
    v=torch.ones(9,dtype=dtype)
    owner=View()
    args=(owner,v,v,v,v*0.5,v*0.,0.,tol,limit,False)
    monkeypatch.setattr(_exchange,"OPT",set())
    ref=_exchange.solve(*args)
    owner.calls=0
    monkeypatch.setattr(_exchange,"OPT",{"lw_tail"})
    got=_exchange.solve(*args)
    assert got[2]==ref[2]
    assert all(torch.equal(a,b) for a,b in zip(ref[:2],got[:2]))
    assert owner.calls==got[2]
