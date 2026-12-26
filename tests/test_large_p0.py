from types import SimpleNamespace
import torch
from raymrt.pedestrian import Pedestrians
from raymrt._geometry_cache import GeometryCache

def test_target_planes():
    w = object.__new__(Pedestrians)
    ids = torch.tensor([[-2,-1,0,32766,65534,65535,2**23,2**24-3]],dtype=torch.int32)
    for n in (2**24-2,2**24-1):
        w.scene = SimpleNamespace(n_elements=n)
        w.table = ids
        w._pack_targets()
        assert (w._high is not None) == (n == 2**24-2)
        assert torch.equal(w.table,ids)

def test_guard_mutation():
    cache = GeometryCache(readonly_callbacks=True)
    build = lambda: torch.arange(6)
    first = cache.visibility('a',build)
    first.add_(1)
    assert torch.equal(cache.visibility('a',build),build())
    assert cache.surface_hits==0

def test_cached_targets_and_crowns():
    import numpy as np
    from raymrt.geometry import Scene
    scene = Scene(np.zeros((8,8)),canopy_top=np.ones((8,8))*5,canopy_base=np.ones((8,8))*2)
    xy = np.array([[2.,2.],[3.,4.]])
    w = Pedestrians(scene,xy)
    ids = w.table.clone()
    values = torch.arange(scene.n_elements,dtype=scene.dtype)
    original = w.fluxes(values,1.,5.)
    w._compress()
    w._pack_targets()
    assert torch.equal(w.table,ids)
    assert torch.equal(original,w.fluxes(values,1.,5.))
    cache = GeometryCache(readonly_callbacks=True)
    cache.visibility('a',lambda: ids)
    first = cache.pedestrians(scene,xy,(),2,lambda:[w])[0]
    assert first is not w
    first._high.zero_()
    cache.visibility('a',lambda:ids.clone())
    assert cache.surface_hits==0
