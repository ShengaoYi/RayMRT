from dataclasses import replace

import numpy as np
import pytest
import torch
from affine import Affine
from raymrt import runner
from raymrt._geometry_cache import GeometryCache, geometry_key
from raymrt.rasters import Domain, build_scene
from raymrt.visibility import as_visibility


def example(trees=True):
    h = np.zeros((5,6))
    h[1,1] = 4.
    canopy = np.zeros_like(h) if trees else None
    if trees:
        canopy[2:4,2] = 6.
    domain = Domain(h,np.zeros_like(h),Affine.identity(),None,canopy)
    cfg = runner.Settings(n_theta=2,n_phi=4)
    return domain,cfg


def load(path,dom,cfg,xy=None):
    scene,_ = build_scene(dom,device='cpu')
    cache = GeometryCache(directory=path)
    table = cache.visibility(geometry_key(dom,scene,cfg),lambda:runner._visibility(scene,cfg,None))
    if xy is None:
        xy = np.array([[2.5,3.5],[3.5,3.5]])
    args = (cfg.pedestrian_height,4,8)
    walkers = cache.pedestrians(scene,xy,args,1,
        lambda:[runner.Pedestrians(scene,p[None],*args) for p in xy])
    return cache, table, walkers


@pytest.mark.parametrize('trees',[True,False])
def test_reload(tmp_path,trees):
    dom,cfg = example(trees)
    c,t,w = load(tmp_path,dom,cfg)
    assert c.disk_pedestrian_hits==c.disk_surface_hits==0
    c,u,v = load(tmp_path,replace(dom,albedo=dom.dem+.3),cfg)
    assert c.disk_pedestrian_hits==c.disk_surface_hits==1
    for a,b in zip(as_visibility(t),as_visibility(u)):
        assert a is b is None or torch.equal(a,b)
    for a,b in zip(w,v):
        assert a.scene is not b.scene
        for k,x in vars(a).items():
            if torch.is_tensor(x):
                assert torch.equal(x,getattr(b,k))
    v[0]._table.zero_()
    c,_,v = load(tmp_path,dom,cfg)
    assert torch.equal(v[0].table,w[0].table)
    c,_,_ = load(tmp_path,dom,replace(cfg,pedestrian_height=1.4))
    assert c.disk_surface_hits==1 and c.disk_pedestrian_hits==0
    c,_,_ = load(tmp_path,dom,cfg,np.array([[3.5,2.5]]))
    assert c.disk_surface_hits==1 and c.disk_pedestrian_hits==0
    (dom.trees if trees else dom.dsm)[0,0] = 5.
    c,_,_ = load(tmp_path,dom,cfg)
    assert c.disk_surface_hits==c.disk_pedestrian_hits==0


def test_corruption(tmp_path):
    dom,cfg = example()
    load(tmp_path,dom,cfg)
    surface = next(tmp_path.glob('surface-*'))
    data = bytearray(surface.read_bytes())
    data[2] ^= 1
    surface.write_bytes(data)
    next(tmp_path.glob('ped-*')).write_bytes(b'cut')
    with pytest.warns(UserWarning,match='Rebuilding'):
        c,_,_ = load(tmp_path,dom,cfg)
    assert c.disk_surface_hits==c.disk_pedestrian_hits==0
    c,_,_ = load(tmp_path,dom,cfg)
    assert c.disk_surface_hits==c.disk_pedestrian_hits==1
