"""One-entry in-memory visibility cache for sequential calls on the same stream."""
import copy
import hashlib
import os

import torch
import numpy as np

from .visibility import as_visibility
from ._perf import OPT


def geometry_key(domain, scene, cfg):
    digest = hashlib.sha256()
    for value in (domain.dsm, domain.dem, domain.trees, domain.tree_base,
                  cfg.leaf_area_density, cfg.extinction_coefficient):
        if value is None:
            digest.update(b"none")
            continue
        a = np.ascontiguousarray(value)
        digest.update(repr((a.dtype.str, a.shape)).encode())
        digest.update(a.tobytes())
    stream = None
    if scene.height.is_cuda:
        stream = torch.cuda.current_stream(scene.height.device).cuda_stream
    return (digest.digest(), scene.height.device, stream, scene.dtype, domain.res,
            cfg.building_threshold, cfg.min_tree_height, cfg.trunk_fraction, cfg.min_crown_base,
            cfg.slanted_walls, cfg.n_theta, cfg.n_phi, scene.n_elements,
            os.getenv("RAYMRT_LIB"), os.getenv("RAYMRT_CPU_TRACE"), OPT)


class GeometryCache:
    """Cache tables only. Never retain thermal state, radiation solutions, or forcing."""
    def __init__(self, *, readonly_callbacks=False, directory=None):
        self.directory = directory
        # Opt in only for observers that never modify geometry or retain mutable
        # aliases. Version counters also catch accidental in-place Torch writes.
        self.readonly_callbacks = readonly_callbacks
        self.clear()

    def clear(self):
        self._key = self._ped_key = self._table = self._walkers = None
        self._versions = None
        self.surface_hits = self.pedestrian_hits = 0
        self.disk_surface_hits = self.disk_pedestrian_hits = 0
        self._disk_key = None

    def visibility(self, key, build):
        if self._table is not None and self._versions != self._stamp():
            self.clear()
        if key != self._key:
            self._table = self._walkers = self._ped_key = self._key = None
            if self.directory is None:
                self._table = build()
            else:
                from ._disk import cached, fingerprint
                self._disk_key = fingerprint(key)
                self._table, hit = cached(self.directory,'surface-'+self._disk_key,key[1],build)
                self.disk_surface_hits += hit
            self._key = key
            self._versions = self._stamp()
        else:
            self.surface_hits += 1
        return self._table if torch.is_tensor(self._table) else copy.copy(self._table)

    def _stamp(self):
        def version(t):
            return (id(t), t._version)
        stamp = [version(t) for t in as_visibility(self._table) if t is not None]
        for w in self._walkers or ():
            stamp.extend(version(t) for t in vars(w).values() if torch.is_tensor(t))
        return stamp

    def pedestrians(self, scene, xy, args, chunk, build):
        key = (args, chunk, xy.shape, xy.dtype.str, hashlib.sha256(xy.tobytes()).digest())
        if key != self._ped_key:
            self._walkers = self._ped_key = None
            if self._disk_key is None:
                self._walkers = build()
            else:
                from ._disk import cached
                token = hashlib.sha256(repr((self._disk_key,key)).encode()).hexdigest()
                self._walkers, hit = cached(self.directory,'ped-'+token,scene.device,build,scene)
                self.disk_pedestrian_hits += hit
            self._ped_key = key
            self._versions = self._stamp()
        else:
            self.pedestrian_hits += 1
        walkers = [copy.copy(w) for w in self._walkers]
        for w in walkers:
            w.scene = scene
        return walkers
