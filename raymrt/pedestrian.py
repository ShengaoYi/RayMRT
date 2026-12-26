"""Radiation at pedestrian points.

For every point, rays over the whole sphere are traced once and the element
each ray ends on is stored (as for the surfaces). At any time the radiance
arriving along a ray is the radiosity of that element divided by pi
(Lambertian surfaces), the sky radiance, or that of the ground outside. The
six sensor fluxes and the sphere mean are weighted sums over the rays.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch
from ._perf import OPT

from .device import ray_batch
from .geometry import GROUND
from .rays import SKY, sphere_directions, sun_direction, trace
from .visibility import SKY_ID, Visibility, pack, targets_along, view_fractions


def sensor_weights(n_mu, n_phi, dtype=torch.float64, device="cpu"):
    """Weights (D, 7) that turn the radiance of the directions of
    rays.sphere_directions into the six sensor fluxes and the sphere mean.
    Each direction stands for its bin of the sphere; the weight is the exact
    integral of the sensor's cosine over the bin, so a uniform radiance L
    gives exactly pi * L on every sensor."""
    if n_mu % 2 or n_phi % 4:
        raise ValueError("n_mu must be even and n_phi a multiple of 4")
    edges_mu = 1 - torch.arange(n_mu + 1, dtype=torch.float64) * 2 / n_mu
    edges_phi = torch.arange(n_phi + 1, dtype=torch.float64) * 2 * math.pi / n_phi
    primitive = lambda m: 0.5 * (m * torch.sqrt(torch.clamp(1 - m ** 2, min=0)) + torch.asin(torch.clamp(m, -1, 1)))
    lateral = (primitive(edges_mu[:-1]) - primitive(edges_mu[1:]))[:, None]              # integral of sin(zenith) dmu
    vertical = (0.5 * (edges_mu[:-1] ** 2 - edges_mu[1:] ** 2))[:, None]                  # integral of mu dmu
    cos_phi = (torch.sin(edges_phi[1:]) - torch.sin(edges_phi[:-1]))[None, :]             # integral of cos(phi) dphi
    sin_phi = (torch.cos(edges_phi[:-1]) - torch.cos(edges_phi[1:]))[None, :]
    d_phi, d_mu = 2 * math.pi / n_phi, 2.0 / n_mu
    ones = torch.ones((n_mu, n_phi), dtype=torch.float64)
    columns = [torch.clamp(vertical, min=0) * d_phi * ones, torch.clamp(-vertical, min=0) * d_phi * ones,   # up, down
               lateral * torch.clamp(-sin_phi, min=0), lateral * torch.clamp(cos_phi, min=0),              # north, east
               lateral * torch.clamp(sin_phi, min=0), lateral * torch.clamp(-cos_phi, min=0),              # south, west
               ones * d_mu * d_phi / 4]                                                                    # sphere
    return torch.stack([c.reshape(-1) for c in columns], dim=1).to(dtype).to(device)


class Pedestrians:
    """``points``: (P, 2) array of x, y in metres (default: the centre of
    every ground cell). The points are ``height`` metres above the surface of
    the cell they are in."""

    @property
    def table(self):
        """Materialize packed ids only for diagnostics and single-field consumers."""
        if self._high is None:
            return self._table
        return ((self._high.int() << 16) | (self._table.int() & 65535)) - 2

    @table.setter
    def table(self, ids):
        self._table, self._high = ids, None

    def _pack_targets(self):
        # -2 and -1 are exterior and sky. Larger scenes retain int32.
        if self._table.dtype == torch.int32 and self.scene.n_elements <= (1 << 24) - 2:
            ids = self._table + 2
            self._table = ids.to(torch.int16)
            self._high = (ids >> 16).to(torch.uint8)

    def __init__(self, scene, points=None, height=1.1, n_mu=16, n_phi=32, max_rays=None, volume_crowns=False):
        self.scene = scene
        dtype, device = scene.dtype, scene.device
        if points is None:
            cells = (scene.kind[:scene.n_top] == GROUND).nonzero(as_tuple=True)[0]
            rows, cols = cells // scene.cols, cells % scene.cols
            points = torch.stack([(cols + 0.5) * scene.res, (rows + 0.5) * scene.res], -1)
        if not torch.is_tensor(points):
            points = np.asarray(points, dtype=float)
        xy = torch.as_tensor(points, dtype=dtype, device=device)
        cols = torch.clamp(torch.floor(xy[:, 0] / scene.res).long(), 0, scene.cols - 1)
        rows = torch.clamp(torch.floor(xy[:, 1] / scene.res).long(), 0, scene.rows - 1)
        self.origins = torch.cat([xy, (scene.height[rows, cols] + height)[:, None]], dim=1)
        self.n_points = xy.shape[0]
        key = (n_mu, n_phi, dtype, device)
        if "static" in OPT:
            if not hasattr(scene, "_ped_geometry"):
                scene._ped_geometry = {}
            if key not in scene._ped_geometry:
                scene._ped_geometry[key] = (sphere_directions(n_mu, n_phi, dtype=dtype, device=device),
                                             sensor_weights(n_mu, n_phi, dtype, device))
            self.directions, self.weights = scene._ped_geometry[key]
        else:
            self.directions = sphere_directions(n_mu, n_phi, dtype=dtype, device=device)
            self.weights = sensor_weights(n_mu, n_phi, dtype, device)
        d = self.directions.shape[0]
        # Both sentinels and every valid element must fit, without quantising a physical value.
        id_type = torch.int16 if ("small_ids" in OPT and scene.n_elements <= 32768 and
                                  xy.is_cuda and "sparse" not in OPT) else torch.int32
        self.table = torch.empty((self.n_points, d), dtype=id_type, device=device)
        trees = scene.n_tree > 0                  # crowns: the tree a ray crosses and the share that passes
        self.volume_crowns = volume_crowns and trees
        self.crown_terms = []
        self.crown = torch.full((self.n_points, d), -1, dtype=id_type, device=device) if trees and not self.volume_crowns else None
        self.through = torch.full((self.n_points, d), 255, dtype=torch.uint8, device=device) if trees else None
        per_chunk = max(1, (max_rays or ray_batch(device)) // d)
        if self.volume_crowns:
            self.through = torch.empty_like(self.table, dtype=dtype)
            per_chunk = min(per_chunk, max(1, 250000 // d))
        grid = not self.volume_crowns and "grid_rays" in OPT and xy.is_cuda and bool(os.getenv("RAYMRT_LIB"))
        if grid and "bounded" in OPT:
            limit = 1048576 if "ray_blocks" in OPT and "hit_ids" in OPT and scene.voxel == 1.0 else 262144
            per_chunk = min(per_chunk, max(1, limit // d))
        for start in range(0, self.n_points, per_chunk):
            part = self.origins[start:start + per_chunk]
            rays = (part, self.directions) if grid else (part[:, None, :].expand(-1, d, 3).reshape(-1, 3),
                    self.directions[None].expand(part.shape[0], d, 3).reshape(-1, 3))
            rows = slice(start, start + per_chunk)
            if self.volume_crowns:
                from .crown_radiation import intercepted
                # Reduce paths directly to seven sensor contributions per point/column.
                ids, parts = [], []

                def record(ray, col, before, depth):
                    ids.append((ray // d + start) * scene.n_tree + col)
                    parts.append((ray % d, intercepted(before, depth)))

                target, _, t = targets_along(scene, *rays, crowns=True, on_segment=record)
                self.table[rows] = target.view(-1, d)
                self.through[rows] = t.view(-1, d)
                if ids:
                    key, inverse = torch.unique(torch.cat(ids), return_inverse=True)
                    if len(key):
                        direction, fraction = (torch.cat(v) for v in zip(*parts))
                        value = t.new_zeros((len(key), 7))
                        for j in range(7):
                            value[:, j].index_add_(0, inverse, fraction * self.weights[direction, j])
                        self.crown_terms.append((key // scene.n_tree, key % scene.n_tree, value))
            elif trees:
                a, b, c = pack(targets_along(scene, *rays, crowns=True, grid=grid))
                self.table[rows], self.crown[rows], self.through[rows] = (x.reshape(part.shape[0], d) for x in (a, b, c))
            else:
                self.table[rows] = targets_along(scene, *rays, grid=grid).reshape(part.shape[0], d).to(torch.int32)
        self._crown_map = None
        self._pair = (not self.volume_crowns and "pair" in OPT and "cuda_light" in OPT and self.table.is_cuda
                      and d == 512 and 0 < self.table.numel() < 2**31 and "sparse" not in OPT)
        if trees and self._pair and "crown_bits" in OPT:
            self._compress()
        self._sparse = not self.volume_crowns and "sparse" in OPT and scene.n_elements < 2**31-2
        if self._sparse:
            self._sky = (self.table == SKY_ID).to(dtype)
            if trees:
                self._hit = (self.through.flatten() < 255).nonzero(as_tuple=True)[0]
                self._pass = self.through.flatten()[self._hit].to(dtype) / 255.0
                self._tree = self.crown.flatten()[self._hit] + 2
                self._sky.view(-1)[self._hit] *= self._pass

        if self._pair and "ids24" in OPT:
            self._pack_targets()

    def _compress(self):
        # Preserve even crowns with 255 transmission. Index by warp and lane.
        if "ray_blocks" in OPT and self.crown.is_cuda:
            from ._native import compact_crowns
            self._crown_map, self.crown, self.through = compact_crowns(self.crown, self.through)
            return
        live = ((self.crown >= 0) | (self.through != 255)).reshape(-1,32)
        hit = live.flatten().nonzero(as_tuple=True)[0]
        width = self.crown.element_size() + 1
        if len(hit)*width + len(live)*8 >= live.numel()*width:
            return
        bit = torch.arange(32,device=live.device,dtype=torch.int32)
        mask = (live.int() << bit).sum(1,dtype=torch.int32)
        count = live.sum(1,dtype=torch.int32)
        offset = count.cumsum(0,dtype=torch.int32) - count
        self._crown_map = torch.stack((mask,offset),dim=1)
        self.crown = self.crown.flatten().index_select(0,hit)
        self.through = self.through.flatten().index_select(0,hit)

    def dense_crowns(self):
        """Lossless materialisation for diagnostics and the legacy single-field API."""
        if self._crown_map is None:
            return self.crown, self.through
        table = self.table
        bit = torch.arange(32,device=table.device,dtype=torch.int32)
        mask = ((self._crown_map[:,0,None] >> bit) & 1).bool().reshape_as(table)
        trees = torch.full_like(table,-1)
        passing = torch.full_like(table,255,dtype=torch.uint8)
        trees[mask], passing[mask] = self.crown, self.through
        return trees, passing

    def _paired(self, sw, lw, f):
        from ._native import cuda_pair
        cached = f.get("_shared_sky")
        if cached is not None and cached[0] is self.directions:
            return cuda_pair(self,sw,lw,cached[1],cached[2],"sensors" in OPT and sw.dtype == torch.float64)
        sky = f.get("sky_radiance")
        sky_s = (sky(self.directions) if sky is not None else
                 sw.new_full((512,),float(f["diffuse_horizontal"])/math.pi))
        sky_l = lw.new_full((512,),float(f["sky_longwave"])/math.pi)
        return cuda_pair(self,sw,lw,sky_s,sky_l,"sensors" in OPT and sw.dtype == torch.float64)

    def fluxes(self, radiosity, exterior=0.0, sky_horizontal=0.0, sky_radiance=None):
        """Sensor fluxes (P, 7) from surfaces with ``radiosity`` (per element),
        the ground outside (``exterior`` radiosity) and the sky: isotropic
        with horizontal irradiance ``sky_horizontal``, or ``sky_radiance``, a
        function of unit directions."""
        return self._integrate(self._extend(radiosity, exterior), sky_horizontal, sky_radiance)

    def _extend(self, radiosity, exterior):
        scene = self.scene
        return torch.cat([torch.as_tensor([float(exterior), 0.0], dtype=scene.dtype, device=scene.device),
                          radiosity]) / math.pi

    def _integrate(self, extended, sky_horizontal, sky_radiance=None):
        scene = self.scene
        if self._high is not None or self._crown_map is not None:
            from copy import copy
            dense = copy(self)
            dense.table = self.table
            dense.crown, dense.through = dense.dense_crowns()
            dense._crown_map = None
            return dense._integrate(extended, sky_horizontal, sky_radiance)
        if self.volume_crowns:
            radiance = extended[self.table.long() + 2] * self.through
            sky = (self.table == SKY_ID).to(scene.dtype) * self.through
            if sky_radiance is None:
                radiance = radiance + sky * (float(sky_horizontal) / math.pi)
            else:
                radiance = radiance + sky * sky_radiance(self.directions)[None, :]
            flux = radiance @ self.weights
            for point, col, weight in self.crown_terms:
                flux.index_add_(0, point, weight * extended[scene.tree_start + 2 * col + 2, None])
            return flux
        if "cuda_light" in OPT and extended.is_cuda and 0 < self.table.numel() < 2**31-256:
            from ._native import cuda_light
            values = (sky_radiance(self.directions) if sky_radiance is not None else
                      extended.new_full((self.table.shape[1],), float(sky_horizontal) / math.pi))
            # FP32 uses the original matrix product to preserve its summation order.
            if ("sensors" in OPT and extended.dtype == torch.float64 and self.table.shape[1] == 512
                    and not extended.requires_grad):
                return cuda_light(self, extended, values, reduce=True)
            return cuda_light(self, extended, values) @ self.weights
        if "light" in OPT and extended.device.type == "cpu" and not extended.requires_grad:
            from ._gather import integrate
            values = (sky_radiance(self.directions) if sky_radiance is not None else
                      extended.new_full((self.table.shape[1],), float(sky_horizontal) / math.pi))
            return integrate(self, extended, values) @ self.weights
        if self._sparse:
            flat = extended.index_select(0, self.table.flatten() + 2)
            if self.through is not None:
                passing = self._pass
                flat[self._hit] = (passing * flat[self._hit] +
                                   (1 - passing) * extended.index_select(0, self._tree))
            radiance, sky = flat.view_as(self.table), self._sky
        else:
            radiance = extended[self.table.long() + 2]                                         # (P, D)
            sky = (self.table == SKY_ID).to(scene.dtype)
            if self.through is not None:              # behind crowns: dimmed; the rest of the ray sees the tree
                passing = self.through.to(scene.dtype) / 255.0
                radiance = passing * radiance + (1 - passing) * extended[self.crown.long() + 2]
                sky = sky * passing
        if sky_radiance is None:
            radiance = radiance + sky * (float(sky_horizontal) / math.pi)
        else:
            radiance = radiance + sky * sky_radiance(self.directions)[None, :]
        return radiance @ self.weights

    def sunlit(self, altitude, azimuth):
        """Share of the direct beam that reaches the point: 1 in the open, 0
        behind a building, in between behind tree crowns."""
        return self._sunlit(self.origins, altitude, azimuth)

    def _sunlit(self, origins, altitude, azimuth):
        if altitude <= 0:
            return torch.zeros(len(origins), dtype=self.scene.dtype, device=self.scene.device)
        sun = sun_direction(altitude, azimuth, dtype=self.scene.dtype, device=self.scene.device)
        kind, _, _, _, depth, _, _ = trace(self.scene, origins, sun.expand_as(origins), crowns=True)
        return (kind == SKY).to(self.scene.dtype) * torch.exp(-depth)

    def view_fractions(self):
        """Share of the sphere (by solid angle) that every point sees as sky,
        ground, roof, wall, tree and exterior ground."""
        if self.volume_crowns:
            return view_fractions(self.scene, Visibility(self.table, self.crown, self.through * 255))
        table = self.table if self.through is None else Visibility(self.table, *self.dense_crowns())
        return view_fractions(self.scene, table)

    def from_model(self, fluxes):
        """Shortwave (diffuse + reflected) and longwave sensor fluxes and the
        sunlit flag from the ``fluxes`` of model.SurfaceModel after a step
        (numpy arrays)."""
        forcing = fluxes["forcing"]
        k = self.fluxes(fluxes["shortwave_radiosity"], fluxes["shortwave_exterior"], forcing["diffuse_horizontal"],
                        forcing.get("sky_radiance"))
        lw = self.fluxes(fluxes["longwave_radiosity"], fluxes["longwave_exterior"], forcing["sky_longwave"])
        lit = self.sunlit(forcing["altitude"], forcing["azimuth"])
        return k.cpu().numpy(), lw.cpu().numpy(), lit.cpu().numpy()

    @staticmethod
    def batched(walkers, fluxes, max_direct=None, six=None):
        """Same scene, ordered batches. Only direct rays use the larger work space."""
        if not walkers:
            return
        if "separate" in OPT:
            for w in walkers:
                yield w.from_model(fluxes)
            return
        first = walkers[0]
        f = fluxes["forcing"]
        sw = first._extend(fluxes["shortwave_radiosity"], fluxes["shortwave_exterior"])
        lw = first._extend(fluxes["longwave_radiosity"], fluxes["longwave_exterior"])
        limit = max_direct or min(1_000_000, ray_batch(first.scene.device))
        stream = "ped_stream" in OPT and "pack" in OPT and sw.is_cuda and six is not None
        if stream and first._pair and f.get("sky_radiance") is None:
            f = dict(f, _shared_sky=(first.directions,
                     sw.new_full((512,),float(f["diffuse_horizontal"])/math.pi),
                     lw.new_full((512,),float(f["sky_longwave"])/math.pi)))
        pipeline = stream and sum(w.n_points for w in walkers) > limit
        pending = None
        i = 0
        while i < len(walkers):
            j, count = i + 1, walkers[i].n_points
            while j < len(walkers) and count + walkers[j].n_points <= limit:
                count += walkers[j].n_points
                j += 1
            group = walkers[i:j]
            origins = torch.cat([w.origins for w in group]) if j > i + 1 else group[0].origins
            lit = first._sunlit(origins, f["altitude"], f["azimuth"])
            if "pack" in OPT:
                # One contiguous transfer per group; keep CPU body arithmetic unchanged.
                rows = [w._paired(sw,lw,f) if w._pair else (w._integrate(sw, f["diffuse_horizontal"], f.get("sky_radiance")),
                         w._integrate(lw, f["sky_longwave"])) for w in group]
                k = torch.cat([r[0] for r in rows])
                l = torch.cat([r[1] for r in rows])
                if six is not None:
                    from ._native import gpu_body
                    if pipeline:
                        read = gpu_body(k,l,lit,f,*six,defer=True)
                        if pending is not None:
                            yield from _ready(*pending)
                        pending = group,read
                        i = j
                        continue
                    values, tm = gpu_body(k, l, lit, f, *six)
                else:
                    values = torch.cat([k, l, lit[:, None]], dim=1).cpu().numpy()
                start = 0
                for w in group:
                    chunk = values[start:start+w.n_points]
                    if six is not None:
                        yield chunk[:, :2], chunk[:, 2:4], chunk[:, 4], tm[start:start+w.n_points], chunk[:, 5]
                    else:
                        yield chunk[:, :7], chunk[:, 7:14], chunk[:, 14]
                    start += w.n_points
                i = j
                continue
            start = 0
            for w in group:
                k = w._integrate(sw, f["diffuse_horizontal"], f.get("sky_radiance"))
                l = w._integrate(lw, f["sky_longwave"])
                yield k.cpu().numpy(), l.cpu().numpy(), lit[start:start + w.n_points].cpu().numpy()
                start += w.n_points
            i = j
        if pending is not None:
            yield from _ready(*pending)


def _ready(group, read):
    values, tm = read()
    start = 0
    for w in group:
        end = start + w.n_points
        chunk = values[start:end]
        yield chunk[:, :2], chunk[:, 2:4], chunk[:, 4], tm[start:end], chunk[:, 5]
        start = end
