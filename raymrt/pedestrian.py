"""Radiation at pedestrian points.

For every point, rays over the whole sphere are traced once and the element
each ray ends on is stored (as for the surfaces). At any time the radiance
arriving along a ray is the radiosity of that element divided by pi
(Lambertian surfaces), the sky radiance, or that of the ground outside. The
six sensor fluxes and the sphere mean are weighted sums over the rays.
"""

from __future__ import annotations

import math

import numpy as np
import torch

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

    def __init__(self, scene, points=None, height=1.1, n_mu=16, n_phi=32, max_rays=None):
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
        self.directions = sphere_directions(n_mu, n_phi, dtype=dtype, device=device)
        d = self.directions.shape[0]
        self.table = torch.empty((self.n_points, d), dtype=torch.int32, device=device)
        trees = scene.n_tree > 0                  # crowns: the tree a ray crosses and the share that passes
        self.crown = torch.full((self.n_points, d), -1, dtype=torch.int32, device=device) if trees else None
        self.through = torch.full((self.n_points, d), 255, dtype=torch.uint8, device=device) if trees else None
        per_chunk = max(1, (max_rays or ray_batch(device)) // d)
        for start in range(0, self.n_points, per_chunk):
            part = self.origins[start:start + per_chunk]
            rays = (part[:, None, :].expand(-1, d, 3).reshape(-1, 3),
                    self.directions[None].expand(part.shape[0], d, 3).reshape(-1, 3))
            rows = slice(start, start + per_chunk)
            if trees:
                a, b, c = pack(targets_along(scene, *rays, crowns=True))
                self.table[rows], self.crown[rows], self.through[rows] = (x.reshape(part.shape[0], d) for x in (a, b, c))
            else:
                self.table[rows] = targets_along(scene, *rays).reshape(part.shape[0], d).to(torch.int32)
        self.weights = sensor_weights(n_mu, n_phi, dtype, device)

    def fluxes(self, radiosity, exterior=0.0, sky_horizontal=0.0, sky_radiance=None):
        """Sensor fluxes (P, 7) from surfaces with ``radiosity`` (per element),
        the ground outside (``exterior`` radiosity) and the sky: isotropic
        with horizontal irradiance ``sky_horizontal``, or ``sky_radiance``, a
        function of unit directions."""
        scene = self.scene
        extended = torch.cat([torch.as_tensor([float(exterior), 0.0], dtype=scene.dtype, device=scene.device),
                              radiosity]) / math.pi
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
        if altitude <= 0:
            return torch.zeros(self.n_points, dtype=self.scene.dtype, device=self.scene.device)
        sun = sun_direction(altitude, azimuth, dtype=self.scene.dtype, device=self.scene.device)
        kind, _, _, _, depth, _, _ = trace(self.scene, self.origins, sun.expand_as(self.origins), crowns=True)
        return (kind == SKY).to(self.scene.dtype) * torch.exp(-depth)

    def view_fractions(self):
        """Share of the sphere (by solid angle) that every point sees as sky,
        ground, roof, wall, tree and exterior ground."""
        table = self.table if self.through is None else Visibility(self.table, self.crown, self.through)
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
