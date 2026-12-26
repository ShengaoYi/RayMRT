"""RAD-01. Isotropic turbid columns, one physical unknown per canopy_index.

Internal rows are solid elements followed by columns. Only adapter vectors use
Scene's paired tree slots. No virtual face participates in the power sum.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import sparse

from .device import ray_batch
from .radiation import Radiation, SBC
from .rays import cosine_hemisphere, sphere_directions, spread_offsets, sun_direction, to_world
from .visibility import EXTERIOR_ID, SKY_ID, targets_along


def intercepted(prefix, segment):
    """Fraction removed on a segment in the direction of traversal."""
    return torch.exp(-prefix) * -torch.expm1(-segment)


def _box_rays(scene, sun, samples, limit, sides_only=False):
    """Incoming top and side apertures. Weights are projected m² per ray.

    Side strips start at the actual height of the border cell. Do not light
    the external face of a solid on the boundary of an edge-continued crop.
    """
    r, c, dx = scene.rows, scene.cols, scene.res
    kw = dict(dtype=scene.dtype, device=scene.device)
    offsets = spread_offsets(samples, seed=1, **kw)
    zmax = max(float(scene.height.max()), float(scene.canopy_top.max())) + 0.01 * dx
    levels = max(1, math.ceil((zmax - float(scene.height.min())) / dx))
    batch = max(1, limit // samples)
    for axis in ((0, 1) if sides_only else (2, 0, 1)):
        mu = float(sun[axis])
        if abs(mu) < 1e-12:
            continue
        if axis == 2:
            count = r * c
        else:
            edge = -1 if mu > 0 else 0
            base = scene.height[:, edge] if axis == 0 else scene.height[edge, :]
            count = len(base) * levels
            inside = (c if axis == 0 else r) * dx
            face = 0.
            if mu > 0:
                face = float(torch.nextafter(torch.tensor(inside, **kw), torch.tensor(0., **kw)))
        for start in range(0, count, batch):
            idx = torch.arange(start, min(start + batch, count), device=scene.device)[:, None]
            pos = torch.empty((len(idx), samples, 3), **kw)
            if axis == 2:
                pos[..., 0] = (idx % c + offsets[:, 0]) * dx
                pos[..., 1] = (idx // c + offsets[:, 1]) * dx
                pos[..., 2] = zmax
                weight = pos.new_full(pos.shape[:2], dx**2 * mu / samples)
            else:
                lo = base[idx // levels]
                dz = (zmax - lo) / levels
                pos[..., axis] = face
                pos[..., 1 - axis] = (idx // levels + offsets[:, 0]) * dx
                pos[..., 2] = lo + (idx % levels + offsets[:, 1]) * dz
                weight = (dz * (dx * abs(mu) / samples)).expand(-1, samples)
            yield pos.reshape(-1, 3), weight.reshape(-1)


def beam_power(scene, altitude, azimuth, dni=1., samples=16, max_rays=None):
    """Forward direct beam before scattering. A single W ledger for solids,
    crown interception and escaping rays, independent of the diffuse matrix.
    """
    if samples < 1 or dni < 0 or not math.isfinite(dni) or not 0 <= altitude <= 90:
        raise ValueError("expected samples >= 1, nonnegative DNI and altitude in [0,90]")
    power = scene.area.new_zeros(scene.tree_start + scene.n_tree)
    incoming = power.new_zeros((), dtype=torch.float64)
    escaped = incoming.clone()
    if altitude > 0 and dni > 0:
        sun = sun_direction(altitude, azimuth, dtype=scene.dtype, device=scene.device)
        for xyz, projected in _box_rays(scene, sun, samples, max_rays or ray_batch(scene.device)):
            watts = projected * dni
            incoming += watts.sum(dtype=torch.float64)

            def deposit(ray, col, prefix, segment):
                power.index_add_(0, scene.tree_start + col, watts[ray] * intercepted(prefix, segment))

            end, _, passing = targets_along(scene, xyz, -sun.expand_as(xyz), True, deposit)
            solid = end >= 0
            remaining = watts * passing
            power.index_add_(0, end[solid], remaining[solid])
            escaped += remaining[~solid].sum(dtype=torch.float64)
    return dict(solid_W=power[:scene.tree_start], intercepted_W=power[scene.tree_start:],
                incoming_W=incoming, escaped_W=escaped,
                residual_W=incoming - escaped - power.sum(dtype=torch.float64))


def reverse_beam_check(scene, altitude, azimuth, dni=1., samples=16, max_rays=250_000):
    """Independent receiver quadrature of beam interception for comparison.

    Launch from solids and downstream exits only. Prefix depths run in
    reverse, so use the remaining depth to the sun for each segment. Check
    the inferred total against the *forward* aperture, especially near edges.
    """
    from .rays import SKY, trace

    if not 0 < altitude <= 90 or samples < 1 or dni < 0:
        raise ValueError("expected daylight, positive samples and nonnegative DNI")
    kw = dict(dtype=scene.dtype, device=scene.device)
    sun = sun_direction(altitude, azimuth, **kw)
    cosine = scene.normal_vector[:scene.tree_start] @ sun
    facing = torch.where(cosine > 0)[0]
    offsets = spread_offsets(samples, seed=1, **kw)
    intercepted_W = scene.area.new_zeros(scene.n_tree)
    solid_W = scene.area.new_zeros(scene.tree_start)

    def sample(pos, projected):
        segments = []

        def record(ray, col, before, depth):
            segments.append((ray, col, before, depth))

        kind, _, _, _, total, _, _ = trace(scene, pos, sun.expand_as(pos), True, record)
        source = projected * dni * (kind == SKY)
        for ray, col, before, depth in segments:
            suffix = (total[ray] - (before + depth)).clamp_min(0.)
            intercepted_W.index_add_(0, col, source[ray] * intercepted(suffix, depth))
        return source * torch.exp(-total)

    step = max(1, max_rays // samples)
    for i in range(0, len(facing), step):
        ids = facing[i:i + step]
        projected = (scene.area[ids] * cosine[ids] / samples).repeat_interleave(samples)
        hit = sample(scene.origins(ids, offsets).reshape(-1, 3), projected)
        solid_W[ids] = hit.view(-1, samples).sum(1)
    escaped = scene.area.new_zeros((), dtype=torch.float64)
    for pos, projected in _box_rays(scene, -sun, samples, max_rays, sides_only=True):
        escaped += sample(pos, projected).sum(dtype=torch.float64)
    return dict(intercepted_W=intercepted_W, solid_W=solid_W, escaped_W=escaped)


def _balance(raw, area, boundary):
    """Symmetric scaling of exchange areas with open boundary reservoirs.

    d_i (sum_j G_ij d_j + b_i) = C_i. Scale all boundary directions for
    the same receiver by the same factor. Never fill missing edges.
    """
    active = area > 0
    g = sparse.diags(area) @ raw
    g = (g + g.T) * 0.5
    b = area * boundary
    d = active.astype(float)
    for it in range(500):
        total = d * (g @ d + b)
        if np.any(total[active] <= 0):
            raise ValueError("disconnected radiating row")
        ratio = total[active] / area[active]
        err = np.max(np.abs(ratio - 1))
        if err < 2e-11:
            break
        d[active] /= np.sqrt(ratio)
    else:
        raise RuntimeError(f"unbalanced exchange matrix (relative residual {err:g}), increase sampling")
    inv = np.divide(d, area, out=np.zeros_like(d), where=active)
    f = (sparse.diags(inv) @ g @ sparse.diags(d)).tocsr()
    f.sort_indices()
    change = np.asarray(abs(f - raw).sum(axis=1)).ravel() + np.abs(d - 1) * boundary
    return f, d, dict(iterations=it, max_row_error=err, nnz=f.nnz,
                      max_row_L1_change=change[active].max(), mean_row_L1_change=change[active].mean())


def _csr_tensor(f, scene):
    if max(f.nnz, f.shape[0]) >= 2**31:
        raise OverflowError("split this tile before using int32 CSR")
    if scene.device.type == "cpu":
        # Avoid nondeterministic torch.mv(CSR, x) NaNs on macOS / torch 2.1.
        return f.astype(np.float32 if scene.dtype == torch.float32 else np.float64, copy=False)
    indices = lambda a: torch.as_tensor(a, device=scene.device, dtype=torch.int32)
    data = torch.as_tensor(f.data, dtype=scene.dtype, device=scene.device)
    return torch.sparse_csr_tensor(indices(f.indptr), indices(f.indices), data, size=f.shape)


class CrownRadiation(Radiation):
    """Shared SW/LW exchange. Static geometry only, reusable for new T and albedo."""

    require_convergence = True

    def __init__(self, scene, n_theta=8, n_phi=16, anisotropic_sky=False, max_rays=None):
        if n_theta < 1 or n_phi < 2 or n_phi % 2:
            raise ValueError("use positive n_theta and positive even n_phi")
        self.scene = scene
        self.normal_vector = scene.normal_vector
        self.start = scene.tree_start
        self.size = self.start + scene.n_tree
        self.n_directions = n_theta * n_phi
        self.limit = max_rays or min(500_000, ray_batch(scene.device))
        self.kw = dict(dtype=scene.dtype, device=scene.device)
        self.hemi = cosine_hemisphere(n_theta, n_phi, **self.kw)
        self.sphere = sphere_directions(n_theta, n_phi, **self.kw)
        self.offsets = spread_offsets(self.n_directions, **self.kw)
        # A different 3-D shift per column avoids correlating the same
        # height with the same direction throughout a stand of trees.
        self.positions = torch.quasirandom.SobolEngine(3, scramble=True, seed=7).draw(
            self.n_directions, dtype=scene.dtype).to(scene.device)
        self.shifts = torch.quasirandom.SobolEngine(3, scramble=True, seed=9).draw(
            max(1, scene.n_tree), dtype=scene.dtype).to(scene.device)
        self.cells = torch.where(scene.canopy_index >= 0)
        self.base = scene.canopy_base[self.cells]
        self.height = scene.canopy_top[self.cells] - self.base
        self.beta = scene.crown_extinction[self.cells]
        if any(not torch.isfinite(v).all() or (v < 0).any() for v in (scene.crown_lad, self.beta, self.height)):
            raise ValueError("invalid crown LAD, extinction or geometry")
        volume = self.height * scene.res**2
        self.leaf_area = volume * scene.crown_lad
        self.area = torch.cat((scene.area[:self.start], 4 * self.beta * volume))
        self.sky_weights = (scene.area.new_empty((self.size, self.n_directions)) if anisotropic_sky else None)
        self._build()

    def compact(self, x):
        return torch.cat((x[:self.start], x[self.start::2]))

    def expand(self, x):
        return torch.cat((x[:self.start], x[self.start:].repeat_interleave(2)))

    def _directions(self, ids, canopy):
        s = self.scene
        if canopy:
            return self.sphere.expand(len(ids), -1, -1)
        frames = torch.stack([to_world(self.hemi, i) for i in range(5)])
        dirs = frames[s.normal[ids]]
        slopes = s.slanted[ids]
        dirs[slopes] = s.frames(ids[slopes], self.hemi)
        return dirs

    def _groups(self):
        chunk = max(1, self.limit // self.n_directions)
        for lo, hi in ((0, self.start), (self.start, self.size)):
            for i in range(lo, hi, chunk):
                ids = torch.arange(i, min(hi, i + chunk), device=self.scene.device)
                yield ids, lo == self.start

    def _origins(self, ids, canopy):
        s = self.scene
        if not canopy:
            return s.origins(ids, self.offsets)
        col = ids - self.start
        p = (self.positions + self.shifts[col, None, :]).remainder_(1.).clamp_(1e-4, 1 - 1e-4)
        p[..., 0] = (self.cells[1][col, None] + p[..., 0]) * s.res
        p[..., 1] = (self.cells[0][col, None] + p[..., 1]) * s.res
        p[..., 2] = self.base[col, None] + self.height[col, None] * p[..., 2]
        return p

    def _build(self):
        # Compress each ray batch before transferring to CPU for global balancing.
        d = self.n_directions
        sky, ext = self.area.new_empty(self.size), self.area.new_empty(self.size)
        blocks = []
        for ids, canopy in self._groups():
            xyz = self._origins(ids, canopy).reshape(-1, 3)
            directions = self._directions(ids, canopy).reshape(-1, 3)
            keys, values = [], []

            def collect(ray, col, prefix, segment):
                keys.append((ray // d) * self.size + self.start + col)
                values.append(intercepted(prefix, segment))

            end, _, t = targets_along(self.scene, xyz, directions, True, collect)
            solid = torch.where(end >= 0)[0]
            keys.append((solid // d) * self.size + end[solid])
            values.append(t[solid])
            index, inverse = torch.unique(torch.cat(keys), return_inverse=True)
            weights = t.new_zeros(len(index)).index_add_(0, inverse, torch.cat(values)) / d
            index = index.cpu().numpy()
            blocks.append(sparse.csr_matrix((weights.cpu().numpy(), (index // self.size, index % self.size)),
                                            shape=(len(ids), self.size)))
            seen = ((end == SKY_ID) * t).view(-1, d)
            if self.sky_weights is not None:
                self.sky_weights[ids] = seen
            sky[ids] = seen.mean(1)
            ext[ids] = ((end == EXTERIOR_ID) * t).view(-1, d).mean(1)
        raw = sparse.vstack(blocks, format="csr")
        del blocks
        f, scale, self.diagnostics = _balance(raw, self.area.double().cpu().numpy(),
                                              (sky + ext).double().cpu().numpy())
        self.exchange = _csr_tensor(f, self.scene)
        self.scale = torch.as_tensor(scale, **self.kw)
        self.sky_fraction = self.expand(sky * self.scale)
        self.exterior_fraction = self.expand(ext * self.scale)

    def gather(self, radiosity, exterior=0.):
        x = self.compact(radiosity)
        if self.scene.device.type == "cpu":
            out = torch.from_numpy(self.exchange @ x.numpy())
        else:
            out = torch.mv(self.exchange, x)
        return self.expand(out) + self.exterior_fraction * exterior

    def sky_irradiance(self, horizontal=None, radiance=None):
        if radiance is None:
            return float(horizontal) * self.sky_fraction
        if self.sky_weights is None:
            raise ValueError("build with anisotropic_sky=True for directional sky")
        e = torch.empty_like(self.area)
        for ids, canopy in self._groups():
            e[ids] = (self.sky_weights[ids] * radiance(self._directions(ids, canopy))).mean(1)
        return self.expand(e * self.scale * math.pi)

    def beam_pattern(self, altitude, azimuth, samples):
        beam = beam_power(self.scene, altitude, azimuth, samples=samples, max_rays=self.limit)
        power = torch.cat((beam['solid_W'], beam['intercepted_W']))
        return self.expand(power / torch.where(self.area > 0, self.area, 1.))

    def direct_irradiance(self, normal_irradiance, altitude, azimuth, samples=16):
        if altitude <= 0:
            return torch.zeros_like(self.scene.area)
        return self.beam_pattern(altitude, azimuth, samples) * float(normal_irradiance)

    def shortwave_budget(self, albedo, direct, sky, solution):
        return self.boundary_budget(direct + sky, solution)

    def boundary_budget(self, source, solution):
        """Discrete boundary balance in W. Audit upstream beam sampling separately."""
        def watts(x):
            return float((self.compact(x) * self.area).sum(dtype=torch.float64))
        arriving = watts(source)
        outside = watts(self.exterior_fraction) * solution["exterior_radiosity"]
        absorbed = watts(solution["absorbed"])
        to_sky = watts(solution["radiosity"] * self.sky_fraction)
        to_ext = watts(solution["radiosity"] * self.exterior_fraction)
        residual = arriving + outside - absorbed - to_sky - to_ext
        return {"arriving": arriving, "from exterior": outside, "absorbed": absorbed,
                "to sky": to_sky, "to exterior": to_ext, "residual": residual,
                "residual / arriving": residual / max(arriving, 1e-12)}

    def column_budget(self, direct, sw, lw, emissivity, temperature):
        """Power W, in canopy_index order. Positive net radiation heats foliage."""
        i = slice(self.start, None, 2)
        c = self.area[self.start:]
        lw_in = c * emissivity[i] * lw["incident"][i]
        emitted = c * emissivity[i] * SBC * (temperature[i] + 273.15)**4
        sw_abs = c * sw["absorbed"][i]
        return dict(area_m2=c, leaf_area_m2=self.leaf_area, direct_intercepted_W=c * direct[i],
                    diffuse_intercepted_W=c * (sw["incident"][i] - direct[i]),
                    sw_absorbed_W=sw_abs, lw_absorbed_in_W=lw_in, lw_emitted_W=emitted,
                    lw_net_W=lw_in - emitted, rn_W=sw_abs + lw_in - emitted)
