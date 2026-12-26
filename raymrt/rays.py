"""Direction sets and ray marching on a height raster.

``trace`` walks every ray cell by cell (Amanatides-Woo traversal), so the
intersection with the prism of each cell is exact: no step-size parameter.
"""

from __future__ import annotations

import math
import os

import torch

from .geometry import FACE_NX, FACE_NY, FACE_PX, FACE_PY, FACE_UP

SKY, TOP, SIDE, EXTERIOR = 0, 1, 2, 3     # what a ray ends on


def cosine_hemisphere(n_theta=8, n_phi=32, dtype=torch.float64, device="cpu"):
    """Directions in the local frame (z = surface normal), stratified so that
    every direction carries the same share 1 / (n_theta * n_phi) of the
    cosine-weighted hemisphere: a view factor is the fraction of rays that
    end on the target. Use an even ``n_phi``."""
    u = (torch.arange(n_theta, dtype=dtype, device=device) + 0.5) / n_theta        # sin^2(theta)
    phi = (torch.arange(n_phi, dtype=dtype, device=device) + 0.5) / n_phi * 2 * math.pi
    sin_t, cos_t = torch.sqrt(u)[:, None], torch.sqrt(1 - u)[:, None]
    local = torch.stack([sin_t * torch.cos(phi)[None], sin_t * torch.sin(phi)[None], cos_t.expand(-1, n_phi)], -1)
    return local.reshape(-1, 3)


def spread_offsets(count, seed=0, dtype=torch.float64, device="cpu"):
    """``count`` well-spread points in the unit square (Hammersley set: the
    first coordinate takes every stratum of width 1 / count once, the second
    is the base-2 radical inverse), in a fixed shuffled order so that they
    are not correlated with the order of the directions they are paired with."""
    index = torch.arange(count, dtype=torch.long)
    first = (index.to(torch.float64) + 0.5) / count
    second, scale, rest = torch.zeros(count, dtype=torch.float64), 0.5, index.clone()
    while bool((rest > 0).any()):
        second += scale * (rest % 2).to(torch.float64)
        rest, scale = rest // 2, scale / 2
    second = second + 0.5 / (2 ** max(1, math.ceil(math.log2(max(count, 2)))))
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return torch.clamp(torch.stack([first, second], -1)[order], 1e-3, 1 - 1e-3).to(dtype).to(device)


def grid_offsets(k, dtype=torch.float64, device="cpu"):
    """k x k cell-centred points in the unit square."""
    s = (torch.arange(k, dtype=dtype, device=device) + 0.5) / k
    return torch.stack(torch.meshgrid(s, s, indexing="ij"), -1).reshape(-1, 2)


def sun_direction(altitude_deg, azimuth_deg, dtype=torch.float64, device="cpu"):
    """Unit vector towards the sun. Azimuth clockwise from north (= -y)."""
    alt, az = math.radians(altitude_deg), math.radians(azimuth_deg)
    return torch.tensor([math.cos(alt) * math.sin(az), -math.cos(alt) * math.cos(az), math.sin(alt)],
                        dtype=dtype, device=device)


def sphere_directions(n_mu=16, n_phi=32, dtype=torch.float64, device="cpu"):
    """Unit vectors over the whole sphere, each with the same solid angle
    4 pi / (n_mu * n_phi): stratified in cos(zenith) and azimuth."""
    mu = 1 - (torch.arange(n_mu, dtype=dtype, device=device) + 0.5) * 2 / n_mu
    phi = (torch.arange(n_phi, dtype=dtype, device=device) + 0.5) / n_phi * 2 * math.pi
    sin_t = torch.sqrt(1 - mu ** 2)[:, None]
    out = torch.stack([sin_t * torch.cos(phi)[None], sin_t * torch.sin(phi)[None], mu[:, None].expand(-1, n_phi)], -1)
    return out.reshape(-1, 3)


def to_world(local, face):
    """Rotate local directions (D, 3) to world for a face code."""
    lx, ly, lz = local[:, 0], local[:, 1], local[:, 2]
    if face == FACE_UP:
        return local.clone()
    if face == FACE_PX:
        return torch.stack([lz, lx, ly], -1)
    if face == FACE_NX:
        return torch.stack([-lz, lx, ly], -1)
    if face == FACE_PY:
        return torch.stack([lx, lz, ly], -1)
    if face == FACE_NY:
        return torch.stack([lx, -lz, ly], -1)
    raise ValueError("unknown face code")


def trace(scene, origins, directions, crowns=False, on_segment=None):
    """Follow rays to the first solid surface.

    ``origins``, ``directions``: (N, 3) tensors, directions of unit length.
    Returns ``kind`` (SKY, TOP, SIDE, EXTERIOR), ``cell`` (flat index of the
    cell hit, -1 otherwise), ``face`` (face code of a SIDE hit, FACE_UP for
    TOP) and ``z`` (height of the hit).

    Tree crowns do not stop a ray. With ``crowns=True`` three more tensors
    are returned: the optical depth collected in crowns on the way (the ray
    keeps exp(-depth) of its radiance), the flat index of the first crown
    cell crossed (-1: none) and whether that crown was entered from below.
    Optional on_segment(ray, column, prefix_depth, segment_depth) is called
    in traversal order, before updating optical depth, for nonempty segments.
    """
    if on_segment is None and os.getenv("RAYMRT_LIB"):
        from ._native import trace_native
        return trace_native(scene, origins, directions, crowns)
    if (on_segment is None and origins.device.type == "cpu" and origins.dtype == directions.dtype == scene.dtype
            and origins.dtype in (torch.float32, torch.float64)
            and os.environ.get("RAYMRT_CPU_TRACE", "torch") == "numba"):
        from ._cpu_trace import trace_cpu
        return trace_cpu(scene, origins, directions, crowns)
    height, res, rows, cols = scene.height, scene.res, scene.rows, scene.cols
    device, dtype = origins.device, origins.dtype
    n = origins.shape[0]
    x, y, z0 = origins[:, 0], origins[:, 1], origins[:, 2]
    dx, dy, dz = directions[:, 0], directions[:, 1], directions[:, 2]
    big = torch.tensor(1e30, dtype=dtype, device=device)

    ix, iy = torch.floor(x / res).long(), torch.floor(y / res).long()
    step_x, step_y = torch.sign(dx).long(), torch.sign(dy).long()
    safe_dx = torch.where(dx == 0, torch.ones_like(dx), dx)
    safe_dy = torch.where(dy == 0, torch.ones_like(dy), dy)
    t_max_x = torch.where(dx == 0, big, ((ix + (step_x > 0)).to(dtype) * res - x) / safe_dx)
    t_max_y = torch.where(dy == 0, big, ((iy + (step_y > 0)).to(dtype) * res - y) / safe_dy)
    t_delta_x = torch.where(dx == 0, big, res / safe_dx.abs())
    t_delta_y = torch.where(dy == 0, big, res / safe_dy.abs())

    kind = torch.full((n,), SKY, dtype=torch.long, device=device)
    cell = torch.full((n,), -1, dtype=torch.long, device=device)
    face = torch.full((n,), -1, dtype=torch.long, device=device)
    z_hit = torch.zeros(n, dtype=dtype, device=device)
    h_max = height.max()
    has_trees = scene.n_tree > 0
    if has_trees:
        crown_top, crown_base = scene.canopy_top.reshape(-1), scene.canopy_base.reshape(-1)
        extinction = scene.crown_extinction.reshape(-1)
        h_max = torch.maximum(h_max, crown_top.max())
    depth = torch.zeros(n, dtype=dtype, device=device)
    crown_cell = torch.full((n,), -1, dtype=torch.long, device=device)
    crown_below = torch.zeros(n, dtype=torch.bool, device=device)
    t_now = torch.zeros(n, dtype=dtype, device=device)          # where the ray entered its current cell

    outside = (ix < 0) | (ix >= cols) | (iy < 0) | (iy >= rows)       # origins on the outer side of a border wall
    kind[outside & (dz < 0)] = EXTERIOR
    alive = ~outside

    for _ in range(rows + cols + 2):
        a = alive.nonzero(as_tuple=True)[0]
        if a.numel() == 0:
            break
        ax, ay = ix[a], iy[a]
        tx, ty = t_max_x[a], t_max_y[a]
        t_exit = torch.minimum(tx, ty)
        z_exit = z0[a] + dz[a] * t_exit
        current = ay * cols + ax

        if has_trees:                                            # path of the ray inside the crown of this cell
            base, top, rate = crown_base[current], crown_top[current], extinction[current]
            dza, start = dz[a], t_now[a]
            flat = dza.abs() < 1e-12
            safe = torch.where(flat, torch.ones_like(dza), dza)
            t_1, t_2 = (base - z0[a]) / safe, (top - z0[a]) / safe
            lo, hi = torch.minimum(t_1, t_2), torch.maximum(t_1, t_2)
            inside = (z0[a] >= base) & (z0[a] <= top)
            lo = torch.where(flat, torch.where(inside, start, t_exit), lo)
            hi = torch.where(flat, torch.where(inside, t_exit, start), hi)
            length = torch.clamp(torch.minimum(hi, t_exit) - torch.maximum(lo, start), min=0.0)
            length = torch.where(rate > 0, length, torch.zeros_like(length))
            crossed = length > 0
            first = crossed & (crown_cell[a] < 0)
            crown_cell[a[first]] = current[first]
            crown_below[a[first]] = dza[first] > 0
            if on_segment is not None:
                ray = a[crossed]
                column = scene.canopy_index.reshape(-1)[current[crossed]]
                on_segment(ray, column, depth[ray], rate[crossed] * length[crossed])
            depth[a] += rate * length

        # the ray comes down on the top of the cell it is in
        h_here = height.reshape(-1)[current]
        on_top = z_exit < h_here
        hit = a[on_top]
        kind[hit], cell[hit], face[hit], z_hit[hit] = TOP, current[on_top], FACE_UP, h_here[on_top]
        # ... or is above everything and rising
        to_sky = ~on_top & (dz[a] >= 0) & (z_exit >= h_max)
        alive[a[on_top | to_sky]] = False

        keep = ~(on_top | to_sky)
        a, ax, ay, tx, ty, z_exit = a[keep], ax[keep], ay[keep], tx[keep], ty[keep], z_exit[keep]
        t_now[a] = t_exit[keep]
        along_x = tx <= ty
        ax = ax + torch.where(along_x, step_x[a], torch.zeros_like(ax))
        ay = ay + torch.where(along_x, torch.zeros_like(ay), step_y[a])
        t_max_x[a] = torch.where(along_x, tx + t_delta_x[a], tx)
        t_max_y[a] = torch.where(along_x, ty, ty + t_delta_y[a])
        ix[a], iy[a] = ax, ay

        left = (ax < 0) | (ax >= cols) | (ay < 0) | (ay >= rows)
        gone = a[left]
        kind[gone] = torch.where(dz[gone] >= 0, SKY, EXTERIOR)
        alive[gone] = False

        inside = ~left
        a, ax, ay, z_exit, along_x = a[inside], ax[inside], ay[inside], z_exit[inside], along_x[inside]
        entered = ay * cols + ax
        on_side = z_exit < height.reshape(-1)[entered]
        hit = a[on_side]
        kind[hit], cell[hit], z_hit[hit] = SIDE, entered[on_side], z_exit[on_side]
        # moving +x enters through the cell's -x face, and so on
        face[hit] = torch.where(along_x[on_side],
                                torch.where(step_x[hit] > 0, FACE_NX, FACE_PX),
                                torch.where(step_y[hit] > 0, FACE_NY, FACE_PY))
        alive[hit] = False
    if crowns:
        return kind, cell, face, z_hit, depth, crown_cell, crown_below
    return kind, cell, face, z_hit
