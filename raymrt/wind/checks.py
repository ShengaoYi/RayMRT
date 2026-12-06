"""Exact checks of the mass-consistent solver (wind step 2).

1. Without buildings a divergence-free initial profile is left unchanged.
2. With buildings the balanced field has no divergence (to the CG tolerance).
3. The balanced field is the minimum of the discrete URock functional: the
   change (u - u0), weighted by the moduli, is orthogonal to every
   divergence-free field that vanishes on closed faces.
4. Role of r = (a1/a2)²: the problem with ratio r on a grid of level
   height dz is the isotropic problem (r = 1) on levels dz / sqrt(r), with
   w scaled by sqrt(r). Plus a table of how r splits the flow over/around a wall.
5. Potential flow over a hemisphere on the ground (uniform u0, r = 1): the
   exact answer is half of the flow around a sphere,
       phi = U R³ x / (2 |x|³),  u = U e_x + grad phi.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .grid import WindGrid, vertical_faces
from .profiles import initial_field, log_law, uniform
from .solver import balance, functional


def random_city(n=120, seed=0, blocks=25, heights=(4.0, 30.0), margin=15):
    """A height raster with ``blocks`` random rectangular buildings."""
    rng = np.random.default_rng(seed)
    h = np.zeros((n, n))
    for _ in range(blocks):
        a, b = rng.integers(6, 22, size=2)
        r, c = rng.integers(margin, n - margin - a), rng.integers(margin, n - margin - b)
        h[r:r + a, c:c + b] = np.maximum(h[r:r + a, c:c + b], np.round(rng.uniform(*heights)))
    return h


def check_no_buildings(device="cpu"):
    """Log profile (z0 = 0.5 m) from 237 deg over flat ground, stretched grid."""
    grid = WindGrid(np.zeros((60, 80)), 1.0, z_faces=vertical_faces(20.0), device=device)
    u0, v0, w0 = initial_field(grid, log_law(5.0, 10.0, 0.5), 237.0)
    u, v, w, info = balance(grid, u0, v0, w0)
    change = max(float(torch.max(torch.abs(a - b))) for a, b in ((u, u0), (v, v0), (w, w0)))
    return {"max |change| (m/s)": change, "iterations": info["iterations"]}


def check_divergence(n=120, tols=(1e-4, 1e-6, 1e-9), device="cpu", dtype=torch.float64):
    """Random city, log profile from 250 deg: divergence before and after."""
    h = random_city(n)
    grid = WindGrid(h, 1.0, device=device, dtype=dtype)
    u0, v0, w0 = initial_field(grid, log_law(5.0, 10.0, 0.5), 250.0)
    rows = []
    for tol in tols:
        u, v, w, info = balance(grid, u0, v0, w0, tol=tol)
        rows.append({"cells": grid.nz * grid.ny * grid.nx, "tol": tol, "iterations": info["iterations"],
                     "max |div| before (1/s)": info["max |div| before"],
                     "max |div| after (1/s)": info["max |div| after"], "seconds": info["seconds"]})
    return rows


def _divergence_free_test_field(grid, seed):
    """A random field made divergence free by the solver itself (r = 1)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd = lambda a: torch.randn(a.shape, generator=g, dtype=grid.dtype).to(grid.device)
    d = tuple(rnd(a) for a in grid.zeros())
    return balance(grid, *d, ratio=1.0, tol=1e-12)[:3]


def check_variational(ratios=(0.1, 1.0, 10.0), n=60, device="cpu"):
    """Orthogonality and minimum of the functional, for several ratios."""
    h = random_city(n, seed=1, blocks=8, margin=8)
    grid = WindGrid(h, 1.0, device=device)
    u0, v0, w0 = initial_field(grid, log_law(5.0, 10.0, 0.5), 300.0)
    ox, oy, oz = grid.open
    dz = grid.dz[:, None, None]
    vol_h = grid.res * grid.res * dz
    vol_z = grid.res * grid.res * grid.gap[:, None, None]
    rows = []
    for seed, ratio in enumerate(ratios):
        u, v, w, info = balance(grid, u0, v0, w0, ratio=ratio, tol=1e-12)
        du, dv, dw = _divergence_free_test_field(grid, seed + 10)
        inner = lambda a, b, c, x, y, z: float((vol_h * ox * a * x).sum() + (vol_h * oy * b * y).sum()
                                               + (vol_z * oz * c * z).sum() / ratio)
        change = (u - u0, v - v0, w - w0)
        delta = (du, dv, dw)
        cosine = inner(*change, *delta) / math.sqrt(inner(*change, *change) * inner(*delta, *delta))
        e = functional(grid, u, v, w, u0, v0, w0, ratio)
        scale = 0.05 * math.sqrt(inner(*change, *change) / inner(*delta, *delta))
        rise = min(functional(grid, u + s * du, v + s * dv, w + s * dw, u0, v0, w0, ratio) - e
                   for s in (scale, -scale))
        rows.append({"ratio": ratio, "cos(change, test field)": cosine, "E": e,
                     "smallest rise of E when perturbed": rise, "iterations": info["iterations"]})
    return rows


def check_ratio_scaling(ratio=4.0, device="cpu"):
    """Ratio r on levels dz = 1 equals r = 1 on levels 1/sqrt(r)."""
    h = random_city(60, seed=2, blocks=8, margin=8, heights=(4.0, 16.0))
    faces = np.arange(41.0)
    s = math.sqrt(ratio)
    g1 = WindGrid(h, 1.0, z_faces=faces, device=device)
    g2 = WindGrid(h / s, 1.0, z_faces=faces / s, device=device)
    u0, v0, w0 = initial_field(g1, log_law(5.0, 10.0, 0.5), 225.0)
    gen = torch.Generator(device="cpu").manual_seed(3)                    # give w0 a part of its own too
    w0 = w0 + 0.3 * torch.randn(w0.shape, generator=gen, dtype=w0.dtype).to(w0.device)
    a = balance(g1, u0, v0, w0, ratio=ratio, tol=1e-12)
    b = balance(g2, u0, v0, w0 / s, ratio=1.0, tol=1e-12)
    return {"ratio": ratio, "max |u_r - u_1|": float(torch.max(torch.abs(a[0] - b[0]))),
            "max |v_r - v_1|": float(torch.max(torch.abs(a[1] - b[1]))),
            "max |w_r - sqrt(r) w_1|": float(torch.max(torch.abs(a[2] - s * b[2]))),
            "max |u|": float(torch.max(torch.abs(a[0])))}


def wall_table(ratios=(0.01, 0.1, 1.0, 10.0, 100.0), device="cpu"):
    """A wall 40 m wide, 10 m tall, 2 m thick across a uniform 1 m/s westerly.
    How much of the blocked flow goes over the wall and how much round it."""
    n = 120
    h = np.zeros((n, n))
    h[40:80, 50:52] = 10.0
    grid = WindGrid(h, 1.0, z_faces=np.arange(41.0), device=device)
    u0, v0, w0 = initial_field(grid, uniform(1.0), 270.0)
    rows = []
    for ratio in ratios:
        u, v, w, info = balance(grid, u0, v0, w0, ratio=ratio)
        plane = u[:, :, 51]                                 # x-faces through the middle of the wall
        over = float(plane[10:, 40:80].sum() - (40 * 30))   # extra flux above the wall (each face 1 m2)
        side = float(plane[:10, :40].sum() + plane[:10, 80:].sum() - 2 * 40 * 10)  # extra flux beside it
        rows.append({"ratio (a1/a2)^2": ratio, "share over the top": over / max(over + side, 1e-12),
                     "share round the ends": side / max(over + side, 1e-12),
                     "max w (m/s)": float(w.max()),
                     "max u beside wall at 1.5 m (m/s)": float(u[1, :, 51].max()),
                     "iterations": info["iterations"]})
    return rows


def sphere_flow(x, y, z, radius, speed=1.0):
    """Exact potential flow round a sphere at the origin (uniform +x wind)."""
    r2 = x * x + y * y + z * z
    r5 = r2 ** 2.5
    k = 0.5 * speed * radius ** 3
    u = speed + k * (1.0 / r2 ** 1.5 - 3.0 * x * x / r5)
    v = -3.0 * k * x * y / r5
    w = -3.0 * k * x * z / r5
    return u, v, w


def check_hemisphere(radius_cells=8, domain_radii=6.0, device="cpu", dtype=torch.float64):
    """Uniform wind over a hemisphere of radius R; errors against the exact
    flow on the faces between 1.25 R and 4 R from the centre, and the
    speed-up at the top (exact 1.5 U at the surface)."""
    R = float(radius_cells)
    n = int(round(2 * domain_radii * R))
    nz = int(round(domain_radii * R))
    xc = yc = n / 2.0
    cx = (np.arange(n) + 0.5)
    rho2 = (cx[None, :] - xc) ** 2 + (cx[:, None] - yc) ** 2
    h = np.sqrt(np.maximum(R * R - rho2, 0.0))
    grid = WindGrid(h, 1.0, z_faces=np.arange(nz + 1.0), device=device, dtype=dtype)
    u0, v0, w0 = initial_field(grid, uniform(1.0), 270.0)
    start = time.time()
    u, v, w, info = balance(grid, u0, v0, w0, ratio=1.0, tol=1e-10)
    seconds = time.time() - start
    z = grid.z_np
    zf = grid.z_faces_np
    # face positions relative to the centre
    xu, yu, zu = np.arange(n + 1)[None, None, :] - xc, cx[None, :, None] - yc, z[:, None, None]
    xw, yw, zw = cx[None, None, :] - xc, cx[None, :, None] - yc, zf[:, None, None]
    xv, yv, zv = cx[None, None, :] - xc, np.arange(n + 1)[None, :, None] - yc, z[:, None, None]
    ue = sphere_flow(xu, yu, zu, R)[0]
    ve = sphere_flow(xv, yv, zv, R)[1]
    we = sphere_flow(xw, yw, zw, R)[2]
    out = {}
    for name, model, exact, (x, y, zz), opened in (("u", u, ue, (xu, yu, zu), grid.open_np[0]),
                                                  ("v", v, ve, (xv, yv, zv), grid.open_np[1]),
                                                  ("w", w, we, (xw, yw, zw), grid.open_np[2])):
        dist = np.sqrt(x * x + y * y + zz * zz) / R
        near = opened & (dist >= 1.25) & (dist <= 4.0)
        err = model.cpu().numpy()[near] - np.broadcast_to(exact, model.shape)[near]
        out[f"rms error {name} (U)"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"max error {name} (U)"] = float(np.max(np.abs(err)))
    # speed over the top: first air cell above the summit, and the side at ground level
    k_top = int(np.searchsorted(z, R))
    ic = int(xc)
    ut = 0.5 * (u[k_top, ic, ic] + u[k_top, ic, ic + 1])
    out["u over summit: model"] = float(ut)
    out["u over summit: exact"] = float(sphere_flow(0.0, 0.0, z[k_top], R)[0])
    j_side = int(np.floor(yc + R)) + 1                   # first air row beside the equator
    us = 0.5 * (u[0, j_side, ic] + u[0, j_side, ic + 1])
    out["u beside base: model"] = float(us)
    out["u beside base: exact"] = float(sphere_flow(0.0, j_side + 0.5 - yc, z[0], R)[0])
    out.update({"R (cells)": R, "domain half-width (R)": domain_radii, "cells": grid.nz * grid.ny * grid.nx,
                "iterations": info["iterations"], "seconds": seconds, "max |div| after": info["max |div| after"]})
    return out
