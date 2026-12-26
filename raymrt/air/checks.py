"""Exact checks of the advection-diffusion solver (air temperature plan, stage 1).

1. column: no wind, constant K, a heated ground exchanging h (T_s - c) with
   the first cell, c = 0 above the top: the profile is linear and the
   discrete solution is exact (also on a stretched grid).
2. plume: uniform wind U, constant K, a point source at height z_s over an
   adiabatic ground: c = Q / (4 pi K) [exp(-U (r - x) / 2K) / r + image].
3. conservation: random buildings, balanced wind, ground sources: the net
   source equals what leaves through the sides and the top.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..wind import WindGrid, balance
from ..wind.checks import random_city
from ..wind.profiles import power_law, initial_field
from .transport import RHO_CP, solve


def check_column(K=2.0, h=15.0, ts=10.0, stretched=True, device="cpu"):
    """Returns the largest |model - exact| / max(exact) and the surface flux error."""
    z = np.concatenate([np.arange(0, 11.0), 10 + np.cumsum(1.0 * 1.2 ** np.arange(1, 12))]) if stretched \
        else np.arange(0, 41.0)
    grid = WindGrid(np.zeros((3, 3)), 2.0, z_faces=z, device=device)
    u, v, w = grid.zeros()
    shape = grid.shape
    s, g = torch.zeros(shape, dtype=grid.dtype), torch.zeros(shape, dtype=grid.dtype)
    dz0 = grid.dz_np[0]
    s[0] = h * ts / (RHO_CP * dz0)
    g[0] = h / (RHO_CP * dz0)
    c, info = solve(grid, u, v, w, torch.full(shape, K, dtype=grid.dtype), s, g, tvd=False, tol=1e-12)
    top, z1 = z[-1], grid.z_np[0]
    q = h * ts / (1.0 + h * (top - z1) / (RHO_CP * K))                 # W m-2
    exact = q / (RHO_CP * K) * (top - grid.z_np)
    model = c[:, 1, 1].cpu().numpy()
    return {"max rel error": float(np.max(np.abs(model - exact)) / exact.max()),
            "flux model": float(h * (ts - model[0])), "flux exact": float(q), "iterations": info["iterations"]}


def plume_exact(x, y, z, zs, Q, U, K):
    r1 = np.sqrt(x ** 2 + y ** 2 + (z - zs) ** 2)
    r2 = np.sqrt(x ** 2 + y ** 2 + (z + zs) ** 2)
    f = lambda r: np.exp(-U * (r - x) / (2 * K)) / r
    return Q / (4 * math.pi * K) * (f(r1) + f(r2))


def check_plume(U=1.0, K=0.5, res=1.0, nx=160, ny=61, height=40.0, src=(30, 30, 5.5), tvd=True, device="cpu"):
    """Centre-line and cross-section errors of the point-source plume at 10-60 m downstream."""
    z = np.arange(0, height + 1e-9, 1.0)
    grid = WindGrid(np.zeros((ny, nx)), res, z_faces=z, device=device)
    u, v, w = grid.zeros()
    u[:] = U
    shape = grid.shape
    s = torch.zeros(shape, dtype=grid.dtype)
    ci, ri, zs = src
    k = int(np.searchsorted(z, zs) - 1)
    Q = 1.0                                                    # c m3 s-1
    s[k, ri, ci] = Q / (res * res * grid.dz_np[k])
    c, info = solve(grid, u, v, w, torch.full(shape, K, dtype=grid.dtype), s, tvd=tvd, tol=1e-10)
    c = c.cpu().numpy()
    zc = grid.z_np
    xs = (np.arange(nx) - ci) * res
    ys = (np.arange(ny) - ri) * res
    rows = []
    for dist in (10, 20, 40, 60):
        col = ci + int(dist / res)
        if col >= nx - 5:
            continue
        model = c[:, :, col]
        exact = plume_exact(xs[col], ys[None, :], zc[:, None], grid.z_np[k], Q, U, K)
        rows.append({"x": dist, "centre model": float(model[k, ri]), "centre exact": float(exact[k, ri]),
                     "centre rel error": float(model[k, ri] / exact[k, ri] - 1),
                     "section rel L2": float(np.linalg.norm(model - exact) / np.linalg.norm(exact)),
                     "mass flux ratio": float((model * U * res * grid.dz_np[:, None]).sum() / Q)})
    return rows, info


def check_conservation(n=80, seed=0, device="cpu", tvd=True):
    height = random_city(n, seed)
    grid = WindGrid(height, 2.0, device=device)
    u0, v0, w0 = initial_field(grid, power_law(2.0, 10.0, 0.2), 250.0)
    u, v, w, _ = balance(grid, u0, v0, w0, tol=1e-10)
    shape = grid.shape
    rng = np.random.default_rng(seed)
    s = torch.zeros(shape, dtype=grid.dtype)
    g = torch.zeros(shape, dtype=grid.dtype)
    ground = ~grid.solid_np[0]
    s[0] = torch.as_tensor(np.where(ground, rng.uniform(0.0, 0.02, ground.shape), 0.0))
    g[0] = torch.as_tensor(np.where(ground, 0.005, 0.0))
    K = torch.where(grid.air > 0, torch.full(shape, 0.3, dtype=grid.dtype), torch.zeros(shape, dtype=grid.dtype))
    c, info = solve(grid, u, v, w, K, s, g, tvd=tvd, tol=1e-11)
    return {"net source": info["net source"], "boundary outflow": info["boundary outflow"],
            "rel imbalance": abs(info["net source"] - info["boundary outflow"]) / abs(info["net source"]),
            "min c": float(c.min()), "max c": float(c.max()), "iterations": info["iterations"],
            "outer": info["outer"], "seconds": info["seconds"]}
