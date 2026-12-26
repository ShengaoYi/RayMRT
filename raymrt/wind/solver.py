"""Mass-consistent adjustment of an initial wind field (Sasaki 1958; Röckle
1990; QUIC-URB, Pardyjak & Brown 2003; URock, Bernard et al. 2023, Eq. 7-9).

The balanced field (u, v, w) is the one closest to the initial field
(u0, v0, w0) that has no divergence:

    minimise  E = ∫ a1² (u - u0)² + a1² (v - v0)² + a2² (w - w0)² dV
    subject to  du/dx + dv/dy + dw/dz = 0.

With a Lagrange multiplier lambda (URock Eq. 9):

    u = u0 + 1/(2 a1²) dlambda/dx,  v = v0 + 1/(2 a1²) dlambda/dy,
    w = w0 + 1/(2 a2²) dlambda/dz,

and continuity gives a Poisson equation for lambda. Only the ratio of the
two moduli matters. Writing phi = lambda / (2 a1²) and r = (a1 / a2)²:

    u = u0 + dphi/dx,  v = v0 + dphi/dy,  w = w0 + r dphi/dz,
    d²phi/dx² + d²phi/dy² + r d²phi/dz² = -div(u0).

r > 1 (a2 < a1): vertical motion is cheap, air goes over obstacles;
r < 1: air goes round them. URock and QUIC-URB use a1 = a2 = 1 (r = 1).

Boundary conditions (URock Sect. 2.4.2): no flow through solid faces and
the ground (dphi/dn = 0: the face is closed); phi = 0 outside the four
sides and the top (the initial wind is left free to cross them).

Discretisation: finite volumes on the staggered grid of ``WindGrid``. Every
air cell's balance is multiplied by its volume, which makes the matrix
symmetric; it is solved by conjugate gradients with a diagonal (Jacobi)
preconditioner, all in torch (CPU or GPU). After convergence the net flux
out of each air cell is the CG residual: the balanced field is divergence
free to the solver tolerance, not just approximately.
"""

from __future__ import annotations

import time

from .._perf import OPT

import numpy as np
import torch
import torch.nn.functional as F


class Poisson:
    """The volume-weighted operator M phi = -sum_faces c_f (phi_nb - phi)
    on the air cells of ``grid`` (identity on solid cells). ``ratio`` = (a1/a2)²:
    a number, or one value per z-face (nz + 1 values, bottom to top) for a
    ratio that changes with height (the operator stays symmetric)."""

    def __init__(self, grid, ratio=1.0):
        self.grid = grid
        if np.ndim(ratio) == 0:
            self.ratio = float(ratio)
        else:
            r = np.asarray(ratio, float)
            if r.shape != (grid.nz + 1,) or np.any(r <= 0):
                raise ValueError("a ratio per z-face needs nz + 1 positive values")
            self.ratio = torch.as_tensor(r, dtype=grid.dtype, device=grid.device)[:, None, None]
        ox, oy, oz = grid.open
        dz = grid.dz[:, None, None]
        res = grid.res
        # conductance of every face: area / distance between the centres (times r for z-faces)
        self.cx = ox * (res * dz / res)
        self.cy = oy * (res * dz / res)
        self.cz = oz * (self.ratio * res * res / grid.gap[:, None, None])
        self.solid = 1.0 - grid.air
        self.diag = (self.cx[:, :, 1:] + self.cx[:, :, :-1] + self.cy[:, 1:, :] + self.cy[:, :-1, :]
                     + self.cz[1:] + self.cz[:-1]) + self.solid

    def gradient_fluxes(self, phi):
        """c_f (phi_nb - phi) on every face, with phi = 0 outside the domain."""
        p = F.pad(phi, (1, 1, 1, 1, 1, 1))
        gx = self.cx * (p[1:-1, 1:-1, 1:] - p[1:-1, 1:-1, :-1])
        gy = self.cy * (p[1:-1, 1:, 1:-1] - p[1:-1, :-1, 1:-1])
        gz = self.cz * (p[1:, 1:-1, 1:-1] - p[:-1, 1:-1, 1:-1])
        return gx, gy, gz

    def __call__(self, phi):
        if ("stencil" in OPT and phi.device.type == "cpu" and not phi.requires_grad
                and phi.shape == self.diag.shape and not self.diag.requires_grad):
            from ._stencil import apply
            return apply(self, phi)
        gx, gy, gz = self.gradient_fluxes(phi)
        lap = (gx[:, :, 1:] - gx[:, :, :-1]) + (gy[:, 1:, :] - gy[:, :-1, :]) + (gz[1:] - gz[:-1])
        return -lap + self.solid * phi


def conjugate_gradient(operator, b, preconditioner_diag, tol=1e-9, max_iter=50_000, x0=None):
    """Solve operator(x) = b (symmetric positive definite). Stops when
    |r| <= tol |b| (2-norms). Returns x, iterations, relative residual."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - operator(x) if x0 is not None else b.clone()
    norm_b = torch.linalg.vector_norm(b)
    if float(norm_b) == 0.0:
        return x, 0, 0.0
    inv = 1.0 / preconditioner_diag
    z = inv * r
    p = z.clone()
    rz = torch.sum(r * z)
    for it in range(1, max_iter + 1):
        ap = operator(p)
        alpha = rz / torch.sum(p * ap)
        x += alpha * p
        r -= alpha * ap
        if it % 10 == 0 or it == max_iter:
            rel = float(torch.linalg.vector_norm(r) / norm_b)
            if rel <= tol:
                return x, it, rel
        z = inv * r
        rz_new = torch.sum(r * z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, max_iter, float(torch.linalg.vector_norm(r) / norm_b)


def balance(grid, u0, v0, w0, ratio=1.0, tol=1e-9, max_iter=50_000, phi0=None):
    """Mass-consistent wind from the initial field (u0, v0, w0) on ``grid``.

    Returns u, v, w and a dict: iterations, relative residual, largest
    |divergence| before and after (s-1), seconds, and phi (lambda / 2 a1²)."""
    start = time.time()
    ox, oy, oz = grid.open
    u0, v0, w0 = (torch.as_tensor(a, dtype=grid.dtype, device=grid.device) for a in (u0, v0, w0))
    u0, v0, w0 = u0 * ox, v0 * oy, w0 * oz
    op = Poisson(grid, ratio)
    b = grid.net_outflow(u0, v0, w0) * grid.air
    phi, iterations, residual = conjugate_gradient(op, b, op.diag, tol, max_iter, phi0)
    res = grid.res
    p = F.pad(phi, (1, 1, 1, 1, 1, 1))
    u = (u0 + (p[1:-1, 1:-1, 1:] - p[1:-1, 1:-1, :-1]) / res) * ox
    v = (v0 + (p[1:-1, 1:, 1:-1] - p[1:-1, :-1, 1:-1]) / res) * oy
    w = (w0 + op.ratio * (p[1:, 1:-1, 1:-1] - p[:-1, 1:-1, 1:-1]) / grid.gap[:, None, None]) * oz
    if grid.device.type == "cuda":
        torch.cuda.synchronize(grid.device)
    info = {"iterations": iterations, "relative residual": residual,
            "max |div| before": float(torch.max(torch.abs(grid.divergence(u0, v0, w0)))),
            "max |div| after": float(torch.max(torch.abs(grid.divergence(u, v, w)))),
            "seconds": time.time() - start, "phi": phi}
    return u, v, w, info


def functional(grid, u, v, w, u0, v0, w0, ratio=1.0):
    """Discrete URock functional with a1 = 1, a2² = 1 / ratio: the sum over
    open faces of (face area x centre distance) x weight x (change)²."""
    ox, oy, oz = grid.open
    dz = grid.dz[:, None, None]
    vol_h = grid.res * dz * grid.res
    vol_z = grid.res * grid.res * grid.gap[:, None, None]
    e = (vol_h * ox * (u - u0) ** 2).sum() + (vol_h * oy * (v - v0) ** 2).sum()
    e = e + (vol_z * oz * (w - w0) ** 2).sum() / ratio
    return float(e)
