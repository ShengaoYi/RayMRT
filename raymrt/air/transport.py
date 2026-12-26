"""Steady advection-diffusion of a scalar (air temperature, humidity) on the
staggered grid of the wind model (air temperature plan, stage 1).

The unknown is the departure ``c`` of the scalar from the background value
(the forcing air temperature): c = theta - theta_bg. In every air cell

    div(U c) - div(K grad c) + g c = s            (units: K s-1 for temperature)

U: the balanced (divergence-free) wind of ``raymrt.wind.balance`` on the
faces; K: eddy diffusivity at the cell centres (m2 s-1); g (s-1) and s: the
linear surface exchange, from the sensible heat of the surfaces next to the
cell, h A (T_s - theta) / (rho c_p V) = s - g c with
g = sum h A / (rho c_p V) and s = sum h A (T_s - theta_bg) / (rho c_p V).

Finite volumes, every balance multiplied by the cell volume:

* advection: upwind fluxes, plus a TVD (van Leer) correction by deferred
  correction (the correction of the last iterate goes to the right-hand
  side; a few outer iterations). Plain upwind on 2 m cells smears like a
  diffusivity of U dx / 2 = 1 m2 s-1 at 1 m s-1, as large as the physical K.
* diffusion: two-point fluxes with the harmonic mean of K, across open faces
  only (ground, roofs and walls are adiabatic: their heat enters as s - g c).
* boundaries: air entering through the four sides or the top carries c = 0
  (the background); air leaving carries its own value (zero gradient).
  Diffusion: none through the four sides; c = 0 half a cell above the top
  centre (the background holds above the domain).
* solid cells: c = 0 (identity rows).

The linear system is not symmetric; it is solved with BiCGSTAB and a
diagonal (Jacobi) preconditioner, in torch (CPU or GPU).
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

RHO_CP = 1.2 * 1005.0          # J m-3 K-1, near-surface air


def _pad(a, n=1):
    return F.pad(a, (n, n, n, n, n, n))


class Transport:
    """Advection-diffusion operator of ``grid`` (``raymrt.wind.WindGrid``)
    for the face winds u, v, w, the cell diffusivity ``K`` (nz, ny, nx) and
    the exchange rate ``g`` (s-1, default 0)."""

    def __init__(self, grid, u, v, w, K, g=None):
        self.grid = grid
        t = lambda a: torch.as_tensor(a, dtype=grid.dtype, device=grid.device)
        ox, oy, oz = grid.open
        res, dz = grid.res, grid.dz[:, None, None]
        self.air = grid.air
        self.solid = 1.0 - grid.air
        # volume fluxes through the faces (m3 s-1), zero on closed faces
        self.fx = t(u) * ox * (res * dz)
        self.fy = t(v) * oy * (res * dz)
        self.fz = t(w) * oz * (res * res)
        K = t(K) * self.air
        # diffusive conductances (m3 s-1): area * harmonic-mean K / distance, open internal faces only

        def harmonic(a, b):
            return torch.where((a > 0) & (b > 0), 2 * a * b / (a + b).clamp_min(1e-30), torch.zeros_like(a))

        self.dx = torch.zeros_like(self.fx)
        self.dx[:, :, 1:-1] = harmonic(K[:, :, 1:], K[:, :, :-1]) * (res * dz) / res * ox[:, :, 1:-1]
        self.dy = torch.zeros_like(self.fy)
        self.dy[:, 1:-1, :] = harmonic(K[:, 1:, :], K[:, :-1, :]) * (res * dz) / res * oy[:, 1:-1, :]
        self.dzc = torch.zeros_like(self.fz)
        self.dzc[1:-1] = harmonic(K[1:], K[:-1]) * (res * res) / grid.gap[1:-1, None, None] * oz[1:-1]
        self.dzc[-1] = K[-1] * (res * res) / (0.5 * grid.dz[-1]) * oz[-1]          # c = 0 above the top
        self.volume = grid.cell_volume()
        self.g = torch.zeros_like(K) if g is None else t(g) * self.air
        # diagonal: outflow through every face + diffusive conductances + exchange; 1 on solid cells
        pos, neg = self.fx.clamp_min(0), (-self.fx).clamp_min(0)
        d = pos[:, :, 1:] + neg[:, :, :-1] + self.dx[:, :, 1:] + self.dx[:, :, :-1]
        pos, neg = self.fy.clamp_min(0), (-self.fy).clamp_min(0)
        d = d + pos[:, 1:, :] + neg[:, :-1, :] + self.dy[:, 1:, :] + self.dy[:, :-1, :]
        pos, neg = self.fz.clamp_min(0), (-self.fz).clamp_min(0)
        d = d + pos[1:] + neg[:-1] + self.dzc[1:] + self.dzc[:-1]
        self.diag = (d + self.g * self.volume) * self.air + self.solid

    # ------------------------------------------------------------------
    def face_fluxes(self, c):
        """Upwind advective minus diffusive flux of c through every face, in
        the positive direction of the axis (m3 s-1 x c). Outside the domain c = 0."""
        p = _pad(c)
        xl, xr = p[1:-1, 1:-1, :-1], p[1:-1, 1:-1, 1:]
        yl, yr = p[1:-1, :-1, 1:-1], p[1:-1, 1:, 1:-1]
        zl, zr = p[:-1, 1:-1, 1:-1], p[1:, 1:-1, 1:-1]
        phx = self.fx.clamp_min(0) * xl + self.fx.clamp_max(0) * xr - self.dx * (xr - xl)
        phy = self.fy.clamp_min(0) * yl + self.fy.clamp_max(0) * yr - self.dy * (yr - yl)
        phz = self.fz.clamp_min(0) * zl + self.fz.clamp_max(0) * zr - self.dzc * (zr - zl)
        return phx, phy, phz

    @staticmethod
    def net(phx, phy, phz):
        return (phx[:, :, 1:] - phx[:, :, :-1]) + (phy[:, 1:, :] - phy[:, :-1, :]) + (phz[1:] - phz[:-1])

    def __call__(self, c):
        out = self.net(*self.face_fluxes(c)) + self.g * self.volume * c
        return out * self.air + self.solid * c

    def boundary_outflow(self, c):
        """Flux of c leaving through the four sides and the top (advective
        and diffusive), m3 s-1 x c: equals the volume integral of s - g c at
        convergence (conservation)."""
        phx, phy, phz = self.face_fluxes(c)
        return float(phx[:, :, -1].sum() - phx[:, :, 0].sum() + phy[:, -1, :].sum() - phy[:, 0, :].sum()
                     + phz[-1].sum())

    # ------------------------------------------------------------------
    def tvd_correction(self, c, limiter="van_leer"):
        """Net flux (per cell) of the high-order minus upwind face values:
        F (c_face - c_upwind), c_face = c_U + psi(r)/2 (c_D - c_U),
        r = (c_U - c_UU) / (c_D - c_U). Zero where U, D or UU is not air."""
        air = self.air
        cp, ap = _pad(c, 2), _pad(air, 2)

        def along(flux, dim):
            # values at offsets -1 (left/below), 0 (right/above), -2, +1 of every face, along ``dim``
            n = c.shape[dim] + 1
            sl = lambda a, start: a.narrow(dim, start, n)
            other = [d for d in range(3) if d != dim]
            take = lambda a: a.narrow(other[0], 2, c.shape[other[0]]).narrow(other[1], 2, c.shape[other[1]])
            vals = [sl(take(cp), s) for s in (0, 1, 2, 3)]          # offsets -2, -1, 0, +1 relative to the face
            mask = [sl(take(ap), s) for s in (0, 1, 2, 3)]
            pos = flux >= 0
            U = torch.where(pos, vals[1], vals[2])
            D = torch.where(pos, vals[2], vals[1])
            UU = torch.where(pos, vals[0], vals[3])
            ok = torch.where(pos, mask[0] * mask[1] * mask[2], mask[1] * mask[2] * mask[3]) > 0
            num, den = U - UU, D - U
            r = num / torch.where(den.abs() > 1e-12, den, torch.full_like(den, 1e-12))
            if limiter == "van_leer":
                psi = (r + r.abs()) / (1 + r.abs())
            elif limiter == "minmod":
                psi = torch.clamp(torch.minimum(r, torch.ones_like(r)), min=0)
            else:
                raise ValueError(limiter)
            psi = torch.where(den.abs() > 1e-12, psi, torch.zeros_like(psi))
            return flux * 0.5 * psi * den * ok

        return self.net(along(self.fx, 2), along(self.fy, 1), along(self.fz, 0)) * air


def bicgstab(operator, b, diag, tol=1e-8, max_iter=20_000, x0=None):
    """Right-preconditioned BiCGSTAB (Jacobi). Returns x, iterations, |r|/|b|."""
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - operator(x)
    norm_b = float(torch.linalg.vector_norm(b))
    if norm_b == 0.0:
        return torch.zeros_like(b), 0, 0.0
    inv = 1.0 / diag
    r_hat = r.clone()
    rho = alpha = omega = 1.0
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)
    for it in range(1, max_iter + 1):
        rho_new = float(torch.sum(r_hat * r))
        if rho_new == 0.0:
            break
        beta = (rho_new / rho) * (alpha / omega) if it > 1 else 0.0
        p = r + beta * (p - omega * v) if it > 1 else r.clone()
        ph = inv * p
        v = operator(ph)
        denom = float(torch.sum(r_hat * v))
        if denom == 0.0:
            break
        alpha = rho_new / denom
        s = r - alpha * v
        if float(torch.linalg.vector_norm(s)) <= tol * norm_b:
            x += alpha * ph
            return x, it, float(torch.linalg.vector_norm(s)) / norm_b
        sh = inv * s
        t = operator(sh)
        tt = float(torch.sum(t * t))
        omega = float(torch.sum(t * s)) / tt if tt > 0 else 0.0
        x += alpha * ph + omega * sh
        r = s - omega * t
        rho = rho_new
        rel = float(torch.linalg.vector_norm(r)) / norm_b
        if rel <= tol:
            return x, it, rel
        if omega == 0.0:
            break
    return x, it, float(torch.linalg.vector_norm(r)) / norm_b


def solve(grid, u, v, w, K, source, g=None, tvd=True, outer=8, tol=1e-8, max_iter=20_000, limiter="van_leer",
          x0=None, tvd_atol=1e-4, tvd_rtol=None):
    """Steady departure c (nz, ny, nx) from the background for the source
    ``source`` (per unit volume, c s-1) and exchange rate ``g`` (s-1).

    Returns c and a dict: iterations, residual, seconds, the volume integral
    of the net source and the boundary outflow (their ratio checks
    conservation), the outer iterations of the TVD correction and its last
    change (max |delta c|). tvd_atol has the units of c. Optionally
    also require ||A c + correction(c) - b|| / ||b|| <= tvd_rtol.
    The original temperature stopping rule remains the default."""
    if outer < 1 and tvd:
        raise ValueError("TVD needs at least one outer iteration")
    start = time.time()
    op = Transport(grid, u, v, w, K, g)
    s = torch.as_tensor(source, dtype=grid.dtype, device=grid.device) * grid.air
    b = s * op.volume
    c, its, rel = bicgstab(op, b, op.diag, tol, max_iter, x0)
    total_its, change = its, float("nan")
    n_outer = 0
    full_rel = None
    converged = rel <= tol
    if tvd:
        converged = False
        for n_outer in range(1, outer + 1):
            corr = op.tvd_correction(c, limiter)
            c_new, its, rel = bicgstab(op, b - corr, op.diag, tol, max_iter, c)
            total_its += its
            change = float(torch.max(torch.abs(c_new - c)))
            c = c_new
            if change < tvd_atol or n_outer == outer:
                if tvd_rtol is not None:
                    residual = op(c) + op.tvd_correction(c, limiter) - b
                    full_rel = float(torch.linalg.vector_norm(residual)) / max(float(torch.linalg.vector_norm(b)), 1e-30)
                if change < tvd_atol and (tvd_rtol is None or full_rel <= tvd_rtol):
                    converged = rel <= tol
                    break
    if grid.device.type == "cuda":
        torch.cuda.synchronize(grid.device)
    net_source = float(((s - op.g * c) * op.volume).sum())
    info = {"iterations": total_its, "relative residual": rel, "seconds": time.time() - start,
            "net source": net_source, "boundary outflow": op.boundary_outflow(c), "outer": n_outer,
            "last change": change, "full relative residual": full_rel, "converged": converged}
    return c, info
