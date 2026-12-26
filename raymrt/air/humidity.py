"""One-way steady humidity on the AIR grid. q is kg/kg moist air, p and e are Pa.

Use ground_sources or a producer's own layered mapping to obtain signed,
already allocated rates. Only solve_humidity aggregates these rows into cells.
No atmosphere/surface feedback, water storage updates or phase adjustment.
"""
from __future__ import annotations

import math

import torch

from ..geometry import GROUND
from .transport import solve

EPS = 0.622
LV = 2.45e6  # J/kg
RHO = 1.2    # kg/m3, same constant-density approximation as transport.RHO_CP


def saturation_pa(ta):
    """Buck over water, as met.vapour_pressure, here in Pa. ta in deg C."""
    if not torch.is_tensor(ta):
        ta = torch.as_tensor(ta, dtype=torch.float64)
    return 611.21 * torch.exp(17.502 * ta / (240.97 + ta))


def specific_humidity(e_pa, p_pa):
    """Vapour pressure to specific humidity. Both pressures in Pa."""
    return EPS * e_pa / (p_pa - (1.0 - EPS) * e_pa)


def background_q(ta, rh_percent, p_pa):
    """Single paired background observation (deg C, %, Pa) for a steady step."""
    e = float(saturation_pa(ta)) * rh_percent / 100
    if not (math.isfinite(p_pa) and p_pa > 10000 and 0 <= e < p_pa):
        raise ValueError("check background observation and station pressure in Pa")
    return specific_humidity(e, p_pa)


def vapour_pa(q, p_pa):
    return p_pa * q / (EPS + (1.0 - EPS) * q)


def diagnostics(q, ta, p_pa):
    """Absolute q and collocated Ta. Preserve supersaturation and signed VPD."""
    e = vapour_pa(q, p_pa)
    es = saturation_pa(ta)
    return dict(vapour_pressure_Pa=e, RH_percent=100 * e / es, VPD_Pa=es - e,
                supersaturated=e > es, invalid_q=(q < 0) | (q >= 1))


def water_rate(latent_W_m2, area_m2):
    """Signed step-mean LE per exchange area -> source total kg/s."""
    return latent_W_m2 * area_m2 / LV


def ground_sources(model, element_cells):
    """Extract ground LE immediately after SurfaceModel.step, without changing state.

    One source per evaporating element. Here the entire source goes to one
    cell, so the allocated and total rates coincide. Never use tree faces.
    """
    ids, solver = model.parts[GROUND]
    wet = solver.evaporating
    src = ids[wet]
    area = model.scene.area[src]
    le = solver.latent[wet]
    rates = water_rate(le, area)
    cells = torch.as_tensor(element_cells, device=src.device)[src]
    return dict(source_id=src, source_type="ground", area_m2=area, latent_W_m2=le,
                water_kg_s_total=rates, cell_id=cells, weight=torch.ones_like(rates),
                water_kg_s=rates)


def allocate_water(grid, water_kg_s_total, source_index, weight):
    """Producer-side helper for one-to-many mappings, including known layer sources.

    source_index is the zero-based row in the totals table for each mapping
    row. Supply one normalized weight per mapping row, e.g. overlapping leaf
    area / column leaf area. Precomputed layer fluxes bypass this function.
    """
    total = torch.as_tensor(water_kg_s_total, dtype=grid.dtype, device=grid.device).flatten()
    idx = torch.as_tensor(source_index, device=grid.device).flatten()
    w = torch.as_tensor(weight, dtype=grid.dtype, device=grid.device).flatten()
    if idx.shape != w.shape or not torch.isfinite(total).all() or not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("expected finite totals and nonnegative weights by mapping row")
    if idx.numel() and (idx.dtype not in (torch.int32, torch.int64) or idx.min() < 0 or idx.max() >= total.numel()):
        raise ValueError("invalid source_index")
    idx = idx.long()
    sums = torch.zeros_like(total).scatter_add_(0, idx, w)
    atol = 1e-8 if grid.dtype == torch.float64 else 1e-5
    if ((sums - 1).abs() > atol).any():
        raise ValueError("weights must sum to 1 separately for each source")
    return total[idx] * w


def cell_rates(grid, cell_id, water_kg_s):
    """Sum allocated rows once. Reject invalid indices, including -1 and solids."""
    ids = torch.as_tensor(cell_id, device=grid.device).reshape(-1)
    rates = torch.as_tensor(water_kg_s, dtype=grid.dtype, device=grid.device).reshape(-1)
    if ids.shape != rates.shape or not torch.isfinite(rates).all():
        raise ValueError("expected one finite allocated water_kg_s per cell_id")
    if ids.numel() and (ids.dtype not in (torch.int32, torch.int64) or
                        ids.min() < 0 or ids.max() >= grid.air.numel()):
        raise ValueError("invalid cell_id for water source")
    ids = ids.long()
    if not grid.air.flatten()[ids].all():
        raise ValueError("water source mapped to solid cell")
    cell = torch.zeros_like(grid.air)
    cell.view(-1).scatter_add_(0, ids, rates)
    return cell, rates


def solve_humidity(grid, u, v, w, K_q, cell_id, water_kg_s, *, q_bg, ta, p_pa,
                   rho=RHO, dt=None, x0=None, tvd=True, outer=40, tol=None,
                   tvd_atol=1e-7, tvd_rtol=1e-5, max_iter=20000):
    """Solve q' with a uniform background, given balanced face winds and cell K.

    ta is prescribed or supplied by AIR (deg C), p_pa is station pressure.
    Both can be scalar or broadcastable to grid.shape. x0 is a q' tensor.
    dt (seconds) only integrates the budget. Check info['converged'] before
    using results. Solid cells are NaN in all continuous diagnostic fields.
    """
    if not (0 <= q_bg < 1 and math.isfinite(rho) and rho > 0):
        raise ValueError("invalid background specific humidity or air density")
    if dt is not None and not (math.isfinite(dt) and dt > 0):
        raise ValueError("dt must be positive seconds")

    def field(x):
        return torch.as_tensor(x, device=grid.device, dtype=grid.dtype).expand(grid.shape)

    air = grid.air.bool()
    ta, p, K = field(ta), field(p_pa), field(K_q)
    valid = (p > 10000) & torch.isfinite(p) & torch.isfinite(ta) & (K >= 0) & torch.isfinite(K)
    if not (valid | ~air).all():
        raise ValueError("invalid temperature, station pressure (Pa) or diffusivity in air")
    if any(tuple(a.shape) != tuple(b.shape) for a, b in zip((u, v, w), grid.open)):
        raise ValueError("expected staggered face velocities")
    if not all(torch.isfinite(torch.as_tensor(a)).all() for a in (u, v, w)):
        raise ValueError("nonfinite face velocity")
    mass, rates = cell_rates(grid, cell_id, water_kg_s)
    source = mass / (rho * grid.cell_volume())
    if tol is None:
        tol = 1e-8 if grid.dtype == torch.float64 else 1e-6
    dq, info = solve(grid, u, v, w, K.masked_fill(~air, 0), source, tvd=tvd,
                     outer=outer, tol=tol, max_iter=max_iter, tvd_atol=tvd_atol,
                     tvd_rtol=tvd_rtol, x0=None if x0 is None else field(x0).masked_fill(~air, 0))
    dq = dq.masked_fill(~air, float("nan"))
    q = dq + float(q_bg)
    fields = diagnostics(q, ta, p)
    fields.update(q=q, q_anomaly=dq)
    fields["invalid_q"] |= air & ~torch.isfinite(q)
    net = float(rates.sum(dtype=torch.float64))
    gross = float(rates.abs().sum(dtype=torch.float64))
    out = rho * info["boundary outflow"]
    info.update(source_kg_s=net, positive_kg_s=float(rates.clamp_min(0).sum(dtype=torch.float64)),
                negative_kg_s=float(rates.clamp_max(0).sum(dtype=torch.float64)),
                mapped_kg_s=rho * info["net source"], boundary_kg_s=out,
                residual_kg_s=net - out, imbalance_fraction=abs(net - out) / gross if gross else None,
                supersaturated_cells=int(fields["supersaturated"].sum()),
                invalid_q_cells=int(fields["invalid_q"].sum()))
    if dt is not None:
        for key in ("source", "positive", "negative", "boundary", "residual"):
            info[key + "_kg"] = info[key + "_kg_s"] * dt
    return fields, info
