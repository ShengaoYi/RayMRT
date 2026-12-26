"""Steady, single-temperature columns under prescribed background air."""
import math

import torch

from .air.humidity import LV, RHO, saturation_pa, specific_humidity
from .air.transport import RHO_CP
from .radiation import SBC


def solve_crowns(rad, initial, emissivity, shortwave, longwave_at, dt, air_temperature, *,
                 q, p_pa, r_heat, r_vapour, r_stomata, available_kg=None, stress=1.,
                 tolerance=0.01, max_iterations=60):
    """Solve leaf temperature and mutual LW at fixed solid temperatures.

    q in kg/kg, p_pa in Pa. Resistances in s/m are effective values on
    one-sided leaf area (both sides already combined). Scalars or one value
    per canopy_index. stress multiplies stomatal conductance. Zero closes
    stomata. available_kg is the allocated mass for this step, never debited
    here. No condensation or intercepted water model. tolerance in W/m² leaf.
    """
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("positive finite time step and tolerance required")
    area = rad.leaf_area
    def columns(x):
        return torch.as_tensor(x, **rad.kw).expand_as(area)
    q, p, rh, rv, rs, stress = map(columns, (q, p_pa, r_heat, r_vapour, r_stomata, stress))
    cap = columns(available_kg) / dt if available_kg is not None else columns(math.inf)
    if (not all(torch.isfinite(v).all() for v in (q, p, rh, rv, rs, stress))
            or not ((q >= 0) & (q < 1) & (p > 0) & (rh > 0) & (rv > 0) & (rs > 0)
                    & (stress >= 0) & (stress <= 1) & (cap >= 0)).all()
            or (available_kg is not None and not torch.isfinite(cap).all())):
        raise ValueError("invalid leaf forcing, resistance or water allocation")
    h = RHO_CP / rh
    gv = stress / (rv * stress + rs)
    i = slice(rad.start, None, 2)
    c = rad.area[rad.start:]
    sw = c * shortwave["absorbed"][i]
    temp = initial.clone()
    leaf = temp[i].clone()
    for _ in range(max_iterations):
        temp[rad.start:] = leaf.repeat_interleave(2)
        lw = longwave_at(temp)
        es = saturation_pa(leaf)
        if not ((es < p) & (leaf > -100.) & (leaf < 100.)).all():
            raise RuntimeError("leaf state outside the saturation model range")
        deficit = specific_humidity(es, p) - q
        potential = area * RHO * gv * deficit.clamp_min(0.)
        water = torch.minimum(potential, cap)
        sensible = area * h * (leaf - air_temperature)
        latent = LV * water
        residual = sw + c * lw["absorbed"][i] - sensible - latent
        if (residual.abs() <= tolerance * area + 1e-8).all():
            return temp, lw, dict(sensible_W=sensible, latent_W=latent, water_kg_s_total=water,
                                  demand_kg_s_at_leaf_T=potential, used_kg=water * dt,
                                  residual_W=residual, condensation_possible=deficit < 0)
        # Damped Newton with lagged incident LW. Re-evaluate both the active
        # supply constraint and incident radiation at every new temperature.
        des = es * (17.502 * 240.97) / (240.97 + leaf)**2
        dq = 0.622 * p * des / (p - 0.378 * es)**2
        dlatent = LV * RHO * gv * dq * ((deficit > 0) & (potential < cap))
        slope = area * (h + dlatent) + c * emissivity[i] * 4 * SBC * (leaf + 273.15)**3
        leaf += (residual / slope.clamp_min(1e-15)).clamp(-8., 8.)
    raise RuntimeError("leaf energy and longwave iteration did not converge")
