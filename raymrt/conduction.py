# Copied on 2026-12-04 from the authors' SOLWEIG surface energy balance code (wall_conduction.py);
# 2026-12-05: latent heat flux of evaporating surfaces (grass) added (``evaporating``, ``advance(..., vapour_pressure)``).
# ("voxel" here means any surface element: wall voxel, ground cell or roof cell).
"""Transient 1-D heat conduction through wall voxels, solved for all voxels at once.

Each voxel is a column of ``N`` cells between the outer surface (node 0) and
the inner surface (node N). Temperatures live on the ``N + 1`` nodes, so the
outer surface temperature is a state variable. Cells carry the material
properties, and layer boundaries coincide with nodes.

Outer node:  C0 dT0/dt = K_abs + L_abs - eps sigma T0^4 - h_out (T0 - Ta) - LE + G0 (T1 - T0)
Inner node:  CN dTN/dt = G(N-1) (T(N-1) - TN) + h_in (T_in - TN)      (h_in = 0: adiabatic)

Time stepping is implicit Euler; the emitted longwave is linearised and
iterated (Newton), each iteration being one tridiagonal (Thomas) solve that
is vectorised over voxels. Unlike the step-heating scheme of Wallenberg et
al. (2026), the wall keeps its temperature profile between time steps (heat
storage) and loses heat by convection.

Evaporating surfaces (``evaporating``; grass) also lose latent heat, as one
big leaf (the transpiration form of SOLWEIG-LEB's leaf energy balance, Kang
et al. 2026, Eq. 18, applied to the ground):

    LE = rho c_p / gamma * (e_s(T0) - e_a) / (r_a + r_s),   r_a = rho c_p / h_out

with the aerodynamic resistance r_a taken from the same convective
coefficient as the sensible heat, and the surface resistance r_s of the
ASCE-EWRI (2005) hourly reference grass (50 s/m by day, 200 s/m at night)
divided by the soil-water factor f_w = min(1, REW / 0.4) (Granier et al.
1999, as SOLWEIG-LEB). e_s is linearised in the Newton iteration.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from ._perf import OPT

SBC = 5.67051e-8
RHO_CP = 1.2 * 1005.0        # J m-3 K-1, air
GAMMA = 0.0665               # kPa K-1, psychrometric constant at 101 kPa


def saturation_vapour_pressure(t):
    """kPa at t deg C (Tetens), and its derivative (kPa K-1)."""
    es = 0.6108 * torch.exp(17.27 * t / (t + 237.3))
    return es, 4098.0 * es / (t + 237.3) ** 2
MIN_OUTER_CELLS = 4      # cells kept in the outermost layer however thin it is


def layer_grid(layers, n_cells=12, growth=1.5):
    """Cell sizes and properties for a wall given as layers, outside first.

    ``layers``: list of dicts with ``thickness`` (m), ``conductivity``
    (W m-1 K-1), ``density`` (kg m-3) and ``specific_heat`` (J kg-1 K-1).
    Cells are shared among layers in proportion to their thermal thickness
    d / sqrt(kappa); the outermost layer is refined towards the surface with
    the geometric ratio ``growth``. The outermost layer gets at least
    ``MIN_OUTER_CELLS`` cells (it carries the diurnal wave; a thin surface
    layer such as 8 cm paving over a thick base would otherwise get one
    cell). Returns ``dz, conductivity, volumetric
    heat capacity`` as float64 arrays of length ``n_cells``.
    """
    if n_cells < len(layers):
        raise ValueError("n_cells must be at least the number of layers")
    thermal = np.array([layer["thickness"] / math.sqrt(layer["conductivity"]
                                                       / (layer["density"] * layer["specific_heat"]))
                        for layer in layers])
    counts = np.maximum(1, np.round(n_cells * thermal / thermal.sum()).astype(int))
    counts[0] = max(counts[0], min(MIN_OUTER_CELLS, n_cells - (len(layers) - 1)))
    while counts.sum() > n_cells:
        inner = counts.copy()
        inner[0] = 0 if len(layers) > 1 else inner[0]
        counts[np.argmax(inner)] -= 1
    while counts.sum() < n_cells:
        counts[np.argmax(thermal / counts)] += 1
    dz, cond, heat = [], [], []
    for index, (layer, count) in enumerate(zip(layers, counts)):
        if index == 0 and count > 1 and growth != 1.0:
            weights = growth ** np.arange(count)
        else:
            weights = np.ones(count)
        dz.extend(layer["thickness"] * weights / weights.sum())
        cond.extend([layer["conductivity"]] * count)
        heat.extend([layer["density"] * layer["specific_heat"]] * count)
    return np.asarray(dz, float), np.asarray(cond, float), np.asarray(heat, float)


class WallConduction:
    """State and solver for the wall temperature profiles of all voxels.

    ``dz``, ``conductivity`` and ``heat_capacity`` (volumetric, J m-3 K-1) are
    tensors of shape (voxels, cells). ``emissivity``, ``h_out``, ``h_in`` and
    ``t_in`` may be scalars or per-voxel tensors. ``absorb_emissivity``: the
    incoming longwave is multiplied by the emissivity (physically consistent);
    False absorbs all of it, as the step-heating scheme does.
    """

    def __init__(self, dz, conductivity, heat_capacity, emissivity, h_out=10.0, h_in=8.0, t_in=22.0,
                 absorb_emissivity=True, max_substep=300.0, newton_iterations=3):
        self.device, self.dtype = dz.device, dz.dtype
        self.n_voxels, self.n_cells = dz.shape
        self.dz = dz
        self.conductance = conductivity / dz                       # between neighbouring nodes
        cell_capacity = heat_capacity * dz
        capacity = torch.zeros((self.n_voxels, self.n_cells + 1), dtype=self.dtype, device=self.device)
        capacity[:, :-1] += 0.5 * cell_capacity
        capacity[:, 1:] += 0.5 * cell_capacity
        self.capacity = capacity                                   # per node, J m-2 K-1
        self.emissivity = self._per_voxel(emissivity)
        self.h_out = self._per_voxel(h_out)
        self.h_in = self._per_voxel(h_in)
        self.t_in = self._per_voxel(t_in)
        self.inner_follows_air = torch.zeros(self.n_voxels, dtype=torch.bool, device=self.device)
        self.evaporating = torch.zeros(self.n_voxels, dtype=torch.bool, device=self.device)
        self.surface_resistance_day = self._per_voxel(50.0)      # s m-1, divided by f_w already
        self.surface_resistance_night = self._per_voxel(200.0)
        self.latent = torch.zeros(self.n_voxels, dtype=self.dtype, device=self.device)   # last LE, W m-2
        self.absorb_emissivity = bool(absorb_emissivity)
        self.max_substep = float(max_substep)
        self.newton_iterations = int(newton_iterations)
        self.temperature = None                                    # (voxels, nodes), deg C
        self.conducted_in = torch.zeros(self.n_voxels, dtype=self.dtype, device=self.device)
        # mean heat flux from the inner surface into the room over the last advance, h_in (T_N - t_in), W m-2
        # (positive: the wall heats the room; read by raymrt/energy.py)
        self.inner_flux = torch.zeros(self.n_voxels, dtype=self.dtype, device=self.device)

    def _per_voxel(self, value):
        return torch.as_tensor(value, dtype=self.dtype, device=self.device).expand(self.n_voxels).clone()

    @classmethod
    def from_layers(cls, layers_per_voxel_class, voxel_class, emissivity, n_cells=12, growth=1.5,
                    dtype=torch.float32, **kwargs):
        """``layers_per_voxel_class``: {class value: layers}; ``voxel_class``:
        tensor giving each voxel's class value."""
        shape = (voxel_class.numel(), n_cells)
        dz = torch.zeros(shape, dtype=dtype, device=voxel_class.device)
        cond, heat = torch.zeros_like(dz), torch.zeros_like(dz)
        assigned = torch.zeros(shape[0], dtype=torch.bool, device=voxel_class.device)
        for value, layers in layers_per_voxel_class.items():
            cells = [torch.tensor(a, dtype=dz.dtype, device=dz.device) for a in layer_grid(layers, n_cells, growth)]
            mask = voxel_class == value
            dz[mask], cond[mask], heat[mask] = cells
            assigned |= mask
        if not bool(assigned.all()):
            raise ValueError("Some voxels have no wall construction assigned")
        return cls(dz, cond, heat, emissivity, **kwargs)

    def reset(self, temperature=None):
        """Forget the profiles, or set every node to ``temperature`` (deg C)."""
        if temperature is None:
            self.temperature = None
        else:
            start = torch.as_tensor(temperature, dtype=self.dtype, device=self.device).expand(self.n_voxels)
            self.temperature = start[:, None].repeat(1, self.n_cells + 1)

    @property
    def surface_temperature(self):
        return self.temperature[:, 0]

    def stored_heat(self):
        """Heat content per unit wall area relative to 0 deg C (J m-2)."""
        return (self.capacity * self.temperature).sum(dim=1)

    def set_evaporation(self, mask, rew=1.0, rew_critical=0.4, day=50.0, night=200.0):
        """Let the voxels of ``mask`` evaporate (grass), with relative
        extractable soil water ``rew`` (scalar or per voxel; 1 = field capacity)."""
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        f_w = torch.clamp(torch.as_tensor(rew, dtype=self.dtype, device=self.device) / rew_critical, max=1.0)
        f_w = torch.clamp(f_w.expand(self.n_voxels), min=1e-6)
        self.evaporating = mask.clone()
        self.surface_resistance_day = torch.as_tensor(day, dtype=self.dtype, device=self.device) / f_w
        self.surface_resistance_night = torch.as_tensor(night, dtype=self.dtype, device=self.device) / f_w

    def advance(self, dt, k_absorbed, l_incoming, ta, h_out=None, t_in=None, vapour_pressure=None, daytime=True):
        """Advance all profiles by ``dt`` seconds with constant forcing.

        ``k_absorbed``: absorbed shortwave; ``l_incoming``: incoming longwave
        (W m-2); ``ta``: air temperature (deg C). Returns the outer surface
        temperature (deg C). ``t_in`` overrides the temperature behind the
        wall for this call (``inner_follows_air`` uses ``ta``: a cladding
        board in front of a ventilated cavity). ``vapour_pressure`` (kPa) of
        the air: needed when some voxels evaporate; ``daytime`` picks the
        day or night surface resistance.
        """
        as_voxels = lambda v: torch.as_tensor(v, dtype=self.dtype, device=self.device).expand(self.n_voxels)  # noqa: E731
        k_absorbed, l_incoming, ta = as_voxels(k_absorbed), as_voxels(l_incoming), as_voxels(ta)
        h_out = self.h_out if h_out is None else as_voxels(h_out)
        if t_in is None:
            t_in = torch.where(self.inner_follows_air, ta, self.t_in)
        else:
            t_in = as_voxels(t_in)
        if self.temperature is None:
            self.reset(ta)
        eps = self.emissivity
        source = k_absorbed + (eps * l_incoming if self.absorb_emissivity else l_incoming)
        substeps = max(1, int(math.ceil(float(dt) / self.max_substep - 1e-9)))
        step = float(dt) / substeps
        g = self.conductance
        n = self.n_cells
        use_cache = "coeff" in OPT and not torch.is_inference_mode_enabled()
        if use_cache:
            key = (step, *((id(v), v._version) for v in (self.capacity, g, self.h_in)))
        if use_cache and getattr(self, "_coeff_key", None) == key:
            c_dt, lower, upper, base_diag = self._coeff
        else:
            c_dt = self.capacity / step
            lower = torch.zeros_like(self.capacity)
            upper = torch.zeros_like(self.capacity)
            lower[:, 1:] = -g
            upper[:, :-1] = -g
            base_diag = c_dt.clone()
            base_diag[:, :-1] += g
            base_diag[:, 1:] += g
            base_diag[:, n] += self.h_in
            if use_cache:
                self._coeff_key = key
                self._coeff = c_dt, lower, upper, base_diag
        if "cuda_static" in OPT and source.is_cuda and not self.evaporating.is_inference():
            # Avoid one GPU reduction and host wait per material and hour.
            mask = self.evaporating
            if getattr(self, "_wet_mask", None) is not mask or self._wet_version != mask._version:
                self._wet_value = bool(mask.any())
                self._wet_mask, self._wet_version = mask, mask._version
            wet = self._wet_value
        else:
            wet = bool(self.evaporating.any())
        if wet:
            if vapour_pressure is None:
                raise ValueError("evaporating surfaces need the vapour pressure of the air")
            e_a = as_voxels(vapour_pressure)
            r_s = self.surface_resistance_day if daytime else self.surface_resistance_night
            # LE = c (e_s(T0) - e_a) / gamma, c = h_out r_a / (r_a + r_s), r_a = rho c_p / h_out
            c_latent = torch.where(self.evaporating, h_out / (1.0 + r_s * h_out / RHO_CP), torch.zeros_like(h_out))
        boundary = ("boundary" in OPT and not wet and torch.device(self.device).type == "cpu"
                    and not (source.requires_grad or self.temperature.requires_grad))
        # Keep Torch powers in FP32. Fusing them changed rounding in the 64 m regression.
        if boundary and "dry" in OPT and self.dtype == torch.float64 and self.newton_iterations > 0:
            arrays = (self.temperature, c_dt, base_diag, g, eps, source, h_out, ta, self.h_in, t_in)
            if not any(a.requires_grad for a in arrays):
                from ._columns import dry
                self.temperature, self.conducted_in, self.inner_flux = dry(arrays, substeps, self.newton_iterations, SBC)
                self.latent = torch.zeros_like(self.conducted_in)
                return self.temperature[:, 0]
        args = (c_dt, base_diag, lower, upper, g, eps, source, h_out, ta, t_in)
        if ("graph" in OPT and not wet and source.is_cuda and self.newton_iterations > 0
                and not torch.cuda.is_current_stream_capturing()):
            arrays = (self.h_in, self.temperature, *args)
            if not any(x.requires_grad for x in arrays):
                from ._graph import advance
                return advance(self, arrays, substeps)
        return self._substeps(substeps, *args, boundary, wet, c_latent if wet else None, e_a if wet else None)

    def _substeps(self, substeps, c_dt, base_diag, lower, upper, g, eps, source, h_out, ta, t_in,
                  boundary, wet, c_latent, e_a):
        n = self.n_cells
        conducted = torch.zeros_like(self.conducted_in)
        released = torch.zeros_like(self.conducted_in)
        latent = torch.zeros_like(self.conducted_in)
        for _ in range(substeps):
            old = self.temperature
            rhs_base = c_dt * old
            rhs_base[:, n] += self.h_in * t_in
            guess = old[:, 0]
            for iteration in range(self.newton_iterations):
                tk = guess + 273.15
                radiative = 4.0 * eps * SBC * tk ** 3
                if boundary:
                    from ._columns import solve
                    d0 = base_diag[:, 0] + (radiative + h_out)
                    r0 = rhs_base[:, 0] + (source - eps * SBC * tk ** 4 + radiative * guess + h_out * ta)
                    new = solve(lower, base_diag, upper, rhs_base, d0, r0)
                    guess = new[:, 0]
                    continue
                if ("edge_columns" in OPT and "cuda_columns" in OPT and not wet and base_diag.is_cuda
                        and n in (12,14) and self.n_voxels and not any(a.requires_grad for a in
                            (lower, upper, base_diag, rhs_base, source, eps, h_out, ta))):
                    from ._native import edge_columns
                    d0 = base_diag[:,0] + (radiative + h_out)
                    r0 = rhs_base[:,0] + (source - eps * SBC * tk ** 4 + radiative * guess + h_out * ta)
                    # Intermediate Newton iterations only need the exterior
                    # temperature. The final iteration keeps the entire column.
                    if "edge_guess" in OPT and iteration + 1 < self.newton_iterations:
                        guess = edge_columns(lower,base_diag,upper,rhs_base,d0,r0,guess_only=True)
                    else:
                        new = edge_columns(lower,base_diag,upper,rhs_base,d0,r0)
                        guess = new[:,0]
                    continue
                diag = base_diag.clone()
                diag[:, 0] += radiative + h_out
                rhs = rhs_base.clone()
                rhs[:, 0] += source - eps * SBC * tk ** 4 + radiative * guess + h_out * ta
                if wet:
                    es, slope = saturation_vapour_pressure(guess)
                    diag[:, 0] += c_latent * slope / GAMMA
                    rhs[:, 0] -= c_latent * (es - slope * guess - e_a) / GAMMA
                new = _thomas(lower, diag, upper, rhs)
                guess = new[:, 0]
            self.temperature = new
            conducted += g[:, 0] * (new[:, 0] - new[:, 1]) / substeps
            released += self.h_in * (new[:, n] - t_in) / substeps
            if wet:
                latent += c_latent * (saturation_vapour_pressure(new[:, 0])[0] - e_a) / GAMMA / substeps
        self.latent = latent
        self.conducted_in = conducted          # mean heat flux from surface into the wall, W m-2
        self.inner_flux = released
        return self.temperature[:, 0]


def _thomas(lower, diag, upper, rhs):
    """Solve tridiagonal systems row-wise: one system per row of the inputs."""
    if "cuda_columns" in OPT and diag.is_cuda and 0 < diag.shape[1] <= 32 and diag.shape[0]:
        from ._native import cuda_columns
        return cuda_columns(lower, diag, upper, rhs)
    if "columns" in OPT and diag.device.type == "cpu" and not (diag.requires_grad or rhs.requires_grad):
        from ._columns import solve
        return solve(lower, diag, upper, rhs)
    n = diag.shape[1]
    c_prime = torch.empty_like(diag)
    d_prime = torch.empty_like(diag)
    c_prime[:, 0] = upper[:, 0] / diag[:, 0]
    d_prime[:, 0] = rhs[:, 0] / diag[:, 0]
    for j in range(1, n):
        denom = diag[:, j] - lower[:, j] * c_prime[:, j - 1]
        c_prime[:, j] = upper[:, j] / denom
        d_prime[:, j] = (rhs[:, j] - lower[:, j] * d_prime[:, j - 1]) / denom
    out = torch.empty_like(diag)
    out[:, -1] = d_prime[:, -1]
    for j in range(n - 2, -1, -1):
        out[:, j] = d_prime[:, j] - c_prime[:, j] * out[:, j + 1]
    return out
