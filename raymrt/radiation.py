"""Shortwave and longwave exchange on the visibility table.

All surfaces are Lambertian. With cosine-weighted directions the irradiance
an element receives from the surfaces it sees is the mean, over its
directions, of the radiosity (W m-2) of the element each direction ends on:

    E_e = (1 / D) * sum_d J[target(e, d)]

Shortwave:  J = albedo * E,        E = direct + sky + gather(J)
Longwave:   J = eps sigma T^4 + (1 - eps) * E,    E = sky + gather(J)

Both are solved by repeated gathering (each pass adds one more reflection).
The ground outside the raster is flat and unobstructed, with its own albedo,
emissivity and temperature.
"""

from __future__ import annotations

import math

import torch
from ._perf import OPT

from .device import ray_batch
from .geometry import FACE_NORMAL
from .rays import SKY, cosine_hemisphere, spread_offsets, sun_direction, to_world, trace
from .visibility import EXTERIOR_ID, SKY_ID, as_visibility

SBC = 5.67051e-8


class Radiation:
    """``table``: visibility table of all elements (visibility.build_visibility)
    built with the same ``n_theta``, ``n_phi``."""

    def __init__(self, scene, table, n_theta, n_phi, chunk=200_000, index_limit=160_000_000):
        if table.shape != (scene.n_elements, n_theta * n_phi):
            raise ValueError("the table must cover all elements with n_theta * n_phi directions")
        self.visibility = table
        table, crown, through = as_visibility(table)
        self.scene, self.table, self.chunk = scene, table, int(chunk)
        # rays that cross tree crowns (few): row, direction, what lies behind, the tree, and the share it takes
        if through is not None:
            where = (through < 255).nonzero(as_tuple=False)
            self._crown_row, self._crown_direction = where[:, 0], where[:, 1]
            self._crown_behind = table[where[:, 0], where[:, 1]].long() + 2
            self._crown_tree = crown[where[:, 0], where[:, 1]].long() + 2
            self._crown_share = 1.0 - through[where[:, 0], where[:, 1]].to(scene.dtype) / 255.0
        else:
            self._crown_row = None
        self.n_directions = table.shape[1]
        local = cosine_hemisphere(n_theta, n_phi, dtype=scene.dtype, device=scene.device)
        self.world_directions = torch.stack([to_world(local, face) for face in range(5)])      # (5, D, 3)
        self.normal_vector = scene.normal_vector
        self._local = local
        # full-size index for fast gathering when it fits in memory (8 bytes per entry)
        self._compact = "index" in OPT and scene.n_elements < 2**31-2
        self._surface = ("surface" in OPT and table.is_cuda and table.dtype == torch.int32
                         and table.is_contiguous() and self.n_directions == 128 and 0 < table.numel() < 2**31)
        self._delta_ids = None
        if (self._surface and "delta_exchange" in OPT and self._crown_row is not None
                and 0 < self._crown_row.numel() < 2**31-256):
            self._delta_ids = self._crown_tree.int(),self._crown_behind.int()
        self._index = None
        if not self._surface and table.numel() <= index_limit:
            self._index = table + 2 if self._compact else table.long() + 2
        self.sky_fraction = self._share(SKY_ID)
        self.exterior_fraction = self._share(EXTERIOR_ID)
        self._packed_lw = self._ordered_lw = None
        if self._surface and OPT.intersection(("lw_codes", "lw_rows")):
            from ._lw import prepare
            prepare(self)

    # ------------------------------------------------------------------
    def _rows(self):
        for start in range(0, self.scene.n_elements, self.chunk):
            yield slice(start, min(start + self.chunk, self.scene.n_elements))

    def _share(self, code):
        out = torch.empty(self.scene.n_elements, dtype=self.scene.dtype, device=self.scene.device)
        for rows in self._rows():
            out[rows] = (self.table[rows] == code).to(self.scene.dtype).mean(dim=1)
        if self._crown_row is not None:                  # the part of those rays that the crowns take
            lost = self._crown_share * (self._crown_behind == code + 2)
            out.index_add_(0, self._crown_row, -lost / self.n_directions)
        return out

    def _crowns(self, out, extended):
        """Correct a gathered mean for the rays that cross crowns: their
        blocked share sees the tree instead of what lies behind."""
        if self._crown_row is not None:
            change = self._crown_share * (extended[self._crown_tree] - extended[self._crown_behind])
            out.index_add_(0, self._crown_row, change / self.n_directions)
        return out

    def gather(self, radiosity, exterior=0.0):
        """Irradiance of every element from the surfaces it sees (the sky adds
        nothing here). ``exterior``: radiosity of the ground outside."""
        extended = torch.cat([torch.as_tensor([float(exterior), 0.0], dtype=radiosity.dtype, device=radiosity.device),
                              radiosity])                       # index 0: exterior (-2), 1: sky (-1)
        return self._gather_extended(extended)

    def _gather_extended(self, extended):
        radiosity = extended[2:]
        if (self._surface and not extended.requires_grad and extended.dtype in (torch.float32, torch.float64)
                and extended.device == self.table.device and extended.numel() == self.scene.n_elements + 2):
            from ._native import surface128
            if self._packed_lw is not None:
                from ._lw import packed_mean
                out = packed_mean(self._packed_lw, extended)
            else:
                out = surface128(self.table, extended)
            if self._delta_ids is not None and extended.dtype == self._crown_share.dtype:
                if self._ordered_lw is not None and torch.are_deterministic_algorithms_enabled():
                    from ._lw import correct
                    return correct(self._ordered_lw,self._delta_ids,self._crown_share,extended,out)
                from ._native import crown_changes
                delta = crown_changes(extended,*self._delta_ids,self._crown_share)
                return out.index_add_(0,self._crown_row,delta)
            return self._crowns(out, extended)
        if self._index is not None:
            if "lookup" in OPT and extended.device.type == "cpu" and not extended.requires_grad:
                from ._gather import surface_mean
                return self._crowns(surface_mean(self._index, extended), extended)
            if self._compact:
                values = extended.index_select(0, self._index.flatten()).view_as(self._index)
                return self._crowns(values.mean(dim=1), extended)
            return self._crowns(extended[self._index].mean(dim=1), extended)
        out = torch.empty_like(radiosity)
        for rows in self._rows():
            if self._compact:
                idx = self.table[rows] + 2
                out[rows] = extended.index_select(0, idx.flatten()).view_as(idx).mean(dim=1)
            else:
                out[rows] = extended[self.table[rows].long() + 2].mean(dim=1)
        return self._crowns(out, extended)

    def sky_irradiance(self, horizontal=None, radiance=None):
        """Irradiance from the sky. ``horizontal``: irradiance of an
        unobstructed horizontal surface under an isotropic sky (W m-2).
        ``radiance``: function of unit directions (..., 3) giving the sky
        radiance (W m-2 sr-1) for an anisotropic sky."""
        if radiance is None:
            return float(horizontal) * self.sky_fraction
        per_direction = radiance(self.world_directions)                     # (5, D)
        out = torch.empty(self.scene.n_elements, dtype=self.scene.dtype, device=self.scene.device)
        for rows in self._rows():
            seen = (self.table[rows] == SKY_ID).to(self.scene.dtype)
            values = per_direction[self.scene.normal[rows]]
            slanted = self.scene.slanted[rows].nonzero(as_tuple=True)[0]
            if slanted.numel():                           # walls with their own normal: their own directions
                values = values.clone()
                values[slanted] = radiance(self.scene.frames(slanted + rows.start, self._local))
            out[rows] = (seen * values).sum(dim=1) * math.pi / self.n_directions
        if self._crown_row is not None:                  # sky seen through crowns is dimmed
            rows, d = self._crown_row, self._crown_direction
            n = self.normal_vector[rows]
            local = self._local[d]
            flat = self.scene.normal[rows] == 4
            tangent = torch.stack([-n[:, 1], n[:, 0], torch.zeros_like(n[:, 0])], dim=1)
            direction = torch.where(flat[:, None], local, local[:, 2:3] * n + local[:, 0:1] * tangent
                                    + local[:, 1:2] * torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype, device=n.device))
            aligned = ~flat & ~self.scene.slanted[rows]   # grid-aligned walls keep the frames of to_world
            if bool(aligned.any()):
                direction[aligned] = self.world_directions[self.scene.normal[rows[aligned]], d[aligned]]
            lost = self._crown_share * (self._crown_behind == SKY_ID + 2) * radiance(direction)
            out.index_add_(0, rows, -lost * math.pi / self.n_directions)
        return out

    # ------------------------------------------------------------------
    def sunlit(self, altitude, azimuth, samples=16):
        """Sunlit fraction of every element (``samples`` well-spread points
        per element, so a shadow edge along the grid is resolved to
        1 / samples of the element) and the cosine of the sun's incidence
        angle."""
        scene = self.scene
        sun = sun_direction(altitude, azimuth, dtype=scene.dtype, device=scene.device)
        cosine = torch.clamp(self.normal_vector @ sun, min=0.0)
        lit = torch.zeros(scene.n_elements, dtype=scene.dtype, device=scene.device)
        if altitude <= 0:
            return lit, cosine * 0
        if "static" in OPT and getattr(self, "_samples", None) == samples:
            offsets = self._offsets
        else:
            offsets = spread_offsets(samples, seed=1, dtype=scene.dtype, device=scene.device)
            if "static" in OPT:
                self._samples, self._offsets = samples, offsets
        facing = (cosine > 0).nonzero(as_tuple=True)[0]
        per_chunk = max(1, ray_batch(scene.device) // offsets.shape[0])
        for start in range(0, facing.numel(), per_chunk):
            part = facing[start:start + per_chunk]
            origins = scene.origins(part, offsets=offsets).reshape(-1, 3)
            kind, _, _, _, depth, _, _ = trace(scene, origins, sun.expand_as(origins), crowns=True)
            through = (kind == SKY).to(scene.dtype) * torch.exp(-depth)      # crowns dim the beam (Beer-Lambert)
            lit[part] = through.reshape(part.numel(), -1).mean(dim=1)
        return lit, cosine

    def direct_irradiance(self, normal_irradiance, altitude, azimuth, samples=16):
        """Direct-beam irradiance of every element (W m-2)."""
        lit, cosine = self.sunlit(altitude, azimuth, samples)
        return float(normal_irradiance) * lit * cosine

    # ------------------------------------------------------------------
    def shortwave(self, albedo, direct, sky, exterior_albedo=0.15, exterior_irradiance=0.0, tolerance=1e-3,
                  max_bounces=100, direct_albedo=None):
        """Solve the shortwave exchange.

        ``albedo``, ``direct``, ``sky``: per-element tensors (albedo; direct
        and sky irradiance, W m-2). ``exterior_irradiance``: global irradiance
        of the open ground outside. Stops when one more reflection changes no
        irradiance by more than ``tolerance`` W m-2. ``direct_albedo``: the
        albedo for the direct beam where it differs from the diffuse albedo
        (e.g. depending on the sun's incidence angle); default ``albedo``.
        Returns incident, absorbed and radiosity tensors and the number of
        reflections."""
        first = direct + sky
        exterior = exterior_albedo * exterior_irradiance
        beam = 0.0 if direct_albedo is None else (direct_albedo - albedo) * direct     # extra reflection of the beam
        radiosity = albedo * first + beam
        incident, bounces = first, 0
        if type(self) is Radiation and radiosity.is_cuda and ("exchange" in OPT or "exchange_graph" in OPT) and not radiosity.requires_grad:
            from ._exchange import solve
            offset = beam if torch.is_tensor(beam) else first.new_zeros(())
            incident, radiosity, bounces = solve(self, first, incident, radiosity, albedo, offset,
                                                  exterior, tolerance, max_bounces, True)
        else:
            incident, bounces, change = first, 0, math.inf
            for bounces in range(1, max_bounces + 1):
                updated = first + self.gather(radiosity, exterior)
                change = float((updated - incident).abs().max())
                incident, radiosity = updated, albedo * updated + beam
                if change < tolerance:
                    break
            if getattr(self, "require_convergence", False) and (not math.isfinite(change) or change >= tolerance):
                raise RuntimeError(f"shortwave did not converge in {max_bounces} iterations (change {change:g})")
        return {"incident": incident, "absorbed": incident - radiosity, "radiosity": radiosity,
                "bounces": bounces, "exterior_radiosity": exterior}

    def longwave(self, emissivity, temperature, sky, exterior_emissivity=0.95, exterior_temperature=None,
                 exterior_sky=None, tolerance=1e-3, max_bounces=100):
        """Solve the longwave exchange.

        ``temperature``: per-element surface temperature (deg C). ``sky``:
        per-element sky irradiance (from sky_irradiance). ``exterior_sky``:
        downward longwave of the open ground outside (W m-2);
        ``exterior_temperature`` (deg C) defaults to the mean ground-level
        temperature. Returns incident, net absorbed (eps * (incident - sigma
        T^4)) and radiosity."""
        emitted = SBC * (temperature + 273.15) ** 4
        if exterior_temperature is None:
            exterior_temperature = float(temperature[self.scene.kind == 0].mean())
        exterior = exterior_emissivity * SBC * (exterior_temperature + 273.15) ** 4
        if exterior_sky is not None:
            exterior = exterior + (1 - exterior_emissivity) * float(exterior_sky)
        if "exchange_inputs" in OPT:
            source, reflect = emissivity * emitted, 1 - emissivity
            radiosity = source + reflect * sky
        else:
            radiosity = emissivity * emitted + (1 - emissivity) * sky
        incident, bounces = sky, 0
        if type(self) is Radiation and radiosity.is_cuda and ("exchange" in OPT or "exchange_graph" in OPT) and not radiosity.requires_grad:
            from ._exchange import solve
            if "exchange_inputs" not in OPT:
                source, reflect = emissivity * emitted, 1 - emissivity
            incident, radiosity, bounces = solve(self, sky, incident, radiosity, reflect,
                                                  source, exterior, tolerance, max_bounces, False)
        else:
            incident, bounces, change = sky, 0, math.inf
            for bounces in range(1, max_bounces + 1):
                updated = sky + self.gather(radiosity, exterior)
                change = float((updated - incident).abs().max())
                incident, radiosity = updated, emissivity * emitted + (1 - emissivity) * updated
                if change < tolerance:
                    break
            if getattr(self, "require_convergence", False) and (not math.isfinite(change) or change >= tolerance):
                raise RuntimeError(f"longwave did not converge in {max_bounces} iterations (change {change:g})")
        return {"incident": incident, "absorbed": emissivity * (incident - emitted), "radiosity": radiosity,
                "bounces": bounces, "exterior_radiosity": exterior}

    # ------------------------------------------------------------------
    def shortwave_budget(self, albedo, direct, sky, solution):
        """Power budget of the raster (W): what arrives must equal what is
        absorbed plus what leaves to the sky and to the exterior. The residual
        measures how well the table obeys reciprocity (A_i F_ij = A_j F_ji)."""
        area = self.scene.area
        arriving = float((area * (direct + sky)).sum())
        from_exterior = float((area * self.exterior_fraction).sum() * solution["exterior_radiosity"])
        absorbed = float((area * solution["absorbed"]).sum())
        to_sky = float((area * solution["radiosity"] * self.sky_fraction).sum())
        to_exterior = float((area * solution["radiosity"] * self.exterior_fraction).sum())
        residual = arriving + from_exterior - absorbed - to_sky - to_exterior
        return {"arriving": arriving, "from exterior": from_exterior, "absorbed": absorbed, "to sky": to_sky,
                "to exterior": to_exterior, "residual": residual,
                "residual / arriving": residual / max(arriving, 1e-12)}
