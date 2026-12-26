"""Opt-in P1 glazed envelope. Call GlazedBuildingEnergy.step IN PLACE OF
before_step / model.step / add, including spin-up. One call must stay within
one local schedule hour. Surface fluxes use actual areas, powers are W.
"""
from copy import copy
import math

import numpy as np
import pandas as pd
import torch

from .geometry import GROUND, WALL, ROOF
from .rays import sun_direction
from .conduction import SBC
from .energy import BuildingEnergy, H_MASS, RHO_CP_AIR, air_rho_cp
from .glazing import simple_glass, glass_faces, window_fractions


class GlazedBuildingEnergy(BuildingEnergy):
    """Two-node RC, separate air and radiant exchange, massless equivalent
    glazing, Lambertian exterior. model.temperature is longwave-equivalent
    on mixed facets. Use fluxes['sensible'] for the actual mean heat flux.
    window_net = transmitted + glass_inner. The glass term includes the
    inward release of absorbed solar. Never add SHGC or U gains again.
    Flux arrays are indexed by scene element except glass_outer, glass_inner
    and glass_residual (wall order, meaningful only where fraction > 0).
    """

    def __init__(
        self,
        model,
        *,
        layout="uniform",
        sill=1.0,
        width_fraction=1.0,
        terrain=None,
        explicit=None,
        tolerance=None,
        max_iterations=40,
        **kwargs,
    ):
        scene = model.scene
        if WALL not in model.parts or ROOF not in model.parts:
            raise ValueError("P1 requires a building with walls and roof")
        if {"window_angular", "panes", "mode"} & kwargs.keys():
            raise ValueError("P1 always uses the two-node RC and simple-glass angular properties")
        super().__init__(model, mode="rc", **kwargs)
        self.tol = tolerance if tolerance is not None else (2e-4 if scene.dtype == torch.float32 else 1e-5)
        self.max_iterations = max_iterations
        self.w = slice(scene.n_top, scene.tree_start)
        owner = self.element_index[self.w]
        p = self._prop
        if np.any((p("wwr") < 0) | (p("wwr") > 1)) or np.any(p("cop") <= 0):
            raise ValueError("Invalid WWR or COP")
        if not (0 < self.tol and self.max_iterations >= 1):
            raise ValueError("Invalid iteration controls")
        if not np.all((p("inside_convective_fraction") >= 0) & (p("inside_convective_fraction") <= 1)):
            raise ValueError("Invalid indoor convective fraction")
        f = window_fractions(
            scene,
            owner,
            p("wwr"),
            layout=layout,
            terrain=terrain,
            storeys=self.info.floors.to_numpy(),
            sill=sill,
            width_fraction=width_fraction,
            explicit=explicit,
        )
        self.fraction = self._tensor(f)
        self.area = scene.area.to(torch.float64)
        self.window_area = torch.zeros_like(self.area)
        self.window_area[self.w] = self.fraction * self.area[self.w]
        self._opaque = torch.where(self._is_wall | self._is_roof, self.area - self.window_area, 0.0)
        self.info["window_area_m2"] = self._sum(self.window_area)
        self.info["opaque_wall_m2"] = self.info.wall_area_m2 - self.info.window_area_m2
        self.index = self._index[self.w]
        self.hi = torch.zeros_like(model.albedo)
        for ids, solver in self._parts():
            if solver.inner_follows_air.any():
                raise ValueError("Ventilated cladding is not a zone boundary")
            self.hi[ids] = solver.h_in
        self.h_total = self._sum(self.hi * (self._opaque + self.window_area))
        glasses = [
            simple_glass(q["u_window"], q["shgc"], q.get("solar_absorptance")) for q in self.properties
        ]
        self.G = self._tensor([1 / x.resistance for x in glasses])[self.index]
        self.diffuse = self._tensor(np.stack([x.diffuse() for x in glasses]))[self.index]
        self.normal = self._tensor([[x.tau, x.rho] for x in glasses])[self.index]
        self.coeff = self._tensor([x.coeff for x in glasses])[self.index]
        self.eps = self._tensor([x.emissivity for x in glasses])[self.index]
        self.emissivity = self._mix(model.emissivity, self.eps)
        self._full_fraction = torch.zeros_like(model.albedo)
        self._full_fraction[self.w] = self.fraction
        self.step_limit = min(s.max_substep for ids, s in model.parts.values())

    def before_step(self, *args, **kwargs):
        raise RuntimeError("Use the coupled step() instead")

    add = before_step

    def _tensor(self, x):
        return torch.as_tensor(x, dtype=self.scene.dtype, device=self.scene.device)

    def _mix(self, opaque, glass):
        result = opaque.clone()
        result[self.w] = torch.lerp(opaque[self.w], glass, self.fraction)
        return result

    def _solar(self, altitude, azimuth, dni, dhi, day):
        model, w = self.model, self.w
        mu = (
            self.scene.normal_vector[w]
            @ sun_direction(altitude, azimuth, dtype=self.scene.dtype, device=self.scene.device)
        ).clamp(0, 1)
        x = mu[:, None]
        a, b, c, d = self.coeff.unbind(2)
        ft, fr = (x * (a + x * (b + x * (c + x * d)))).unbind(1)
        t, r = self.normal.unbind(1)
        tb = torch.where(mu == 1, t, t * ft).clamp(0, 1)
        rb = torch.minimum(torch.where(mu == 1, r, 1 + (1 - r) * fr).clamp(min=0), 1 - tb)
        td, rd, ad = self.diffuse.unbind(1)
        albedo = self._mix(model.albedo, rd)
        direct, sky, sw, sky_rad = model.shortwave_step(
            altitude, azimuth, dni, dhi, day, albedo, self._mix(model.albedo, rb)
        )
        total = sw["incident"]
        reflected = total - direct - sky
        absorbed = sw["absorbed"].clone()
        absorbed[w] = total[w] * (1 - model.albedo[w])
        glass = direct[w] * (1 - tb - rb) + (total[w] - direct[w]) * ad
        transmitted = direct[w] * tb + (total[w] - direct[w]) * td
        actual = self._mix(absorbed, glass)
        through = torch.zeros_like(actual)
        through[w] = self.fraction * transmitted
        domain_sw = model.radiation.shortwave_budget(albedo, direct, sky, sw)
        fluxes = dict(
            domain_sw_residual_W=domain_sw["residual"],
            direct=direct,
            shortwave_sky=sky,
            shortwave_reflected=reflected,
            shortwave_incident=total,
            shortwave_radiosity=sw["radiosity"],
            shortwave_exterior=sw["exterior_radiosity"],
            shortwave_absorbed=actual,
            shortwave_transmitted=through,
            shortwave_residual=total - sw["radiosity"] - through - actual,
            forcing=dict(
                altitude=altitude,
                azimuth=azimuth,
                direct_normal=dni,
                diffuse_horizontal=dhi if altitude > 0 else 0.0,
                sky_radiance=sky_rad,
            ),
        )

        def solar_power(value):
            return self._walls(value * self.window_area[w])

        terms = dict(
            transmitted=solar_power(transmitted),
            transmitted_beam=solar_power(tb * direct[w]),
            transmitted_sky=solar_power(td * sky[w]),
            transmitted_reflected=solar_power(td * reflected[w]),
            glass_absorbed=solar_power(glass),
            window_incident=solar_power(total[w]),
        )
        return fluxes, absorbed, glass, terms

    def _walls(self, values):
        out = torch.zeros(len(self.buildings), dtype=torch.float64, device=self.scene.device)
        return out.index_add_(0, self.index, values.double()).cpu().numpy()

    def _room(self, dt, ta, hour, inner_power, solar, pulse):
        # inner_power = sum(h_i A_i T_inner). Separate h_c(T_inner-T_air)
        # and h_r(T_inner-T_mass) even when they have opposite signs.
        p, info = self._prop, self.info
        floor = info.floor_area_m2.to_numpy()
        _, _, internal = self._conductances(hour, ta)
        vent = air_rho_cp(ta, self.pressure) * floor * p("outdoor_air") * self._schedule("outdoor_air", hour)
        inf = (
            air_rho_cp(ta, self.pressure)
            * info.wall_area_m2.to_numpy()
            * p("infiltration_wall")
            * self._schedule("infiltration", hour)
        )
        ca = RHO_CP_AIR * info.volume_m3.to_numpy() / dt
        cm = p("internal_capacity") * floor / dt
        hm = H_MASS * p("internal_area") * floor
        f = p("inside_convective_fraction")
        a = ca + hm + vent + inf + f * self.h_total
        b = cm + hm + (1 - f) * self.h_total
        ra = ca * self.room + f * inner_power + 0.5 * internal + (vent + inf) * ta
        rm = cm * self.mass + (1 - f) * inner_power + 0.5 * internal + solar + pulse
        free = (ra + hm * rm / b) / (a - hm * hm / b)
        air = np.where(
            self._schedule("hvac", hour) > 0,
            np.clip(free, p("heating_setpoint"), p("cooling_setpoint")),
            free,
        )
        mass = (rm + hm * air) / b
        hvac = np.where(air == free, 0.0, a * air - hm * mass - ra)
        cooling = np.maximum(-hvac, 0.0)
        electricity = cooling / p("cop")
        terms = dict(
            ventilation=vent * (ta - air),
            infiltration=inf * (ta - air),
            air=(vent + inf) * (ta - air),
            internal=internal + pulse,
            stored=ca * (air - self.room) + cm * (mass - self.mass),
            cooling=cooling,
            heating=np.maximum(hvac, 0.0),
            electricity=electricity,
            rejected=cooling + electricity,
            surface_conv=f * (inner_power - self.h_total * air),
            surface_rad=(1 - f) * (inner_power - self.h_total * mass),
        )
        return air, mass, terms

    def _prepare_zone(self, dt, ta, hour, sw, pulse):
        f = self._prop("inside_convective_fraction")
        return f * self.room + (1 - f) * self.mass

    def _boundaries(self, eq):
        boundary = self._tensor(eq)[self._index]
        return boundary, boundary[self.w], self.hi[self.w]

    def _iterate_zone(self, dt, ta, hour, inner, gi, sw, pulse):
        w = self.w
        inner_power = self._sum(self.hi * inner * self._opaque) + self._walls(
            self.hi[w] * gi * self.window_area[w]
        )
        air, mass, terms = self._room(dt, ta, hour, inner_power, sw["transmitted"], pulse)
        f = self._prop("inside_convective_fraction")
        return f * air + (1 - f) * mass, air, mass, terms

    def _glass_exchange(self, gi, air, mass):
        w = self.w
        f = self._prop("inside_convective_fraction")
        moment = self._walls(self.hi[w] * gi * self.window_area[w])
        h = self._walls(self.hi[w] * self.window_area[w])
        return f * (moment - air * h), (1 - f) * (moment - mass * h)

    def _end_temperatures(self):
        return dict(t_room=self.room, t_mass=self.mass)

    def _commit_zone(self, trial):
        self.room, self.mass = trial.room, trial.mass

    def _advance(self, dt, ta, hour, ho, sky_lw, sky, vapour, daytime, pulse, solar, surface_air):
        model, w = self.model, self.w
        fluxes, absorbed, glass, sw = solar
        eq = self._prepare_zone(dt, ta, hour, sw, pulse)
        rad_temp = model.temperature.clone()
        rad_temp[model.is_tree] = surface_air[model.is_tree]
        wall_air = surface_air[w]
        ground = self.scene.kind == GROUND
        lw_tol = min(model.longwave_tolerance, self.tol * 2)
        # advance() replaces profiles, never modifies an old tensor in place.
        start = {kind: s.temperature for kind, (_, s) in model.parts.items()}
        initial = {kind: s.stored_heat() for kind, (_, s) in model.parts.items()}
        for iteration in range(1, self.max_iterations + 1):
            lw = model.radiation.longwave(
                self.emissivity,
                rad_temp,
                sky,
                model.exterior_emissivity,
                float(rad_temp[ground].mean()),
                sky_lw,
                tolerance=lw_tol,
            )
            incident = lw["incident"]
            boundary, glass_boundary, glass_h = self._boundaries(eq)
            outer = rad_temp.clone()
            inner = torch.zeros_like(outer)
            for kind, (ids, s) in model.parts.items():
                s.temperature = start[kind]
                if kind in (WALL, ROOF):
                    s.t_in = torch.where((self._is_wall | self._is_roof)[ids], boundary[ids], s.t_in)
                outer[ids] = s.advance(
                    dt,
                    absorbed[ids],
                    incident[ids],
                    surface_air[ids],
                    h_out=ho[ids],
                    vapour_pressure=vapour,
                    daytime=daytime,
                )
                inner[ids] = s.temperature[:, -1]
            go, gi = glass_faces(wall_air, glass_boundary, incident[w], glass, ho[w], glass_h, self.G, self.eps)
            # Equivalent emission for the existing radiosity solver.
            emission = self._mix(model.emissivity * (outer + 273.15) ** 4, self.eps * (go + 273.15) ** 4)
            new = outer.clone()
            new[w] = torch.where(
                self.emissivity[w] > 0,
                (emission[w] / self.emissivity[w].clamp_min(1e-12)) ** 0.25 - 273.15,
                outer[w],
            )
            new_eq, air, mass, terms = self._iterate_zone(dt, ta, hour, inner, gi, sw, pulse)
            error = max(float((new - rad_temp).abs().max()), float(np.abs(new_eq - eq).max()))
            if error <= self.tol:
                break
            rad_temp, eq = new, new_eq
        else:
            raise RuntimeError(f"Zone did not converge after {self.max_iterations} trials, delta={error:g} K")

        self.room, self.mass = air, mass
        model.temperature = new
        sensible = self._mix(ho * (outer - surface_air), ho[w] * (go - wall_air))
        sensible[model.is_tree] = 0
        net_lw = self.emissivity * incident - SBC * emission
        qglass = glass_h * (gi - glass_boundary)
        g_res = glass + self.eps * (incident[w] - SBC * (go + 273.15) ** 4) - ho[w] * (go - wall_air) - qglass
        qin = torch.zeros_like(outer)
        stored = torch.zeros_like(outer)
        for kind, (ids, s) in model.parts.items():
            qin[ids] = s.inner_flux
            stored[ids] = (s.stored_heat() - initial[kind]) / dt
        qwall = self._sum(qin * self._opaque * self._is_wall)
        qroof = self._sum(qin * self._opaque * self._is_roof)
        qwin = self._walls(qglass * self.window_area[w])
        external = fluxes["shortwave_absorbed"] + net_lw - sensible
        area = self._opaque + self.window_area
        room_res = (
            qwall
            + qroof
            + qwin
            + sw["transmitted"]
            + terms["internal"]
            + terms["air"]
            + terms["heating"]
            - terms["cooling"]
            - terms["stored"]
        )
        env_res = external - self._mix(qin, qglass) - (1 - self._full_fraction) * stored
        glass_max = torch.zeros(len(self.buildings), dtype=go.dtype, device=go.device)
        glass_max.scatter_reduce_(
            0, self.index, torch.where(self.fraction > 0, g_res.abs(), 0.0), reduce="amax"
        )
        glass_max = glass_max.cpu().numpy()
        glass_conv, glass_rad = self._glass_exchange(gi, air, mass)
        terms.update(
            roof=qroof,
            wall=qwall,
            glass_inner=qwin,
            window_net=qwin + sw["transmitted"],
            envelope_stored=self._sum(self._opaque * stored),
            exterior_h=self._sum(area * sensible),
            exterior_lw=self._sum(area * net_lw),
            exterior_sw_abs=self._sum(area * fluxes["shortwave_absorbed"]),
            room_residual=room_res,
            envelope_abs_residual=self._sum(area * env_res.abs()),
            building_residual=room_res + self._sum(area * env_res),
            glass_max_W_m2=glass_max,
            glass_conv=glass_conv,
            glass_rad=glass_rad,
            iterations=iteration,
            delta_K=error,
        )
        fluxes.update(
            longwave_incident=incident,
            longwave_radiosity=lw["radiosity"],
            longwave_exterior=lw["exterior_radiosity"],
            opaque_temperature=outer,
            glass_outer=go,
            glass_inner=gi,
        )
        return terms, dict(
            sensible=sensible,
            wall_storage=(1 - self._full_fraction) * stored,
            envelope_residual=torch.where(area > 0, env_res, 0.0),
            glass_sensible=ho[w] * (go - wall_air),
            glass_net_lw=self.eps * (incident[w] - SBC * (go + 273.15) ** 4),
            longwave_net=net_lw,
            inner_flux=self._mix(qin, qglass),
            glass_residual=g_res,
        )

    def step(
        self,
        dt,
        altitude,
        azimuth,
        direct_normal,
        diffuse_horizontal,
        air_temperature,
        sky_longwave,
        *,
        local_hour,
        h_out=None,
        surface_air_temperature=None,
        intake_air_temperature=None,
        day_of_year=None,
        relative_humidity=None,
        radiant_pulse=0.0,
        time=None,
        record=True,
    ):
        """Advance both solvers once, constant forcing. radiant_pulse in W per building.
        Return step means in W and end temperatures in °C. Failed trials leave
        all caller states untouched. Substeps also update the zone.

        Optional spatial dry-bulb inputs in °C: surface_air_temperature in
        scene element order for exterior convection and tree emission, and
        intake_air_temperature in building order for ventilation and leakage.
        Each defaults independently to scalar air_temperature, still used
        for initialization and background vapour pressure.
        """
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected positive dt")
        # Copy only mutable state containers; static geometry and tensors are shared.
        trial = copy(self)
        m = trial.model = copy(self.model)
        m.parts = {k: (ids, copy(s)) for k, (ids, s) in self.model.parts.items()}
        ta = float(air_temperature)
        if surface_air_temperature is None:
            surface_air = self._tensor(ta).expand_as(m.albedo)
        else:
            surface_air = self._tensor(surface_air_temperature)
            if surface_air.shape != m.albedo.shape or not torch.isfinite(surface_air).all():
                raise ValueError("Need one finite air temperature per scene element")
        intake = ta
        if intake_air_temperature is not None:
            intake = np.asarray(intake_air_temperature, dtype=float)
            if intake.shape != (len(self.buildings),) or not np.isfinite(intake).all():
                raise ValueError("Need one finite intake temperature per building")
        if m.temperature is None:
            m.temperature = torch.full_like(m.albedo, ta)
        for ids, s in m.parts.values():
            if s.temperature is None:
                s.reset(ta)
        ho = self._tensor(m.h_out if h_out is None else h_out).expand_as(m.albedo)
        vapour = (
            None
            if relative_humidity is None
            else float(relative_humidity) * 0.006108 * math.exp(17.27 * ta / (ta + 237.3))
        )
        solar = trial._solar(altitude, azimuth, direct_normal, diffuse_horizontal, day_of_year)
        fluxes, _, _, sw = solar
        fluxes["forcing"]["sky_longwave"] = sky_longwave
        sky = m.radiation.sky_irradiance(sky_longwave)
        n = max(1, math.ceil(dt / self.step_limit - 1e-9))
        means = {}
        solver_means = {}
        for _ in range(n):
            terms, fields = trial._advance(
                dt / n, intake, local_hour, ho, sky_longwave, sky, vapour, altitude > 0, radiant_pulse, solar,
                surface_air,
            )
            for kind, (_, solver) in m.parts.items():
                for name in ("conducted_in", "inner_flux", "latent"):
                    key = kind, name
                    solver_means[key] = solver_means.get(key, 0.0) + getattr(solver, name) / n
            for name, value in terms.items():
                if name in ("iterations", "delta_K", "glass_max_W_m2"):
                    means[name] = np.maximum(means.get(name, 0), value)
                else:
                    means[name] = means.get(name, 0) + value / n
            for name, value in fields.items():
                fluxes[name] = fluxes.get(name, 0) + value / n
        rows = pd.DataFrame(
            dict(
                time=time,
                hour=int(local_hour) % 24,
                dt=dt,
                building=self.buildings,
                **trial._end_temperatures(),
                **sw,
                **means,
            )
        )
        if not np.isfinite(rows.drop(columns="time").to_numpy()).all():
            raise RuntimeError("Non-finite coupled results")
        self._commit_zone(trial)
        self.model.temperature, self.model.fluxes = m.temperature, fluxes
        for kind, (_, s) in m.parts.items():
            target = self.model.parts[kind][1]
            for name in ("temperature", "t_in", "h_in", "conducted_in", "inner_flux", "latent"):
                setattr(target, name, solver_means.get((kind, name), getattr(s, name)))
        if record:
            self.rows.append(rows)
        return rows
