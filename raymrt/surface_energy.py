"""P2 indoor air, internal mass and adiabatic floor surface, in °C.

The massless longwave balance is eliminated together with the zone equations.
The interior faces of walls, roofs and windows retain their own temperatures.
All zone arrays have buildings on axis 0. Surface groups use the fixed order
opaque wall, roof, glass, internal mass, floor. See docs/building_energy_p2_CN.md.
"""
import numpy as np
import torch

from .conduction import SBC
from .energy import RHO_CP_AIR, air_rho_cp
from .glazed_energy import GlazedBuildingEnergy


def natural_convection(delta):
    """Lagged group coefficients in W/(m² K). ASHRAE vertical and Walton
    horizontal correlations, with vertical approximation for glazing.
    EnergyPlus Engineering Reference 26.2, Inside Heat Balance, TARP.
    """
    factor = np.full_like(delta, 1.31, dtype=float)
    for i, sign in ((1, -1), (4, 1)):
        factor[:, i] = np.where(sign * delta[:, i] > 0, 9.482 / 6.238, 1.810 / 2.382)
    return np.maximum(0.5, factor * np.cbrt(np.abs(delta)))


def distribute_solar(area, beam, total, floor_absorptance):
    """Beam first reaches the floor. Spread the remainder by opaque A*alpha.
    Retain all transmitted power indoors, as in P1. No second SHGC gain.
    """
    weights = area * np.array([0.7, 0.7, 0.0, 0.7, floor_absorptance])
    direct = floor_absorptance * beam
    power = weights * ((total - direct) / weights.sum(axis=1))[:, None]
    power[:, 4] += direct
    return power


class SurfaceBuildingEnergy(GlazedBuildingEnergy):
    """Optional P2 solver. Use step() exactly as for GlazedBuildingEnergy.
    'lumped' locks floor and mass together to isolate the extra degree of freedom.
    'fixed' uses 3.2 W/(m² K) for all interior convection as a sensitivity case.
    P2 computes its own indoor films, overriding h_in on owned faces.
    """

    def __init__(self, model, *, variant="P2", floor_capacity=19200.0, floor_absorptance=0.7, **kwargs):
        super().__init__(model, **kwargs)
        if variant not in ("P2", "lumped", "fixed"):
            raise ValueError("Unknown zone variant")
        if not np.isfinite(floor_capacity) or floor_capacity <= 0 or not 0 <= floor_absorptance <= 1:
            raise ValueError("Invalid floor capacity or absorptance")
        self.variant = variant
        self.floor_absorptance = floor_absorptance
        a = self.info.floor_area_m2.to_numpy()
        self.group_area = np.column_stack(
            (
                self.info.opaque_wall_m2,
                self.info.footprint_m2,
                self.info.window_area_m2,
                self._prop("internal_area") * a,
                a,
            )
        )
        self.capacity = np.column_stack(
            (RHO_CP_AIR * self.info.volume_m3, self._prop("internal_capacity") * a, floor_capacity * a)
        )
        if (
            not np.isfinite(self.capacity).all()
            or np.any(self.capacity <= 0)
            or np.any(self.group_area[:, 3] <= 0)
        ):
            raise ValueError("P2 requires active floors and internal mass")
        self.info["floor_capacity_J_K"] = self.capacity[:, 2]
        self.info["mass_capacity_J_K"] = self.capacity[:, 1]
        self.hr = 4 * SBC * 298.15**3 * np.array([0.9, 0.9, 0.84, 0.9, 0.9])
        self.rad = self.group_area * self.hr
        self.surface = self.room.copy()
        self.faces = np.repeat(self.room[:, None], 5, axis=1)
        self.radiant = self.room.copy()

    def _prepare_zone(self, dt, ta, hour, sw, pulse):
        area = self.group_area
        hc = natural_convection(self.faces - self.room[:, None])
        if self.variant == "fixed":
            hc.fill(3.2)
        self.hc, self.conv = hc, hc * area
        self.film = hc + self.hr
        self.solar = distribute_solar(area, sw["transmitted_beam"], sw["transmitted"], self.floor_absorptance)
        q = np.divide(self.solar, area, out=np.zeros_like(area), where=area > 0)
        self.offset = q / self.film
        for ids, solver in self._parts():
            h = self._tensor(self.film)[self._index[ids], self._is_roof[ids].long()]
            solver.h_in = torch.where((self._is_wall | self._is_roof)[ids], h, solver.h_in)
        self.previous = np.column_stack((self.room, self.mass, self.surface))
        self.storage = self.capacity / dt
        p, info = self._prop, self.info
        _, _, self.gains = self._conductances(hour, ta)
        rho_cp = air_rho_cp(ta, self.pressure)
        self.vent = rho_cp * area[:, 4] * p("outdoor_air") * self._schedule("outdoor_air", hour)
        self.inf = (
            rho_cp
            * info.wall_area_m2.to_numpy()
            * p("infiltration_wall")
            * self._schedule("infiltration", hour)
        )
        self.qrad = 0.5 * self.gains + pulse
        self.available = self._schedule("hvac", hour) > 0
        self.limits = p("heating_setpoint"), p("cooling_setpoint")
        self._assemble(ta)
        return np.column_stack((self.room, self.radiant))

    def _assemble(self, ta):
        # Rows: air, mass, floor, massless radiant balance. Thermal links
        # between any two unknowns enter their two balances with opposite signs.
        c, r = self.conv, self.rad
        n = len(c)
        k = np.zeros((n, 4, 4))
        k[:, 0, 0] = self.storage[:, 0] + c.sum(axis=1) + self.vent + self.inf
        k[:, 3, 3] = r.sum(axis=1)
        for i, j in ((1, 3), (2, 4)):
            k[:, i, i] = self.storage[:, i] + c[:, j] + r[:, j]
            k[:, i, 0] = k[:, 0, i] = -c[:, j]
            k[:, i, 3] = k[:, 3, i] = -r[:, j]
        b = np.zeros((n, 4))
        b[:, :3] = self.storage * self.previous
        b[:, 0] += 0.5 * self.gains + (self.vent + self.inf) * ta
        b[:, 1:3] += self.solar[:, 3:]
        b[:, 3] = self.qrad
        # Constrain T_floor=T_mass by summing their equations, without
        # dropping any area or capacity. Solve once for the response to
        # constant sources, envelope convection, and envelope radiation.
        p = np.eye(4) if self.variant != "lumped" else np.eye(3)[[0, 1, 1, 2]]
        loads = np.empty((n, 4, 3))
        loads[:, :, 0] = b
        loads[:, :, 1:] = np.eye(4)[:, [0, 3]]
        self.response = p @ np.linalg.solve(p.T @ k @ p, p.T @ loads)

    def _boundaries(self, eq):
        t = (self.hc * eq[:, 0, None] + self.hr * eq[:, 1, None]) / self.film + self.offset
        temp = self._tensor(t)
        boundary = temp[self._index, self._is_roof.long()]
        return boundary, temp[self.index, 2], self._tensor(self.film[:, 2])[self.index]

    def _iterate_zone(self, dt, ta, hour, inner, gi, sw, pulse):
        area, c, r = self.group_area, self.conv, self.rad
        moments = np.column_stack(
            (
                self._sum(inner * self._opaque * self._is_wall),
                self._sum(inner * self._opaque * self._is_roof),
                self._walls(gi * self.window_area[self.w]),
            )
        )
        faces = np.divide(moments, area[:, :3], out=np.zeros_like(moments), where=area[:, :3] > 0)
        qconv = (c[:, :3] * faces).sum(axis=1)
        qlw = (r[:, :3] * faces).sum(axis=1)
        base, air_gain, rad_gain = self.response.transpose(2, 0, 1)
        free = base + air_gain * qconv[:, None] + rad_gain * qlw[:, None]
        target = np.where(self.available, np.clip(free[:, 0], *self.limits), free[:, 0])
        hvac = (target - free[:, 0]) / air_gain[:, 0]
        state = free + air_gain * hvac[:, None]
        air, mass, surface, radiant = state.T
        self.faces = np.column_stack((faces, mass, surface))
        self.surface, self.radiant = surface, radiant
        cooling = np.maximum(-hvac, 0.0)
        electricity = cooling / self._prop("cop")
        conv = c * (self.faces - air[:, None])
        rad = r * (self.faces - radiant[:, None])
        storage = self.storage * (state[:, :3] - self.previous)
        terms = dict(
            ventilation=self.vent * (ta - air),
            infiltration=self.inf * (ta - air),
            air=(self.vent + self.inf) * (ta - air),
            internal=self.gains + pulse,
            stored=storage.sum(axis=1),
            cooling=cooling,
            heating=np.maximum(hvac, 0),
            electricity=electricity,
            rejected=cooling + electricity,
            surface_conv=conv[:, :3].sum(axis=1),
            surface_rad=rad[:, :3].sum(axis=1),
            mass_conv=conv[:, 3],
            floor_conv=conv[:, 4],
            mass_rad=rad[:, 3],
            floor_rad=rad[:, 4],
            air_stored=storage[:, 0],
            mass_stored=storage[:, 1],
            floor_stored=storage[:, 2],
            radiant_source=self.qrad,
            radiant_residual=rad.sum(axis=1) + self.qrad,
            air_residual=conv.sum(axis=1)
            + 0.5 * self.gains
            + (self.vent + self.inf) * (ta - air)
            + hvac
            - storage[:, 0],
            solid_residual=self.solar[:, 3:].sum(axis=1)
            - (rad[:, 3:] + conv[:, 3:]).sum(axis=1)
            - storage[:, 1:].sum(axis=1),
        )
        for j, name in enumerate(("wall", "roof", "glass", "mass", "floor")):
            terms["solar_" + name] = self.solar[:, j]
            terms["internal_rad_" + name] = self.qrad * r[:, j] / r.sum(axis=1)
            terms["hc_" + name] = self.hc[:, j]
        self._glass_power = conv[:, 2], rad[:, 2]
        return state[:, [0, 3]], air, mass, terms

    def _glass_exchange(self, gi, air, mass):
        return self._glass_power

    def _end_temperatures(self):
        return dict(**super()._end_temperatures(), t_surface=self.surface, t_radiant_balance=self.radiant)

    def _commit_zone(self, trial):
        super()._commit_zone(trial)
        self.surface, self.faces, self.radiant = trial.surface, trial.faces, trial.radiant
