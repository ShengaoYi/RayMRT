"""Building cooling loads from a RayMRT surface run: one zone per building.

For the opt-in, energy-conserving glazed envelope use
raymrt.glazed_energy.GlazedBuildingEnergy.step instead of the legacy driver below.

Two legacy modes (docs/building_energy_plan_CN.md):

"ideal" (version 1): ideal air conditioning holds the room at the
SurfaceModel's ``t_in`` all the time and there is no internal thermal mass:
the load of a step is the heat that enters the zone in that step.

"rc" (version 2): the room air temperature floats. Each building has an air
node (air heat capacity) and an internal-mass node (interior floors,
partitions, furniture; the envelope's own mass is in the conduction
profiles), which also stands for the other inside surfaces: the inner
surfaces of walls and roofs exchange with the air by convection
(inside_convective_fraction of h_in) and with this node by radiation (the
rest), as the star network of ISO 13790. Ideal air conditioning with unlimited capacity holds the air
between the heating and cooling setpoints while the HVAC schedule is on;
when it is off the room floats. Before every surface step the room
temperature of the step is predicted and given to the walls and roofs as
their inner boundary (``WallConduction.t_in``); after the step the room
balance is solved again with the flux the walls really delivered.

Gains of a step (W), read after every ``SurfaceModel.step``:

  Q_opaque             sum over the building's roof and wall elements of
                       A f_opaque h_in (T_inner - T_room): the inner-surface
                       flux of the conduction solver (WallConduction.inner_flux);
                       f_opaque = 1 on roofs and 1 - WWR on walls
  Q_window_solar       WWR SHGC sum_walls A K_incident: the shortwave reaching
                       each wall element (direct + sky + all reflections,
                       model.fluxes["shortwave_incident"]): what a cool
                       pavement reflects onto the facades enters through the
                       windows here
  Q_window_conduction  U_window WWR A_walls (Ta - T_room)
  Q_internal           floor area x (people + lights + equipment) x schedules
  Q_air                rho c_p (outdoor air + infiltration) (Ta - T_room)

"ideal": cooling = max(sum, 0), heating = max(-sum, 0). "rc": the window
solar gain and half of the internal gains go to the mass node, the rest to
the air node (ISO 13790 style split); the loads come from the two-node
balance, and the difference to the sum of the gains is heat stored in the
internal mass and the air. Sensible loads only. Electricity = cooling / COP;
heat rejected to the outdoor air = cooling + electricity (air-cooled
condensers on the roof; ``rejection_map``, the ``extra`` source of
raymrt/air/exchange.surface_sources).

Known simplifications: the facade is opaque in the surface model (the glazed
share of each wall element keeps the wall's albedo and conduction, its inner
flux is not counted); no ground floor exchange (adiabatic); SHGC has an optional
clear-glass angular correction; Ta is the forcing air temperature.

Buildings: connected building cells (4-neighbours) by default, or an id
raster. A wall element belongs to the higher of the two cells it stands
between, so every facade goes to its own building. Buildings that touch the
edge of the domain are flagged (``edge``): the scene continues them outwards
(border "edge"), so they miss the walls on that side.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .geometry import ROOF, WALL

RHO_CP_AIR = 1.2 * 1005.0          # J m-3 K-1 at about 20 C and sea level (room air capacity)
H_MASS = 9.1                       # W m-2 K-1, internal mass surface to air (ISO 13790 h_ms)
R_AIR, CP_AIR = 287.05, 1005.0     # J kg-1 K-1


def air_rho_cp(temperature, pressure=101325.0):
    """rho c_p of outdoor air (J m-3 K-1) at its temperature (deg C) and the pressure (Pa)."""
    return pressure / (R_AIR * (np.asarray(temperature, float) + 273.15)) * CP_AIR

# Weekday hourly fractions, local hours 0-23 (hour 0 = 00:00-01:00). DOE prototype buildings, PNNL scorecard
# (PNNL_Prototype_Scorecards.xlsx, sheet "Schedule Summary", energycodes.gov, read 2026-12-07).
# Medium Office (OfficeMedium), Mon-Fri:
_OFFICE = {
    "people": [0, 0, 0, 0, 0, 0, 0.1, 0.2, 0.95, 0.95, 0.975703, 0.95, 0.513528, 0.95, 0.975703, 0.95, 0.95, 0.3,
               0.1, 0.1, 0.1, 0.1, 0.05, 0.05],
    "lights": [0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.3, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.5, 0.3,
               0.3, 0.2, 0.2, 0.1, 0.05],
    "equipment": [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.9, 0.9, 0.9, 0.9, 0.8, 0.9, 0.9, 0.9, 0.9, 0.5, 0.4,
                  0.4, 0.4, 0.4, 0.4, 0.4],
    "hvac": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    "infiltration": [1, 1, 1, 1, 1, 1, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25,
                     0.25, 0.25, 0.25, 0.25, 1, 1],
}
_OFFICE["outdoor_air"] = list(_OFFICE["hvac"])
# Mid-rise Apartment (ApartmentMidRise), apartments, every day:
_APARTMENT = {
    "people": [1, 1, 1, 1, 1, 1, 1, 0.85, 0.39, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.3, 0.52, 0.87, 0.87,
               0.87, 1, 1, 1],
    "lights": [0.01132, 0.01132, 0.01132, 0.01132, 0.03395, 0.07355, 0.07921, 0.07355, 0.03395, 0.02263, 0.02263,
               0.02263, 0.02263, 0.02263, 0.02263, 0.03961, 0.07921, 0.11316, 0.15277, 0.18106, 0.18106, 0.12448,
               0.0679, 0.02829],
    "equipment": [0.45, 0.41, 0.39, 0.38, 0.38, 0.43, 0.54, 0.65, 0.66, 0.67, 0.69, 0.7, 0.69, 0.66, 0.65, 0.68,
                  0.8, 1, 1, 0.93, 0.89, 0.85, 0.71, 0.58],
    "hvac": [1] * 24,
    "infiltration": [1] * 24,
    "outdoor_air": [1] * 24,
}

# Per building type. From the PNNL scorecard (ASHRAE 90.1-2004 prototypes, sheets "Building Summary" and
# "raw_data"): wwr, lights (lighting power density, W m-2 of floor), equipment (plug and process, W m-2),
# occupant_area (m2 per person), infiltration_wall (m3 s-1 per m2 of above-ground exterior wall, times the
# infiltration schedule), outdoor_air of the apartment (0.026 m3/s per 88.25 m2 apartment) and the setpoints
# (cooling 24 C; heating 21 C office, 21.1 C apartment). NOT from that table (assumptions, see the plan):
# floor_height, shgc, u_window, sensible_per_person, outdoor_air of the office (ASHRAE 62.1 estimate),
# cop, internal_capacity (J K-1 per m2 of floor, ISO 13790 "light" class: the envelope's mass is counted
# in the conduction profiles), internal_area (m2 of internal mass surface per m2 of floor) and
# inside_convective_fraction ("rc": the share of h_in that is convection to the room air; the rest is
# radiation to the other inside surfaces, lumped with the internal mass node).
BUILDING_TYPES = {
    "office": {"floor_height": 3.96, "wwr": 0.33, "shgc": 0.25, "u_window": 3.0, "occupant_area": 18.58,
               "sensible_per_person": 75.0, "lights": 11.03, "equipment": 8.07, "outdoor_air": 0.43e-3,
               "infiltration_wall": 0.001025, "cop": 3.0, "cooling_setpoint": 24.0, "heating_setpoint": 21.0,
               "internal_capacity": 110e3, "internal_area": 2.5, "inside_convective_fraction": 0.4,
               "schedule": _OFFICE},
    "apartment": {"floor_height": 3.05, "wwr": 0.199, "shgc": 0.40, "u_window": 3.5, "occupant_area": 35.3,
                  "sensible_per_person": 75.0, "lights": 17.44, "equipment": 6.67, "outdoor_air": 0.026 / 88.25,
                  "infiltration_wall": 0.001025, "cop": 3.0, "cooling_setpoint": 24.0, "heating_setpoint": 21.1,
                  "internal_capacity": 110e3, "internal_area": 2.5, "inside_convective_fraction": 0.4,
                  "schedule": _APARTMENT},
}
BUILDING_TYPES["residential"] = BUILDING_TYPES["apartment"]          # the name of the first prototype
COMPONENTS = ["roof", "wall", "window_solar", "window_conduction", "internal", "air"]


def glazing_angular(cosine, panes=2, n=1.526):
    """Solar transmittance of ``panes`` clear uncoated glass panes at the
    incidence cosine, relative to normal incidence: Fresnel reflection at
    every surface (s and p averaged, all inter-reflections, absorption
    neglected), T = (1 - r) / (1 + (2 panes - 1) r). Used as the angular
    dependence of the SHGC (the absorbed-and-reradiated share is taken to
    follow the same curve)."""
    def transmittance(c):
        c = np.clip(np.asarray(c, float), 1e-9, 1.0)
        s = np.sqrt(1 - c ** 2)
        ct = np.sqrt(1 - (s / n) ** 2)
        rs = ((c - n * ct) / (c + n * ct)) ** 2
        rp = ((ct - n * c) / (ct + n * c)) ** 2
        t = lambda r: (1 - r) / (1 + (2 * panes - 1) * r)
        return 0.5 * (t(rs) + t(rp))
    return transmittance(cosine) / transmittance(1.0)


def glazing_diffuse(panes=2, n=1.526):
    """The same factor for isotropic diffuse light (cosine-weighted over the hemisphere)."""
    theta = (np.arange(2000) + 0.5) / 2000 * np.pi / 2
    weight = np.sin(2 * theta)
    return float((glazing_angular(np.cos(theta), panes, n) * weight).sum() / weight.sum())


def label_buildings(building):
    """Id raster (0: none, 1..n) of connected building cells (4-neighbours)."""
    from scipy import ndimage
    labels, _ = ndimage.label(np.asarray(building, bool))
    return labels.astype(np.int64)


class BuildingEnergy:
    """Loads of every building over the steps of a run.

    ``model``: a SurfaceModel. ``building_ids``: id raster of the scene's
    shape (0: no building; default: connected building cells).
    ``height_above_ground``: raster (m) for the number of floors (default:
    the height range of the building's walls). ``building_type``: a key of
    BUILDING_TYPES for all buildings, or a dict {id: key}; ``properties``:
    values that replace those of the type (all buildings). ``mode``:
    "ideal" or "rc" (module docstring). ``window_angular``: the SHGC falls
    off with the angle of incidence of the sun (glazing_angular, double
    glazing) and is lower for diffuse light (glazing_diffuse); False: the
    SHGC applies to all the incident shortwave as it is.

    Use per step:  energy.before_step(dt, ta, local_hour); model.step(...);
    energy.add(dt, ta, local_hour, time, record). In "rc" mode call both for
    the spin-up steps too (record=False), so the rooms warm up with the walls.
    """

    def __init__(self, model, building_ids=None, height_above_ground=None, building_type="office",
                 properties=None, mode="ideal", window_angular=True, panes=2, pressure=101325.0):
        if mode not in ("ideal", "rc"):
            raise ValueError("mode must be 'ideal' or 'rc'")
        self.mode = mode
        self.window_angular, self.panes = bool(window_angular), int(panes)
        self.pressure = float(pressure)
        self.diffuse_factor = glazing_diffuse(self.panes) if self.window_angular else 1.0
        self.model, scene = model, model.scene
        self.scene = scene
        kind = scene.kind_np
        roof_cells = (kind[:scene.n_top] == ROOF).reshape(scene.rows, scene.cols)
        ids = label_buildings(roof_cells) if building_ids is None else np.where(roof_cells, building_ids, 0)
        ids = np.asarray(ids, np.int64)
        self.ids_raster = ids
        element_building = np.zeros(scene.n_elements, np.int64)
        element_building[:scene.n_top] = ids.ravel()
        if scene.n_wall:
            element_building[scene.n_top:scene.tree_start] = ids[scene.wall_row, scene.wall_col]
        element_building[(kind != ROOF) & (kind != WALL)] = 0               # ground, trees
        self.buildings = np.unique(ids[ids > 0])
        index = np.zeros(int(ids.max()) + 1 if ids.size else 1, np.int64)
        index[self.buildings] = np.arange(len(self.buildings))
        self.element_index = np.where(element_building > 0, index[element_building], -1)
        n = len(self.buildings)
        area = scene.area_np
        is_wall, is_roof = (kind == WALL) & (self.element_index >= 0), (kind == ROOF) & (self.element_index >= 0)
        count = lambda mask, w: np.bincount(self.element_index[mask], weights=w[mask], minlength=n)
        footprint = count(is_roof, area)
        wall_area = count(is_wall, area)
        types = building_type if isinstance(building_type, dict) else {}
        self.properties = []
        for b in self.buildings:
            name = types.get(int(b), "office") if isinstance(building_type, dict) else building_type
            props = dict(BUILDING_TYPES[name])
            props.update(properties or {})
            self.properties.append(props)
        prop = lambda key: np.array([p[key] for p in self.properties], float)
        if height_above_ground is not None:
            h = np.asarray(height_above_ground, float)
            height = np.array([np.nanmean(h[ids == b]) for b in self.buildings])
        else:
            z_hi = np.full(n, -np.inf)
            z_lo = np.full(n, np.inf)
            if scene.n_wall:
                w = self.element_index[scene.n_top:scene.tree_start]
                ok = w >= 0
                np.maximum.at(z_hi, w[ok], scene.wall_z_hi[ok])
                np.minimum.at(z_lo, w[ok], scene.wall_z_lo[ok])
            height = np.where(np.isfinite(z_hi - z_lo), z_hi - z_lo, prop("floor_height"))
        floors = np.maximum(1, np.round(height / prop("floor_height")))
        edge = np.zeros(n, bool)
        border = np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]])
        edge[np.isin(self.buildings, border)] = True
        self.info = pd.DataFrame({"building": self.buildings, "footprint_m2": footprint, "height_m": height,
                                  "floors": floors.astype(int), "floor_area_m2": footprint * floors,
                                  "volume_m3": footprint * np.maximum(height, 1.0), "wall_area_m2": wall_area,
                                  "window_area_m2": wall_area * prop("wwr"), "edge": edge})
        # per-element weights (torch, on the scene's device): opaque area and window area x SHGC
        which = np.maximum(self.element_index, 0)
        opaque = np.where(is_roof, area, 0.0) + np.where(is_wall, area * (1 - prop("wwr")[which]), 0.0)
        glazing = np.where(is_wall, area * (prop("wwr") * prop("shgc"))[which], 0.0)
        as_t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=scene.device)
        self._index = torch.as_tensor(which, device=scene.device)
        self._opaque, self._glazing = as_t(opaque), as_t(glazing)
        self._is_roof, self._is_wall = torch.as_tensor(is_roof, device=scene.device), torch.as_tensor(
            is_wall, device=scene.device)
        self._prop = prop
        self.rows = []
        # rc state: room air and internal mass temperatures, the room temperature the walls were given
        start = prop("cooling_setpoint")
        self.room, self.mass, self.predicted = start.copy(), start.copy(), start.copy()
        self.predicted_surface = start.copy()
        self.mismatch = 0.0                    # largest |inside surface temperature - its prediction| so far, K

    # ------------------------------------------------------------------
    def _sum(self, values):
        out = torch.zeros(len(self.buildings), dtype=torch.float64, device=self.scene.device)
        out.index_add_(0, self._index, values)
        return out.cpu().numpy()

    def _parts(self):
        return [self.model.parts[kind] for kind in (ROOF, WALL) if kind in self.model.parts]

    def setpoint(self):
        """The room temperature behind roofs and walls in "ideal" mode (the model's t_in)."""
        for _, solver in self._parts():
            return float(solver.t_in.mean())
        raise ValueError("the model has no roofs or walls")

    def _schedule(self, name, hour):
        return np.array([q["schedule"][name][int(hour) % 24] for q in self.properties], float)

    def _conductances(self, hour, air_temperature):
        """Window + air exchange conductance to the outdoor air (W K-1) and the internal gains (W), per
        building. The outdoor air brought in carries rho c_p at its own temperature and the site pressure."""
        p, info = self._prop, self.info
        floor = info.floor_area_m2.to_numpy()
        flow = (floor * p("outdoor_air") * self._schedule("outdoor_air", hour)
                + info.wall_area_m2.to_numpy() * p("infiltration_wall") * self._schedule("infiltration", hour))
        h_window = p("u_window") * info.window_area_m2.to_numpy()
        internal = floor * (p("sensible_per_person") / p("occupant_area") * self._schedule("people", hour)
                            + p("lights") * self._schedule("lights", hour)
                            + p("equipment") * self._schedule("equipment", hour))
        return h_window, air_rho_cp(air_temperature, self.pressure) * flow, internal

    def _envelope_linear(self, air_temperature):
        """Q_env(T) = e - g T from the inner node temperatures at the start of the step (W, W K-1). A profile
        not started yet starts at the air temperature (WallConduction.advance)."""
        e = torch.zeros(self.scene.n_elements, dtype=torch.float64, device=self.scene.device)
        g = torch.zeros_like(e)
        for ids, solver in self._parts():
            h = solver.h_in.to(torch.float64)
            t = (solver.temperature[:, -1].to(torch.float64) if solver.temperature is not None
                 else torch.full_like(h, float(air_temperature)))
            e[ids], g[ids] = h * t, h
        return self._sum(e * self._opaque), self._sum(g * self._opaque)

    def _solve_room(self, dt, ta, hour, e, g, solar):
        """Two-node balance over ``dt`` (implicit Euler). The envelope delivers Q_env = e - g T_s, T_s =
        f T_air + (1 - f) T_mass the temperature its inner surfaces see (f: inside_convective_fraction);
        the share f of it goes to the air, the rest to the mass node. Returns air and mass temperature and
        the HVAC heat (W, positive: heating)."""
        p, info = self._prop, self.info
        h_window, h_air, internal = self._conductances(hour, ta)
        floor = info.floor_area_m2.to_numpy()
        c_air = RHO_CP_AIR * info.volume_m3.to_numpy() / dt
        c_mass = p("internal_capacity") * floor / dt
        h_mass = H_MASS * p("internal_area") * floor
        f = p("inside_convective_fraction")
        r = 1.0 - f
        h_out = h_window + h_air
        # air:  a11 Ta + a12 Tm = b1 + Q_hvac      mass:  a21 Ta + a22 Tm = b2
        a11 = c_air + f * f * g + h_out + h_mass
        a12 = f * r * g - h_mass
        b1 = c_air * self.room + f * e + 0.5 * internal + h_out * ta
        a21 = r * f * g - h_mass
        a22 = c_mass + r * r * g + h_mass
        b2 = c_mass * self.mass + r * e + solar + 0.5 * internal
        det = a11 * a22 - a12 * a21
        free = (b1 * a22 - a12 * b2) / det
        on = self._schedule("hvac", hour) > 0
        cool, heat = p("cooling_setpoint"), p("heating_setpoint")
        air = np.where(on & (free > cool), cool, np.where(on & (free < heat), heat, free))
        held = air != free
        mass = np.where(held, (b2 - a21 * air) / a22, (a11 * b2 - a21 * b1) / det)
        hvac = np.where(held, a11 * air + a12 * mass - b1, 0.0)          # heat added by the HVAC (negative: cooling)
        return air, mass, hvac

    def _surface_temperature(self, air, mass):
        f = self._prop("inside_convective_fraction")
        return f * air + (1.0 - f) * mass

    def before_step(self, dt, air_temperature, local_hour):
        """"rc": predict the room of the coming step and give the walls and roofs the temperature their inner
        surfaces see (air and the other inside surfaces, inside_convective_fraction) as their inner boundary.
        "ideal": nothing."""
        if self.mode != "rc":
            return
        e, g = self._envelope_linear(air_temperature)
        solar = self._last_solar if hasattr(self, "_last_solar") else np.zeros(len(self.buildings))
        air, mass, _ = self._solve_room(dt, float(air_temperature), local_hour, e, g, solar)
        self.predicted = air
        self.predicted_surface = self._surface_temperature(air, mass)
        room = torch.as_tensor(self.predicted_surface, dtype=torch.float64, device=self.scene.device)[self._index]
        for ids, solver in self._parts():
            inside = torch.as_tensor(self.element_index[ids.cpu().numpy()] >= 0, device=self.scene.device)
            solver.t_in = torch.where(inside, room[ids].to(solver.dtype), solver.t_in)

    def add(self, dt, air_temperature, local_hour, time=None, record=True):
        """Loads (W) of every building for the step just computed by
        model.step. ``local_hour`` (0-23) picks the schedules. Returns the
        rows of the step (a DataFrame); kept in ``table()`` when ``record``."""
        ta = float(air_temperature)
        inner = torch.zeros(self.scene.n_elements, dtype=torch.float64, device=self.scene.device)
        g_el = torch.zeros_like(inner)
        for ids, solver in self._parts():
            inner[ids] = solver.inner_flux.to(torch.float64)
            g_el[ids] = solver.h_in.to(torch.float64)
        opaque = inner * self._opaque
        roof = self._sum(torch.where(self._is_roof, opaque, torch.zeros_like(opaque)))
        wall = self._sum(torch.where(self._is_wall, opaque, torch.zeros_like(opaque)))
        window_solar = self._sum(self.window_irradiance() * self._glazing)
        p = self._prop
        h_window, h_air, internal = self._conductances(local_hour, ta)
        extra = {}
        if self.mode == "ideal":
            room = np.full(len(self.buildings), self.setpoint())
            window_conduction, air = h_window * (ta - room), h_air * (ta - room)
            total = roof + wall + window_solar + window_conduction + internal + air
            cooling, heating = np.maximum(total, 0.0), np.maximum(-total, 0.0)
        else:
            # the walls delivered roof + wall with the predicted inside temperature; linearise around it
            g = self._sum(g_el * self._opaque)
            e = roof + wall + g * self.predicted_surface
            room, mass, hvac = self._solve_room(dt, ta, local_hour, e, g, window_solar)
            surface = self._surface_temperature(room, mass)
            self.mismatch = max(self.mismatch, float(np.abs(surface - self.predicted_surface).max()))
            envelope_correction = -g * (surface - self.predicted_surface)
            roof_share = np.divide(roof, roof + wall, out=np.full_like(roof, 0.5), where=np.abs(roof + wall) > 0)
            roof, wall = roof + roof_share * envelope_correction, wall + (1 - roof_share) * envelope_correction
            window_conduction, air = h_window * (ta - room), h_air * (ta - room)
            total = roof + wall + window_solar + window_conduction + internal + air
            cooling, heating = np.maximum(-hvac, 0.0), np.maximum(hvac, 0.0)
            self.room, self.mass, self._last_solar = room, mass, window_solar
            extra = {"t_room": room, "t_mass": mass, "stored": total - cooling + heating}
        electricity = cooling / p("cop")
        rows = pd.DataFrame({"time": time, "hour": int(local_hour) % 24, "dt": float(dt), "building": self.buildings,
                             "roof": roof, "wall": wall, "window_solar": window_solar,
                             "window_conduction": window_conduction, "internal": internal, "air": air,
                             "cooling": cooling, "heating": heating, "electricity": electricity,
                             "rejected": cooling + electricity, **extra})
        if record:
            self.rows.append(rows)
        return rows

    def window_irradiance(self):
        """Shortwave on every element weighted by the glass's angular transmittance (W m-2): the direct beam
        times glazing_angular of its incidence, the rest (sky and reflections) times glazing_diffuse."""
        fluxes = self.model.fluxes
        incident = fluxes["shortwave_incident"].to(torch.float64)
        if not self.window_angular:
            return incident
        direct = fluxes["direct"].to(torch.float64)
        if not torch.is_tensor(direct) or float(direct.abs().max()) == 0.0:
            return incident * self.diffuse_factor
        from .rays import sun_direction
        forcing = fluxes["forcing"]
        sun = sun_direction(forcing["altitude"], forcing["azimuth"], dtype=torch.float64, device=self.scene.device)
        cosine = (self.scene.normal_vector.to(torch.float64) @ sun).clamp(min=0.0)
        factor = torch.as_tensor(glazing_angular(cosine.cpu().numpy(), self.panes), dtype=torch.float64,
                                 device=self.scene.device)
        return direct * factor + (incident - direct) * self.diffuse_factor

    def table(self):
        """All recorded steps: one row per building and step, loads in W."""
        return pd.concat(self.rows, ignore_index=True) if self.rows else pd.DataFrame()

    def rejection_map(self, rows):
        """Heat rejected (W) per raster cell for one step's ``rows`` (from
        ``add``), spread evenly over each building's roof cells: the
        ``extra`` source of the air model, at roof level."""
        per_building = dict(zip(rows.building, rows.rejected))
        out = np.zeros(self.ids_raster.shape)
        for b in self.buildings:
            cells = self.ids_raster == b
            out[cells] = per_building.get(b, 0.0) / cells.sum()
        return out


def daily_summary(table, info, interior_only=True):
    """Sums over the run, kWh, for all buildings (or those not on the edge):
    each component, cooling, heating, electricity, the peak cooling load
    (kW, sum over buildings) and the cooling per m2 of floor."""
    keep = info.building[~info.edge] if interior_only else info.building
    t = table[table.building.isin(keep)]
    kwh = lambda col: float((t[col] * t.dt).sum() / 3.6e6)
    components = (["roof", "wall", "transmitted", "glass_inner", "internal", "air", "stored", "rejected"]
                  if "transmitted" in t else COMPONENTS)
    out = {name: kwh(name) for name in components + ["cooling", "heating", "electricity"]}
    out["peak_cooling_kw"] = float(t.groupby("time").cooling.sum().max() / 1000.0)
    floor = float(info.floor_area_m2[info.building.isin(keep)].sum())
    out["floor_area_m2"] = floor
    out["cooling_wh_per_m2_floor"] = out["cooling"] * 1000.0 / floor if floor else np.nan
    out["buildings"] = int(len(keep))
    if "t_room" in t:
        out["t_room_max"] = float(t.t_room.max())
    return out
