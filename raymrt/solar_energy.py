"""Sunshine and solar energy maps from a run: what the roofs, facades and
the ground receive, and what photovoltaic panels on them would give.

Accumulated over every step of the run (spin-up excluded), not only the
output hours:

  insolation.tif          shortwave reaching the top surface of each cell (roof or ground), kWh m-2:
                          direct, diffuse and reflected by the surroundings (the model's incident shortwave)
  sunshine_hours.tif      hours of sunshine on that surface: the WMO definition (direct normal irradiance of
                          at least 120 W m-2), times the sunlit share of the surface (shadows, crowns)
  facade_insolation.tif   mean shortwave on the facades of a building cell, kWh m-2 (area-weighted over its walls)
  facade_area.tif         wall area of that cell, m2
  pv_roof.tif             electricity of PV panels lying flat on the roof, kWh per m2 of panel
  pv_facade.tif           electricity of PV panels covering all the cell's facades, kWh per cell
and pv_summary.json: totals and the specific yield (kWh per kWp) of roofs and facades.

PV: P = G eta_ref (1 - gamma (T_cell - 25)) PR, T_cell = Ta + G (NOCT - 20) / 800
(the NOCT cell temperature; wind ignored). Panels in the plane of the
surface (flat roofs: horizontal; walls: vertical), so neither tilt nor
inverter clipping are modelled; with hourly steps the sunshine hours are
rounded to the hour where the hourly mean direct normal crosses 120 W m-2.
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from .geometry import GROUND, WALL
from .rays import sun_direction

SUNSHINE_THRESHOLD = 120.0          # W m-2 of direct normal irradiance (WMO)
PV_DEFAULTS = {"efficiency": 0.20, "temperature_coefficient": 0.004, "noct": 45.0, "performance_ratio": 0.86}


class SolarAccumulator:
    def __init__(self, model, pv=None):
        self.model, self.scene = model, model.scene
        self.pv = {**PV_DEFAULTS, **(pv or {})}
        n = self.scene.n_elements
        zeros = lambda: torch.zeros(n, dtype=torch.float64, device=self.scene.device)
        self.energy, self.sunshine, self.pv_energy = zeros(), zeros(), zeros()
        self.hours = 0.0

    def add(self, dt, altitude, azimuth, direct_normal, air_temperature):
        """Add the step just computed by model.step (its fluxes)."""
        fluxes = self.model.fluxes
        hours = dt / 3600.0
        self.hours += hours
        incident = fluxes["shortwave_incident"].to(torch.float64)
        self.energy += incident * hours / 1000.0
        pv = self.pv
        cell = air_temperature + incident * (pv["noct"] - 20.0) / 800.0
        eta = pv["efficiency"] * (1.0 - pv["temperature_coefficient"] * (cell - 25.0)) * pv["performance_ratio"]
        self.pv_energy += incident * eta.clamp(min=0.0) * hours / 1000.0
        if altitude > 0 and direct_normal >= SUNSHINE_THRESHOLD:
            sun = sun_direction(altitude, azimuth, dtype=self.scene.dtype, device=self.scene.device)
            cosine = (self.model.radiation.normal_vector @ sun).to(torch.float64)
            direct = fluxes["direct"].to(torch.float64)
            lit = torch.where(cosine > 1e-6, direct / (direct_normal * cosine.clamp(min=1e-6)), 0.0).clamp(0.0, 1.0)
            self.sunshine += lit * hours

    def maps(self):
        """dict name -> (rows, cols) arrays, and the summary."""
        scene = self.scene
        top = slice(0, scene.n_top)
        shape = (scene.rows, scene.cols)
        out = {"insolation": self.energy[top].reshape(shape).cpu().numpy(),
               "sunshine_hours": self.sunshine[top].reshape(shape).cpu().numpy()}
        building = (scene.kind[top] != GROUND).reshape(shape).cpu().numpy()
        out["pv_roof"] = np.where(building, self.pv_energy[top].reshape(shape).cpu().numpy(), np.nan)
        walls = slice(scene.n_top, scene.tree_start)
        area = scene.area[walls].to(torch.float64).cpu().numpy()
        index = scene.wall_row * scene.cols + scene.wall_col
        size = scene.rows * scene.cols
        facade_area = np.bincount(index, weights=area, minlength=size)
        facade_energy = np.bincount(index, weights=area * self.energy[walls].cpu().numpy(), minlength=size)
        facade_pv = np.bincount(index, weights=area * self.pv_energy[walls].cpu().numpy(), minlength=size)
        has = facade_area > 0
        out["facade_area"] = np.where(has, facade_area, np.nan).reshape(shape)
        out["facade_insolation"] = np.where(has, facade_energy / np.maximum(facade_area, 1e-12), np.nan).reshape(shape)
        out["pv_facade"] = np.where(has, facade_pv, np.nan).reshape(shape)
        roof_area = float(building.sum()) * scene.res ** 2
        roof_pv = float(np.nansum(out["pv_roof"])) * scene.res ** 2
        kwp = lambda a: a * self.pv["efficiency"]                          # kWp of panels on area a (1 kW m-2 STC)
        summary = {"hours": self.hours, "pv": self.pv, "roof_area_m2": roof_area, "roof_pv_kwh": roof_pv,
                   "roof_specific_yield_kwh_per_kwp": roof_pv / kwp(roof_area) if roof_area else math.nan,
                   "facade_area_m2": float(facade_area.sum()), "facade_pv_kwh": float(facade_pv.sum()),
                   "facade_specific_yield_kwh_per_kwp":
                       float(facade_pv.sum()) / kwp(float(facade_area.sum())) if facade_area.sum() else math.nan,
                   "ground_mean_sunshine_hours": float(out["sunshine_hours"][~building].mean())
                   if (~building).any() else math.nan}
        return out, summary

    def write(self, out_dir, domain, period, write_raster):
        maps, summary = self.maps()
        notes = {"insolation": "kWh m-2 on the top surface", "sunshine_hours": "h (WMO, DNI >= 120 W m-2)",
                 "facade_insolation": "kWh m-2, mean over the cell's facades", "facade_area": "m2 of wall",
                 "pv_roof": "kWh per m2 of flat roof panel", "pv_facade": "kWh of the cell's facades"}
        for name, data in maps.items():
            write_raster(out_dir / f"{name}.tif", data.astype(np.float32), domain, [f"{notes[name]}, {period}"])
        with open(out_dir / "pv_summary.json", "w") as handle:
            json.dump({**summary, "period": period}, handle, indent=2)
        return summary
