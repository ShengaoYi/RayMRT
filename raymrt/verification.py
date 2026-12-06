"""Step 1 verification: view factors of the ray engine against exact values.

``step1_cases`` returns rows (case, quantity, exact, ray) for one direction
count; scripts/check_step1_view_factors.py tabulates them and
tests/test_step1_view_factors.py asserts the tolerances.
"""

from __future__ import annotations

import torch

from . import reference
from .geometry import FACE_PX, FACE_UP, Scene
from .rays import cosine_hemisphere
from .visibility import build_visibility, targets_from, view_fractions

CANYON_WIDTH, CANYON_HEIGHTS, CANYON_LENGTH_FACTOR, BUILDING_WIDTH = 12.0, (6.0, 12.0, 24.0, 36.0), 40, 6.0
BOX_DOMAIN, BOX, BOX_HEIGHT = (80, 80), (35, 45, 35, 45), 15.0
BOX_POINTS = ((46.5, 40.5), (50.5, 40.5), (47.5, 47.5), (40.5, 60.5), (60.5, 30.5))


def _fractions(scene, origins, face, n_theta, n_phi):
    local = cosine_hemisphere(n_theta, n_phi, dtype=scene.dtype, device=scene.device)
    origins = torch.as_tensor(origins, dtype=scene.dtype, device=scene.device)
    return view_fractions(scene, targets_from(scene, origins, face, local))


def step1_cases(n_theta=16, n_phi=64, device="cpu"):
    rows = []
    eps = 1e-4
    # --- long canyon: floor and wall points at mid-length -----------------
    for height in CANYON_HEIGHTS:
        raster, first = reference.canyon_height(CANYON_WIDTH, height, CANYON_LENGTH_FACTOR * CANYON_WIDTH,
                                                BUILDING_WIDTH)
        scene = Scene(raster, device=device)
        y = raster.shape[0] / 2 + 0.5
        name = f"canyon H/W={height / CANYON_WIDTH:g}"
        offsets = (0.5, 2.5, 5.5)
        got = _fractions(scene, [[first + x, y, eps] for x in offsets], FACE_UP, n_theta, n_phi)
        for i, x in enumerate(offsets):
            rows.append((name, f"floor x={x:g} m: sky", reference.canyon_floor_sky(x, CANYON_WIDTH, height),
                         float(got["sky"][i])))
        levels = (0.5, height / 2, height - 0.5)
        got = _fractions(scene, [[first + eps, y, z] for z in levels], FACE_PX, n_theta, n_phi)
        for i, z in enumerate(levels):
            exact = reference.canyon_wall_fractions(z, CANYON_WIDTH, height)
            rows.append((name, f"wall z={z:g} m: sky", exact["sky"], float(got["sky"][i])))
            rows.append((name, f"wall z={z:g} m: facing wall", exact["wall"], float(got["wall"][i])))
            rows.append((name, f"wall z={z:g} m: ground", exact["ground"],
                         float(got["ground"][i] + got["exterior"][i])))
    # --- isolated box: ground points --------------------------------------
    scene = Scene(reference.box_height(BOX_DOMAIN, BOX, BOX_HEIGHT), device=device)
    got = _fractions(scene, [[x, y, eps] for x, y in BOX_POINTS], FACE_UP, n_theta, n_phi)
    for i, (x, y) in enumerate(BOX_POINTS):
        rows.append(("isolated box", f"ground ({x:g}, {y:g}): sky", reference.box_ground_sky(x, y, BOX, BOX_HEIGHT),
                     float(got["sky"][i])))
    return rows


def step1_closure(n_theta=8, n_phi=32, device="cpu"):
    """Element-level table on the isolated box: every row sums to 1; a wall
    in the open sees half sky and half ground; a flat roof sees only sky."""
    scene = Scene(reference.box_height((40, 40), (15, 25, 15, 25), 15.0), device=device)
    parts = view_fractions(scene, build_visibility(scene, n_theta, n_phi))
    total = sum(parts.values())
    wall, roof = scene.kind == 2, scene.kind == 1
    return {"elements": scene.n_elements, "walls": scene.n_wall,
            "max |sum - 1|": float((total - 1).abs().max()),
            "wall sky (exact 0.5)": (float(parts["sky"][wall].min()), float(parts["sky"][wall].max())),
            "wall ground + exterior (exact 0.5)": (float((parts["ground"] + parts["exterior"])[wall].min()),
                                                   float((parts["ground"] + parts["exterior"])[wall].max())),
            "roof sky (exact 1)": float(parts["sky"][roof].min())}


# =============================================================================
# Step 2: radiation on the visibility table
# =============================================================================
import numpy as np  # noqa: E402

from .geometry import FACE_NX  # noqa: E402
from .radiation import SBC, Radiation  # noqa: E402

GROUND_ALBEDO, ROOF_ALBEDO, WALL_EMISSIVITY, GROUND_EMISSIVITY = 0.15, 0.15, 0.90, 0.95
NORMAL_IRRADIANCE, DIFFUSE_HORIZONTAL, SKY_LONGWAVE = 800.0, 120.0, 380.0


class CanyonCase:
    """A long raster canyon with its visibility table, and the map from the
    elements of a band of rows at mid-length to the strips of the exact
    reference (reference.CanyonStrips)."""

    def __init__(self, height, n_theta=8, n_phi=32, band=40, device="cpu", length_factor=CANYON_LENGTH_FACTOR):
        raster, first = reference.canyon_height(CANYON_WIDTH, height, length_factor * CANYON_WIDTH, BUILDING_WIDTH)
        self.scene = scene = Scene(raster, device=device)
        self.exact = exact = reference.CanyonStrips(CANYON_WIDTH, height)
        self.radiation = Radiation(scene, build_visibility(scene, n_theta, n_phi), n_theta, n_phi)
        mid, m = raster.shape[0] // 2, exact.n_floor
        self.first, self.mid = first, mid
        in_band = lambda rows: (rows >= mid - band // 2) & (rows < mid + band // 2)
        strip = np.full(scene.n_elements, -1)
        top_r, top_c = np.divmod(np.arange(scene.n_top), scene.cols)
        floor = in_band(top_r) & (top_c >= first) & (top_c < first + m)
        strip[:scene.n_top][floor] = exact.n_wall + (top_c[floor] - first)
        wall_a = in_band(scene.wall_row) & (scene.wall_col == first - 1) & (scene.wall_face == FACE_PX)
        wall_b = in_band(scene.wall_row) & (scene.wall_col == first + m) & (scene.wall_face == FACE_NX)
        strip[scene.n_top:][wall_a] = scene.wall_level[wall_a]
        strip[scene.n_top:][wall_b] = exact.n_wall + m + scene.wall_level[wall_b]
        self.strip = strip
        # strip of every canyon element along the whole length (to prescribe temperatures)
        whole = np.full(scene.n_elements, -1)
        street = (top_c >= first) & (top_c < first + m)
        whole[:scene.n_top][street] = exact.n_wall + (top_c[street] - first)
        a_all = (scene.wall_col == first - 1) & (scene.wall_face == FACE_PX)
        b_all = (scene.wall_col == first + m) & (scene.wall_face == FACE_NX)
        whole[scene.n_top:][a_all] = scene.wall_level[a_all]
        whole[scene.n_top:][b_all] = exact.n_wall + m + scene.wall_level[b_all]
        self.whole = whole

    def to_strips(self, values):
        """Mean of a per-element tensor over the band, per strip."""
        values = values.cpu().numpy()
        keep = self.strip >= 0
        total = np.bincount(self.strip[keep], weights=values[keep], minlength=self.exact.n)
        return total / np.bincount(self.strip[keep], minlength=self.exact.n)

    def to_elements(self, per_strip, elsewhere):
        """Per-element tensor from per-strip values (``elsewhere`` for roofs
        and outer walls)."""
        out = np.full(self.scene.n_elements, float(elsewhere))
        keep = self.whole >= 0
        out[keep] = per_strip[self.whole[keep]]
        return torch.as_tensor(out, dtype=self.scene.dtype, device=self.scene.device)

    def shortwave(self, wall_albedo, altitude, azimuth):
        scene, rad, exact = self.scene, self.radiation, self.exact
        albedo = scene.element_values(GROUND_ALBEDO, ROOF_ALBEDO, wall_albedo)
        direct = rad.direct_irradiance(NORMAL_IRRADIANCE, altitude, azimuth)
        sky = rad.sky_irradiance(DIFFUSE_HORIZONTAL)
        open_ground = NORMAL_IRRADIANCE * np.sin(np.radians(altitude)) + DIFFUSE_HORIZONTAL
        ray = rad.shortwave(albedo, direct, sky, GROUND_ALBEDO, open_ground)
        strip_albedo = exact.per_strip(wall_albedo, GROUND_ALBEDO, wall_albedo)
        ref = exact.shortwave(strip_albedo, exact.direct(NORMAL_IRRADIANCE, altitude, azimuth), DIFFUSE_HORIZONTAL)
        return {"direct": (self.to_strips(direct), exact.direct(NORMAL_IRRADIANCE, altitude, azimuth)),
                "absorbed": (self.to_strips(ray["absorbed"]), ref["absorbed"]), "bounces": ray["bounces"]}

    def longwave(self):
        exact, n = self.exact, self.exact.n_wall
        level = (np.arange(n) + 0.5) / n
        temperature = exact.per_strip(40 + 10 * level, 50.0, 30 - 4 * level)       # deg C: sunlit wall, floor, shaded wall
        emissivity = exact.per_strip(WALL_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY)
        ref = exact.longwave(emissivity, temperature, SKY_LONGWAVE)
        rad = self.radiation
        ray = rad.longwave(self.scene.element_values(GROUND_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY),
                           self.to_elements(temperature, 40.0), rad.sky_irradiance(SKY_LONGWAVE),
                           GROUND_EMISSIVITY, 50.0, SKY_LONGWAVE)
        return {"incident": (self.to_strips(ray["incident"]), ref["incident"]),
                "absorbed": (self.to_strips(ray["absorbed"]), ref["absorbed"]), "bounces": ray["bounces"]}

    def errors(self, pair):
        """Bias and RMSE (ray minus exact) per group of strips."""
        ray, ref = pair
        return {name: (float((ray[s] - ref[s]).mean()), float(np.sqrt(((ray[s] - ref[s]) ** 2).mean())),
                       float(ref[s].mean())) for name, s in self.exact.groups.items()}


def step2_canyons(n_theta=8, n_phi=32, wall_albedos=(0.2, 0.6), suns=((60.0, 90.0), (35.0, 120.0), (70.0, 180.0)),
                  device="cpu"):
    """Rows (case, quantity, group, exact mean, bias, rmse) in W m-2."""
    rows = []
    for height in CANYON_HEIGHTS:
        case = CanyonCase(height, n_theta, n_phi, device=device)
        name = f"H/W={height / CANYON_WIDTH:g}"
        for wall_albedo in wall_albedos:
            for altitude, azimuth in suns:
                result = case.shortwave(wall_albedo, altitude, azimuth)
                label = f"{name} wall albedo {wall_albedo:g} sun {altitude:g}/{azimuth:g}"
                for quantity in ("direct", "absorbed"):
                    for group, (bias, rmse, mean) in case.errors(result[quantity]).items():
                        rows.append((label, f"shortwave {quantity}", group, mean, bias, rmse))
        result = case.longwave()
        for quantity in ("incident", "absorbed"):
            for group, (bias, rmse, mean) in case.errors(result[quantity]).items():
                rows.append((name, f"longwave {quantity}", group, mean, bias, rmse))
    return rows


def random_block(size=120, buildings=25, seed=0):
    rng = np.random.default_rng(seed)
    h = np.zeros((size, size))
    for _ in range(buildings):
        r, c = rng.integers(5, size - 25, 2)
        h[r:r + rng.integers(8, 20), c:c + rng.integers(8, 20)] = rng.integers(4, 30)
    return h


def step2_budget(n_theta=8, n_phi=32, wall_albedo=0.5, device="cpu"):
    """Conservation on a random block: shortwave power budget, and longwave
    with everything (surfaces, sky, exterior) at one temperature."""
    scene = Scene(random_block(), device=device)
    rad = Radiation(scene, build_visibility(scene, n_theta, n_phi), n_theta, n_phi)
    albedo = scene.element_values(GROUND_ALBEDO, ROOF_ALBEDO, wall_albedo)
    direct, sky = rad.direct_irradiance(NORMAL_IRRADIANCE, 50.0, 140.0), rad.sky_irradiance(DIFFUSE_HORIZONTAL)
    open_ground = NORMAL_IRRADIANCE * np.sin(np.radians(50.0)) + DIFFUSE_HORIZONTAL
    solution = rad.shortwave(albedo, direct, sky, GROUND_ALBEDO, open_ground)
    budget = rad.shortwave_budget(albedo, direct, sky, solution)
    budget["bounces"], budget["elements"] = solution["bounces"], scene.n_elements
    # direct beam: power on all sunlit surfaces = beam through the horizontal footprint
    budget["direct power / (I sin(alt) * area)"] = float((scene.area * direct).sum()) / (
        NORMAL_IRRADIANCE * np.sin(np.radians(50.0)) * scene.rows * scene.cols * scene.res ** 2)
    uniform = torch.full((scene.n_elements,), 30.0, dtype=scene.dtype, device=scene.device)
    black = SBC * 303.15 ** 4
    longwave = rad.longwave(scene.element_values(GROUND_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY), uniform,
                            rad.sky_irradiance(black), 1.0, 30.0)
    budget["isothermal longwave: max |net| (W m-2)"] = float(longwave["absorbed"].abs().max())
    return budget


# =============================================================================
# Step 3: surface temperatures (radiation + conduction + convection)
# =============================================================================
import math  # noqa: E402

from .conduction import WallConduction  # noqa: E402
from .convection import jurges, teb_canyon_wind  # noqa: E402
from .model import BRICK, PAVED_GROUND, SurfaceModel  # noqa: E402
from .sun import sun_position  # noqa: E402

LATITUDE, DAY_OF_YEAR, REFERENCE_WIND, REFERENCE_WIND_HEIGHT = 40.0, 197, 3.0, 10.0
H_IN, T_IN, WALL_CELLS, GROUND_CELLS, MAX_SUBSTEP = 8.0, 24.0, 12, 14, 300.0


def synthetic_forcing(altitude, hour):
    """Clear summer day: air temperature (deg C), direct normal and diffuse
    horizontal shortwave, sky longwave (W m-2)."""
    ta = 26.0 + 7.0 * math.sin((hour - 9.0) / 24.0 * 2 * math.pi)
    l_sky = 0.80 * SBC * (ta + 273.15) ** 4
    if altitude <= 0:
        return ta, 0.0, 0.0, l_sky
    sin_alt = math.sin(math.radians(altitude))
    return ta, 950.0 * math.exp(-0.14 / max(sin_alt, 0.05)), 60.0 + 60.0 * sin_alt, l_sky


def canyon_h_out(height):
    """Juerges coefficient with the TEB canyon wind."""
    return float(jurges(teb_canyon_wind(REFERENCE_WIND, REFERENCE_WIND_HEIGHT, height, height / CANYON_WIDTH)))


class CanyonTransient:
    """Exact strip radiation (reference.CanyonStrips) with the same conduction
    solver, constructions and coupling as model.SurfaceModel: the two can
    differ only through the radiation the surfaces receive."""

    def __init__(self, height, wall_albedo, h_out):
        self.exact = exact = reference.CanyonStrips(CANYON_WIDTH, height)
        n, m = exact.n_wall, exact.n_floor
        self.albedo = exact.per_strip(wall_albedo, GROUND_ALBEDO, wall_albedo)
        self.emissivity = exact.per_strip(WALL_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY)
        self.wall_ids = np.r_[np.arange(n), np.arange(n + m, 2 * n + m)]
        self.floor_ids = np.arange(n, n + m)
        make = lambda count, layers, eps, cells, h_in: WallConduction.from_layers(
            {0: layers}, torch.zeros(count, dtype=torch.long), eps, n_cells=cells, dtype=torch.float64, h_out=h_out,
            h_in=h_in, t_in=T_IN, max_substep=MAX_SUBSTEP)
        self.walls = make(2 * n, BRICK, WALL_EMISSIVITY, WALL_CELLS, H_IN)
        self.ground = make(m, PAVED_GROUND, GROUND_EMISSIVITY, GROUND_CELLS, 0.0)
        self.temperature = None

    def step(self, dt, altitude, azimuth, direct_normal, diffuse_horizontal, air_temperature, sky_longwave):
        exact = self.exact
        if self.temperature is None:
            self.temperature = np.full(exact.n, float(air_temperature))
        direct = exact.direct(direct_normal, altitude, azimuth)
        shortwave = exact.shortwave(self.albedo, direct, diffuse_horizontal if altitude > 0 else 0.0)
        longwave = exact.longwave(self.emissivity, self.temperature, sky_longwave)
        t64 = lambda v: torch.as_tensor(v, dtype=torch.float64)
        for ids, solver in ((self.wall_ids, self.walls), (self.floor_ids, self.ground)):
            self.temperature[ids] = solver.advance(dt, t64(shortwave["absorbed"][ids]),
                                                   t64(longwave["incident"][ids]), air_temperature).numpy()
        self.fluxes = {"shortwave_absorbed": shortwave["absorbed"], "longwave_incident": longwave["incident"],
                       "shortwave_radiosity": shortwave["radiosity"], "longwave_radiosity": longwave["radiosity"]}
        return self.temperature.copy()


def step3_case(height, wall_albedo, axis_azimuth=0.0, days=3, step_minutes=20, n_theta=8, n_phi=32, device="cpu",
               case=None, pedestrians=None):
    """Run the model and the exact reference through ``days`` identical days.
    Returns the last day's series per strip: time (h), model and reference
    surface temperature, absorbed shortwave and incoming longwave, and the
    CanyonCase (reusable for other albedos and orientations of this height)."""
    if case is None:
        case = CanyonCase(height, n_theta, n_phi, band=20, device=device, length_factor=20)
    h_out = canyon_h_out(height)
    model = SurfaceModel(case.scene, n_theta, n_phi, albedo={"wall": wall_albedo, "ground": GROUND_ALBEDO,
                                                             "roof": ROOF_ALBEDO},
                         emissivity={"wall": WALL_EMISSIVITY, "ground": GROUND_EMISSIVITY, "roof": GROUND_EMISSIVITY},
                         layers={"wall": BRICK, "ground": PAVED_GROUND},
                         cells={"wall": WALL_CELLS, "ground": GROUND_CELLS}, h_out=h_out, h_in=H_IN, t_in=T_IN,
                         max_substep=MAX_SUBSTEP, table=case.radiation.visibility)
    exact = CanyonTransient(height, wall_albedo, h_out)
    per_day, dt = 24 * 60 // step_minutes, step_minutes * 60.0
    out = {key: [] for key in ("hour", "t_model", "t_exact", "k_model", "k_exact", "l_model", "l_exact")}
    if pedestrians is not None:          # (Pedestrians, CanyonPedestrian) at the same points: see step4_points
        out.update({f"{key}_{side}": [] for key in ("ped_k", "ped_l", "ped_lit") + tuple(f"tmrt_{b}" for b in BODIES)
                    for side in ("model", "exact")})
    for index in range(days * per_day):
        hour = ((index % per_day) + 0.5) * step_minutes / 60.0
        altitude, azimuth = sun_position(DAY_OF_YEAR, hour, LATITUDE)
        ta, direct_normal, diffuse, l_sky = synthetic_forcing(altitude, hour)
        args = (dt, altitude, azimuth - axis_azimuth, direct_normal, diffuse, ta, l_sky)
        t_model, t_exact = model.step(*args), exact.step(*args)
        if index >= (days - 1) * per_day:
            out["hour"].append(hour)
            out["t_model"].append(case.to_strips(t_model)); out["t_exact"].append(t_exact)
            out["k_model"].append(case.to_strips(model.fluxes["shortwave_absorbed"]))
            out["k_exact"].append(exact.fluxes["shortwave_absorbed"])
            out["l_model"].append(case.to_strips(model.fluxes["longwave_incident"]))
            out["l_exact"].append(exact.fluxes["longwave_incident"])
            if pedestrians is not None:
                ped, ped_exact = pedestrians
                sides = {"model": ped.from_model(model.fluxes),
                         "exact": (ped_exact.fluxes(exact.fluxes["shortwave_radiosity"], diffuse if altitude > 0 else 0.0),
                                   ped_exact.fluxes(exact.fluxes["longwave_radiosity"], l_sky),
                                   ped_exact.sunlit(altitude, azimuth - axis_azimuth))}
                for side, (k, lw, lit) in sides.items():
                    out[f"ped_k_{side}"].append(k); out[f"ped_l_{side}"].append(lw); out[f"ped_lit_{side}"].append(lit)
                    for body in BODIES:
                        out[f"tmrt_{body}_{side}"].append(mean_radiant_temperature(
                            k, lw, direct_normal, altitude, azimuth - axis_azimuth, lit, body))
    return {key: np.asarray(value) for key, value in out.items()}, case


def step3_errors(series, case):
    """Per group of strips: RMSE, bias and largest difference of the surface
    temperature (K), and bias of the fluxes (W m-2), model minus exact."""
    rows = {}
    for name, strips in case.exact.groups.items():
        dt = series["t_model"][:, strips] - series["t_exact"][:, strips]
        rows[name] = {"rmse": float(np.sqrt((dt ** 2).mean())), "bias": float(dt.mean()),
                      "max": float(np.abs(dt).max()),
                      "t_max_exact": float(series["t_exact"][:, strips].mean(axis=1).max()),
                      "k_bias": float((series["k_model"][:, strips] - series["k_exact"][:, strips]).mean()),
                      "l_bias": float((series["l_model"][:, strips] - series["l_exact"][:, strips]).mean())}
    return rows


# =============================================================================
# Step 4: pedestrian radiation and mean radiant temperature
# =============================================================================
from .body import SENSORS, mean_radiant_temperature  # noqa: E402
from .pedestrian import Pedestrians  # noqa: E402

BODIES = ("six", "cylinder", "sphere")
PEDESTRIAN_OFFSETS = tuple(i + 0.5 for i in range(int(CANYON_WIDTH)))      # m from wall A, every metre


def step4_points(case, n_mu=16, n_phi=32, height=1.1):
    """Pedestrian points across the canyon at mid-length for the model, and
    the exact reference at the same points."""
    xy = [[case.first + x, case.mid + 0.5] for x in PEDESTRIAN_OFFSETS]
    return (Pedestrians(case.scene, xy, height, n_mu, n_phi),
            reference.CanyonPedestrian(case.exact, PEDESTRIAN_OFFSETS, height))


def step4_static(case, wall_albedo, altitude, azimuth, pedestrians):
    """Prescribed state (as in step 2): the sensor fluxes and Tmrt of the
    points from the model radiosities against the exact ones. Returns
    {quantity: (model, exact)} with arrays (points, 7) or (points,)."""
    scene, rad, exact = case.scene, case.radiation, case.exact
    ped, ped_exact = pedestrians
    albedo = scene.element_values(GROUND_ALBEDO, ROOF_ALBEDO, wall_albedo)
    open_ground = NORMAL_IRRADIANCE * np.sin(np.radians(altitude)) + DIFFUSE_HORIZONTAL
    sw = rad.shortwave(albedo, rad.direct_irradiance(NORMAL_IRRADIANCE, altitude, azimuth),
                       rad.sky_irradiance(DIFFUSE_HORIZONTAL), GROUND_ALBEDO, open_ground)
    n = exact.n_wall
    level = (np.arange(n) + 0.5) / n
    temperature = exact.per_strip(40 + 10 * level, 50.0, 30 - 4 * level)
    lw = rad.longwave(scene.element_values(GROUND_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY),
                      case.to_elements(temperature, 40.0), rad.sky_irradiance(SKY_LONGWAVE), GROUND_EMISSIVITY, 50.0,
                      SKY_LONGWAVE)
    k_model = ped.fluxes(sw["radiosity"], sw["exterior_radiosity"], DIFFUSE_HORIZONTAL).cpu().numpy()
    l_model = ped.fluxes(lw["radiosity"], lw["exterior_radiosity"], SKY_LONGWAVE).cpu().numpy()
    lit_model = ped.sunlit(altitude, azimuth).cpu().numpy()
    sw_exact = exact.shortwave(exact.per_strip(wall_albedo, GROUND_ALBEDO, wall_albedo),
                               exact.direct(NORMAL_IRRADIANCE, altitude, azimuth), DIFFUSE_HORIZONTAL)
    lw_exact = exact.longwave(exact.per_strip(WALL_EMISSIVITY, GROUND_EMISSIVITY, WALL_EMISSIVITY), temperature,
                              SKY_LONGWAVE)
    k_exact = ped_exact.fluxes(sw_exact["radiosity"], DIFFUSE_HORIZONTAL)
    l_exact = ped_exact.fluxes(lw_exact["radiosity"], SKY_LONGWAVE)
    lit_exact = ped_exact.sunlit(altitude, azimuth)
    out = {"shortwave": (k_model, k_exact), "longwave": (l_model, l_exact), "sunlit": (lit_model, lit_exact)}
    for body in BODIES:
        out[f"tmrt_{body}"] = tuple(mean_radiant_temperature(k, lw_, NORMAL_IRRADIANCE, altitude, azimuth, lit, body)
                                    for k, lw_, lit in ((k_model, l_model, lit_model), (k_exact, l_exact, lit_exact)))
    return out


def step4_static_rows(n_theta=8, n_phi=32, n_mu=16, n_phi_p=32, wall_albedos=(0.2, 0.6),
                      suns=((60.0, 90.0), (35.0, 120.0), (70.0, 180.0)), device="cpu"):
    """Rows (case, quantity, exact mean, bias, largest difference) over the
    points; fluxes in W m-2, Tmrt in K."""
    rows = []
    for height in CANYON_HEIGHTS:
        case = CanyonCase(height, n_theta, n_phi, device=device, length_factor=20)
        points = step4_points(case, n_mu, n_phi_p)
        for wall_albedo in wall_albedos:
            for altitude, azimuth in suns:
                result = step4_static(case, wall_albedo, altitude, azimuth, points)
                label = f"H/W={height / CANYON_WIDTH:g} albedo {wall_albedo:g} sun {altitude:g}/{azimuth:g}"
                assert np.array_equal(*result["sunlit"]), "sunlit flags differ"
                for wave in ("shortwave", "longwave"):
                    model, exact = result[wave]
                    for i, sensor in enumerate(SENSORS + ("sphere",)):
                        diff = model[:, i] - exact[:, i]
                        rows.append((label, f"{wave} {sensor}", float(exact[:, i].mean()), float(diff.mean()),
                                     float(np.abs(diff).max())))
                for body in BODIES:
                    model, exact = result[f"tmrt_{body}"]
                    rows.append((label, f"Tmrt {body}", float(exact.mean()), float((model - exact).mean()),
                                 float(np.abs(model - exact).max())))
    return rows


def step4_transient(height, wall_albedo, axis_azimuth=0.0, days=3, step_minutes=20, n_theta=8, n_phi=32, n_mu=16,
                    n_phi_p=32, device="cpu", case=None):
    """Full run (step 3) with pedestrian output on the last day. Returns the
    series and the case; Tmrt arrays are (steps, points)."""
    if case is None:
        case = CanyonCase(height, n_theta, n_phi, band=20, device=device, length_factor=20)
    points = step4_points(case, n_mu, n_phi_p)
    return step3_case(height, wall_albedo, axis_azimuth, days, step_minutes, n_theta, n_phi, device, case, points)


def step4_errors(series):
    """Tmrt of the points over the last day, model minus exact, per body
    model: RMSE, bias, largest difference (K), the range of the exact values
    and the share of point-times where the sunlit flags agree."""
    out = {}
    agree = float((series["ped_lit_model"] == series["ped_lit_exact"]).mean())
    for body in BODIES:
        model, exact = series[f"tmrt_{body}_model"], series[f"tmrt_{body}_exact"]
        same = series["ped_lit_model"] == series["ped_lit_exact"]
        diff = (model - exact)[same]
        out[body] = {"rmse": float(np.sqrt((diff ** 2).mean())), "bias": float(diff.mean()),
                     "max": float(np.abs(diff).max()), "min_exact": float(exact.min()),
                     "max_exact": float(exact.max()), "sunlit_agree": agree}
    return out


# =============================================================================
# Step 5: anisotropic sky (Perez)
# =============================================================================
from .sky import PerezSky  # noqa: E402


def step5_static(case, wall_albedo, altitude, azimuth, pedestrians, day_of_year=DAY_OF_YEAR):
    """As step 2 and step 4, with the Perez sky instead of an isotropic one:
    absorbed shortwave per strip and the shortwave sensor fluxes of the
    points, model against the reference. Returns {quantity: (model, exact)};
    "isotropic" holds the exact isotropic values, for the size of the effect."""
    scene, rad, exact = case.scene, case.radiation, case.exact
    ped, ped_exact = pedestrians
    sky = PerezSky(NORMAL_IRRADIANCE, DIFFUSE_HORIZONTAL, altitude, azimuth, day_of_year)
    albedo = scene.element_values(GROUND_ALBEDO, ROOF_ALBEDO, wall_albedo)
    open_ground = NORMAL_IRRADIANCE * np.sin(np.radians(altitude)) + DIFFUSE_HORIZONTAL
    direct = rad.direct_irradiance(NORMAL_IRRADIANCE, altitude, azimuth)
    sw = rad.shortwave(albedo, direct, rad.sky_irradiance(radiance=sky), GROUND_ALBEDO, open_ground)
    k_model = ped.fluxes(sw["radiosity"], sw["exterior_radiosity"], sky_radiance=sky).cpu().numpy()
    strip_albedo = exact.per_strip(wall_albedo, GROUND_ALBEDO, wall_albedo)
    beam = exact.direct(NORMAL_IRRADIANCE, altitude, azimuth)
    sw_exact = exact.shortwave(strip_albedo, beam, DIFFUSE_HORIZONTAL, sky=exact.sky_irradiance(sky))
    sw_isotropic = exact.shortwave(strip_albedo, beam, DIFFUSE_HORIZONTAL)
    k_exact = ped_exact.fluxes(sw_exact["radiosity"], DIFFUSE_HORIZONTAL, sky_radiance=sky)
    k_isotropic = ped_exact.fluxes(sw_isotropic["radiosity"], DIFFUSE_HORIZONTAL)
    return {"absorbed": (case.to_strips(sw["absorbed"]), sw_exact["absorbed"]),
            "sensors": (k_model, k_exact),
            "isotropic": (sw_isotropic["absorbed"], k_isotropic)}


def step5_rows(n_theta=8, n_phi=32, n_mu=16, n_phi_p=32, wall_albedos=(0.2, 0.6),
               suns=((60.0, 90.0), (35.0, 120.0), (70.0, 180.0), (20.0, 250.0)), device="cpu"):
    """Rows (case, quantity, exact mean, bias, largest difference, mean
    anisotropic minus isotropic) in W m-2."""
    rows = []
    for height in CANYON_HEIGHTS:
        case = CanyonCase(height, n_theta, n_phi, device=device, length_factor=20)
        points = step4_points(case, n_mu, n_phi_p)
        for wall_albedo in wall_albedos:
            for altitude, azimuth in suns:
                result = step5_static(case, wall_albedo, altitude, azimuth, points)
                label = f"H/W={height / CANYON_WIDTH:g} albedo {wall_albedo:g} sun {altitude:g}/{azimuth:g}"
                model, exact = result["absorbed"]
                for name, strips in case.exact.groups.items():
                    diff = model[strips] - exact[strips]
                    rows.append((label, f"absorbed {name}", float(exact[strips].mean()), float(diff.mean()),
                                 float(np.abs(diff).max()),
                                 float((exact[strips] - result["isotropic"][0][strips]).mean())))
                model, exact = result["sensors"]
                for i, sensor in enumerate(SENSORS + ("sphere",)):
                    diff = model[:, i] - exact[:, i]
                    rows.append((label, f"sensor {sensor}", float(exact[:, i].mean()), float(diff.mean()),
                                 float(np.abs(diff).max()), float((exact[:, i] - result["isotropic"][1][:, i]).mean())))
    return rows


def step5_open_ground(n_theta=8, n_phi=32, device="cpu"):
    """Flat open ground under the Perez sky: every element must receive the
    diffuse horizontal irradiance. Returns the relative error for several
    skies (the quadrature error of the direction set)."""
    scene = Scene(np.zeros((6, 6)), device=device)
    rad = Radiation(scene, build_visibility(scene, n_theta, n_phi), n_theta, n_phi)
    out = {}
    for direct_normal, diffuse, altitude in ((800.0, 120.0, 60.0), (300.0, 300.0, 45.0), (0.0, 250.0, 40.0),
                                             (850.0, 100.0, 20.0)):
        sky = PerezSky(direct_normal, diffuse, altitude, 200.0, DAY_OF_YEAR)
        out[(direct_normal, diffuse, altitude)] = float(rad.sky_irradiance(radiance=sky).mean()) / diffuse - 1
    return out
