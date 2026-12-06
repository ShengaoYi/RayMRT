"""Input / output: solar position, met forcing, rasters and a whole run."""

import math

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from raymrt.met import clear_sky_emissivity, diffuse_fraction, prepare_forcing, read_met
from raymrt.rasters import read_domain, write_raster
from raymrt.runner import Settings, run
from raymrt.solar import grid_convergence, solar_position

CRS = "EPSG:32612"            # UTM 12N (Phoenix)


def test_solar_position_against_nrel_spa():
    pvlib = pytest.importorskip("pvlib")
    times = pd.date_range("2020-01-01", "2020-12-31", freq="97min", tz="UTC")
    for lat, lon in [(33.45, -112.07), (39.95, -75.19), (-33.9, 151.2), (60.0, 10.0)]:
        ours = solar_position(times, lat, lon)
        spa = pvlib.solarposition.spa_python(times, lat, lon)
        up = ours["altitude"] > 3
        assert np.abs(ours["altitude"] - spa.apparent_elevation.to_numpy())[up].max() < 0.03
        assert np.abs((ours["azimuth"] - spa.azimuth.to_numpy() + 180) % 360 - 180)[up].max() < 0.1


def test_grid_convergence_matches_a_projected_meridian():
    from pyproj import Transformer
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    for lon in (-113.5, -111.0, -108.5):
        x0, y0 = to_utm.transform(lon, 33.4)
        x1, y1 = to_utm.transform(lon, 33.42)
        bearing = math.degrees(math.atan2(x1 - x0, y1 - y0))          # true north on the grid
        assert abs(grid_convergence(CRS, x0, y0) - bearing) < 0.01


def test_split_and_sky_longwave_are_sensible():
    alt = np.array([60.0, 60.0, 60.0])
    fraction = diffuse_fraction(np.array([900.0, 500.0, 100.0]), alt, 30.0, 30.0)
    assert fraction[0] < 0.25 and 0.3 < fraction[1] < 0.8 and fraction[2] > 0.9       # clear .. overcast
    eps = clear_sky_emissivity(np.array([0.0, 30.0]), np.array([50.0, 50.0]))
    assert 0.6 < eps[0] < eps[1] < 0.95


def _met_csv(path, kdown_scale=1.0):
    times = pd.date_range("2020-08-18 00:30", periods=24, freq="h")
    hours = np.arange(24) + 0.5
    kdown = kdown_scale * np.clip(1000 * np.sin(np.pi * (hours - 5.5) / 14), 0, None)
    pd.DataFrame({"time": times.strftime("%Y-%m-%d %H:%M"), "ta": 32 + 7 * np.sin(np.pi * (hours - 9) / 12),
                  "rh": 25.0, "wind": 2.0, "kdown": kdown}).to_csv(path, index=False)


def test_prepare_forcing_keeps_the_global_shortwave(tmp_path):
    _met_csv(tmp_path / "met.csv")
    met = read_met(tmp_path / "met.csv", "America/Phoenix")
    assert str(met.time.dt.tz) == "UTC" and met.time.iloc[0].hour == 7              # MST = UTC - 7
    forcing = prepare_forcing(met, 33.45, -112.07)
    rebuilt = forcing.direct_normal * np.sin(np.radians(forcing.altitude.clip(lower=0))) + forcing.diffuse
    day = forcing.altitude > 0
    assert np.allclose(rebuilt[day], met.kdown[day], atol=1e-6)
    assert (forcing.direct_normal[~day] == 0).all() and (forcing.diffuse[~day] == 0).all()
    noon = forcing.iloc[forcing.altitude.idxmax()]
    assert 11 <= noon.time_center.tz_convert("America/Phoenix").hour <= 12 and 68 < noon.altitude < 71
    ended = prepare_forcing(met, 33.45, -112.07, time_label="end")
    assert (ended.time_center - forcing.time_center).iloc[0] == pd.Timedelta(minutes=-30)
    assert 350 < forcing.sky_longwave.mean() < 500


def _write(path, data, transform):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype="float32", crs=CRS, transform=transform, nodata=-9999) as out:
        out.write(data.astype(np.float32), 1)


def _scene_files(folder):
    """30 x 30 m at 1 m: a 10 m high block, a tree, land cover on a 2 m grid."""
    transform = from_origin(400000.0, 3700000.0, 1.0, 1.0)
    dem = np.full((30, 30), 330.0) + np.linspace(0, 0.5, 30)[None, :]
    dsm = dem.copy()
    dsm[10:20, 12:18] += 10.0
    trees = np.zeros((30, 30))
    trees[3:6, 3:6] = 6.0
    cover = np.ones((15, 15))
    cover[:, 8:] = 2                                    # concrete east of x = 16 m
    _write(folder / "dsm.tif", dsm, transform)
    _write(folder / "dem.tif", dem, transform)
    _write(folder / "trees.tif", trees, transform)
    _write(folder / "cover.tif", cover, from_origin(400000.0, 3700000.0, 2.0, 2.0))
    return folder / "dsm.tif", folder / "dem.tif", folder / "trees.tif", folder / "cover.tif"


def test_read_domain_aligns_rasters_and_write_round_trip(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    domain = read_domain(dsm, dem, trees, land_cover=cover, bounds=(400002.0, 3699975.0, 400027.0, 3699998.0))
    assert domain.shape == (23, 25) and domain.transform.c == 400002.0 and domain.transform.f == 3699998.0
    assert domain.land_cover[0, 0] == 1 and domain.land_cover[0, -1] == 2      # resampled from the 2 m grid
    assert domain.trees[2, 2] == pytest.approx(6.0)
    write_raster(tmp_path / "out.tif", np.stack([domain.dsm, domain.dem]), domain, ["a", "b"])
    with rasterio.open(tmp_path / "out.tif") as back:
        assert back.count == 2 and back.descriptions == ("a", "b") and back.transform == domain.transform
        assert np.allclose(back.read(1), domain.dsm.astype(np.float32))


def test_whole_run_writes_georeferenced_maps(tmp_path):
    dsm, dem, trees, cover = _scene_files(tmp_path)
    _met_csv(tmp_path / "met.csv")
    domain = read_domain(dsm, dem, trees, land_cover=cover)
    x, y = domain.centre()
    forcing = prepare_forcing(read_met(tmp_path / "met.csv", "America/Phoenix"), 33.45, -112.07,
                              grid_convergence(CRS, x, y))
    settings = Settings(n_theta=4, n_phi=8, n_mu=8, n_phi_pedestrian=16, spinup_days=1, output_hours=[6, 15],
                        timezone="America/Phoenix", point_chunk=300)
    points = np.array([[400015.5, 3699985.5 - 6.0], [400002.5, 3699972.5]])     # north of the block; open
    result = run(domain, forcing, settings, tmp_path / "out", points=points, log=lambda *_: None)
    for name in ("tmrt", "kdown", "sunlit", "tsurf", "svf"):
        assert (tmp_path / "out" / f"{name}.tif").exists()
    with rasterio.open(tmp_path / "out" / "tmrt.tif") as maps:
        assert maps.count == 2 and maps.crs.to_string() == CRS and maps.descriptions[1].startswith("2020-08-18 15:")
        tmrt = maps.read(2)
    assert np.isnan(tmrt[12, 14])                                       # on the block
    assert np.isfinite(tmrt[25, 25]) and 40 < tmrt[25, 25] < 80          # open ground, 15:00 in August
    sunlit = result["maps"]["sunlit"][1]
    assert sunlit[25, 25] == 1.0 and sunlit[15, 21] == 0.0              # sun in the west-south-west: shade east
    assert result["svf"][4, 4] < 0.9 * result["svf"][25, 25]           # under the tree
    assert len(result["points"]) == 2 * 24 and result["points"].tmrt.notna().all()


def test_tiles_cover_the_area_and_join(tmp_path):
    from raymrt.tiles import mosaic, plan_tiles, run_tiles
    dsm, dem, trees, cover = _scene_files(tmp_path)
    _met_csv(tmp_path / "met.csv")
    tiles = plan_tiles(dsm, core=16.0, halo=6.0)
    assert len(tiles) == 4 and tiles[0]["core"] == (400000.0, 3699984.0, 400016.0, 3700000.0)
    assert tiles[0]["padded"] == (400000.0, 3699978.0, 400022.0, 3700000.0)     # cut at the raster's edge
    settings = Settings(n_theta=4, n_phi=8, n_mu=8, n_phi_pedestrian=16, spinup_days=0, output_hours=[15],
                        timezone="America/Phoenix", precision="float32")
    rasters = dict(dsm=dsm, dem=dem, trees=trees, land_cover=cover)
    met = read_met(tmp_path / "met.csv", "America/Phoenix")
    for task in range(2):                                        # two array tasks share the tiles
        run_tiles(tiles, rasters, met, settings, tmp_path / "city", task=task, n_tasks=2, log=lambda *_: None)
    assert mosaic(tmp_path / "city", log=lambda *_: None) == 4
    with rasterio.open(tmp_path / "city" / "tmrt.tif") as joined, rasterio.open(dsm) as source:
        assert joined.shape == (30, 30) and joined.transform == source.transform
        tmrt = joined.read(1)
    building = np.zeros((30, 30), bool)
    building[10:20, 12:18] = True
    assert np.isfinite(tmrt[~building]).all() and np.isnan(tmrt[building]).all()
