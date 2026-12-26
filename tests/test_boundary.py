"""Offline checks for the installed boundary command."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from raymrt import cli
from raymrt import public_data as data

BOUNDARY = Path(__file__).parents[1] / "raymrt" / "phoenix.geojson"


def test_grid_and_options(tmp_path):
    opts = ["run", str(BOUNDARY), "--date", "2020-08-18", "--out", str(tmp_path / "new")]
    cli.main(opts + ["--dry-run"])
    assert not (tmp_path / "new").exists()
    for bad in (["--buildings", "gba"], ["--weather", "era5-land"], ["--numba", "--device", "cuda"]):
        with pytest.raises(SystemExit):
            cli.arguments(opts + bad)


def test_hourly_weather(tmp_path, monkeypatch):
    import requests
    args = cli.arguments(["run", str(BOUNDARY), "--date", "2020-08-18"])
    sample = dict(time=[0, 3600, 7200], temperature_2m=[10, 12, 14], relative_humidity_2m=[60]*3,
                  wind_speed_10m=[1, 3, 5], wind_direction_10m=[90]*3, shortwave_radiation=[0, 30, 90])
    reply = SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(timezone="UTC", hourly=sample))
    monkeypatch.setattr(requests, "get", lambda *a, **kw: reply)
    frame, label = cli.weather(args, SimpleNamespace(centre=(33, -112)), tmp_path)
    assert args.timezone == "UTC" and label == "end"
    assert frame.ta.tolist() == [11, 13] and frame.wind.tolist() == [2, 4]
    assert frame.kdown.tolist() == [30, 90]


@pytest.mark.parametrize("source", ["none", "local"])
def test_boundary_mask_and_canopy(tmp_path, monkeypatch, source):
    import geopandas as gpd
    from shapely.geometry import box
    original = data.meta_canopy
    site = data.area(boundary=BOUNDARY, margin=3)
    crs = f"EPSG:{site.epsg}"
    x, y, right, top = site.bounds_utm()
    shape = int(top-y), int(right-x)
    def features(kind, *args):
        return gpd.GeoDataFrame({"height": [6.], "num_floors": [2], "class": ["residential"],
                                 "subtype": ["road"]}, geometry=[box(x, y, x+2, y+2)], crs=crs)
    monkeypatch.setattr(data, "overture", features)
    monkeypatch.setattr(data, "terrain", lambda *args: (np.zeros(shape), "test"))
    monkeypatch.setattr(data, "worldcover", lambda *args: np.full(shape, 50))
    src = tmp_path / "height.tif"
    with rasterio.open(src, "w", driver="GTiff", dtype="float32", count=1, crs=crs,
                       transform=from_origin(x, top, 1, 1), width=shape[1], height=shape[0]) as ds:
        ds.write(np.full(shape, 8., dtype="float32"), 1)
        ds.set_band_description(1, "noon")
    args = cli.arguments(["run", str(BOUNDARY), "--date", "2020-08-18", "--canopy",
                          "none" if source == "none" else str(src)])
    files = cli.inputs(args, site, tmp_path)
    assert data.meta_canopy is original
    with rasterio.open(files["Trees"]) as trees:
        assert trees.read(1).max() == (0 if source == "none" else 8)
    cli.clip_tmrt(src, files["Inside"], tmp_path / "clip.tif")
    with rasterio.open(tmp_path / "clip.tif") as result:
        assert result.descriptions == ("noon",)
        assert result.height < shape[0] and result.width < shape[1]
        assert np.isnan(result.read(1)).any() and np.nanmean(result.read(1)) == 8


def test_demo_and_version(capsys):
    from raymrt import __version__
    args = cli.arguments(["demo", "--dry-run"])
    assert args.boundary.is_file() and args.numba and args.threads == 2
    cli.main(["demo", "--dry-run"])
    output = capsys.readouterr().out
    assert "EPSG:32612" in output and "America/Phoenix" in output
    with pytest.raises(SystemExit) as stop:
        cli.main(["--version"])
    assert stop.value.code == 0 and __version__ in capsys.readouterr().out


def test_automatic_timezone(tmp_path):
    assert cli.local_zone(SimpleNamespace(centre=(22.55, 114.06))) == "Asia/Shanghai"
    assert cli.local_zone(SimpleNamespace(centre=(48.85, 2.35))) == "Europe/Paris"
    assert cli.local_zone(None, "UTC") == "UTC"
    met = tmp_path / "met.csv"
    met.touch()
    for args in [["--weather", str(met)], ["--weather", "era5-land", "--ee-project", "example"]]:
        cli.main(["run", str(BOUNDARY), "--date", "2020-08-18", "--dry-run", *args])
