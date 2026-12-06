"""Public-data inputs (raymrt/public_data.py): the parts that need no download."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raymrt import public_data as p  # noqa: E402


def test_area_from_a_point_is_a_square_of_the_size():
    site = p.area(point=(33.4563, -112.0544), size=300, margin=50)
    assert site.epsg == 32612
    left, bottom, right, top = site.bounds_utm(1.0)
    assert abs((right - left) - 400) <= 2 and abs((top - bottom) - 400) <= 2      # 300 m + 2 x 50 m
    lat, lon = site.centre
    assert abs(lat - 33.4563) < 1e-6 and abs(lon + 112.0544) < 1e-6
    corners = site.rectangle_wgs84()
    assert corners[0][0] < -112.0544 < corners[2][0] and corners[0][1] < 33.4563 < corners[2][1]


def test_area_from_a_boundary_file_in_another_crs(tmp_path):
    x0, y0 = 401900.0, 3702250.0                              # UTM 12N, a 200 m x 100 m rectangle
    feature = {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[
        [x0, y0], [x0 + 200, y0], [x0 + 200, y0 + 100], [x0, y0 + 100], [x0, y0]]]}}
    path = tmp_path / "area.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature],
                                "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32612"}}}))
    site = p.area(boundary=path)
    left, bottom, right, top = site.bounds_utm(1.0)
    assert abs(left - x0) <= 1 and abs(right - x0 - 200) <= 1 and abs(top - y0 - 100) <= 1
    with pytest.raises(ValueError):
        p.area(point=(33.0, -112.0), boundary=path)


def test_isd_values_and_nearest_stations():
    values = p._isd_value(pd.Series(["+0345,1", "-0012,5", "+9999,9", "+0300,3"]))
    assert values.iloc[0] == 34.5 and values.iloc[1] == -1.2 and np.isnan(values.iloc[2]) and np.isnan(values.iloc[3])
    history = ('"USAF","WBAN","STATION NAME","CTRY","STATE","ICAO","LAT","LON","ELEV(M)","BEGIN","END"\n'
               '"722780","23183","PHOENIX SKY HARBOR","US","AZ","KPHX","+33.428","-112.004","+0339.2","19730101","20250826"\n'
               '"722784","03184","DEER VALLEY","US","AZ","KDVT","+33.688","-112.083","+0442.9","19840101","20250826"\n'
               '"722780","99999","OLD STATION","US","AZ","","+33.450","-112.050","+0339.2","19500101","19721231"\n'
               '"999999","23183","PHOENIX OLD","US","AZ","KPHX","+33.428","-112.004","+0337.4","19480101","20250101"\n')
    site = p.area(point=(33.4563, -112.0544), size=300)
    near = p.stations_near(site, "2020-08-16", "2020-08-18", 50, history=history)
    assert list(near["STATION NAME"]) == ["PHOENIX SKY HARBOR", "DEER VALLEY"]     # old and placeholder ids dropped
    assert 5 < near.km.iloc[0] < 6.5


def test_land_cover_and_road_codes_are_raymrt_codes():
    from raymrt.model import LAND_COVER
    assert set(p.WORLDCOVER_TO_RAYMRT.values()) <= set(LAND_COVER) | {0}
    assert p.WORLDCOVER_TO_RAYMRT[50] == 2 and p.WORLDCOVER_TO_RAYMRT[60] == 3 and p.WORLDCOVER_TO_RAYMRT[80] == 0
    assert {code for _, code in p.ROAD_WIDTH.values()} <= {1, 2} and p.ROAD_WIDTH["residential"][1] == 1


def test_degree_tiles_cover_the_box():
    site = p.area(point=(33.999, -112.001), size=1000)          # straddles 34 N and 112 W
    assert set(p._degree_tiles(site, 1.0, 1)) == {(33, -113), (33, -112), (34, -113), (34, -112)}
    assert p._degree_tiles(site, 1.0, 3) == [(33, -114)]
