"""Example 1: RayMRT inputs for any place from public data.

Set the area (a point and a square size, or a boundary file) and the dates, then run with no arguments.
Writes to OUT: DSM.tif, DEM.tif, Trees.tif, LandCover.tif, Inside.tif and manifest.json (no account
needed), met.csv (ERA5-Land; needs an Earth Engine project) and station.csv (nearest station with hourly
air temperature, NOAA ISD). Example 2 runs the model on them.
"""

from pathlib import Path

from raymrt import public_data

# ---------------------------------------------------------------------------- configuration
POINT = (33.4563, -112.0544)        # (latitude, longitude): a residential block in Phoenix, Arizona
SIZE = 500.0                        # m, side of the square
BOUNDARY = None                     # or a polygon file (.shp, .gpkg, .geojson); then POINT = None
MARGIN = 150.0                      # m of surroundings (shadows from outside the area)
RESOLUTION = 1.0                    # m
START, END = "2020-08-16", "2020-08-18"     # forcing dates, spin-up days included
EE_PROJECT = None                   # your Google Earth Engine project id, for the ERA5-Land forcing
OUT = Path(__file__).parent / "outputs" / "phoenix_inputs"
# ----------------------------------------------------------------------------

site = public_data.area(point=POINT if BOUNDARY is None else None, size=SIZE, boundary=BOUNDARY, margin=MARGIN)
public_data.static_rasters(site, OUT, RESOLUTION)
public_data.city_station(site, START, END, OUT / "station.csv")
if EE_PROJECT:
    public_data.era5_land(site, START, END, OUT / "met.csv", ee_project=EE_PROJECT)
else:
    print("EE_PROJECT is not set: no met.csv (give your own met file to example 2)")
