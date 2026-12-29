"""
County geography: Census 2024 cartographic boundaries -> GeoJSON + county names.

Why not Plotly's sample ``geojson-counties-fips.json``? It predates 2015, so it lacks
Connecticut's 2022 planning regions (09110-09190), which QCEW 2024 reports instead of the
eight legacy counties, and Alaska's 2019 Valdez-Cordova split. Connecticut would render blank.
"""
from __future__ import annotations

import json

import pandas as pd
import shapefile  # pyshp

from . import config as C


def _round_coords(obj, ndigits: int):
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (int, float)):
            return [round(v, ndigits) for v in obj]
        return [_round_coords(o, ndigits) for o in obj]
    return obj


def read_counties(path=C.COUNTY_SHAPEFILE, ndigits: int = 4) -> tuple[dict, pd.DataFrame]:
    """Return (GeoJSON FeatureCollection keyed by 5-digit FIPS, county-name lookup table)."""
    sf = shapefile.Reader(str(path))
    features, names = [], []
    for sr in sf.shapeRecords():
        rec = sr.record.as_dict()
        if rec["STATEFP"] > "56":  # 50 states + DC only (drop Puerto Rico, 72)
            continue
        geom = sr.shape.__geo_interface__
        features.append(
            {
                "type": "Feature",
                "id": rec["GEOID"],
                "properties": {"name": rec["NAMELSAD"], "state": rec["STUSPS"]},
                "geometry": {
                    "type": geom["type"],
                    "coordinates": _round_coords(geom["coordinates"], ndigits),
                },
            }
        )
        names.append(
            {
                "area_fips": rec["GEOID"],
                "county_name": rec["NAMELSAD"],
                "county_label": f"{rec['NAMELSAD']}, {rec['STUSPS']}",
                "land_sq_mi": rec["ALAND"] / 2_589_988.11,
            }
        )
    return {"type": "FeatureCollection", "features": features}, pd.DataFrame(names)


def write_geojson(geojson: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(geojson, fh, separators=(",", ":"))


def load_geojson(path=None) -> dict:
    path = path or (C.DATA_PROCESSED / "us_counties_2024.geojson")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
