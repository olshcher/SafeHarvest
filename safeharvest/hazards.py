"""Hazard layer from public DSNS data (mine.dsns.gov.ua).

What the public map exposes (checked 2026-11-29):
  * /api/location/ : ~1250 points of reported explosive objects (id, lat, lon, accepted = verified).
                     No dates, no object type.
  * Vector tiles   : in the open part only the "occupied as of 24.02.2022" polygon.
                     Confirmed / potential hazard polygons (IMSMA) are NOT public.
PoC hazard zones = DSNS points buffered (verified 500 m, unverified 250 m).
In production this module is replaced by IMSMA polygons obtained from DSNS / НАЦ ПМД.
"""
import json
import time

import geopandas as gpd
import requests
from shapely.geometry import Point

from .config import AOI, DATA_DIR

API = "https://mine.dsns.gov.ua/api/location/"
BUFFER_M = {True: 500, False: 250}
WEIGHT = {"verified_report": 1.0, "unverified_report": 0.6}
CACHE_HOURS = 24


def dsns_points():
    cache = DATA_DIR / "dsns_points.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < CACHE_HOURS * 3600:
        return json.loads(cache.read_text(encoding="utf-8"))
    pts = requests.get(API, timeout=60, headers={"User-Agent": "safeharvest-poc"}).json()
    cache.write_text(json.dumps(pts), encoding="utf-8")
    return pts


def build(aoi: AOI):
    w, s, e, n = aoi.bbox
    pts = [p for p in dsns_points() if w < p["longitude"] < e and s < p["latitude"] < n]
    reports = gpd.GeoDataFrame(
        [{"id": p["id"], "accepted": bool(p["accepted"]), "source": "ДСНС України"} for p in pts],
        geometry=[Point(p["longitude"], p["latitude"]) for p in pts], crs=4326)
    reports.to_file(aoi.run / "dsns_reports.geojson", driver="GeoJSON")
    if reports.empty:
        zones = gpd.GeoDataFrame(columns=["zone_id", "hazard_class", "area_ha", "source", "geometry"],
                                 geometry="geometry", crs=4326)
    else:
        utm = reports.to_crs(aoi.utm_epsg)
        utm["geometry"] = [g.buffer(BUFFER_M[a]) for g, a in zip(utm.geometry, utm.accepted)]
        zones = utm.dissolve(by="accepted").explode(index_parts=False).reset_index()
        zones["hazard_class"] = zones["accepted"].map({True: "verified_report", False: "unverified_report"})
        zones["zone_id"] = [f"Z{i:03d}" for i in range(len(zones))]
        zones["area_ha"] = (zones.area / 1e4).round(1)
        zones = zones[["zone_id", "hazard_class", "area_ha", "geometry"]].to_crs(4326)
        zones["source"] = "ДСНС України (buffered reports)"
    zones.to_file(aoi.run / "zones.geojson", driver="GeoJSON")
    print(f"[hazards] {aoi.id}: {len(reports)} DSNS reports -> {len(zones)} zones")
    return zones
