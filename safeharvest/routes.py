"""Road routes from the DSNS / pyrotechnic base to each alert field (OpenStreetMap via OSRM).

OSRM snaps the destination to the nearest road: the team stops at the field edge,
it does not drive into the hazard zone. Responses are cached in data/routes_cache.json.
"""
import json
import time

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

from .config import AOI, DATA_DIR

OSRM = "https://router.project-osrm.org/route/v1/driving/{a};{b}?overview=full&geometries=geojson"


def build(aoi: AOI):
    alerts = pd.read_csv(aoi.run / "alerts.csv")
    cache_f = DATA_DIR / "routes_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    s = requests.Session(); s.headers["User-Agent"] = "safeharvest-poc"
    a0 = f"{aoi.base['lon']},{aoi.base['lat']}"
    rows, km, eta = [], [], []
    for _, a in alerts.iterrows():
        key = f"{a0};{a.lon},{a.lat}"
        r = cache.get(key)
        for attempt in range(4):
            if r is not None:
                break
            try:
                r = s.get(OSRM.format(a=a0, b=f"{a.lon},{a.lat}"), timeout=30).json()
                cache[key] = r
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
            time.sleep(1.0)  # public demo server: be polite
        r = r or {}
        if r.get("code") != "Ok":
            km.append(None); eta.append(None); continue
        rt = r["routes"][0]
        km.append(round(rt["distance"] / 1000, 1)); eta.append(round(rt["duration"] / 60))
        rows.append({"patch_id": a.patch_id, "route_km": km[-1], "eta_min": eta[-1], "geometry": shape(rt["geometry"])})
    cache_f.write_text(json.dumps(cache))
    alerts["route_km"], alerts["eta_min"] = km, eta
    alerts.to_csv(aoi.run / "alerts.csv", index=False, encoding="utf-8-sig")
    gpd.GeoDataFrame(rows, columns=["patch_id", "route_km", "eta_min", "geometry"], geometry="geometry",
                     crs=4326).to_file(aoi.run / "routes.geojson", driver="GeoJSON")
    print(f"[routes] {aoi.id}: {sum(k is not None for k in km)}/{len(alerts)} routes")
