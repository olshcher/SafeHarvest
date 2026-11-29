"""Static, self-contained HTML report of all AOIs: site/index.html (no Python needed to view).

Everything is embedded: data as JSON, the basemap as a Sentinel-2 NDVI image (data: URI),
Leaflet CSS inline; only Leaflet JS loads from cdnjs. Works offline-ish and as a hosted page
where remote images are blocked.
"""
import base64
import io
import json
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.warp import Resampling, reproject
from rasterio.transform import from_bounds

from .config import ROOT, RUNS_DIR, list_aois, load_aoi

matplotlib.use("Agg")

from PIL import Image  # noqa: E402

HERE = Path(__file__).parent
SITE = ROOT / "site"
IMG_W = 1000


def _round_geojson(gdf, simplify_m, epsg):
    if len(gdf) and simplify_m:
        gdf = gdf.to_crs(epsg)
        gdf["geometry"] = gdf.geometry.simplify(simplify_m, preserve_topology=True)
        gdf = gdf.to_crs(4326)
    gj = json.loads(gdf.to_json(drop_id=True))

    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 5), round(c[1], 5)]
    for f in gj["features"]:
        if f["geometry"]:
            f["geometry"]["coordinates"] = rnd(f["geometry"]["coordinates"])
    return gj


def _basemap(aoi):
    """NDVI of the pre-incident window, reprojected to lat/lon, as a JPEG data URI."""
    pre = next((w for w in aoi.windows[1:] if aoi.before_incident(w)), aoi.windows[-1])
    ds = xr.open_dataset(aoi.data / f"s2_comp_{pre[0]}_{pre[1]}.nc")
    x, y = ds.x.values, ds.y.values
    src_tr = rasterio.Affine(x[1] - x[0], 0, x[0] - (x[1] - x[0]) / 2, 0, y[1] - y[0], y[0] - (y[1] - y[0]) / 2)
    w, s, e, n = aoi.bbox
    h = int(IMG_W * (n - s) / ((e - w) * np.cos(np.radians((s + n) / 2))))
    dst = np.full((h, IMG_W), np.nan, dtype="float32")
    reproject(ds.NDVI.values.astype("float32"), dst, src_transform=src_tr, src_crs=f"EPSG:{aoi.utm_epsg}",
              dst_transform=from_bounds(w, s, e, n, IMG_W, h), dst_crs="EPSG:4326",
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    rgba = matplotlib.colormaps["YlGn"](np.clip(np.nan_to_num(dst, nan=0.0) / 0.85, 0, 1))
    rgba[np.isnan(dst)] = [0.85, 0.85, 0.85, 1]
    img = Image.fromarray((rgba[..., :3] * 255).astype("uint8"))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=78, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), f"{pre[0]}..{pre[1]}"


def _aoi_payload(aoi_id):
    aoi = load_aoi(aoi_id)
    d = RUNS_DIR / aoi_id
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    alerts = pd.read_csv(d / "alerts.csv")
    patches = gpd.read_file(d / "patches.geojson")
    keep = ["patch_id", "window", "in_hazard", "risk", "area_ha", "geometry"]
    img, img_win = _basemap(aoi)
    alerts = alerts.astype(object).where(alerts.notna(), None)
    return {
        "id": aoi.id, "title": aoi.title, "oblast": aoi.oblast, "bbox": aoi.bbox,
        "windows": [f"{a}..{b}" for a, b in aoi.windows[1:]],
        "pre": [f"{a}..{b}" for a, b in aoi.windows[1:] if aoi.before_incident([a, b])],
        "base": aoi.base, "incidents": aoi.incidents, "summary": summary,
        "alerts": alerts[["patch_id", "window", "risk", "area_ha", "zone_id", "s1_confirmed", "s1_dVH_dB",
                          "idle_years", "idle_list", "reason", "lat", "lon", "route_km", "eta_min"]].to_dict("records"),
        "zones": _round_geojson(gpd.read_file(d / "zones.geojson")[["zone_id", "hazard_class", "geometry"]], 0, 0),
        "patches": _round_geojson(patches[keep], 12, aoi.utm_epsg),
        "routes": _round_geojson(gpd.read_file(d / "routes.geojson"), 15, aoi.utm_epsg),
        "basemap": img, "basemap_window": img_win,
    }


def _ukraine_payload():
    d = RUNS_DIR / "ukraine"
    if not (d / "summary.json").exists():
        return None
    from .config import DATA_DIR
    z = gpd.read_file(d / "zones.geojson")
    adm = gpd.read_file(DATA_DIR / "boundaries" / "ukr_adm1.geojson")[["shapeName", "geometry"]]
    adm["geometry"] = adm.geometry.simplify(0.02)
    pts = [{"id": r.zone_id, "o": r.oblast, "a": r.area_ha, "c": r.crop_ha, "w": r.worked_ha,
            "lat": r.lat, "lon": r.lon} for r in z.itertuples()]
    return {"summary": json.loads((d / "summary.json").read_text(encoding="utf-8")),
            "zones": pts, "oblasts": _round_geojson(adm, 0, 0)}


def build():
    ids = [a for a in list_aois() if (RUNS_DIR / a / "routes.geojson").exists()]
    data = {"aois": [_aoi_payload(a) for a in ids], "ukraine": _ukraine_payload()}
    tpl = (HERE / "site_template.html").read_text(encoding="utf-8")
    css = (HERE / "vendor" / "leaflet.css").read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__LEAFLET_CSS__*/", css).replace("/*__DATA__*/null", blob)
    SITE.mkdir(exist_ok=True)
    (SITE / "index.html").write_text(html, encoding="utf-8")
    print(f"[export] site/index.html: {len(ids)} AOIs, {len(html) / 1e6:.1f} MB")
