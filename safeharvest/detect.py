"""Field-work detection on cropland inside hazard zones, risk score and reasons.

Per detection window i (vs window i-1), per 10 m pixel:
  Sentinel-2 : NDVI drops >= 0.15 AND BSI rises >= 0.08  -> vegetation removed, bare soil (tillage, harvest)
  WorldCereal: pixel is cropland (temporary crops 2021)
Pixels -> patches (>= 1 ha). Per patch:
  Sentinel-1 : VH change vs regional cropland background <= -1 dB -> confirmed (works through clouds)
  Novelty    : years of 2022-2024 without any bare-soil month May-Sep (field idle)
  Hazard     : patch intersects a DSNS hazard zone
risk = 100 * zone_weight * (0.35 + 0.20*size + 0.25*S1 + 0.20*idle_years/3)
"""
import json

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
import rasterio.warp
import scipy.ndimage as nd
import xarray as xr
from affine import Affine
from shapely.geometry import shape

from .config import AOI
from .hazards import WEIGHT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D_NDVI, D_BSI, MIN_HA = -0.15, 0.08, 1.0
S1_CONFIRM_DB = -1.0
IDLE_FRAC = 0.5


def _grid(ds):
    x, y = ds.x.values, ds.y.values
    rx, ry = float(x[1] - x[0]), float(y[1] - y[0])
    return Affine(rx, 0, x[0] - rx / 2, 0, ry, y[0] - ry / 2), x, y


def _cropland(aoi, shape_, tr):
    dst = np.zeros(shape_, dtype="uint8")
    with rasterio.open(aoi.data / "cropland.tif") as src:
        rasterio.warp.reproject(rasterio.band(src, 1), dst, dst_transform=tr, dst_crs=f"EPSG:{aoi.utm_epsg}",
                                resampling=rasterio.warp.Resampling.nearest)
    return dst == 100


def _score(r, hz):
    if not r.in_hazard:
        return 0
    wh = max(WEIGHT[hz[z]] for z in r.zone_id.split(","))
    size = min(1.0, r.area_ha / 30)
    return int(round(100 * wh * (0.35 + 0.20 * size + 0.25 * r.s1_confirmed + 0.20 * r.idle_years / 3)))


def _reason(r):
    if not r.in_hazard:
        return ""
    s1 = (f"Sentinel-1 confirms: VH {r.s1_dVH_dB:+.1f} dB vs area (works through clouds)" if r.s1_confirmed
          else f"Sentinel-1 not confirmed (VH {r.s1_dVH_dB:+.1f} dB)")
    nov = ((f"Field NOT cultivated in {r.idle_list} ({r.idle_years}/3 years)"
            + (": first return after the war" if r.idle_years == 3 else "")) if r.idle_years
           else "Field was cultivated every year 2022-2024")
    return (f"Field work on cropland {r.window}, {r.area_ha} ha: NDVI down, bare soil up (Sentinel-2). "
            f"{s1}. {nov}. Inside DSNS hazard zone {r.zone_id}.")


def build(aoi: AOI):
    W = aoi.windows
    s2 = [xr.open_dataset(aoi.data / f"s2_comp_{a}_{b}.nc") for a, b in W]
    ref = s2[0]
    s1 = [xr.open_dataset(aoi.data / f"s1_comp_{a}_{b}.nc").reindex_like(ref, method="nearest", tolerance=5)
          for a, b in W]
    tr, x, y = _grid(ref)
    crs = f"EPSG:{aoi.utm_epsg}"
    px_ha = abs(tr.a * tr.e) / 1e4
    crop = _cropland(aoi, ref.NDVI.shape, tr)
    zones = gpd.read_file(aoi.run / "zones.geojson").to_crs(crs)

    patches = []
    n_panels = len(W) - 1
    fig, ax = plt.subplots(1, n_panels, figsize=(5.3 * n_panels, 5.5), squeeze=False)
    ext = [x.min(), x.max(), y.min(), y.max()]
    for i in range(1, len(W)):
        a, b = s2[i - 1], s2[i]
        till = (((b.NDVI - a.NDVI) <= D_NDVI) & ((b.BSI - a.BSI) >= D_BSI)).values & crop
        m = nd.binary_opening(till, iterations=1)
        d_vh = (s1[i].VH - s1[i - 1].VH).values
        vh_bg = np.nanmedian(np.where(crop, d_vh, np.nan))  # weather / soil moisture common to the area
        lab, _ = nd.label(m)
        for geom, v in rasterio.features.shapes(lab.astype("int32"), mask=lab > 0, transform=tr):
            g = shape(geom)
            if g.area / 1e4 >= MIN_HA:
                patches.append({"geometry": g, "window": aoi.window_label(W[i]),
                                "before_incident": aoi.before_incident(W[i]),
                                "area_ha": round(g.area / 1e4, 1),
                                "s1_dVH_dB": round(float(np.nanmedian(d_vh[lab == int(v)])) - vh_bg, 2)})
        axi = ax[0, i - 1]
        axi.imshow(b.NDVI.values, cmap="Greens", vmin=0, vmax=0.9, extent=ext, origin="upper")
        axi.imshow(np.ma.masked_where(~m, m), cmap="autumn", alpha=0.9, extent=ext, origin="upper")
        if len(zones):
            zones.boundary.plot(ax=axi, color="k", lw=0.5)
        axi.set_xlim(ext[0], ext[1]); axi.set_ylim(ext[2], ext[3]); axi.set_xticks([]); axi.set_yticks([])
        axi.set_title(f"newly bare cropland {W[i][0]}..{W[i][1]} ({int(m.sum() * px_ha)} ha)", fontsize=10)
    fig.tight_layout(); fig.savefig(aoi.run / "change_panels.png", dpi=100); plt.close(fig)

    cols = ["window", "before_incident", "area_ha", "s1_dVH_dB", "geometry"]
    p = gpd.GeoDataFrame(patches, columns=cols, geometry="geometry", crs=crs).reset_index(drop=True)
    if len(zones) and len(p):
        j = gpd.sjoin(p, zones[["zone_id", "geometry"]], how="left", predicate="intersects")
        p["zone_id"] = j.groupby(level=0)["zone_id"].agg(lambda s: ",".join(sorted(set(s.dropna()))))
    else:
        p["zone_id"] = ""
    p["in_hazard"] = p.zone_id != ""
    p["s1_confirmed"] = p.s1_dVH_dB <= S1_CONFIRM_DB

    # novelty: was the field idle in the history years?
    lab = rasterio.features.rasterize([(g, k + 1) for k, g in enumerate(p.geometry)] or [(None, 0)],
                                      out_shape=ref.NDVI.shape, transform=tr, fill=0) if len(p) else None
    idle = []
    for yr in aoi.history_years:
        h = xr.open_dataset(aoi.data / f"s2_monthly_{yr}.nc").reindex_like(ref, method="nearest", tolerance=5)
        cult = (((h.BSI > 0.05) & (h.NDVI < 0.35)).sum("t") >= 1).values.astype(float)
        frac = nd.mean(cult, lab, index=np.arange(1, len(p) + 1)) if len(p) else np.array([])
        p[f"cult_{yr}"] = np.round(frac, 2)
        idle.append(np.asarray(frac) < IDLE_FRAC)
    p["idle_years"] = np.sum(idle, axis=0).astype(int) if len(p) else 0
    p["idle_list"] = [",".join(str(yr) for yr, f in zip(aoi.history_years, col) if f) for col in zip(*idle)] \
        if len(p) else []

    hz = zones.set_index("zone_id")["hazard_class"] if len(zones) else {}
    p["risk"] = p.apply(_score, axis=1, hz=hz) if len(p) else 0
    p["reason"] = p.apply(_reason, axis=1) if len(p) else ""
    p["patch_id"] = p.index
    c = p.geometry.centroid.to_crs(4326)
    p["lat"], p["lon"] = c.y.round(5), c.x.round(5)
    p.to_crs(4326).to_file(aoi.run / "patches.geojson", driver="GeoJSON")
    alerts = pd.DataFrame(p[p.in_hazard].drop(columns="geometry")).sort_values("risk", ascending=False)
    alerts.to_csv(aoi.run / "alerts.csv", index=False, encoding="utf-8-sig")

    summary = {
        "aoi": aoi.id, "cropland_share": round(float(crop.mean()), 3), "zones": int(len(zones)),
        "patches": int(len(p)), "alerts": int(len(alerts)),
        "alerts_before_incident": int(alerts.before_incident.sum()) if len(alerts) else 0,
        "alerts_s1_confirmed": int(alerts.s1_confirmed.sum()) if len(alerts) else 0,
        "alerts_idle_land": int((alerts.idle_years > 0).sum()) if len(alerts) else 0,
        "by_window": {w: {"s2_valid_share": round(float(s2[k + 1].NDVI.notnull().mean()), 2),
                          "patches": int((p.window == w).sum()),
                          "alerts": int((alerts.window == w).sum()) if len(alerts) else 0,
                          "alert_ha": float(alerts[alerts.window == w].area_ha.sum()) if len(alerts) else 0.0}
                      for k, w in enumerate(aoi.window_label(x) for x in W[1:])},
    }
    (aoi.run / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[detect] {aoi.id}: {summary['patches']} patches, {summary['alerts']} alerts "
          f"({summary['alerts_before_incident']} in pre-incident window, {summary['alerts_s1_confirmed']} S1-confirmed, "
          f"{summary['alerts_idle_land']} on idle land)")
    return summary
