"""Presentation figures: one map per AOI for the window before the incident (figures/<aoi>_map.jpg)."""
import geopandas as gpd
import matplotlib
import numpy as np
import xarray as xr
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import rasterio

from .config import ROOT, list_aois, load_aoi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "figures"


def _ndvi_ll(aoi, win, width=1400):
    ds = xr.open_dataset(aoi.data / f"s2_comp_{win[0]}_{win[1]}.nc")
    x, y = ds.x.values, ds.y.values
    tr = rasterio.Affine(x[1] - x[0], 0, x[0] - (x[1] - x[0]) / 2, 0, y[1] - y[0], y[0] - (y[1] - y[0]) / 2)
    w, s, e, n = aoi.bbox
    h = int(width * (n - s) / ((e - w) * np.cos(np.radians((s + n) / 2))))
    dst = np.full((h, width), np.nan, dtype="float32")
    reproject(ds.NDVI.values.astype("float32"), dst, src_transform=tr, src_crs=f"EPSG:{aoi.utm_epsg}",
              dst_transform=from_bounds(w, s, e, n, width, h), dst_crs="EPSG:4326",
              resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def aoi_map(aoi_id):
    aoi = load_aoi(aoi_id)
    run = aoi.run
    win = next(w for w in aoi.windows[1:] if aoi.before_incident(w))
    label = aoi.window_label(win)
    zones = gpd.read_file(run / "zones.geojson")
    patches = gpd.read_file(run / "patches.geojson")
    routes = gpd.read_file(run / "routes.geojson")
    p = patches[patches.window == label]
    w, s, e, n = aoi.bbox
    lat0 = np.radians((s + n) / 2)

    fig = plt.figure(figsize=(12, 12 * (n - s) / ((e - w) * np.cos(lat0))), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(_ndvi_ll(aoi, win), cmap="YlGn", vmin=0, vmax=0.85, extent=[w, e, s, n], interpolation="bilinear")
    p[~p.in_hazard].plot(ax=ax, color="#8d978f", alpha=0.55, linewidth=0)
    if len(zones):
        zones.boundary.plot(ax=ax, color="#e8590c", linewidth=1.6, linestyle=(0, (4, 3)))
    hot = p[p.in_hazard]
    col = np.where(hot.risk >= 70, "#c92a2a", np.where(hot.risk >= 55, "#f76707", "#fab005"))
    if len(hot):
        hot.plot(ax=ax, color=col, edgecolor="#5c1a00", linewidth=0.8)
        top = hot.sort_values("risk", ascending=False).iloc[0]
        r = routes[routes.patch_id == top.patch_id]
        if len(r):
            r.plot(ax=ax, color="#1c7ed6", linewidth=4)
    for i in aoi.incidents:
        ax.scatter(i["lon"], i["lat"], s=260, c="#111", edgecolors="white", linewidths=2.5, zorder=5)
    b = aoi.base
    if w < b["lon"] < e and s < b["lat"] < n:
        ax.scatter(b["lon"], b["lat"], s=220, c="#1c7ed6", edgecolors="white", linewidths=2.5, zorder=5)
    ax.set_xlim(w, e); ax.set_ylim(s, n); ax.set_aspect(1 / np.cos(lat0)); ax.axis("off")
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{aoi_id}_map.jpg"
    fig.savefig(out, dpi=150, pil_kwargs={"quality": 85, "optimize": True}); plt.close(fig)
    print(f"[figures] {out.name}")
    return out


def build():
    for a in list_aois():
        if (load_aoi(a).run / "routes.geojson").exists():
            aoi_map(a)
