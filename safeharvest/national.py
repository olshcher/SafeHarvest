"""Ukraine overview: field work inside ALL public DSNS hazard zones, one openEO request.

Per 10 m pixel, server-side: Sentinel-2 median NDVI / BSI in window A and window B,
tillage flag = NDVI drop >= 0.15 and BSI rise >= 0.08, on ESA WorldCover 2021 cropland (class 40).
Aggregated per hazard zone: share of the zone that is cropland and share newly worked.
Coarser than the per-community pipeline (no Sentinel-1, no history): a screening layer that says
where to run the full pipeline. Output: runs/ukraine/zones.geojson, runs/ukraine/summary.json
"""
import json
import sys
import time

import geopandas as gpd
from shapely.geometry import Point

from .config import RUNS_DIR
from .eo import connect
from .hazards import BUFFER_M, dsns_points

WIN_A = ("2025-09-01", "2025-09-20")
WIN_B = ("2025-09-20", "2025-10-10")
UA = (22.0, 44.0, 40.5, 52.5)


def zones():
    pts = [p for p in dsns_points() if UA[0] < p["longitude"] < UA[2] and UA[1] < p["latitude"] < UA[3]]
    g = gpd.GeoDataFrame({"accepted": [bool(p["accepted"]) for p in pts]},
                         geometry=[Point(p["longitude"], p["latitude"]) for p in pts], crs=4326).to_crs(3035)
    g["geometry"] = [p.buffer(BUFFER_M[a], quad_segs=4) for p, a in zip(g.geometry, g.accepted)]
    z = g.dissolve(by="accepted").explode(index_parts=False).reset_index()
    z["hazard_class"] = z.accepted.map({True: "verified_report", False: "unverified_report"})
    z["area_ha"] = (z.area / 1e4).round(1)
    z = z.to_crs(4326)
    z["zone_id"] = [f"UA{i:04d}" for i in range(len(z))]
    return z[["zone_id", "hazard_class", "area_ha", "geometry"]]


def _idx(con, ext, win):
    s2 = con.load_collection("SENTINEL2_L2A", spatial_extent=ext, temporal_extent=list(win),
                             bands=["B02", "B04", "B08", "B11", "SCL"], max_cloud_cover=85)
    scl = s2.band("SCL")
    bad = (scl == 0) | (scl == 1) | (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)
    s2 = s2.filter_bands(["B02", "B04", "B08", "B11"]).mask(bad)
    b02, b04, b08, b11 = (s2.band(b) for b in ["B02", "B04", "B08", "B11"])
    ndvi = ((b08 - b04) / (b08 + b04)).reduce_dimension(dimension="t", reducer="median")
    bsi = (((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02))).reduce_dimension(dimension="t", reducer="median")
    return ndvi, bsi


def run(mode="sync"):
    out = RUNS_DIR / "ukraine"
    out.mkdir(parents=True, exist_ok=True)
    z = zones()
    z.to_file(out / "zones_raw.geojson", driver="GeoJSON")
    print(f"[national] {len(z)} zones, {z.area_ha.sum() / 100:.0f} km2", flush=True)
    con = connect()
    zs = z[["zone_id", "geometry"]].copy()
    zs["geometry"] = zs.geometry.simplify(0.0002).set_precision(0.00001)
    fc = json.loads(zs.to_json(drop_id=True))
    print(f"[national] geometry payload {len(json.dumps(fc)) / 1e3:.0f} kB", flush=True)
    w, s, e, n = z.total_bounds
    ext = dict(west=float(w), south=float(s), east=float(e), north=float(n))
    na, ba = _idx(con, ext, WIN_A)
    nb, bb = _idx(con, ext, WIN_B)
    till = ((nb - na) <= -0.15) & ((bb - ba) >= 0.08)
    crop = con.load_collection("ESA_WORLDCOVER_10M_2021_V2", spatial_extent=ext, bands=["MAP"])
    crop = (crop.band("MAP") == 40).reduce_dimension(dimension="t", reducer="max") \
        if "t" in str(crop.metadata.dimension_names()) else (crop.band("MAP") == 40)
    crop = crop.resample_cube_spatial(na, method="near")
    worked = (till * crop).add_dimension("bands", "worked", type="bands")
    cube = worked.merge_cubes(crop.add_dimension("bands", "crop", type="bands"))
    agg = cube.aggregate_spatial(geometries=fc, reducer="mean")
    t0 = time.time()
    res_f = out / "agg.json"
    if mode == "batch":
        job = agg.create_job(title="safeharvest_ukraine", out_format="JSON")
        job.start_and_wait()
        job.get_results().download_file(res_f)
    else:
        agg.download(res_f, format="JSON")
    print(f"[national] openEO done in {time.time() - t0:.0f} s", flush=True)


def _chunk_graph(con, zc):
    zs = zc[["zone_id", "geometry"]].copy()
    zs["geometry"] = zs.geometry.simplify(0.0002).set_precision(0.00001)
    fc = json.loads(zs.to_json(drop_id=True))
    w, s, e, n = zc.total_bounds
    ext = dict(west=float(w) - 0.002, south=float(s) - 0.002, east=float(e) + 0.002, north=float(n) + 0.002)
    na, ba = _idx(con, ext, WIN_A)
    nb, bb = _idx(con, ext, WIN_B)
    till = ((nb - na) <= -0.15) & ((bb - ba) >= 0.08)
    crop = con.load_collection("ESA_WORLDCOVER_10M_2021_V2", spatial_extent=ext, bands=["MAP"])
    crop = (crop.band("MAP") == 40).reduce_dimension(dimension="t", reducer="max")
    crop = crop.resample_cube_spatial(na, method="near")
    cube = (till * crop).add_dimension("bands", "worked", type="bands").merge_cubes(
        crop.add_dimension("bands", "crop", type="bands"))
    return cube.aggregate_spatial(geometries=fc, reducer="mean")


def run_chunks(workers=1, cell=0.5, limit=None, budget_s=None):
    """Split the zones on a grid; one small synchronous request per cell, several in parallel."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = RUNS_DIR / "ukraine"
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    z = gpd.read_file(out / "zones_raw.geojson") if (out / "zones_raw.geojson").exists() else zones()
    z.to_file(out / "zones_raw.geojson", driver="GeoJSON")
    c = z.geometry.representative_point()
    z["cell"] = [f"{int(x // cell)}_{int(y // cell)}" for x, y in zip(c.x, c.y)]
    cells = z.cell.value_counts().index.tolist()  # densest cells first
    if limit:
        cells = cells[:int(limit)]
    t_start = time.time()
    print(f"[national] {len(z)} zones in {len(cells)} cells", flush=True)
    con = connect()

    def one(cid):
        f = out / "chunks" / f"{cid}.json"
        if f.exists():
            return cid, "cached"
        if budget_s and time.time() - t_start > float(budget_s):
            return cid, "skipped (time budget)"
        zc = z[z.cell == cid]
        t0 = time.time()
        for attempt in range(6):  # free tier: one connection at a time
            try:
                _chunk_graph(con, zc).download(f, format="JSON")
                break
            except Exception as err:
                if "429" not in str(err) or attempt == 5:
                    raise
                time.sleep(10 * (attempt + 1))
        (out / "chunks" / f"{cid}.ids").write_text(json.dumps(zc.zone_id.tolist()))
        return cid, f"{len(zc)} zones, {time.time() - t0:.0f} s"

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, cid) for cid in cells]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                cid, msg = fu.result()
                print(f"[national] {k}/{len(cells)} {cid}: {msg}", flush=True)
            except Exception as err:  # keep going; a failed cell is retried on the next run
                print(f"[national] {k}/{len(cells)} failed: {str(err)[:160]}", flush=True)


def _merge_chunks(out):
    vals = {}
    for f in (out / "chunks").glob("*.json"):
        ids_f = f.with_suffix(".ids")
        if not ids_f.exists():
            continue
        ids = json.loads(ids_f.read_text())
        for zid, v in zip(ids, _values(json.loads(f.read_text()), len(ids))):
            vals[zid] = v
    return vals


def _values(raw, n):
    """openEO JSON for aggregate_spatial without time: list per geometry, maybe under a date key."""
    if isinstance(raw, dict):
        raw = next(iter(raw.values()))
    out = []
    for v in raw[:n]:
        while isinstance(v, list) and v and isinstance(v[0], list):
            v = v[0]
        out.append(v if v else [None, None])
    return out


def finish():
    from .config import DATA_DIR
    out = RUNS_DIR / "ukraine"
    z = gpd.read_file(out / "zones_raw.geojson")
    vm = _merge_chunks(out)
    total, total_km2 = len(z), round(float(z.area_ha.sum()) / 100, 1)
    z = z[z.zone_id.isin(vm)].copy()  # only cells that were processed
    z["worked_share"] = [vm[i][0] for i in z.zone_id]
    z["crop_share"] = [vm[i][1] for i in z.zone_id]
    z["worked_ha"] = (z.worked_share.fillna(0) * z.area_ha).round(1)
    z["crop_ha"] = (z.crop_share.fillna(0) * z.area_ha).round(1)
    adm = gpd.read_file(DATA_DIR / "boundaries" / "ukr_adm1.geojson")[["shapeName", "geometry"]]
    c = gpd.GeoDataFrame(z[["zone_id"]], geometry=z.geometry.representative_point(), crs=4326)
    j = gpd.sjoin(c, adm, how="left", predicate="within").drop_duplicates("zone_id")
    z["oblast"] = j.set_index("zone_id").shapeName.reindex(z.zone_id).fillna("—").values
    c4 = z.geometry.representative_point()
    z["lat"], z["lon"] = c4.y.round(4), c4.x.round(4)
    z.to_file(out / "zones.geojson", driver="GeoJSON")
    by = (z.groupby("oblast").agg(zones=("zone_id", "size"), zone_ha=("area_ha", "sum"), crop_ha=("crop_ha", "sum"),
                                  worked_ha=("worked_ha", "sum"),
                                  zones_with_work=("worked_ha", lambda s: int((s >= 1).sum())))
            .sort_values("worked_ha", ascending=False).round(1))
    summary = {"windows": [list(WIN_A), list(WIN_B)], "zones": int(len(z)), "zones_total": total,
               "zones_total_km2": total_km2,
               "zone_km2": round(float(z.area_ha.sum()) / 100, 1),
               "crop_ha": round(float(z.crop_ha.sum()), 1), "worked_ha": round(float(z.worked_ha.sum()), 1),
               "zones_with_work": int((z.worked_ha >= 1).sum()),
               "by_oblast": by.reset_index().to_dict("records"),
               "top": z.sort_values("worked_ha", ascending=False).head(15)[
                   ["zone_id", "oblast", "area_ha", "crop_ha", "worked_ha", "lat", "lon"]].to_dict("records")}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(by.head(12).to_string())
    print(f"[national] {summary['zones_with_work']} zones with >= 1 ha of field work, {summary['worked_ha']} ha total")


if __name__ == "__main__":
    arg = sys.argv[1:] or ["sync"]
    {"finish": finish, "chunks": lambda: run_chunks(1, 0.5, *arg[1:])}.get(arg[0], lambda: run(*arg))()
