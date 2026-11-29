"""Sentinel-1 / Sentinel-2 downloads from CDSE openEO (synchronous requests, no batch queue).

All products share one 10 m UTM grid over the AOI:
  s2_comp_<start>_<end>.nc : median NDVI, BSI per detection window (cloud-masked by SCL)
  s1_comp_<start>_<end>.nc : median sigma0 VV, VH in dB per detection window
  s2_monthly_<year>.nc     : monthly median NDVI, BSI May..Sep (history / novelty)
"""
import openeo

from .config import AOI, OPENEO_URL

_con = None


def connect():
    global _con
    if _con is None:
        _con = openeo.connect(OPENEO_URL).authenticate_oidc()
    return _con


def _s2_indices(con, aoi, start, end, max_cc):
    s2 = con.load_collection("SENTINEL2_L2A", spatial_extent=aoi.extent, temporal_extent=[start, end],
                             bands=["B02", "B04", "B08", "B11", "SCL"], max_cloud_cover=max_cc)
    scl = s2.band("SCL")
    bad = (scl == 0) | (scl == 1) | (scl == 3) | (scl == 8) | (scl == 9) | (scl == 10)
    s2 = s2.filter_bands(["B02", "B04", "B08", "B11"]).mask(bad).resample_spatial(10)
    b02, b04, b08, b11 = (s2.band(b) for b in ["B02", "B04", "B08", "B11"])
    ndvi = ((b08 - b04) / (b08 + b04)).add_dimension("bands", "NDVI", type="bands")
    bsi = (((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02))).add_dimension("bands", "BSI", type="bands")
    return ndvi.merge_cubes(bsi)


def _get(cube, out):
    print(f"[eo] downloading {out.name}", flush=True)
    tmp = out.with_suffix(".part")
    cube.download(tmp, format="netCDF")
    tmp.replace(out)  # only complete files count as done


def s2_composites(aoi: AOI):
    for start, end in aoi.windows:
        out = aoi.data / f"s2_comp_{start}_{end}.nc"
        if not out.exists():
            cube = _s2_indices(connect(), aoi, start, end, 85).reduce_dimension(dimension="t", reducer="median")
            _get(cube, out)


def s1_composites(aoi: AOI):
    for start, end in aoi.windows:
        out = aoi.data / f"s1_comp_{start}_{end}.nc"
        if not out.exists():
            s1 = connect().load_collection("SENTINEL1_GRD", spatial_extent=aoi.extent,
                                           temporal_extent=[start, end], bands=["VV", "VH"])
            s1 = s1.sar_backscatter(coefficient="sigma0-ellipsoid").reduce_dimension(dimension="t", reducer="median")
            _get(s1.apply(lambda v: 10 * v.log(10)), out)


def s2_history(aoi: AOI):
    for y in aoi.history_years:
        out = aoi.data / f"s2_monthly_{y}.nc"
        if not out.exists():
            cube = _s2_indices(connect(), aoi, f"{y}-05-01", f"{y}-10-01", 70)
            _get(cube.aggregate_temporal_period("month", reducer="median"), out)


def build(aoi: AOI):
    s2_composites(aoi)
    s1_composites(aoi)
    s2_history(aoi)
    print(f"[eo] {aoi.id}: all products present")
