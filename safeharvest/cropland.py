"""Cropland mask: ESA WorldCereal 2021 temporary crops (Zenodo record 7875105).

Only the agro-ecological-zone (AEZ) tile covering the AOI is pulled out of the 15.5 GB archive
(HTTP range requests), then cropped to the AOI. Value 100 = temporary crops.
"""
import shutil

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from shapely.geometry import box

from .config import AOI, DATA_DIR

ZENODO = "https://zenodo.org/records/7875105/files/"
ZIP = "WorldCereal_2021_tc-annual_temporarycrops_classification.zip"


def _aez_ids(aoi: AOI):
    wc = DATA_DIR / "worldcereal"
    wc.mkdir(parents=True, exist_ok=True)
    f = wc / "WorldCereal_AEZ.geojson"
    if not f.exists():
        r = requests.get(ZENODO + "WorldCereal_AEZ.geojson?download=1", timeout=300)
        r.raise_for_status()
        f.write_bytes(r.content)
    aez = gpd.read_file(f)
    return aez[aez.intersects(box(*aoi.bbox))]["aez_id"].astype(int).tolist()


def _aez_tile(aez_id):
    out = DATA_DIR / "worldcereal" / f"{aez_id}_temporarycrops_2021.tif"
    if out.exists():
        return out
    from remotezip import RemoteZip
    print(f"[cropland] extracting AEZ {aez_id} from WorldCereal archive (~0.5 GB)...", flush=True)
    z = RemoteZip(ZENODO + ZIP + "?download=1")
    name = next(i.filename for i in z.infolist() if f"/{aez_id}_" in i.filename)
    with z.open(name) as src, open(out, "wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    return out


def build(aoi: AOI):
    out = aoi.data / "cropland.tif"
    if out.exists():
        print(f"[cropland] {aoi.id}: cached"); return out
    tiles = [_aez_tile(a) for a in _aez_ids(aoi)]
    arr, prof = None, None
    for t in tiles:  # AOI may touch several AEZs: take the union of crop pixels
        with rasterio.open(t) as r:
            b = transform_bounds("EPSG:4326", r.crs, *aoi.bbox)
            w = from_bounds(*b, transform=r.transform).round_offsets().round_lengths()
            a = r.read(1, window=w, boundless=True, fill_value=0)
            if arr is None:
                arr = a
                prof = r.profile | dict(height=a.shape[0], width=a.shape[1], transform=r.window_transform(w),
                                        compress="deflate", tiled=False)
                prof.pop("blockxsize", None); prof.pop("blockysize", None)
            elif a.shape == arr.shape:
                arr = np.where(a == 100, 100, arr)
    with rasterio.open(out, "w", **prof) as d:
        d.write(arr, 1)
    print(f"[cropland] {aoi.id}: cropland share {(arr == 100).mean():.0%} (AEZ {_aez_ids(aoi)})")
    return out
