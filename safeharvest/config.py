"""Area-of-interest (AOI) configuration and project paths."""
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AOI_DIR = ROOT / "aois"
DATA_DIR = ROOT / "data"     # raw satellite data and caches (not in git)
RUNS_DIR = ROOT / "runs"     # pipeline results per AOI (read by the dashboard)
OPENEO_URL = "openeo.dataspace.copernicus.eu"


@dataclass
class AOI:
    id: str
    title: str
    oblast: str
    bbox: list              # [west, south, east, north], EPSG:4326
    windows: list           # [[start, end], ...]; the first is the baseline
    history_years: list
    base: dict              # DSNS / pyrotechnic team base
    incidents: list = field(default_factory=list)

    @property
    def extent(self):
        w, s, e, n = self.bbox
        return dict(west=w, south=s, east=e, north=n)

    @property
    def utm_epsg(self):
        lon = (self.bbox[0] + self.bbox[2]) / 2
        lat = (self.bbox[1] + self.bbox[3]) / 2
        return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1

    @property
    def data(self) -> Path:
        p = DATA_DIR / self.id
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def run(self) -> Path:
        p = RUNS_DIR / self.id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def window_label(self, w):
        return f"{w[0]}..{w[1]}"

    def before_incident(self, w):
        """True if the detection window ends on the day of an incident (the 'could we have warned' window)."""
        return any(w[1] == i["date"] for i in self.incidents)


def load_aoi(aoi_id: str) -> AOI:
    cfg = json.loads((AOI_DIR / f"{aoi_id}.json").read_text(encoding="utf-8"))
    return AOI(**cfg)


def list_aois():
    return sorted(p.stem for p in AOI_DIR.glob("*.json"))
