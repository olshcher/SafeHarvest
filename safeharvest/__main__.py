"""SafeHarvest pipeline CLI.

  python -m safeharvest list
  python -m safeharvest run verbivka                 # all steps, cached steps are skipped
  python -m safeharvest run verbivka --steps detect,routes
  python -m safeharvest run all
"""
import argparse
import json

from . import cropland, detect, eo, hazards, routes
from .config import list_aois, load_aoi

STEPS = {"hazards": hazards.build, "cropland": cropland.build, "eo": eo.build,
         "detect": detect.build, "routes": routes.build}


def run(aoi_id, steps):
    aoi = load_aoi(aoi_id)
    (aoi.run / "aoi.json").write_text(json.dumps(aoi.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")
    for s in steps:
        STEPS[s](aoi)


def main():
    ap = argparse.ArgumentParser(prog="safeharvest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("export", help="write site/index.html, a self-contained report of all AOIs")
    r = sub.add_parser("run")
    r.add_argument("aoi", help="AOI id from aois/*.json, or 'all'")
    r.add_argument("--steps", default=",".join(STEPS), help=f"comma list of {list(STEPS)}")
    a = ap.parse_args()
    if a.cmd == "list":
        print("\n".join(list_aois()))
        return
    if a.cmd == "export":
        from . import export
        export.build()
        return
    for aoi_id in (list_aois() if a.aoi == "all" else [a.aoi]):
        run(aoi_id, a.steps.split(","))


if __name__ == "__main__":
    main()
