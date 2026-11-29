"""SafeHarvest dashboard.  Run:  .venv\\Scripts\\streamlit run app.py"""
import json
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

RUNS = Path(__file__).parent / "runs"
st.set_page_config(page_title="SafeHarvest", layout="wide")


def available():
    return sorted(p.name for p in RUNS.glob("*") if (p / "alerts.csv").exists() and (p / "routes.geojson").exists())


@st.cache_data
def load(aoi_id, mtime):
    d = RUNS / aoi_id
    aoi = json.loads((d / "aoi.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return (aoi, summary, gpd.read_file(d / "zones.geojson"), gpd.read_file(d / "patches.geojson"),
            gpd.read_file(d / "routes.geojson"), pd.read_csv(d / "alerts.csv"))


aois = available()
if not aois:
    st.error("No pipeline results in runs/. Run:  python -m safeharvest run all")
    st.stop()

with st.sidebar:
    st.header("Area")
    aoi_id = st.selectbox("Community", aois, format_func=lambda a: json.loads(
        (RUNS / a / "aoi.json").read_text(encoding="utf-8"))["title"])
    aoi, summary, zones, patches, routes, alerts = load(aoi_id, (RUNS / aoi_id / "alerts.csv").stat().st_mtime)
    det = [f"{a}..{b}" for a, b in aoi["windows"][1:]]
    pre = [w for w in det if any(w.endswith(i["date"]) for i in aoi["incidents"])]
    st.header("Filters")
    win = st.radio("Detection window", det, index=det.index(pre[0]) if pre else len(det) - 1,
                   format_func=lambda w: w.replace("..", " – ") + ("  (before incident)" if w in pre else ""))
    min_risk = st.slider("Minimum risk", 0, 100, 50)
    only_s1 = st.checkbox("Only confirmed by Sentinel-1", False)
    only_idle = st.checkbox("Only fields idle in 2022-2024", False)
    show_all = st.checkbox("Show field work outside hazard zones", True)

st.title("SafeHarvest: field work on hazardous land")
st.caption(f"{aoi['title']}, {aoi['oblast']} · Sentinel-2 + Sentinel-1 (CDSE openEO) · ESA WorldCereal cropland · "
           "hazard zones: ДСНС України · PoC on historical data, not for field use.")

a = alerts[(alerts.window == win) & (alerts.risk >= min_risk)]
if only_s1:
    a = a[a.s1_confirmed]
if only_idle:
    a = a[a.idle_years > 0]
a = a.sort_values("risk", ascending=False)

cov = summary["by_window"].get(win, {}).get("s2_valid_share", 1.0)
if cov < 0.6:
    st.warning(f"Only {cov:.0%} of the area has cloud-free Sentinel-2 data in this window: "
               "missing alerts here do NOT mean no field work. Sentinel-1-only detection is the next step.")

k = st.columns(5)
k[0].metric("Alerts in window", len(a))
k[1].metric("Area under work in hazard zones", f"{a.area_ha.sum():.0f} ha")
k[2].metric("Confirmed by Sentinel-1", int(a.s1_confirmed.sum()))
k[3].metric("On land idle 2022-24", int((a.idle_years > 0).sum()))
k[4].metric("Max risk", int(a.risk.max()) if len(a) else 0)

left, right = st.columns([3, 2])
sel = None
with right:
    st.subheader("Alerts")
    if a.empty:
        st.info("No alerts for this filter.")
    else:
        ai = a.set_index("patch_id")
        sel = st.selectbox("Select alert", ai.index.tolist(),
                           format_func=lambda i: f"#{i} · risk {int(ai.risk[i])} · {ai.area_ha[i]} ha")
        r = ai.loc[sel]
        st.markdown(f"**Risk {int(r.risk)}/100** · zone {r.zone_id} · {r.area_ha} ha")
        st.write(r.reason)
        if pd.notna(r.route_km):
            st.markdown(f"**Route for pyrotechnic team:** {r.route_km} km, ~{int(r.eta_min)} min from "
                        f"{aoi['base']['name']}. Route ends at the nearest road, not inside the zone.")
        st.markdown(f"Field centre: `{r.lat}, {r.lon}`")
        msg = (f"⚠️ SafeHarvest: на полі біля {r.lat:.4f}, {r.lon:.4f} супутник виявив польові роботи "
               f"({win.replace('..', ' – ')}, {r.area_ha} га) у потенційно небезпечній зоні ДСНС. "
               "Не заходьте на поле до обстеження піротехніками. Екстрений номер: 101.")
        st.text_area("Alert text for community / ДСНС", msg, height=120)
        st.dataframe(a[["patch_id", "risk", "area_ha", "zone_id", "s1_confirmed", "idle_years", "route_km", "eta_min"]],
                     hide_index=True, use_container_width=True)

with left:
    w, s, e, n = aoi["bbox"]
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=12, tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="OSM", show=False).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#fff", weight=1, fill=False, tooltip="Analysis area").add_to(m)
    if len(zones):
        folium.GeoJson(zones, name="Hazard zones (ДСНС)",
                       style_function=lambda f: {"color": "#e8590c", "fillOpacity": 0.12, "weight": 1.5, "dashArray": "4"},
                       tooltip=folium.GeoJsonTooltip(["zone_id", "hazard_class", "area_ha"])).add_to(m)
    pw = patches[patches.window == win]
    if show_all and len(pw[~pw.in_hazard]):
        folium.GeoJson(pw[~pw.in_hazard], name="Field work outside zones",
                       style_function=lambda f: {"color": "#adb5bd", "fillOpacity": 0.35, "weight": 0.5}).add_to(m)

    def color(rk):
        return "#c92a2a" if rk >= 70 else "#f76707" if rk >= 55 else "#fab005"
    pa = pw[pw.patch_id.isin(a.patch_id)]
    if len(pa):
        folium.GeoJson(pa, name="Alerts", style_function=lambda f: {
            "color": color(f["properties"]["risk"]), "fillOpacity": 0.7, "weight": 2},
            tooltip=folium.GeoJsonTooltip(["patch_id", "risk", "area_ha", "s1_dVH_dB", "idle_years"])).add_to(m)
    if sel is not None:
        rt = routes[routes.patch_id == sel]
        if len(rt):
            folium.GeoJson(rt, name="Route", style_function=lambda f: {"color": "#1c7ed6", "weight": 5}).add_to(m)
        folium.Marker([r.lat, r.lon], tooltip=f"Alert #{sel}", icon=folium.Icon(color="red", icon="exclamation-sign")).add_to(m)
    b = aoi["base"]
    folium.Marker([b["lat"], b["lon"]], tooltip=b["name"], icon=folium.Icon(color="blue", icon="home")).add_to(m)
    for i in aoi["incidents"]:
        folium.Marker([i["lat"], i["lon"]], tooltip=f"{i['date']}: {i['text']} ({i['location_precision']})",
                      icon=folium.Icon(color="black", icon="warning-sign")).add_to(m)
    folium.LayerControl().add_to(m)
    st_folium(m, height=620, use_container_width=True, returned_objects=[], key=f"map_{aoi_id}")

with st.expander("Method and limitations"):
    st.markdown("""
- **Field work**: Sentinel-2 NDVI drop ≥ 0.15 and bare-soil index rise ≥ 0.08 between windows, on WorldCereal cropland, patches ≥ 1 ha.
- **Sentinel-1 confirmation**: VH backscatter drop ≥ 1 dB vs the area's cropland (canopy removal / soil disturbance), works through clouds.
- **Novelty**: years in 2022–2024 without any bare-soil month (May–Sep) → field was idle.
- **Risk** = 100 × zone weight × (0.35 + 0.20·size + 0.25·S1 + 0.20·idle years/3).
- **Hazard zones** are DSNS public report points buffered 250–500 m; official IMSMA polygons are not public.
- Incident locations are village centres from news reports; the exact field is not published.
- Galileo OSNMA (authenticated positioning for field teams) is part of the target architecture, not implemented here.
""")
