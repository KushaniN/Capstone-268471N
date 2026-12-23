"""Where to see a species in Sri Lanka: Random Forest suitability + SHAP explanations."""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Where to see a species in Sri Lanka", layout="wide")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

NAMES = ["BIO1", "BIO2", "BIO4", "BIO12", "lc_tree", "lc_shrub_grass", "lc_crop", "lc_built", "lc_wet_water",
         "dist_waterbody_km", "dist_waterway_km", "inside_protected_area", "dist_protected_km"]
NICE = {"BIO1": "annual mean temperature", "BIO2": "daily temperature range", "BIO4": "temperature seasonality",
        "BIO12": "annual rainfall", "lc_tree": "tree cover", "lc_shrub_grass": "shrub and grass cover",
        "lc_crop": "cropland", "lc_built": "built-up land", "lc_wet_water": "wetland and water cover",
        "dist_waterbody_km": "distance to a waterbody", "dist_waterway_km": "distance to a river or stream",
        "protected_area": "protected area (inside / distance)"}
CONF_COLOUR = {"High": "#b2182b", "Medium": "#ef8a62", "Low": "#999999"}


@st.cache_data
def load():
    recs = pd.read_csv(f"{DATA}/recommendations.csv")
    place_shap = pd.read_csv(f"{DATA}/place_shap.csv")
    rel = pd.read_csv(f"{DATA}/reliability.csv").set_index("species")
    maps = dict(np.load(f"{DATA}/maps.npz"))
    grid = json.load(open(f"{DATA}/grid.json"))
    drivers = json.load(open(f"{DATA}/drivers.json"))
    return recs, place_shap, rel, maps, grid, drivers


recs, place_shap, rel, maps, grid, drivers = load()
a, b, c, d, e, f = grid["transform"]
h, w = grid["shape"]
EXTENT = [c, c + a * w, f + e * h, f]          # left, right, bottom, top

# ------------------------------------------------------------------ sidebar
st.sidebar.header("Choose")
species = st.sidebar.selectbox("Species", sorted(recs["species"].unique()))
n_places = st.sidebar.slider("Number of places", 1, 10, 10)
# conf_filter = st.sidebar.radio("Show places with confidence", ["All", "Medium and High", "High only"])
conf_filter = st.sidebar.radio("Show places with confidence", ["All", "Medium and High", "High only"], index=1)
only_pa = st.sidebar.checkbox("Only places mostly inside protected areas")

st.title("Where to see a species in Sri Lanka")
st.caption(f"Model: {grid['model']} habitat suitability, with SHAP explanations. Built from GBIF citizen-science records.")

sp_recs = recs[recs["species"] == species].sort_values("rank")
show = sp_recs[sp_recs["rank"] <= n_places]
if conf_filter == "Medium and High":
    show = show[show["confidence"].isin(["Medium", "High"])]
elif conf_filter == "High only":
    show = show[show["confidence"] == "High"]
if only_pa:
    show = show[show["percent_inside_protected_area"] >= 50]

r = rel.loc[species]
tab1, tab2, tab3 = st.tabs(["Recommended places", "Why these places? (SHAP)", "How far can I trust it?"])

# ------------------------------------------------------------------ tab 1: map and table
with tab1:
    if show.empty:
        st.info("No place matches these filters. Try 'All' or untick the protected-area box.")
    col_map, col_tab = st.columns([1, 1.2])
    with col_map:
        fig, ax = plt.subplots(figsize=(5, 6.4))
        arr = maps[species.replace(" ", "_")].astype("float32")
        im = ax.imshow(arr, extent=EXTENT, cmap="viridis", vmin=0, vmax=float(np.nanpercentile(arr, 99)))
        for _, p in show.iterrows():
            ax.scatter(p["lon"], p["lat"], s=260, c=CONF_COLOUR[p["confidence"]], edgecolor="white", zorder=3)
            ax.text(p["lon"], p["lat"], int(p["rank"]), color="white", ha="center", va="center",
                    fontsize=9, weight="bold", zorder=4)
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_title(f"{species}: relative suitability")
        fig.colorbar(im, ax=ax, shrink=0.7, label="Relative suitability")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Dot colour = confidence: dark red high, orange medium, grey low.")
    with col_tab:
        if not show.empty:
            table = show[["rank", "confidence", "suitability_score", "better_than_percent_of_land",
                          "percent_inside_protected_area", "lat", "lon", "maps_link"]].copy()
            table.columns = ["Rank", "Confidence", "Suitability", "Better than % of land",
                             "% inside protected area", "Latitude", "Longitude", "Map"]
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Map": st.column_config.LinkColumn("Map", display_text="Open"),
                                        "Suitability": st.column_config.NumberColumn(format="%.2f"),
                                        "Better than % of land": st.column_config.NumberColumn(format="%.0f"),
                                        "Latitude": st.column_config.NumberColumn(format="%.3f"),
                                        "Longitude": st.column_config.NumberColumn(format="%.3f")})
            for _, p in show.iterrows():
                st.markdown(f"**{int(p['rank'])}. ({p['confidence']})** {p['reasons']}")

# ------------------------------------------------------------------ tab 2: SHAP
with tab2:
    st.subheader(f"What drives suitability for {species}")
    for line in drivers.get(species, []):
        st.markdown(f"- {line}")
    img = f"{DATA}/shap_summary_{species.replace(' ', '_')}.png"
    if os.path.exists(img):
        st.image(img, width="stretch")
    st.caption("Each dot is a land cell. Right of 0 pushes suitability up, left pushes it down. Red = high value of that variable.")

    st.subheader("Why is a particular place recommended?")
    if show.empty:
        st.info("Choose at least one place in the first tab.")
    else:
        labels = {int(p["rank"]): f"Place {int(p['rank'])} ({p['lat']:.3f}, {p['lon']:.3f})" for _, p in show.iterrows()}
        pick = st.selectbox("Place", list(labels), format_func=lambda k: labels[k])
        row = place_shap[(place_shap["species"] == species) & (place_shap["rank"] == pick)].iloc[0]
        vals = {n: row[f"shap_{n}"] for n in NAMES if n not in ("inside_protected_area", "dist_protected_km")}
        vals["protected_area"] = row["shap_inside_protected_area"] + row["shap_dist_protected_km"]
        s = pd.Series(vals)
        s = s.reindex(s.abs().sort_values(ascending=False).index)[:8][::-1]
        fig2, ax2 = plt.subplots(figsize=(7, 3.8))
        ax2.barh([NICE[k] for k in s.index], s.values, color=["#b2182b" if v > 0 else "#2166ac" for v in s.values])
        ax2.axvline(0, color="black", lw=0.8)
        ax2.set_xlabel("Effect on the suitability score (right = raises, left = lowers)")
        ax2.set_title(f"{species}, place {pick}")
        st.pyplot(fig2)
        plt.close(fig2)
        st.write(show[show["rank"] == pick].iloc[0]["reasons"])

# ------------------------------------------------------------------ tab 3: trust
with tab3:
    st.subheader(f"Model reliability for {species}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Presence records", int(r["presences"]))
    m2.metric("AUC, random test", f"{r['test_AUC']:.2f}")
    m3.metric("AUC, new regions", f"{r['spatial_AUC']:.2f}")
    m4.metric("Reliability", r["reliability"])
    if r["reliability"] == "Lower":
        st.warning("This species' model was clearly less accurate on regions it had not seen. Treat its places as rough guidance.")
    st.markdown("""
**How to read the results**
- The suitability score is *relative*, not a probability. Confidence is High when most trees vote 'present' (score 0.5 or more), Medium for 0.25 to 0.5 and Low below 0.25.
- 'Better than X% of land' compares a place with every land cell in Sri Lanka.
- Places are blocks of about 11 km and at least about 33 km apart, so the list covers different areas.

**Limitations**
- The records come from GBIF citizen science, which is concentrated in places people can easily visit, such as national parks. The model partly learns where species are *recorded*, so protected areas can look more suitable than they truly are.
- 'Where to see' is the aim here, so a place that is suitable and often visited ranks high. It is not a guarantee of seeing the animal.
- The same list is shown to every user. It does not use personal preferences.
- Accuracy is measured on held-out data; the 'new regions' score tests how well the model works away from the places it was trained on.
""")
