"""Compliance analytics dashboard."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ui import common

cfg = common.settings()
common.page_header("Safety Dashboard", f"Compliance analytics for {cfg.site_name}")

store = common.store()
f1, f2, f3 = st.columns([1.2, 2, 1])
with f1:
    start, end_ts, period = common.date_range_picker("dash", 7)
cams_all = store.cameras()
cams = f2.multiselect("Cameras", cams_all, placeholder="All cameras")
auto = f3.toggle("Auto-refresh (15s)", False)

CHART = dict(margin=dict(l=0, r=0, t=36, b=0), height=300, legend_title=None)
COLORS = px.colors.qualitative.Set2


@st.fragment(run_every=15 if auto else None)
def body() -> None:
    end = end_ts if period == "Custom" else time.time() + 60  # keep rolling windows current on auto-refresh
    inc = store.incidents_df(start, end, cams or None)
    stats = store.stats_df(start, end, cams or None)

    exploded = pd.DataFrame()
    if not inc.empty:
        exploded = inc.assign(violation=inc["violations"].str.split(",")).explode("violation")
        exploded["violation"] = exploded["violation"].map(common.nice)

    worker_obs = int(stats["worker_obs"].sum()) if not stats.empty else 0
    compliant_obs = int(stats["compliant_obs"].sum()) if not stats.empty else 0
    rate = compliant_obs / worker_obs if worker_obs else None

    k = st.columns(5)
    k[0].metric("Incidents", len(inc))
    k[1].metric("Open", int((~inc["acknowledged"]).sum()) if not inc.empty else 0)
    k[2].metric("Compliance rate", f"{rate:.1%}" if rate is not None else "—",
                help="Share of worker observations (frames × workers) with all required PPE")
    top = exploded["violation"].mode().iat[0] if not exploded.empty else "—"
    k[3].metric("Top violation", top)
    k[4].metric("Cameras reporting", stats["camera"].nunique() if not stats.empty else len(set(inc.get("camera", []))))

    if inc.empty and stats.empty:
        st.info("No data for this period yet. Start a stream in **Live Monitor** (or run the headless monitor) "
                "and incidents will appear here.", icon="📊")
        return

    a, b = st.columns([1.6, 1])
    with a:
        if not exploded.empty:
            freq = "h" if (end - start) <= 2 * 86400 else "D"
            ts = (exploded.set_index("time").groupby("violation").resample(freq).size()
                  .rename("count").reset_index())
            fig = px.bar(ts, x="time", y="count", color="violation", title="Violations over time",
                         color_discrete_sequence=COLORS)
            fig.update_layout(**CHART, xaxis_title=None, yaxis_title="Violations")
            st.plotly_chart(fig, width="stretch")
    with b:
        if not exploded.empty:
            by = exploded["violation"].value_counts().rename_axis("violation").reset_index(name="count")
            fig = px.pie(by, names="violation", values="count", hole=0.55, title="By PPE item",
                         color_discrete_sequence=COLORS)
            fig.update_layout(**CHART)
            st.plotly_chart(fig, width="stretch")

    c, d = st.columns([1.6, 1])
    with c:
        if not stats.empty:
            freq = "h" if (end - start) <= 2 * 86400 else "D"
            s = stats.set_index("time").resample(freq)[["worker_obs", "compliant_obs"]].sum()
            s = s[s["worker_obs"] > 0]
            s["rate"] = s["compliant_obs"] / s["worker_obs"]
            fig = px.line(s.reset_index(), x="time", y="rate", markers=True, title="Compliance rate trend")
            fig.update_traces(line_color="#16a34a")
            fig.update_layout(**CHART, xaxis_title=None, yaxis_title=None, yaxis_tickformat=".0%",
                              yaxis_range=[0, 1.02])
            st.plotly_chart(fig, width="stretch")
    with d:
        if not inc.empty:
            zc = inc.groupby(["zone", "camera"]).size().reset_index(name="incidents")
            fig = px.bar(zc, y="camera", x="incidents", color="zone", orientation="h", title="Incidents by camera",
                         color_discrete_sequence=COLORS)
            fig.update_layout(**CHART, yaxis_title=None)
            st.plotly_chart(fig, width="stretch")

    if not inc.empty:
        e, f = st.columns([1.6, 1])
        with e:
            hm = inc.assign(day=inc["time"].dt.day_name().str[:3], hour=inc["time"].dt.hour)
            days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            grid = (hm.groupby(["day", "hour"]).size().unstack(fill_value=0)
                    .reindex(index=days, columns=range(24), fill_value=0))
            fig = px.imshow(grid, aspect="auto", color_continuous_scale="Reds", title="When violations happen",
                            labels=dict(x="Hour of day", y="", color="Incidents"))
            fig.update_layout(**CHART)
            st.plotly_chart(fig, width="stretch")
        with f:
            st.markdown("##### Latest incidents")
            for _, r in inc.head(4).iterrows():
                with st.container(border=True):
                    cols = st.columns([1, 1.4])
                    if r["snapshot"] and Path(r["snapshot"]).exists():
                        cols[0].image(r["snapshot"], width="stretch")
                    cols[1].markdown(f"**{common.nice_list(r['violations'])}**  \n"
                                     f"{r['camera']} · {r['subject_id']}  \n"
                                     f"<small>{common.fmt_ago(r['ts'])}</small>", unsafe_allow_html=True)


body()
