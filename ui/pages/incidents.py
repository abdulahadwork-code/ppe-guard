"""Incident log: review, acknowledge, export."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ppe_guard.classes import PPE_ITEMS
from ui import common

cfg = common.settings()
common.page_header("Incidents", "Review, acknowledge and export PPE violations")

store = common.store()
f1, f2, f3, f4 = st.columns([1.2, 1.6, 1.4, 1])
with f1:
    start, end, _ = common.date_range_picker("inc", 7)
cams = f2.multiselect("Cameras", store.cameras(), placeholder="All cameras")
items = f3.multiselect("Violation", list(PPE_ITEMS), format_func=common.nice, placeholder="Any")
status = f4.selectbox("Status", ["All", "Open", "Acknowledged"])

ack = {"All": None, "Open": False, "Acknowledged": True}[status]
df = store.incidents_df(start, end, cams or None, acknowledged=ack)
if not df.empty and items:
    df = df[df["violations"].apply(lambda v: any(i in v.split(",") for i in items))]

if df.empty:
    st.info("No incidents match these filters.", icon="✅")
    st.stop()

view = df.assign(
    Missing=df["violations"].map(common.nice_list),
    Status=df["acknowledged"].map({True: "Acknowledged", False: "Open"}),
    Notified=df["notified"].fillna("").replace("", "—"),
)[["time", "camera", "zone", "subject_id", "Missing", "confidence", "Status", "Notified", "id"]].rename(
    columns={"time": "Time", "camera": "Camera", "zone": "Zone", "subject_id": "Worker", "confidence": "Confidence"}
)

top_l, top_r = st.columns([3, 1])
top_l.caption(f"{len(view)} incidents · select rows to act on them")
top_r.download_button("Export CSV", view.to_csv(index=False), "ppe_incidents.csv", "text/csv",
                      icon=":material/download:", width="stretch")

sel = st.dataframe(
    view, hide_index=True, width="stretch", height=380, on_select="rerun", selection_mode="multi-row",
    column_config={
        "Time": st.column_config.DatetimeColumn(format="YYYY-MM-DD HH:mm:ss"),
        "Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
        "id": st.column_config.TextColumn("ID", width="small"),
    },
    key="inc_table",
)
rows = sel.selection.rows if sel and sel.selection else []
ids = view.iloc[rows]["id"].tolist() if rows else []

a, b, c, _ = st.columns([1.3, 1.3, 2.4, 2])
note = c.text_input("Note (optional)", placeholder="e.g. Supervisor spoke to worker", label_visibility="collapsed")
if a.button(f"Acknowledge ({len(ids)})", disabled=not ids, type="primary", icon=":material/check:", width="stretch"):
    n = store.acknowledge(ids, by="operator", notes=note or None)
    st.toast(f"Acknowledged {n} incident(s)")
    st.rerun()


@st.dialog("Delete incidents")
def confirm_delete(ids_: list[str]) -> None:
    st.write(f"Permanently delete **{len(ids_)}** incident(s) and their snapshots? This cannot be undone.")
    if st.button("Delete", type="primary"):
        store.delete(ids_)
        st.rerun()


if b.button(f"Delete ({len(ids)})", disabled=not ids, icon=":material/delete:", width="stretch"):
    confirm_delete(ids)

if ids:
    st.markdown("#### Details")
    for iid in ids[:6]:
        r = df[df["id"] == iid].iloc[0]
        with st.container(border=True):
            l, rcol = st.columns([1.5, 1])
            if r["snapshot"] and Path(r["snapshot"]).exists():
                l.image(r["snapshot"], width="stretch")
            else:
                l.caption("No snapshot stored.")
            rcol.markdown(
                f"**{common.nice_list(r['violations'])}**  \n"
                f"Camera: {r['camera']} · Zone: {r['zone']}  \n"
                f"Worker: `{r['subject_id']}` · Confidence: {r['confidence'] or 0:.2f}  \n"
                f"Time: {r['time']:%Y-%m-%d %H:%M:%S}  \n"
                f"Notified: {r['notified'] or '—'}  \n"
                f"Status: {'Acknowledged by ' + str(r['ack_by']) if r['acknowledged'] else 'Open'}"
            )
            if r.get("notes"):
                rcol.info(r["notes"])
            if r["snapshot"] and Path(r["snapshot"]).exists():
                rcol.download_button("Download snapshot", Path(r["snapshot"]).read_bytes(), f"incident_{iid}.jpg",
                                     "image/jpeg", key=f"dl_{iid}")
    if len(ids) > 6:
        st.caption(f"Showing details for 6 of {len(ids)} selected.")
