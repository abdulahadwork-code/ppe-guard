from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="PPE Guard", page_icon="", layout="wide", initial_sidebar_state="expanded")
from ppe_guard import __version__  # noqa: E402
from ui import common  # noqa: E402

common.apply_style()

try:
    cfg = common.settings()
except Exception as e:  
    st.error(f"Configuration error: {e}")
    st.stop()

pages = {
    "Monitoring": [
        st.Page("ui/pages/live.py", title="Live Monitor", icon=":material/videocam:", default=True),
        st.Page("ui/pages/analyze.py", title="Analyze Media", icon=":material/image_search:"),
    ],
    "Insights": [
        st.Page("ui/pages/dashboard.py", title="Dashboard", icon=":material/monitoring:"),
        st.Page("ui/pages/incidents.py", title="Incidents", icon=":material/report:"),
    ],
    "System": [
        st.Page("ui/pages/settings.py", title="Settings", icon=":material/settings:"),
    ],
}
nav = st.navigation(pages)

with st.sidebar:
    st.markdown(f"### PPE Guard\n**{cfg.site_name}**")
    try:
        open_n = common.store().count_unacknowledged()
        kind = "bad" if open_n else "ok"
        st.markdown(common.badge(f"{open_n} open incident{'s' if open_n != 1 else ''}", kind), unsafe_allow_html=True)
    except Exception as e:
        st.markdown(common.badge("DB unavailable", "bad"), unsafe_allow_html=True)
        st.caption(str(e))
    st.caption("Required PPE: " + common.nice_list(cfg.compliance.required_ppe))
    st.divider()
    st.caption(f"v{__version__}")

nav.run()
