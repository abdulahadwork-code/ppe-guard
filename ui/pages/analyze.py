"""Offline analysis of uploaded images and videos."""

from __future__ import annotations

import hashlib
import io
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ppe_guard.classes import PPE_ITEMS
from ppe_guard.pipeline import FrameProcessor
from ui import common

cfg = common.settings()
common.page_header("Analyze Media", "Audit photos and recorded footage for PPE compliance")

required = st.multiselect("Required PPE", list(PPE_ITEMS), cfg.compliance.required_ppe, format_func=common.nice)
if not required:
    st.warning("Select at least one required PPE item.")
    st.stop()

tab_img, tab_vid = st.tabs([":material/image: Images", ":material/movie: Video"])

# ====================================================================== images
with tab_img:
    c1, c2, c3 = st.columns([3, 1, 1])
    files = c1.file_uploader("Upload images", type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    log_img = c2.toggle("Log violations as incidents", False, key="img_log")
    cam_img = c3.text_input("Source label", "Photo audit", key="img_cam")

    if files:
        det = common.shared_detector()
        common.model_banner(det, required)
        h = hashlib.sha1()
        for f in files:
            h.update(f.name.encode()); h.update(f.getvalue())
        sig = (h.hexdigest(), tuple(required), log_img, cam_img, cfg.model_dump_json())
        # Only (re)process when inputs change, so widget interactions never re-log incidents.
        if st.session_state.get("img_sig") != sig:
            proc = FrameProcessor(cfg, det, common.store() if log_img else None,
                                  common.dispatcher() if log_img else None,
                                  camera=cam_img, zone="Audit", required_ppe=required, track=False)
            results, rows = [], []
            prog = st.progress(0.0, "Analyzing...")
            for i, f in enumerate(files):
                img = common.decode_upload(f.getvalue())
                if img is None:
                    st.error(f"Could not decode {f.name}")
                    continue
                proc.alerts.reset()
                res = proc.process(img, immediate=True, record=log_img)
                results.append((f.name, img, res))
                s = res.summary
                rows.append({"Image": f.name, "Workers": s.workers, "Compliant": s.compliant,
                             "Violations": s.violators, "Too far": s.unknown,
                             "Missing items": common.nice_list(sorted(s.violations_by_item)),
                             "Inference (ms)": round(res.inference_ms)})
                prog.progress((i + 1) / len(files), f"Analyzed {i + 1}/{len(files)}")
            prog.empty()
            st.session_state.img_sig = sig
            st.session_state.img_results = (results, rows)
        results, rows = st.session_state.img_results
        if results:
            df = pd.DataFrame(rows)
            k = st.columns(4)
            k[0].metric("Images", len(results))
            k[1].metric("Workers", int(df["Workers"].sum()))
            k[2].metric("Violations", int(df["Violations"].sum()))
            judged = int(df["Compliant"].sum() + df["Violations"].sum())
            k[3].metric("Compliance", f"{df['Compliant'].sum() / judged:.0%}" if judged else "—")
            st.dataframe(df, hide_index=True, width="stretch")

            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
                for name, _, res in results:
                    z.writestr(f"annotated_{Path(name).stem}.png", common.encode_png(res.annotated))
                z.writestr("summary.csv", df.to_csv(index=False))
            st.download_button("Download annotated images + report (.zip)", zbuf.getvalue(), "ppe_audit.zip",
                               "application/zip", icon=":material/download:")
            if log_img:
                st.success(f"Logged {sum(len(r.incidents) for *_, r in results)} incidents.")

            for name, img, res in results:
                sm = res.summary
                if sm.violators:
                    state, label = "bad", f"{sm.violators} violation(s)"
                elif sm.compliant:
                    state, label = "ok", "Compliant"
                else:
                    state, label = "warn", "No workers judged" if sm.workers else "No workers detected"
                with st.expander(f"{name} — {label}", expanded=len(results) <= 3):
                    st.markdown(common.badge(label, state), unsafe_allow_html=True)
                    a, b = st.columns(2)
                    a.image(common.bgr_to_rgb(img), caption="Original", width="stretch")
                    b.image(common.bgr_to_rgb(res.annotated), caption="Detections", width="stretch")
                    if res.subjects:
                        st.dataframe(common.subjects_table(res.subjects), hide_index=True, width="stretch")
                    else:
                        st.caption("No workers detected.")

# ======================================================================= video
with tab_vid:
    c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
    vid = c1.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv", "webm"])
    every_n = c2.number_input("Analyze every Nth frame", 1, 30, 2, help="Higher = faster, coarser")
    log_vid = c3.toggle("Log incidents", False, key="vid_log")
    cam_vid = c4.text_input("Source label", "Video audit", key="vid_cam")

    if vid is not None and st.button("Run analysis", type="primary", icon=":material/play_arrow:"):
        import imageio.v2 as imageio

        from ppe_guard.video import VideoSource

        data = vid.getvalue()
        tmp_dir = cfg.storage.data_dir / "uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        in_path = tmp_dir / f"{hashlib.sha1(data).hexdigest()[:12]}{Path(vid.name).suffix.lower()}"
        in_path.write_bytes(data)

        det = common.session_detector("video")
        common.model_banner(det, required)
        src = VideoSource(str(in_path))
        try:
            src.start()
        except ConnectionError as e:
            st.error(str(e))
            st.stop()
        fps = src.fps if src.fps and src.fps > 1 else 25.0
        total = src.frame_count or 0
        frame_idx = 0
        proc = FrameProcessor(cfg, det, common.store() if log_vid else None, common.dispatcher() if log_vid else None,
                              camera=cam_vid, zone="Audit", required_ppe=required, track=True,
                              clock=lambda: frame_idx / fps)
        det.reset_tracker()

        out_path = Path(tempfile.gettempdir()) / f"ppe_{in_path.stem}_{int(time.time())}.mp4"
        writer = imageio.get_writer(str(out_path), fps=fps / every_n, codec="libx264", quality=7,
                                    macro_block_size=1, ffmpeg_log_level="error")
        timeline, incidents = [], []
        prog = st.progress(0.0, "Processing video...")
        preview = st.empty()
        t0 = time.perf_counter()
        try:
            while True:
                frame = src.read()
                if frame is None:
                    break
                frame_idx += 1
                if frame_idx % every_n:
                    continue
                res = proc.process(frame, record=log_vid)
                writer.append_data(common.bgr_to_rgb(res.annotated))
                t = frame_idx / fps
                timeline.append({"t": t, "Workers": res.summary.workers, "Violators": res.summary.violators})
                for inc in res.incidents:
                    incidents.append({"Video time": f"{int(t // 60):02d}:{t % 60:05.2f}", "Worker": inc.subject_id,
                                      "Missing": common.nice_list(inc.violations),
                                      "Confidence": round(inc.confidence or 0, 2)})
                if total:
                    prog.progress(min(frame_idx / total, 1.0), f"Frame {frame_idx}/{total}")
                if len(timeline) % 15 == 1:
                    preview.image(common.bgr_to_rgb(res.annotated), width=480)
        finally:
            writer.close()
            src.release()
            proc.flush_stats()
        prog.empty()
        preview.empty()
        elapsed = time.perf_counter() - t0
        st.session_state.video_result = {
            "path": str(out_path), "timeline": timeline, "incidents": incidents, "name": vid.name,
            "elapsed": elapsed, "frames": len(timeline),
        }

    vr = st.session_state.get("video_result")
    if vr:
        tl = pd.DataFrame(vr["timeline"])
        k = st.columns(4)
        k[0].metric("Frames analyzed", vr["frames"])
        k[1].metric("Incidents", len(vr["incidents"]))
        k[2].metric("Peak violators", int(tl["Violators"].max()) if not tl.empty else 0)
        k[3].metric("Processing speed", f"{vr['frames'] / max(vr['elapsed'], 1e-6):.1f} FPS")
        a, b = st.columns([1.4, 1])
        with a:
            out = Path(vr["path"])
            if out.exists():
                st.video(out.read_bytes())
                st.download_button("Download annotated video", out.read_bytes(), f"annotated_{Path(vr['name']).stem}.mp4",
                                   "video/mp4", icon=":material/download:")
        with b:
            if not tl.empty:
                fig = px.area(tl, x="t", y=["Workers", "Violators"], labels={"t": "Video time (s)", "value": "Count"},
                              color_discrete_map={"Workers": "#64748b", "Violators": "#dc2626"})
                fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), legend_title=None)
                st.plotly_chart(fig, width="stretch")
            if vr["incidents"]:
                idf = pd.DataFrame(vr["incidents"])
                st.dataframe(idf, hide_index=True, width="stretch", height=220)
                st.download_button("Download incident report (.csv)", idf.to_csv(index=False), "incidents.csv",
                                   "text/csv", icon=":material/download:")
            else:
                st.success("No violations detected in this video.")
