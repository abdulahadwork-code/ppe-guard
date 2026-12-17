"""Configuration editor, notification tests and system information."""

from __future__ import annotations

import platform

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from ppe_guard import __version__
from ppe_guard.classes import PPE_ITEMS, model_capabilities
from ppe_guard.config import Settings, config_path, save_settings
from ui import common

cfg = common.settings()
common.page_header("Settings", f"Stored in <code>{config_path()}</code> · secrets come from environment variables")

tab_det, tab_alert, tab_notify, tab_cams, tab_sys = st.tabs(
    ["Detection", "Alerts", "Notifications", "Cameras", "System"]
)

with st.container():
    with tab_det:
        st.subheader("Model")
        c1, c2 = st.columns(2)
        weights = c1.text_input("Model weights", cfg.model.weights,
                                help="Path to a trained PPE model (.pt, .onnx or OpenVINO folder)")
        device = c2.selectbox("Device", ["auto", "cpu", "cuda", "cuda:0", "mps"],
                              index=["auto", "cpu", "cuda", "cuda:0", "mps"].index(cfg.model.device)
                              if cfg.model.device in ["auto", "cpu", "cuda", "cuda:0", "mps"] else 0)
        c1, c2, c3 = st.columns(3)
        conf = c1.slider("Confidence threshold", 0.05, 0.95, cfg.model.confidence, 0.01)
        iou = c2.slider("NMS IoU", 0.1, 0.9, cfg.model.iou, 0.05)
        imgsz = c3.select_slider("Inference size", [320, 416, 480, 512, 640, 768, 960, 1280], cfg.model.imgsz
                                 if cfg.model.imgsz in [320, 416, 480, 512, 640, 768, 960, 1280] else 640)
        st.subheader("Compliance rules")
        c1, c2 = st.columns(2)
        req = c1.multiselect("Required PPE (default for all cameras)", list(PPE_ITEMS), cfg.compliance.required_ppe,
                             format_func=common.nice)
        min_h = c2.number_input("Min. worker height to judge (px)", 0, 1000, cfg.compliance.min_person_height_px,
                                help="Workers smaller than this are 'too far to judge' and never alert")
        c1, c2 = st.columns(2)
        overlap = c1.slider("PPE-to-worker overlap", 0.05, 0.95, cfg.compliance.min_overlap, 0.05,
                            help="Fraction of a PPE box that must lie in the worker's body region")
        missing = c2.toggle("Undetected item counts as violation", cfg.compliance.missing_is_violation,
                            help="Off = only explicit 'no helmet'/'no vest' detections trigger violations")

    with tab_alert:
        c1, c2, c3 = st.columns(3)
        al_on = c1.toggle("Alerts enabled", cfg.alerts.enabled)
        snaps = c2.toggle("Save snapshots", cfg.alerts.save_snapshots)
        sound = c3.toggle("Alert sound in UI", cfg.alerts.sound)
        c1, c2 = st.columns(2)
        persist = c1.number_input("Persistence before alert (s)", 0.0, 60.0, cfg.alerts.persistence_seconds, 0.5,
                                  help="Filters out single-frame false positives")
        gap = c2.number_input("Gap tolerance (s)", 0.0, 30.0, cfg.alerts.gap_tolerance_seconds, 0.5,
                              help="Short occlusions don't reset the persistence timer")
        c1, c2 = st.columns(2)
        cooldown = c1.number_input("Cooldown per worker (s)", 0.0, 3600.0, cfg.alerts.cooldown_seconds, 5.0)
        rate = c2.number_input("Max notifications / minute", 1, 1000, cfg.alerts.max_alerts_per_minute)
        st.subheader("Data")
        c1, c2 = st.columns(2)
        site = c1.text_input("Site name", cfg.site_name)
        retention = c2.number_input("Retention (days)", 1, 3650, cfg.storage.retention_days)

    with tab_notify:
        n = cfg.notify
        st.caption("Secrets (SMTP password, Slack/webhook URLs, Telegram token) are read from environment variables "
                   "or `.env` - see `.env.example`. They are never written to the config file.")
        st.markdown("**E-mail (SMTP)**")
        c1, c2, c3, c4 = st.columns([0.8, 2, 1, 1])
        em_on = c1.toggle("Enabled", n.email_enabled, key="em_on")
        smtp_host = c2.text_input("SMTP host", n.smtp_host)
        smtp_port = c3.number_input("Port", 1, 65535, n.smtp_port)
        smtp_tls = c4.toggle("STARTTLS", n.smtp_use_tls)
        c1, c2, c3 = st.columns(3)
        smtp_user = c1.text_input("SMTP user", n.smtp_user)
        email_from = c2.text_input("From", n.email_from)
        email_to = c3.text_input("To (comma separated)", ", ".join(n.email_to))
        st.markdown("**Slack · Webhook · Telegram**")
        c1, c2, c3, c4 = st.columns(4)
        sl_on = c1.toggle("Slack", n.slack_enabled)
        wh_on = c2.toggle("Generic webhook", n.webhook_enabled)
        tg_on = c3.toggle("Telegram", n.telegram_enabled)
        tg_chat = c4.text_input("Telegram chat ID", n.telegram_chat_id)

    with tab_cams:
        st.caption("Source: webcam index (`0`), a file path, or an `rtsp://` / `http://` URL. "
                   "Leave *Required PPE* empty to use the default.")
        cam_df = pd.DataFrame([
            {"name": c.name, "source": c.source, "zone": c.zone, "enabled": c.enabled,
             "required_ppe": ", ".join(c.required_ppe or [])}
            for c in cfg.streams.cameras
        ], columns=["name", "source", "zone", "enabled", "required_ppe"])
        edited = st.data_editor(
            cam_df, num_rows="dynamic", width="stretch", hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Name", required=True),
                "source": st.column_config.TextColumn("Source", required=True),
                "zone": st.column_config.TextColumn("Zone", default="General"),
                "enabled": st.column_config.CheckboxColumn("Enabled", default=True),
                "required_ppe": st.column_config.TextColumn("Required PPE", help="e.g. helmet, vest, gloves"),
            },
        )
        c1, c2, c3 = st.columns(3)
        every_n = c1.number_input("Process every Nth frame", 1, 30, cfg.streams.process_every_n_frames)
        max_fps = c2.number_input("Max display FPS", 1.0, 60.0, float(cfg.streams.max_display_fps))
        reconnect = c3.number_input("Reconnect delay (s)", 0.5, 120.0, float(cfg.streams.reconnect_delay_seconds))

    saved = st.button("Save settings", type="primary", icon=":material/save:")

if saved:
    data = cfg.model_dump()
    data["site_name"] = site
    data["model"].update(weights=weights.strip(), device=device, confidence=conf, iou=iou, imgsz=imgsz)
    data["compliance"].update(required_ppe=req, min_person_height_px=int(min_h), min_overlap=overlap,
                              missing_is_violation=missing)
    data["alerts"].update(enabled=al_on, save_snapshots=snaps, sound=sound, persistence_seconds=persist,
                          gap_tolerance_seconds=gap, cooldown_seconds=cooldown, max_alerts_per_minute=int(rate))
    data["storage"]["retention_days"] = int(retention)
    data["notify"].update(email_enabled=em_on, smtp_host=smtp_host.strip(), smtp_port=int(smtp_port),
                          smtp_use_tls=smtp_tls, smtp_user=smtp_user.strip(), email_from=email_from.strip(),
                          email_to=[e.strip() for e in email_to.split(",") if e.strip()],
                          slack_enabled=sl_on, webhook_enabled=wh_on, telegram_enabled=tg_on,
                          telegram_chat_id=tg_chat.strip())
    cams = []
    for r in edited.to_dict("records"):
        if not str(r.get("name") or "").strip() or not str(r.get("source") or "").strip():
            continue
        rp = [p.strip().lower() for p in str(r.get("required_ppe") or "").split(",") if p.strip()]
        cams.append({"name": str(r["name"]).strip(), "source": str(r["source"]).strip(),
                     "zone": str(r.get("zone") or "General").strip(), "enabled": bool(r.get("enabled", True)),
                     "required_ppe": rp or None})
    data["streams"].update(cameras=cams, process_every_n_frames=int(every_n), max_display_fps=max_fps,
                           reconnect_delay_seconds=reconnect)
    try:
        if not req:
            raise ValueError("Select at least one required PPE item")
        new = Settings(**data)
        path = save_settings(new)
        common.invalidate_settings()
        st.success(f"Saved to `{path}`.", icon="✅")
        st.rerun()
    except (ValidationError, ValueError) as e:
        st.error(f"Invalid settings: {e}")

# ------------------------------------------------- outside the form: actions
with tab_notify:
    st.divider()
    st.markdown("**Channel status**")
    disp = common.dispatcher()
    cols = st.columns(len(disp.notifiers))
    for col, notifier in zip(cols, disp.notifiers):
        ok = notifier.configured()
        col.markdown(f"**{notifier.name.title()}**  \n" + common.badge("ready" if ok else "off", "ok" if ok else "warn"),
                     unsafe_allow_html=True)
        if col.button("Send test", key=f"test_{notifier.name}", disabled=not ok):
            with st.spinner(f"Sending via {notifier.name}..."):
                success, msg = disp.test(notifier.name)
            (st.success if success else st.error)(msg)

with tab_sys:
    det = common.shared_detector()
    info = det.info
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", info.weights.split("/")[-1].split("\\")[-1])
    c2.metric("Device", info.device)
    c3.metric("Classes", len(info.class_names))
    c4.metric("Mode", "Demo" if info.demo_mode else "PPE")
    common.model_banner(det, cfg.compliance.required_ppe)
    caps = model_capabilities(info.class_names)
    st.markdown("**What this model can detect**")
    st.dataframe(pd.DataFrame([
        {"Item": common.nice(k) if k != "person" else "Person", "Detects presence": v["positive"],
         "Detects absence": v["negative"]} for k, v in caps.items()
    ]), hide_index=True, width="stretch")
    with st.expander("Raw class names"):
        st.json(info.class_names)
    import streamlit as _st
    import torch
    import ultralytics

    st.caption(f"PPE Guard {__version__} · Python {platform.python_version()} · Streamlit {_st.__version__} · "
               f"Ultralytics {ultralytics.__version__} · Torch {torch.__version__}")

    st.divider()
    st.markdown("**Maintenance**")
    if st.button(f"Purge data older than {cfg.storage.retention_days} days", icon=":material/delete_sweep:"):
        n_del = common.store().purge_older_than(cfg.storage.retention_days)
        st.success(f"Purged {n_del} incident(s).")
