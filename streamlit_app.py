"""RipGuard AI — Streamlit Dashboard (Local & Streamlit Community Cloud).

Single-page full-width dashboard with NO sidebar clutter — all controls live
directly on the main dashboard canvas, and Model Status uses clean visual cards
instead of raw JSON.

Reuses the exact backend engines from ``backend/`` with zero duplicated logic.
"""

from __future__ import annotations

import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.alerts import AlertManager
from backend.config import (
    AppSettings,
    add_custom_beach,
    delete_custom_beach,
    get_all_beaches,
    infer_shore_normal_deg,
    load_settings,
    save_settings,
)
from backend.cv_engine import RipVisionEngine
from backend.demo_assets import generate_synthetic_rip_scene
from backend.fusion import fuse_risks
from backend.ocean_engine import OceanRiskEngine

st.set_page_config(
    page_title="RipGuard AI — Rip Current Detection",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean ocean command-center styling + hide unused sidebar completely
st.markdown(
    """
    <style>
      [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
      }
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
      }
      .rg-hero {
        padding: 18px 22px;
        border-radius: 16px;
        background: linear-gradient(120deg, rgba(2,132,199,0.24), rgba(15,118,110,0.20));
        border: 1px solid rgba(56,189,248,0.32);
        margin-bottom: 14px;
      }
      .rg-hero h1 { margin: 0; font-size: 1.85rem; letter-spacing: -0.2px; }
      .rg-hero p { margin: 6px 0 0 0; color: #a7c9e8; font-size: 0.94rem; }
      .rg-badge {
        display: inline-block; padding: 3px 11px; border-radius: 999px;
        font-weight: 700; font-size: 0.78rem; letter-spacing: 0.5px;
      }
      .rg-SAFE, .rg-LOW { background: rgba(34,197,94,0.2); color: #4ade80; border: 1px solid rgba(34,197,94,0.5); }
      .rg-CAUTION, .rg-MODERATE { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.5); }
      .rg-HIGH { background: rgba(249,115,22,0.22); color: #fb923c; border: 1px solid rgba(249,115,22,0.55); }
      .rg-CRITICAL, .rg-EXTREME { background: rgba(239,68,68,0.26); color: #f87171; border: 1px solid rgba(239,68,68,0.7); }
      .rg-status-card {
        background: rgba(11, 28, 48, 0.86);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
      }
      .rg-kv {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 8px 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.07);
        font-size: 0.9rem;
      }
      .rg-kv:last-child { border-bottom: none; }
      .rg-kv span { color: #8ea9c4; }
      .rg-kv strong { color: #e6f1fb; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engines():
    settings = load_settings()
    vision = RipVisionEngine(temporal_window=settings.temporal_window_frames)
    ocean = OceanRiskEngine()
    alerts = AlertManager()
    return vision, ocean, alerts


@st.cache_data(ttl=600, show_spinner=False)
def cached_ocean_forecast(lat: float, lon: float, shore_deg: float, name: str) -> Dict:
    _, ocean, _ = get_engines()
    return ocean.fetch_live_forecast(lat=lat, lon=lon, shore_normal_deg=shore_deg, beach_name=name)


def search_worldwide(query: str) -> List[Dict]:
    if len(query.strip()) < 2:
        return []
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": query.strip(), "count": 6, "language": "en", "format": "json"},
        timeout=7,
    )
    resp.raise_for_status()
    out = []
    for item in resp.json().get("results") or []:
        lat, lon = float(item["latitude"]), float(item["longitude"])
        parts = [item.get("name"), item.get("admin1"), item.get("country")]
        out.append({
            "name": ", ".join(p for p in parts if p),
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "shore_normal_deg": infer_shore_normal_deg(lat, lon),
        })
    return out


def level_badge(level: str, text: str | None = None) -> str:
    label = text or level
    return f'<span class="rg-badge rg-{level}">{label}</span>'


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def encode_jpg_bytes(bgr: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def decode_bytes_to_bgr(raw: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# ---------------- Init ----------------
vision_engine, ocean_engine, alert_manager = get_engines()
if "settings" not in st.session_state:
    st.session_state.settings = load_settings()
settings: AppSettings = st.session_state.settings

all_beaches = get_all_beaches()
beach_map = {b["id"]: b for b in all_beaches}
ids = list(beach_map.keys())
default_idx = ids.index(settings.active_beach_id) if settings.active_beach_id in ids else 0
mode_label = "YOLO-Seg Active" if vision_engine.mode == "yolo_seg" else "Physics-CV Mode"
ocean_model_name = ocean_engine.model_meta.get("type", "physics_formula").replace("_", " ").title()

# ---------------- Front Title Banner (formerly in sidebar + top) ----------------
st.markdown(
    f"""
    <div class="rg-hero">
      <h1>🌊 RipGuard AI — Rip Current Detection System</h1>
      <p>IIT Guwahati — Hybrid Computer Vision &amp; Oceanographic Safety Dashboard •
      Vision Engine: <strong>{mode_label}</strong> • Ocean ML: <strong>{ocean_model_name}</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- Front Command Bar (Location + Live Risk + SOS) ----------------
ctrl_beach, ctrl_status, ctrl_sos = st.columns([2.2, 1.3, 1.0], vertical_alignment="bottom")

with ctrl_beach:
    selected_id = st.selectbox(
        "📍 Select Beach Location (30 Presets + Custom)",
        options=ids,
        index=default_idx,
        format_func=lambda bid: f"{'★ ' if beach_map[bid].get('is_custom') else ''}{beach_map[bid]['name']} — {beach_map[bid]['region']}",
    )
    active_beach = beach_map[selected_id]
    if selected_id != settings.active_beach_id:
        settings.active_beach_id = selected_id
        save_settings(settings)

ocean_payload = cached_ocean_forecast(
    active_beach["lat"],
    active_beach["lon"],
    active_beach["shore_normal_deg"],
    active_beach["name"],
)
ocean_score = float(ocean_payload["risk"]["score"])
ocean_level = ocean_payload["risk"]["level"]

with ctrl_status:
    st.markdown(
        f"""
        <div class="rg-status-card" style="padding:10px 14px; margin-bottom:2px; text-align:center;">
          <div style="font-size:0.75rem; color:#8ea9c4; text-transform:uppercase; letter-spacing:0.6px;">Live Ocean Risk</div>
          <div style="font-size:1.35rem; font-weight:800; line-height:1.2;">{ocean_score:.0f}/100 &nbsp;{level_badge(ocean_level)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with ctrl_sos:
    if st.button("🚨 TRIGGER SOS", type="primary", use_container_width=True):
        alert_manager.record_alert(
            level="CRITICAL",
            source="manual_sos",
            beach=active_beach["name"],
            composite_risk=100.0,
            visual_score=0.0,
            ocean_score=ocean_score,
            swimmers_in_rip=1,
            message="Manual SOS triggered from dashboard. Immediate lifeguard response requested.",
            settings=settings,
            force=True,
        )
        st.error("CRITICAL SOS logged to Alert Center!")

# ---------------- Front Expanders (Search/Add Beach & Hybrid Fusion Controls) ----------------
exp_col1, exp_col2 = st.columns(2)

with exp_col1:
    with st.expander("🔎 Search Worldwide / Add Custom Beach"):
        sc1, sc2 = st.columns([3, 1], vertical_alignment="bottom")
        q = sc1.text_input("Search coastal city or beach", placeholder="e.g., Miami, Galle, Rameshwaram, Phuket")
        if sc2.button("Search", key="front_search_btn", use_container_width=True) and q:
            try:
                st.session_state.search_results = search_worldwide(q)
            except Exception as exc:
                st.error(f"Search unavailable: {exc}")
        for idx, res in enumerate(st.session_state.get("search_results", [])):
            r1, r2 = st.columns([3, 1], vertical_alignment="center")
            r1.caption(f"**{res['name']}** ({res['lat']:.3f}, {res['lon']:.3f})")
            if r2.button("Save & Use", key=f"save_sr_{idx}", use_container_width=True):
                created = add_custom_beach(res["name"], res["lat"], res["lon"], res["shore_normal_deg"])
                settings.active_beach_id = created["id"]
                save_settings(settings)
                st.session_state.search_results = []
                st.rerun()

        st.divider()
        st.caption("**Or add coordinates manually:**")
        cname = st.text_input("Custom beach name", placeholder="My Local Beach")
        cc1, cc2, cc3 = st.columns([1, 1, 1.3])
        clat = cc1.number_input("Latitude", value=15.5439, format="%.4f", min_value=-90.0, max_value=90.0)
        clon = cc2.number_input("Longitude", value=73.7553, format="%.4f", min_value=-180.0, max_value=180.0)
        cfacing = cc3.slider("Facing angle (°)", 0, 355, 250, 5)
        if st.button("Save Custom Beach", key="add_custom_btn") and cname.strip():
            created = add_custom_beach(cname, clat, clon, cfacing)
            settings.active_beach_id = created["id"]
            save_settings(settings)
            st.rerun()

        custom_list = [b for b in all_beaches if b.get("is_custom")]
        if custom_list:
            st.divider()
            st.caption("**Saved Custom Beaches:**")
            for cb in custom_list:
                d1, d2 = st.columns([3, 1], vertical_alignment="center")
                d1.caption(f"{cb['name']} ({cb['lat']:.2f}, {cb['lon']:.2f})")
                if d2.button("Delete", key=f"del_{cb['id']}", use_container_width=True):
                    delete_custom_beach(cb["id"])
                    st.rerun()

with exp_col2:
    with st.expander("🎛️ Hybrid Fusion Controls & Detection Threshold"):
        fc1, fc2 = st.columns(2)
        vw = fc1.slider("CV Vision Weight", 0.1, 0.9, float(settings.vision_weight), 0.05)
        ow = fc2.slider("Ocean Risk Weight", 0.1, 0.9, float(settings.ocean_weight), 0.05)
        conf_th = st.slider("Rip Confidence Threshold", 0.15, 0.80, float(settings.rip_conf_threshold), 0.02)
        settings.vision_weight = vw
        settings.ocean_weight = ow
        settings.rip_conf_threshold = conf_th
        st.caption(
            f"Normalized fusion ratio: **{vw / (vw + ow):.0%} CV Vision** + **{ow / (vw + ow):.0%} Ocean Risk** "
            f"| Confidence threshold: **{conf_th:.2f}**"
        )

# ---------------- Main Tabs ----------------
tab_img, tab_vid, tab_ocean, tab_alerts = st.tabs([
    "📷 Analyze Image & Camera",
    "🎥 Analyze Video",
    "🌊 Ocean Risk & Simulator",
    "⚠️ Alerts & Model Status",
])

# ---------- TAB 1: IMAGE & CAMERA ----------
with tab_img:
    col_in, col_opt = st.columns([2, 1])
    with col_in:
        source_mode = st.radio("Input Source", ["Upload Image", "Sample Rip Scene", "Camera Snapshot"], horizontal=True)
        raw_bgr = None
        if source_mode == "Upload Image":
            up = st.file_uploader("Upload a beach photo", type=["jpg", "jpeg", "png", "webp"])
            if up is not None:
                raw_bgr = decode_bytes_to_bgr(up.read())
        elif source_mode == "Sample Rip Scene":
            raw_bgr = generate_synthetic_rip_scene()
            st.caption("Synthetic aerial beach scene with two breaking whitewater bars flanking a central rip channel.")
        else:
            cam = st.camera_input("Take a snapshot (phone rear camera or webcam)")
            if cam is not None:
                raw_bgr = decode_bytes_to_bgr(cam.read())
    with col_opt:
        st.markdown("**Overlay Layers**")
        show_masks = st.checkbox("Segmentation Masks", value=True)
        show_heatmap = st.checkbox("Probability Heatmap", value=True)
        show_boxes = st.checkbox("Bounding Boxes", value=True)
        view_mode = st.selectbox("Preview Mode", ["Combined Overlay", "Masks Only", "Heatmap Only", "Original"])

    if raw_bgr is not None:
        with st.spinner("Analyzing rip current channels..."):
            det = vision_engine.analyze_frame(
                raw_bgr,
                conf_threshold=settings.rip_conf_threshold,
                person_conf_threshold=settings.person_conf_threshold,
                swimmer_proximity_px=settings.swimmer_proximity_px,
                use_flow=False,
                update_temporal=False,
            )
            fusion = fuse_risks(
                visual_score=det.visual_score,
                ocean_score=ocean_score,
                swimmers_in_rip=det.swimmers_in_rip,
                swimmers_near_rip=det.swimmers_near_rip,
                settings=settings,
                extra_notes=det.notes,
            )
            if view_mode == "Original":
                shown_bgr = raw_bgr
            elif view_mode == "Masks Only":
                shown_bgr = vision_engine.render_overlay(
                    raw_bgr, det, show_masks=True, show_heatmap=False, show_boxes=True, alert_level=fusion["alert_level"]
                )
            elif view_mode == "Heatmap Only":
                shown_bgr = vision_engine.render_overlay(
                    raw_bgr, det, show_masks=False, show_heatmap=True, show_boxes=False, alert_level=fusion["alert_level"]
                )
            else:
                shown_bgr = vision_engine.render_overlay(
                    raw_bgr, det, show_masks=show_masks, show_heatmap=show_heatmap, show_boxes=show_boxes, alert_level=fusion["alert_level"]
                )

        if fusion["alert_level"] in ("HIGH", "CRITICAL"):
            alert_manager.record_alert(
                level=fusion["alert_level"],
                source="streamlit_image",
                beach=active_beach["name"],
                composite_risk=fusion["composite_risk"],
                visual_score=det.visual_score,
                ocean_score=ocean_score,
                swimmers_in_rip=det.swimmers_in_rip,
                message=fusion["recommended_action"],
                settings=settings,
                force=det.swimmers_in_rip > 0,
            )

        c_left, c_right = st.columns([1.6, 1])
        with c_left:
            st.image(bgr_to_rgb(shown_bgr), caption=f"RipGuard AI • {det.mode.upper()} • {det.inference_ms:.0f} ms", use_container_width=True)
            st.download_button(
                "Download Annotated Image",
                data=encode_jpg_bytes(shown_bgr),
                file_name="ripguard_detection.jpg",
                mime="image/jpeg",
            )
        with c_right:
            st.markdown(f"### Hybrid Assessment {level_badge(fusion['alert_level'])}", unsafe_allow_html=True)
            m1, m2 = st.columns(2)
            m1.metric("Composite Risk", f"{fusion['composite_risk']:.1f} / 100")
            m2.metric("CV Visual Score", f"{det.visual_score:.1f} / 100")
            m3, m4 = st.columns(2)
            m3.metric("Ocean Risk", f"{ocean_score:.1f} / 100")
            m4.metric("Mask Coverage", f"{det.mask_coverage_pct:.2f}%")
            m5, m6 = st.columns(2)
            m5.metric("Rip Zones", len(det.rip_boxes))
            m6.metric("Swimmers in Rip", det.swimmers_in_rip)

            if fusion["alert_level"] == "CRITICAL":
                st.error(fusion["recommended_action"])
            elif fusion["alert_level"] == "HIGH":
                st.warning(fusion["recommended_action"])
            else:
                st.success(fusion["recommended_action"])

            st.markdown("**Reasoning**")
            for r in fusion["reasons"]:
                st.markdown(f"- {r}")

# ---------- TAB 2: VIDEO ----------
with tab_vid:
    vid_up = st.file_uploader("Upload a short beach video (MP4, MOV, AVI)", type=["mp4", "mov", "avi", "mkv"])
    if vid_up is not None and st.button("Analyze Video", type="primary"):
        suffix = Path(vid_up.name).suffix or ".mp4"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                tmp.write(vid_up.read())

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                st.error("Could not open video file.")
            else:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                sample_every = max(1, int(fps // 2))
                max_samples = 40
                vision_engine.reset_temporal(settings.temporal_window_frames)

                timeline = []
                peak_score = -1.0
                peak_img = None
                peak_meta = None
                prog = st.progress(0, text="Sampling video frames & computing optical flow...")

                idx = 0
                sampled = 0
                while sampled < max_samples:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if idx % sample_every != 0:
                        idx += 1
                        continue
                    det = vision_engine.analyze_frame(
                        frame,
                        conf_threshold=settings.rip_conf_threshold,
                        person_conf_threshold=settings.person_conf_threshold,
                        swimmer_proximity_px=settings.swimmer_proximity_px,
                        use_flow=True,
                        update_temporal=True,
                    )
                    fusion = fuse_risks(
                        det.smoothed_visual_score,
                        ocean_score,
                        det.swimmers_in_rip,
                        det.swimmers_near_rip,
                        settings,
                        det.notes,
                    )
                    t_s = round(idx / max(1.0, fps), 2)
                    timeline.append({
                        "time_s": t_s,
                        "Composite Risk": fusion["composite_risk"],
                        "Optical Flow": det.flow_strength,
                        "alert_level": fusion["alert_level"],
                    })
                    if fusion["composite_risk"] > peak_score:
                        peak_score = fusion["composite_risk"]
                        peak_img = vision_engine.render_overlay(
                            frame, det, show_masks=True, show_heatmap=True, show_boxes=True, show_flow=True, alert_level=fusion["alert_level"]
                        )
                        peak_meta = {"time_s": t_s, "fusion": fusion, "flow": det.flow_strength}
                    sampled += 1
                    idx += 1
                    prog.progress(min(100, int(100 * sampled / max_samples)))
                cap.release()
                prog.empty()

                if timeline and peak_img is not None and peak_meta is not None:
                    df_t = pd.DataFrame(timeline).set_index("time_s")
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Peak Risk", f"{peak_score:.1f}")
                    k2.metric("Avg Risk", f"{df_t['Composite Risk'].mean():.1f}")
                    k3.metric("Avg Optical Flow", f"{df_t['Optical Flow'].mean():.1f}")
                    k4.metric("Peak Timestamp", f"{peak_meta['time_s']}s")

                    vc1, vc2 = st.columns([1.2, 1])
                    with vc1:
                        st.image(bgr_to_rgb(peak_img), caption=f"Peak Hazard Frame @ t={peak_meta['time_s']}s", use_container_width=True)
                    with vc2:
                        st.markdown("#### Risk & Optical Flow Timeline")
                        st.line_chart(df_t[["Composite Risk", "Optical Flow"]])
                        st.info(peak_meta["fusion"]["recommended_action"])
                else:
                    st.warning("No readable frames found in the uploaded video.")
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

# ---------- TAB 3: OCEAN RISK ----------
with tab_ocean:
    st.caption(ocean_payload.get("warning") or f"Source: {ocean_payload['source']} ({active_beach['lat']:.3f}, {active_beach['lon']:.3f})")
    r = ocean_payload["risk"]
    raw = ocean_payload["raw_current"]

    ok1, ok2, ok3, ok4, ok5, ok6 = st.columns(6)
    ok1.metric("Ocean Risk", f"{r['score']:.0f}/100", r["level"])
    ok2.metric("Wave Height", f"{raw.get('wave_height_m') or 0:.2f} m")
    ok3.metric("Wave Period", f"{raw.get('wave_period_s') or 0:.1f} s")
    ok4.metric("Swell Height", f"{raw.get('swell_wave_height_m') or 0:.2f} m")
    ok5.metric("Wind Speed", f"{raw.get('wind_speed_ms') or 0:.1f} m/s")
    ok6.metric("Energy Flux", f"{r['features']['wave_energy_flux']:.1f}")
    st.info(r["advisory"])

    oc1, oc2 = st.columns([1.3, 1])
    with oc1:
        st.markdown("#### 24-Hour Rip Risk Forecast")
        df_fc = pd.DataFrame(ocean_payload["forecast_24h"])
        df_fc["hour"] = df_fc["time"].apply(lambda t: t.split("T")[1] if "T" in str(t) else str(t))
        st.line_chart(df_fc.set_index("hour")[["risk_score"]])
    with oc2:
        st.markdown("#### Explainable Factor Contributions")
        df_c = pd.DataFrame(
            [{"Factor": k, "Points": v} for k, v in r["contributions"].items()]
        ).set_index("Factor")
        st.bar_chart(df_c)

    st.divider()
    st.markdown("#### What-If Surf Simulator")
    s1, s2, s3, s4 = st.columns(4)
    sim_wh = s1.slider("Wave Height (m)", 0.2, 4.5, 1.8, 0.1)
    sim_wp = s2.slider("Wave Period (s)", 4.0, 20.0, 11.0, 0.5)
    sim_ws = s3.slider("Wind Speed (m/s)", 0.0, 20.0, 6.5, 0.5)
    sim_tide = s4.slider("Tide Stage (0=Low, 1=High)", 0.0, 1.0, 0.25, 0.05)
    sim_res = ocean_engine.score_conditions(
        wave_height_m=sim_wh,
        wave_period_s=sim_wp,
        wind_speed_ms=sim_ws,
        shore_normal_deg=active_beach["shore_normal_deg"],
        tide_stage=sim_tide,
    )
    st.markdown(
        f"Simulated Risk: **{sim_res['score']:.1f}/100** {level_badge(sim_res['level'])} — {sim_res['advisory']}",
        unsafe_allow_html=True,
    )

# ---------- TAB 4: ALERTS & STATUS (NO raw JSON / code blocks!) ----------
with tab_alerts:
    a_left, a_right = st.columns([1.6, 1])
    with a_left:
        st.markdown("#### Lifeguard Alert Log")
        alerts = alert_manager.list_alerts(limit=100)
        if alerts:
            rows = []
            for a in alerts:
                rows.append({
                    "ID": a["id"],
                    "Time": datetime.fromtimestamp(a["created_at"]).strftime("%Y-%m-%d %H:%M:%S"),
                    "Level": a["level"],
                    "Risk": a["composite_risk"],
                    "Beach": a["beach"],
                    "Source": a["source"],
                    "Message": a["message"],
                    "Status": "Acknowledged" if a["acknowledged"] else "Active",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            bc1, bc2 = st.columns(2)
            bc1.download_button(
                "Export Alerts CSV",
                data=alert_manager.export_csv(),
                file_name="ripguard_alerts.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if bc2.button("Clear All Alerts", use_container_width=True):
                alert_manager.clear_all()
                st.rerun()
        else:
            st.info("No alerts logged yet. Upload a high-risk image/video or click **Trigger SOS** at the top of the dashboard.")

    with a_right:
        st.markdown("#### Engine & Model Status")
        rip_status = "Loaded (YOLO-Seg)" if vision_engine.model_info.get("rip_model_found") else "Not uploaded yet (using Physics-CV)"
        ultra_status = "Installed" if vision_engine.model_info.get("ultralytics_installed") else "Not installed (optional)"
        ocean_metrics = ocean_engine.model_meta.get("metrics", {})
        best_r2 = None
        if isinstance(ocean_metrics, dict) and ocean_engine.model_meta.get("type") in ocean_metrics:
            best_r2 = ocean_metrics[ocean_engine.model_meta["type"]].get("R2")

        st.markdown(
            f"""
            <div class="rg-status-card">
              <div class="rg-kv"><span>Vision Engine</span><strong>{mode_label}</strong></div>
              <div class="rg-kv"><span>YOLO Model Weights</span><strong>{rip_status}</strong></div>
              <div class="rg-kv"><span>Ultralytics Package</span><strong>{ultra_status}</strong></div>
              <div class="rg-kv"><span>Ocean Risk Model</span><strong>{ocean_model_name}</strong></div>
              {f'<div class="rg-kv"><span>Ocean Model R² Score</span><strong>{best_r2:.4f}</strong></div>' if best_r2 is not None else ''}
              <div class="rg-kv"><span>Active Beach</span><strong>{active_beach['name']}</strong></div>
              <div class="rg-kv"><span>Region</span><strong>{active_beach.get('region', 'Custom')}</strong></div>
              <div class="rg-kv"><span>Coordinates</span><strong>{active_beach['lat']:.4f}, {active_beach['lon']:.4f}</strong></div>
              <div class="rg-kv"><span>Shore Facing Angle</span><strong>{active_beach['shore_normal_deg']:.0f}°</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔄 Reload Models & Refresh Forecast", use_container_width=True):
            vision_engine.reload_models()
            ocean_engine.reload_model()
            cached_ocean_forecast.clear()
            st.success("Models and forecast refreshed!")
            st.rerun()
