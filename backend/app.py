"""Starlette ASGI backend & WebSocket streaming server for RipGuard AI."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import requests
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from .alerts import AlertManager
from .config import (
    AppSettings,
    OCEAN_MODEL_PATH,
    PERSON_MODEL_PATH,
    PRESET_BEACHES,
    RIP_MODEL_PATH,
    STATIC_DIR,
    UPLOADS_DIR,
    add_custom_beach,
    delete_custom_beach,
    get_all_beaches,
    infer_shore_normal_deg,
    load_settings,
    save_settings,
)
from .cv_engine import RipVisionEngine, encode_jpeg_base64
from .fusion import fuse_risks
from .ocean_engine import OceanRiskEngine

settings: AppSettings = load_settings()
vision_engine = RipVisionEngine(temporal_window=settings.temporal_window_frames)
ocean_engine = OceanRiskEngine()
alert_manager = AlertManager()


def _get_active_beach(beach_id: str | None = None) -> Dict:
    target = beach_id or settings.active_beach_id
    all_beaches = get_all_beaches()
    return next((b for b in all_beaches if b["id"] == target), all_beaches[0])


def _decode_upload_image(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _decode_data_url_image(data_url: str) -> np.ndarray | None:
    if "," in data_url:
        _, b64 = data_url.split(",", 1)
    else:
        b64 = data_url
    try:
        raw = base64.b64decode(b64)
        return _decode_upload_image(raw)
    except Exception:
        return None


def _current_ocean_score(beach_id: str | None = None) -> Dict:
    b = _get_active_beach(beach_id)
    return ocean_engine.fetch_live_forecast(
        lat=b["lat"],
        lon=b["lon"],
        shore_normal_deg=b["shore_normal_deg"],
        beach_name=b["name"],
    )


async def homepage(request: Request) -> Response:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("RipGuard AI UI missing. Ensure static/index.html exists.", status_code=500)
    return FileResponse(index_file)


async def api_status(request: Request) -> JSONResponse:
    active_beach = _get_active_beach()
    return JSONResponse({
        "status": "ok",
        "app": "RipGuard AI",
        "version": "1.0.0",
        "vision": vision_engine.model_info,
        "ocean_model": ocean_engine.model_meta,
        "active_beach": active_beach,
        "models_dir": str(RIP_MODEL_PATH.parent),
        "weights_expected": {
            "rip_seg": str(RIP_MODEL_PATH),
            "person_det": str(PERSON_MODEL_PATH),
            "ocean_model": str(OCEAN_MODEL_PATH),
        },
        "settings": settings.to_dict(),
    })


async def api_reload_models(request: Request) -> JSONResponse:
    vision_engine.reload_models()
    ocean_engine.reload_model()
    return JSONResponse({
        "ok": True,
        "vision": vision_engine.model_info,
        "ocean_model": ocean_engine.model_meta,
    })


async def api_beaches(request: Request) -> JSONResponse:
    return JSONResponse({"beaches": get_all_beaches(), "active_beach_id": settings.active_beach_id})


async def api_beaches_search(request: Request) -> JSONResponse:
    q = (request.query_params.get("q") or "").strip()
    if len(q) < 2:
        return JSONResponse({"results": []})
    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": 8, "language": "en", "format": "json"},
            timeout=7,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("results") or []:
            lat = float(item["latitude"])
            lon = float(item["longitude"])
            parts = [item.get("name"), item.get("admin1"), item.get("country")]
            label = ", ".join(p for p in parts if p)
            results.append({
                "name": label,
                "short_name": item.get("name"),
                "admin1": item.get("admin1") or "",
                "country": item.get("country") or "",
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "suggested_shore_deg": infer_shore_normal_deg(lat, lon),
            })
        return JSONResponse({"results": results})
    except Exception as exc:
        return JSONResponse({"results": [], "error": f"Search unavailable ({exc})"}, status_code=502)


async def api_add_custom_beach(request: Request) -> JSONResponse:
    global settings
    try:
        body = await request.json()
        name = str(body.get("name") or "").strip()
        if not name:
            return JSONResponse({"error": "Beach name is required."}, status_code=400)
        lat = float(body["lat"])
        lon = float(body["lon"])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return JSONResponse({"error": "Latitude must be -90..90 and Longitude -180..180."}, status_code=400)
        raw_shore = body.get("shore_normal_deg")
        shore_deg = float(raw_shore) if raw_shore not in (None, "") else None
        beach = add_custom_beach(name=name, lat=lat, lon=lon, shore_normal_deg=shore_deg)
        if body.get("set_active", True):
            current = settings.to_dict()
            current["active_beach_id"] = beach["id"]
            settings = save_settings(AppSettings(**current))
        return JSONResponse({
            "ok": True,
            "beach": beach,
            "beaches": get_all_beaches(),
            "active_beach_id": settings.active_beach_id,
        })
    except (KeyError, ValueError, TypeError) as exc:
        return JSONResponse({"error": f"Invalid beach input: {exc}"}, status_code=400)


async def api_delete_custom_beach(request: Request) -> JSONResponse:
    global settings
    beach_id = request.path_params["beach_id"]
    deleted = delete_custom_beach(beach_id)
    if not deleted:
        return JSONResponse({"error": "Custom beach not found."}, status_code=404)
    if settings.active_beach_id == beach_id:
        current = settings.to_dict()
        current["active_beach_id"] = PRESET_BEACHES[0]["id"]
        settings = save_settings(AppSettings(**current))
    return JSONResponse({
        "ok": True,
        "beaches": get_all_beaches(),
        "active_beach_id": settings.active_beach_id,
    })


async def api_ocean(request: Request) -> JSONResponse:
    beach_id = request.query_params.get("beach_id")
    lat_s = request.query_params.get("lat")
    lon_s = request.query_params.get("lon")
    if lat_s and lon_s:
        try:
            lat = float(lat_s)
            lon = float(lon_s)
            shore_deg = request.query_params.get("shore_normal_deg")
            payload = ocean_engine.fetch_live_forecast(
                lat=lat,
                lon=lon,
                shore_normal_deg=float(shore_deg) if shore_deg else None,
            )
            return JSONResponse(payload)
        except ValueError:
            return JSONResponse({"error": "Invalid lat/lon coordinates."}, status_code=400)

    beach = _get_active_beach(beach_id)
    payload = ocean_engine.fetch_live_forecast(
        lat=beach["lat"],
        lon=beach["lon"],
        shore_normal_deg=beach["shore_normal_deg"],
        beach_name=beach["name"],
    )
    return JSONResponse(payload)


async def api_ocean_simulate(request: Request) -> JSONResponse:
    body = await request.json()
    res = ocean_engine.score_conditions(
        wave_height_m=float(body.get("wave_height_m", 1.5)),
        wave_period_s=float(body.get("wave_period_s", 10.0)),
        wave_direction_deg=float(body.get("wave_direction_deg", 250.0)),
        swell_wave_height_m=float(body["swell_wave_height_m"]) if body.get("swell_wave_height_m") is not None else None,
        swell_wave_period_s=float(body["swell_wave_period_s"]) if body.get("swell_wave_period_s") is not None else None,
        wind_speed_ms=float(body.get("wind_speed_ms", 5.0)),
        wind_direction_deg=float(body.get("wind_direction_deg", 250.0)),
        shore_normal_deg=float(body.get("shore_normal_deg", 250.0)),
        tide_stage=float(body.get("tide_stage", 0.3)),
    )
    return JSONResponse({"source": "manual-simulation", "risk": res})


async def api_analyze_image(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "Missing image file field 'file'."}, status_code=400)

    raw_bytes = await upload.read()
    bgr = _decode_upload_image(raw_bytes)
    if bgr is None:
        return JSONResponse({"error": "Unsupported or corrupted image file."}, status_code=400)

    show_masks = str(form.get("show_masks", "true")).lower() == "true"
    show_heatmap = str(form.get("show_heatmap", "true")).lower() == "true"
    show_boxes = str(form.get("show_boxes", "true")).lower() == "true"
    beach_id = form.get("beach_id") or settings.active_beach_id

    ocean_override = form.get("ocean_score")
    if ocean_override not in (None, ""):
        ocean_score = float(ocean_override)
        ocean_info = {"score": ocean_score, "source": "override"}
    else:
        ocean_data = _current_ocean_score(str(beach_id))
        ocean_score = float(ocean_data["risk"]["score"])
        ocean_info = {
            "score": ocean_score,
            "level": ocean_data["risk"]["level"],
            "source": ocean_data["source"],
            "beach_name": ocean_data["beach_name"],
        }

    det = vision_engine.analyze_frame(
        bgr,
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

    # Render combined overlay + individual layer views for interactive switching
    annotated = vision_engine.render_overlay(
        bgr, det,
        show_masks=show_masks,
        show_heatmap=show_heatmap,
        show_boxes=show_boxes,
        show_flow=False,
        alert_level=fusion["alert_level"],
    )
    mask_only = vision_engine.render_overlay(
        bgr, det, show_masks=True, show_heatmap=False, show_boxes=True, show_flow=False, alert_level=fusion["alert_level"]
    )
    heatmap_only = vision_engine.render_overlay(
        bgr, det, show_masks=False, show_heatmap=True, show_boxes=False, show_flow=False, alert_level=fusion["alert_level"]
    )

    created_alert = None
    if fusion["alert_level"] in ("HIGH", "CRITICAL"):
        beach = _get_active_beach(str(beach_id))
        created_alert = alert_manager.record_alert(
            level=fusion["alert_level"],
            source="image_analysis",
            beach=beach["name"],
            composite_risk=fusion["composite_risk"],
            visual_score=det.visual_score,
            ocean_score=ocean_score,
            swimmers_in_rip=det.swimmers_in_rip,
            message=fusion["recommended_action"],
            settings=settings,
            force=det.swimmers_in_rip > 0,
        )

    return JSONResponse({
        "original_image": encode_jpeg_base64(bgr),
        "annotated_image": encode_jpeg_base64(annotated),
        "mask_image": encode_jpeg_base64(mask_only),
        "heatmap_image": encode_jpeg_base64(heatmap_only),
        "detection": {
            "mode": det.mode,
            "inference_ms": det.inference_ms,
            "rip_count": len(det.rip_boxes),
            "rip_boxes": det.rip_boxes,
            "swimmer_count": len(det.swimmer_boxes),
            "swimmers_in_rip": det.swimmers_in_rip,
            "swimmers_near_rip": det.swimmers_near_rip,
            "swimmer_boxes": det.swimmer_boxes,
            "mask_coverage_pct": det.mask_coverage_pct,
            "visual_score": det.visual_score,
        },
        "ocean": ocean_info,
        "fusion": fusion,
        "alert_created": created_alert,
    })


async def api_analyze_video(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "Missing video file field 'file'."}, status_code=400)

    suffix = Path(getattr(upload, "filename", "video.mp4")).suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=UPLOADS_DIR) as tmp:
            tmp_path = tmp.name
            tmp.write(await upload.read())

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return JSONResponse({"error": "Unable to decode video file."}, status_code=400)

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_every = max(1, int(fps // 2))  # ~2 analyzed frames per second
        max_samples = 45

        beach_id = form.get("beach_id") or settings.active_beach_id
        ocean_data = _current_ocean_score(str(beach_id))
        ocean_score = float(ocean_data["risk"]["score"])

        vision_engine.reset_temporal(settings.temporal_window_frames)
        timeline: List[Dict] = []
        peak_score = -1.0
        peak_payload: Dict | None = None
        processed_idx = 0
        frame_idx = 0

        while processed_idx < max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every != 0:
                frame_idx += 1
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
                visual_score=det.smoothed_visual_score,
                ocean_score=ocean_score,
                swimmers_in_rip=det.swimmers_in_rip,
                swimmers_near_rip=det.swimmers_near_rip,
                settings=settings,
                extra_notes=det.notes,
            )
            t_sec = round(frame_idx / max(1.0, fps), 2)
            entry = {
                "frame": frame_idx,
                "time_s": t_sec,
                "visual_score": det.visual_score,
                "smoothed_visual_score": det.smoothed_visual_score,
                "flow_strength": det.flow_strength,
                "composite_risk": fusion["composite_risk"],
                "alert_level": fusion["alert_level"],
                "rip_count": len(det.rip_boxes),
                "swimmers_in_rip": det.swimmers_in_rip,
            }
            timeline.append(entry)

            if fusion["composite_risk"] > peak_score:
                peak_score = fusion["composite_risk"]
                peak_img = vision_engine.render_overlay(
                    frame, det,
                    show_masks=True,
                    show_heatmap=True,
                    show_boxes=True,
                    show_flow=True,
                    alert_level=fusion["alert_level"],
                )
                peak_payload = {
                    "time_s": t_sec,
                    "frame": frame_idx,
                    "annotated_image": encode_jpeg_base64(peak_img),
                    "fusion": fusion,
                    "detection": {
                        "rip_count": len(det.rip_boxes),
                        "swimmer_count": len(det.swimmer_boxes),
                        "swimmers_in_rip": det.swimmers_in_rip,
                        "flow_strength": det.flow_strength,
                        "mask_coverage_pct": det.mask_coverage_pct,
                        "mode": det.mode,
                    },
                }

            processed_idx += 1
            frame_idx += 1

        cap.release()
        if not timeline:
            return JSONResponse({"error": "No readable frames found in video."}, status_code=400)

        max_level = "SAFE"
        rank = {"SAFE": 0, "CAUTION": 1, "HIGH": 2, "CRITICAL": 3}
        for t in timeline:
            if rank[t["alert_level"]] > rank[max_level]:
                max_level = t["alert_level"]

        avg_risk = round(sum(t["composite_risk"] for t in timeline) / len(timeline), 1)
        avg_flow = round(sum(t["flow_strength"] for t in timeline) / len(timeline), 1)

        if max_level in ("HIGH", "CRITICAL") and peak_payload:
            beach = _get_active_beach(str(beach_id))
            alert_manager.record_alert(
                level=max_level,
                source="video_analysis",
                beach=beach["name"],
                composite_risk=peak_score,
                visual_score=peak_payload["fusion"]["components"]["visual_score"],
                ocean_score=ocean_score,
                swimmers_in_rip=peak_payload["detection"]["swimmers_in_rip"],
                message=f"Video peak hazard at t={peak_payload['time_s']}s: {peak_payload['fusion']['recommended_action']}",
                settings=settings,
            )

        return JSONResponse({
            "video_meta": {
                "fps": round(fps, 1),
                "total_frames": total_frames,
                "sampled_frames": len(timeline),
                "duration_s": round(total_frames / max(1.0, fps), 1) if total_frames else timeline[-1]["time_s"],
            },
            "summary": {
                "avg_composite_risk": avg_risk,
                "peak_composite_risk": round(peak_score, 1),
                "peak_alert_level": max_level,
                "avg_flow_strength": avg_flow,
                "ocean_score": ocean_score,
            },
            "peak_frame": peak_payload,
            "timeline": timeline,
        })
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


async def api_sample_image(request: Request) -> JSONResponse:
    """Generate a synthetic coastal rip-current scene for instant zero-upload testing."""
    from .demo_assets import generate_synthetic_rip_scene

    bgr = generate_synthetic_rip_scene()
    return JSONResponse({
        "image": encode_jpeg_base64(bgr, quality=90),
        "description": "Synthetic aerial beach scene with two breaking whitewater bars flanking a darker central rip-current channel.",
    })


async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    vision_engine.reset_temporal(settings.temporal_window_frames)
    cached_ocean_ts = 0.0
    cached_ocean_score = 45.0

    try:
        while True:
            raw_msg = await websocket.receive_text()
            msg = json.loads(raw_msg)
            frame_data = msg.get("frame")
            if not frame_data:
                continue

            bgr = _decode_data_url_image(frame_data)
            if bgr is None:
                continue

            opts = msg.get("options", {})
            show_masks = bool(opts.get("show_masks", True))
            show_heatmap = bool(opts.get("show_heatmap", True))
            show_boxes = bool(opts.get("show_boxes", True))
            show_flow = bool(opts.get("show_flow", True))
            beach_id = opts.get("beach_id") or settings.active_beach_id

            now = time.time()
            if now - cached_ocean_ts > 60:
                ocean_data = _current_ocean_score(beach_id)
                cached_ocean_score = float(ocean_data["risk"]["score"])
                cached_ocean_ts = now

            det = vision_engine.analyze_frame(
                bgr,
                conf_threshold=settings.rip_conf_threshold,
                person_conf_threshold=settings.person_conf_threshold,
                swimmer_proximity_px=settings.swimmer_proximity_px,
                use_flow=show_flow,
                update_temporal=True,
            )
            fusion = fuse_risks(
                visual_score=det.smoothed_visual_score,
                ocean_score=cached_ocean_score,
                swimmers_in_rip=det.swimmers_in_rip,
                swimmers_near_rip=det.swimmers_near_rip,
                settings=settings,
                extra_notes=det.notes,
            )

            annotated = vision_engine.render_overlay(
                bgr, det,
                show_masks=show_masks,
                show_heatmap=show_heatmap,
                show_boxes=show_boxes,
                show_flow=show_flow,
                alert_level=fusion["alert_level"],
            )

            created_alert = None
            if fusion["alert_level"] in ("HIGH", "CRITICAL"):
                beach = _get_active_beach(beach_id)
                created_alert = alert_manager.record_alert(
                    level=fusion["alert_level"],
                    source="live_stream",
                    beach=beach["name"],
                    composite_risk=fusion["composite_risk"],
                    visual_score=det.smoothed_visual_score,
                    ocean_score=cached_ocean_score,
                    swimmers_in_rip=det.swimmers_in_rip,
                    message=fusion["recommended_action"],
                    settings=settings,
                    force=False,
                )

            await websocket.send_json({
                "annotated_frame": encode_jpeg_base64(annotated, quality=72),
                "mode": det.mode,
                "inference_ms": det.inference_ms,
                "rip_count": len(det.rip_boxes),
                "swimmer_count": len(det.swimmer_boxes),
                "swimmers_in_rip": det.swimmers_in_rip,
                "swimmers_near_rip": det.swimmers_near_rip,
                "flow_strength": det.flow_strength,
                "mask_coverage_pct": det.mask_coverage_pct,
                "fusion": fusion,
                "alert_created": created_alert,
            })
    except WebSocketDisconnect:
        return
    except Exception:
        return


async def api_list_alerts(request: Request) -> JSONResponse:
    return JSONResponse({"alerts": alert_manager.list_alerts(limit=150)})


async def api_sos_alert(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    beach = _get_active_beach(body.get("beach_id"))
    note = str(body.get("message") or "Manual SOS triggered by beach operator / mobile user. Immediate lifeguard response requested.")
    alert = alert_manager.record_alert(
        level="CRITICAL",
        source="manual_sos",
        beach=beach["name"],
        composite_risk=100.0,
        visual_score=float(body.get("visual_score", 0.0)),
        ocean_score=float(body.get("ocean_score", 0.0)),
        swimmers_in_rip=int(body.get("swimmers_in_rip", 1)),
        message=note,
        settings=settings,
        force=True,
    )
    return JSONResponse({"ok": True, "alert": alert})


async def api_ack_alert(request: Request) -> JSONResponse:
    alert_id = int(request.path_params["alert_id"])
    ok = alert_manager.acknowledge(alert_id)
    return JSONResponse({"ok": ok}, status_code=200 if ok else 404)


async def api_clear_alerts(request: Request) -> JSONResponse:
    alert_manager.clear_all()
    return JSONResponse({"ok": True})


async def api_export_alerts(request: Request) -> Response:
    csv_text = alert_manager.export_csv()
    return PlainTextResponse(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="ripguard_alerts.csv"'},
    )


async def api_get_settings(request: Request) -> JSONResponse:
    return JSONResponse({"settings": settings.to_dict()})


async def api_update_settings(request: Request) -> JSONResponse:
    global settings
    body = await request.json()
    current = settings.to_dict()
    for k, v in body.items():
        if k not in current:
            continue
        expected_type = type(current[k])
        if expected_type is bool:
            current[k] = bool(v)
        elif expected_type is int:
            current[k] = int(v)
        elif expected_type is float:
            current[k] = float(v)
        else:
            current[k] = str(v)
    settings = save_settings(AppSettings(**current))
    vision_engine.reset_temporal(settings.temporal_window_frames)
    return JSONResponse({"ok": True, "settings": settings.to_dict()})


routes = [
    Route("/", homepage),
    Route("/api/status", api_status),
    Route("/api/models/reload", api_reload_models, methods=["POST"]),
    Route("/api/beaches", api_beaches, methods=["GET"]),
    Route("/api/beaches/search", api_beaches_search, methods=["GET"]),
    Route("/api/beaches/custom", api_add_custom_beach, methods=["POST"]),
    Route("/api/beaches/custom/{beach_id}", api_delete_custom_beach, methods=["DELETE"]),
    Route("/api/ocean", api_ocean),
    Route("/api/ocean/simulate", api_ocean_simulate, methods=["POST"]),
    Route("/api/analyze/image", api_analyze_image, methods=["POST"]),
    Route("/api/analyze/video", api_analyze_video, methods=["POST"]),
    Route("/api/sample-image", api_sample_image),
    WebSocketRoute("/ws/live", ws_live),
    Route("/api/alerts", api_list_alerts, methods=["GET"]),
    Route("/api/alerts", api_clear_alerts, methods=["DELETE"]),
    Route("/api/alerts/sos", api_sos_alert, methods=["POST"]),
    Route("/api/alerts/export", api_export_alerts, methods=["GET"]),
    Route("/api/alerts/{alert_id:int}/ack", api_ack_alert, methods=["POST"]),
    Route("/api/settings", api_get_settings, methods=["GET"]),
    Route("/api/settings", api_update_settings, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
