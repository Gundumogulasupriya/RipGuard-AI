"""Dual-mode Computer Vision engine for RipGuard AI.

Modes:
1. YOLO Instance Segmentation mode (active automatically when ``ultralytics``
   is installed and ``models/rip_seg.pt`` is present). Also loads a lightweight
   person detector (``models/yolov8n.pt``) for swimmer-in-rip hazard checks.
2. Physics-Informed Coastal CV mode (zero-download out-of-the-box fallback):
   Detects candidate rip channels by finding calm/darker gaps between breaking
   whitewater foam lines, sediment plume color anomalies, and texture smoothness,
   enhanced with Farneback dense optical flow on video/webcam streams.
"""

from __future__ import annotations

import base64
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PERSON_MODEL_PATH, RIP_MODEL_PATH

try:
    from ultralytics import YOLO  # type: ignore
    ULTRALYTICS_AVAILABLE = True
except Exception:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False


@dataclass
class DetectionResult:
    rip_masks: List[np.ndarray] = field(default_factory=list)   # binary uint8 (H, W)
    rip_boxes: List[Dict] = field(default_factory=list)         # x1,y1,x2,y2,conf,label,area_pct
    swimmer_boxes: List[Dict] = field(default_factory=list)     # x1,y1,x2,y2,conf,in_rip,near_rip,dist_px
    heatmap: Optional[np.ndarray] = None                        # float32 (H, W) 0..1
    flow_vectors: List[Dict] = field(default_factory=list)      # sampled quiver arrows
    flow_strength: float = 0.0
    visual_score: float = 0.0                                   # 0..100 raw frame score
    smoothed_visual_score: float = 0.0                          # 0..100 temporally smoothed
    mask_coverage_pct: float = 0.0
    swimmers_in_rip: int = 0
    swimmers_near_rip: int = 0
    mode: str = "physics_cv"
    inference_ms: float = 0.0
    notes: List[str] = field(default_factory=list)


def encode_jpeg_base64(bgr_img: np.ndarray, quality: int = 84) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _min_distance_to_mask(box: Tuple[int, int, int, int], union_mask: np.ndarray) -> Tuple[bool, float]:
    """Compute whether a swimmer box overlaps the rip mask and min pixel distance."""
    h, w = union_mask.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False, 9999.0

    roi = union_mask[y1:y2, x1:x2]
    overlap_ratio = float(np.count_nonzero(roi)) / float(max(1, roi.size))
    if overlap_ratio >= 0.08:
        return True, 0.0

    # Distance from swimmer center / feet to nearest rip pixel
    dist_map = cv2.distanceTransform((1 - (union_mask > 0).astype(np.uint8)), cv2.DIST_L2, 3)
    cx = min(w - 1, max(0, (x1 + x2) // 2))
    cy = min(h - 1, max(0, int(y1 + (y2 - y1) * 0.72)))
    d_body = float(dist_map[cy, cx])
    d_min = float(dist_map[y1:y2, x1:x2].min())
    return False, min(d_body, d_min)


class RipVisionEngine:
    """Thread-friendly CV inference engine supporting YOLO-Seg + Physics-CV fallback."""

    def __init__(self, temporal_window: int = 5) -> None:
        self.rip_model = None
        self.person_model = None
        self.mode = "physics_cv"
        self.model_info: Dict = {
            "mode": "physics_cv",
            "ultralytics_installed": ULTRALYTICS_AVAILABLE,
            "rip_model_found": RIP_MODEL_PATH.exists(),
            "person_model_found": PERSON_MODEL_PATH.exists(),
            "label": "Physics-Informed CV Analyzer (Drop models/rip_seg.pt for YOLO-Seg)",
        }
        self._prev_gray: Optional[np.ndarray] = None
        self._score_history: Deque[float] = deque(maxlen=max(1, temporal_window))
        self.reload_models()

    def reset_temporal(self, window: Optional[int] = None) -> None:
        maxlen = max(1, window) if window else (self._score_history.maxlen or 5)
        self._prev_gray = None
        self._score_history = deque(maxlen=maxlen)

    def reload_models(self) -> None:
        self.rip_model = None
        self.person_model = None
        self.mode = "physics_cv"

        if ULTRALYTICS_AVAILABLE and RIP_MODEL_PATH.exists():
            try:
                self.rip_model = YOLO(str(RIP_MODEL_PATH))
                self.mode = "yolo_seg"
            except Exception as exc:
                self.model_info["rip_load_error"] = str(exc)

        if ULTRALYTICS_AVAILABLE and PERSON_MODEL_PATH.exists():
            try:
                self.person_model = YOLO(str(PERSON_MODEL_PATH))
            except Exception as exc:
                self.model_info["person_load_error"] = str(exc)

        if self.mode == "yolo_seg":
            label = f"YOLO Instance Segmentation ({RIP_MODEL_PATH.name})"
            if self.person_model is not None:
                label += " + Swimmer Detector"
        else:
            label = "Physics-Informed CV Analyzer (YOLO-Seg ready once rip_seg.pt is added)"

        self.model_info = {
            "mode": self.mode,
            "ultralytics_installed": ULTRALYTICS_AVAILABLE,
            "rip_model_found": RIP_MODEL_PATH.exists(),
            "person_model_found": PERSON_MODEL_PATH.exists(),
            "label": label,
        }

    def _compute_optical_flow(self, bgr: np.ndarray, water_mask: Optional[np.ndarray] = None) -> Tuple[List[Dict], float, np.ndarray]:
        """Compute Farneback dense optical flow to detect coherent seaward drift."""
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        scale = 0.5 if max(h, w) > 540 else 1.0
        small = cv2.resize(gray, (max(64, int(w * scale)), max(48, int(h * scale)))) if scale < 1.0 else gray

        flow_map = np.zeros((h, w), dtype=np.float32)
        vectors: List[Dict] = []

        if self._prev_gray is None or self._prev_gray.shape != small.shape:
            self._prev_gray = small
            return vectors, 0.0, flow_map

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, small, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        self._prev_gray = small

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        # Suppress global camera jitter using median subtraction
        med_mag = float(np.median(mag))
        rel_mag = np.clip(mag - med_mag * 0.85, 0.0, None)
        rel_mag_full = cv2.resize(rel_mag, (w, h)) if scale < 1.0 else rel_mag
        norm_mag = np.clip(rel_mag_full / 4.5, 0.0, 1.0)

        if water_mask is not None:
            norm_mag = norm_mag * (water_mask > 0).astype(np.float32)

        flow_map = cv2.GaussianBlur(norm_mag, (15, 15), 0)
        flow_strength = float(np.percentile(flow_map, 95)) * 100.0 if flow_map.size else 0.0

        # Sample sparse quiver arrows for UI visualization
        sh, sw = small.shape[:2]
        step = max(16, min(sh, sw) // 10)
        for sy in range(step // 2, sh, step):
            for sx in range(step // 2, sw, step):
                m = float(rel_mag[sy, sx])
                if m < 0.8:
                    continue
                fx, fy = float(flow[sy, sx, 0]), float(flow[sy, sx, 1])
                x1, y1 = int(sx / scale), int(sy / scale)
                x2 = int(np.clip(x1 + fx * 3.2 / scale, 0, w - 1))
                y2 = int(np.clip(y1 + fy * 3.2 / scale, 0, h - 1))
                vectors.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "mag": round(m, 2)})

        return vectors, round(min(100.0, flow_strength), 1), flow_map

    def _detect_physics_cv(
        self,
        bgr: np.ndarray,
        conf_threshold: float,
        use_flow: bool,
    ) -> DetectionResult:
        """Physics-informed rip channel candidate detector.

        Exploits three classic coastal visual signatures of rip currents:
        1. Calm/darker narrow channel gaps bounded laterally by breaking whitewater foam.
        2. Turbid sediment plumes pushed seaward (brown/greenish-cyan hue anomaly).
        3. Reduced local high-frequency wave-foam texture inside the rip neck.
        """
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        b, g, r = cv2.split(bgr.astype(np.float32) / 255.0)

        # Estimate water mask (exclude sky/top horizon and bright dry sand)
        y_coords = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        # Water hues typically span 75..135 (cyan/blue/teal) or moderate-low brightness coastal surf
        hue = hsv[..., 0].astype(np.float32)
        sat = hsv[..., 1].astype(np.float32) / 255.0
        val = hsv[..., 2].astype(np.float32) / 255.0

        blue_green_dominance = np.clip((b * 0.55 + g * 0.45) - r * 0.72 + 0.2, 0.0, 1.0)
        foam_mask = ((val > 0.72) & (sat < 0.24)).astype(np.float32)
        foam_blur = cv2.GaussianBlur(foam_mask, (0, 0), sigmaX=max(3.0, w * 0.012))

        # Suppress top sky strip heuristically if it looks smooth & very bright blue
        horizon_prior = np.clip((y_coords - 0.16) / 0.18, 0.0, 1.0)
        # Mildly suppress bottom foreground dry beach edge if sandy
        sandy = ((hue > 12) & (hue < 34) & (sat > 0.18) & (val > 0.45)).astype(np.float32)
        water_prob = np.clip((blue_green_dominance * 0.7 + foam_blur * 0.55) * (1.0 - sandy * 0.85), 0.0, 1.0)
        water_prob = water_prob * (0.25 + 0.75 * horizon_prior)
        water_mask = (water_prob > 0.24).astype(np.uint8)

        # 1. Bilateral flanking-foam gap score (vectorized O(HW) via row prefix sums):
        #    A true rip channel sits INSIDE a gap with breaking whitewater on BOTH left & right.
        foam_band = cv2.GaussianBlur(foam_mask, (9, 25), 0)
        foam_row = cv2.GaussianBlur(foam_mask, (1, max(35, int(h * 0.14) | 1)), 0)
        win = max(60, int(w * 0.22))
        csum = np.pad(foam_row, ((0, 0), (1, 0)), mode="constant").cumsum(axis=1)
        x_idx = np.arange(w)
        x_l0 = np.clip(x_idx - win, 0, w)
        x_l1 = np.clip(x_idx - max(8, int(w * 0.02)), 0, w)
        x_r0 = np.clip(x_idx + max(8, int(w * 0.02)), 0, w)
        x_r1 = np.clip(x_idx + win, 0, w)
        left_foam = (csum[:, x_l1] - csum[:, x_l0]) / np.maximum(1, (x_l1 - x_l0))[None, :]
        right_foam = (csum[:, x_r1] - csum[:, x_r0]) / np.maximum(1, (x_r1 - x_r0))[None, :]
        bilateral_flank = np.sqrt(np.clip(left_foam, 0.0, 1.0) * np.clip(right_foam, 0.0, 1.0))
        non_foam_gate = np.clip(1.0 - foam_band * 2.2, 0.0, 1.0)
        calm_gap = np.clip(bilateral_flank * 5.2, 0.0, 1.0) * non_foam_gate

        # 2. Darker channel relative to local neighborhood (deeper rip trough)
        wide_k = max(31, (int(w * 0.22) | 1))
        local_mean = cv2.GaussianBlur(gray, (wide_k, max(21, int(h * 0.10) | 1)), 0)
        dark_channel = np.clip((local_mean - gray) * 5.0, 0.0, 1.0) * non_foam_gate

        # 3. Texture smoothness inside channel vs turbulent breaking foam
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.GaussianBlur(np.sqrt(grad_x ** 2 + grad_y ** 2), (17, 17), 0)
        edge_norm = edge_mag / (float(np.percentile(edge_mag, 95)) + 1e-4)
        smooth_channel = np.clip(1.0 - edge_norm, 0.0, 1.0) * non_foam_gate

        # 4. Turbid sediment plume indicator (yellowish-green/brown water pushed out)
        plume = np.clip(((g * 0.6 + r * 0.4) - b * 0.75 + 0.12) * (1.0 - sandy), 0.0, 1.0) * water_mask * non_foam_gate

        # Restrict strongly to active surf-zone rows where breaking foam exists
        row_foam_energy = cv2.GaussianBlur(foam_mask.mean(axis=1, keepdims=True), (1, max(31, int(h * 0.16) | 1)), 0)
        surf_zone_prior = np.clip(row_foam_energy / (float(row_foam_energy.max()) * 0.45 + 1e-4), 0.0, 1.0)

        # Combine physics cues into normalized rip-probability heatmap
        heat = (
            calm_gap * 0.56
            + dark_channel * 0.18
            + smooth_channel * 0.12
            + plume * 0.14
        ) * water_mask.astype(np.float32) * (0.25 + 0.75 * surf_zone_prior)

        # Optional optical flow boost for video/live webcam streams
        vectors: List[Dict] = []
        flow_strength = 0.0
        if use_flow:
            vectors, flow_strength, flow_map = self._compute_optical_flow(bgr, water_mask)
            heat = np.clip(heat * 0.80 + flow_map * 0.35, 0.0, 1.0)

        heat = cv2.GaussianBlur(heat, (19, 19), 0)
        peak = float(heat.max()) if heat.size else 0.0
        if peak > 0.01:
            # Gentle contrast scaling while preserving weak-scene restraint
            scale_factor = min(1.85, 0.92 / max(peak, 0.32))
            heat_vis = np.clip(heat * scale_factor, 0.0, 1.0)
        else:
            heat_vis = heat

        # Threshold into candidate rip-current instance masks
        # Map UI conf_threshold (0.1..0.9) into sensible heatmap threshold
        thresh_val = float(np.clip(0.30 + conf_threshold * 0.48, 0.35, 0.78))
        cand_bin = (heat_vis >= thresh_val).astype(np.uint8)
        open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 39))
        cand_bin = cv2.morphologyEx(cand_bin, cv2.MORPH_OPEN, open_k)
        cand_bin = cv2.morphologyEx(cand_bin, cv2.MORPH_CLOSE, close_k)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
        min_area = max(300, int(h * w * 0.008))

        rip_masks: List[np.ndarray] = []
        rip_boxes: List[Dict] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            comp_mask = (labels == idx).astype(np.uint8)
            conf = float(heat_vis[comp_mask > 0].mean())
            # Favor vertically elongated/plume shapes typical of rip channels
            aspect = bh / float(max(1, bw))
            shape_boost = 0.08 if aspect >= 0.65 else -0.04
            conf_adj = float(np.clip(conf + shape_boost, 0.15, 0.92))
            if conf_adj < conf_threshold:
                continue

            rip_masks.append(comp_mask)
            rip_boxes.append({
                "x1": x,
                "y1": y,
                "x2": x + bw,
                "y2": y + bh,
                "conf": round(conf_adj, 3),
                "label": "rip_channel_candidate",
                "area_pct": round(100.0 * area / float(max(1, h * w)), 2),
            })

        # Keep top 4 strongest candidates
        order = np.argsort([b["conf"] for b in rip_boxes])[::-1][:4]
        rip_masks = [rip_masks[i] for i in order]
        rip_boxes = [rip_boxes[i] for i in order]

        coverage = sum(b["area_pct"] for b in rip_boxes)
        max_conf = max((b["conf"] for b in rip_boxes), default=0.0)
        visual_score = min(100.0, max_conf * 68.0 + min(24.0, coverage * 1.4) + min(12.0, flow_strength * 0.18))
        if not rip_boxes:
            visual_score = min(22.0, float(heat_vis.mean()) * 55.0)

        notes = [
            "Using Physics-Informed CV Analyzer (calm foam-gap, depth darkness, sediment plume cues).",
            "Drop your Colab-trained YOLO weights at models/rip_seg.pt to switch to deep instance segmentation.",
        ]
        if use_flow and flow_strength > 18:
            notes.append(f"Optical flow detected active surf/drift motion (index {flow_strength:.0f}/100).")

        return DetectionResult(
            rip_masks=rip_masks,
            rip_boxes=rip_boxes,
            heatmap=heat_vis,
            flow_vectors=vectors,
            flow_strength=flow_strength,
            visual_score=round(visual_score, 1),
            mask_coverage_pct=round(coverage, 2),
            mode="physics_cv",
            notes=notes,
        )

    def _detect_yolo(
        self,
        bgr: np.ndarray,
        conf_threshold: float,
        person_conf_threshold: float,
        use_flow: bool,
    ) -> DetectionResult:
        """Run trained Ultralytics YOLO instance segmentation + optional person detector."""
        h, w = bgr.shape[:2]
        res = self.rip_model.predict(bgr, conf=conf_threshold, verbose=False)[0]

        rip_masks: List[np.ndarray] = []
        rip_boxes: List[Dict] = []
        swimmer_boxes: List[Dict] = []
        heat = np.zeros((h, w), dtype=np.float32)

        names = res.names or {}
        if res.masks is not None and res.boxes is not None:
            raw_masks = res.masks.data.cpu().numpy()
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for m_raw, xyxy, c, cls_id in zip(raw_masks, boxes_xyxy, confs, clss):
                cls_name = str(names.get(cls_id, "rip_current")).lower()
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                if "person" in cls_name or "swimmer" in cls_name:
                    swimmer_boxes.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "conf": round(float(c), 3),
                        "label": cls_name,
                        "in_rip": False, "near_rip": False, "dist_px": 9999.0,
                    })
                    continue

                m_bin = (cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                area_pct = round(100.0 * float(np.count_nonzero(m_bin)) / float(max(1, h * w)), 2)
                rip_masks.append(m_bin)
                rip_boxes.append({
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "conf": round(float(c), 3),
                    "label": cls_name,
                    "area_pct": area_pct,
                })
                heat = np.maximum(heat, m_bin.astype(np.float32) * float(c))

        # Secondary person detector if available and no swimmers came from main model
        if self.person_model is not None and not swimmer_boxes:
            pres = self.person_model.predict(bgr, conf=person_conf_threshold, classes=[0], verbose=False)[0]
            if pres.boxes is not None:
                for xyxy, c in zip(pres.boxes.xyxy.cpu().numpy(), pres.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    swimmer_boxes.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "conf": round(float(c), 3),
                        "label": "swimmer",
                        "in_rip": False, "near_rip": False, "dist_px": 9999.0,
                    })

        vectors: List[Dict] = []
        flow_strength = 0.0
        if use_flow:
            vectors, flow_strength, flow_map = self._compute_optical_flow(bgr)
            heat = np.clip(np.maximum(heat, flow_map * 0.45), 0.0, 1.0)

        heat = cv2.GaussianBlur(heat, (15, 15), 0)
        coverage = sum(b["area_pct"] for b in rip_boxes)
        max_conf = max((b["conf"] for b in rip_boxes), default=0.0)
        visual_score = min(100.0, max_conf * 74.0 + min(26.0, coverage * 1.5) + min(10.0, flow_strength * 0.15))

        return DetectionResult(
            rip_masks=rip_masks,
            rip_boxes=rip_boxes,
            swimmer_boxes=swimmer_boxes,
            heatmap=heat,
            flow_vectors=vectors,
            flow_strength=flow_strength,
            visual_score=round(visual_score, 1),
            mask_coverage_pct=round(coverage, 2),
            mode="yolo_seg",
            notes=[f"YOLO-Seg active ({len(rip_boxes)} rip zone(s), {len(swimmer_boxes)} swimmer(s))."],
        )

    def analyze_frame(
        self,
        bgr: np.ndarray,
        conf_threshold: float = 0.38,
        person_conf_threshold: float = 0.35,
        swimmer_proximity_px: int = 48,
        use_flow: bool = False,
        update_temporal: bool = True,
    ) -> DetectionResult:
        t0 = time.perf_counter()

        # Resize very large frames for snappy local CPU inference while keeping quality crisp
        orig_h, orig_w = bgr.shape[:2]
        max_side = 960
        if max(orig_h, orig_w) > max_side:
            scale = max_side / float(max(orig_h, orig_w))
            work = cv2.resize(bgr, (int(orig_w * scale), int(orig_h * scale)))
        else:
            work = bgr

        if self.mode == "yolo_seg" and self.rip_model is not None:
            result = self._detect_yolo(work, conf_threshold, person_conf_threshold, use_flow)
        else:
            result = self._detect_physics_cv(work, conf_threshold, use_flow)

        # Swimmer-in-rip hazard check (also works if person_model is loaded in physics_cv mode)
        if self.mode != "yolo_seg" and self.person_model is not None:
            pres = self.person_model.predict(work, conf=person_conf_threshold, classes=[0], verbose=False)[0]
            if pres.boxes is not None:
                for xyxy, c in zip(pres.boxes.xyxy.cpu().numpy(), pres.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    result.swimmer_boxes.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "conf": round(float(c), 3),
                        "label": "swimmer",
                        "in_rip": False, "near_rip": False, "dist_px": 9999.0,
                    })

        if result.rip_masks and result.swimmer_boxes:
            union_mask = np.zeros(work.shape[:2], dtype=np.uint8)
            for m in result.rip_masks:
                union_mask = np.maximum(union_mask, m)
            in_cnt, near_cnt = 0, 0
            for sb in result.swimmer_boxes:
                inside, dist_px = _min_distance_to_mask(
                    (sb["x1"], sb["y1"], sb["x2"], sb["y2"]), union_mask
                )
                sb["in_rip"] = inside
                sb["dist_px"] = round(dist_px, 1)
                sb["near_rip"] = (not inside) and (dist_px <= swimmer_proximity_px)
                if inside:
                    in_cnt += 1
                elif sb["near_rip"]:
                    near_cnt += 1
            result.swimmers_in_rip = in_cnt
            result.swimmers_near_rip = near_cnt
            if in_cnt > 0:
                result.visual_score = round(min(100.0, max(result.visual_score, 90.0)), 1)
                result.notes.insert(0, f"ALERT: {in_cnt} swimmer(s) detected inside rip channel!")
            elif near_cnt > 0:
                result.visual_score = round(min(100.0, result.visual_score + 12.0), 1)
                result.notes.insert(0, f"CAUTION: {near_cnt} swimmer(s) within {swimmer_proximity_px}px of rip zone.")

        if update_temporal:
            self._score_history.append(result.visual_score)
            result.smoothed_visual_score = round(float(np.mean(self._score_history)), 1)
        else:
            result.smoothed_visual_score = result.visual_score

        result.inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return result

    def render_overlay(
        self,
        bgr: np.ndarray,
        result: DetectionResult,
        show_masks: bool = True,
        show_heatmap: bool = True,
        show_boxes: bool = True,
        show_flow: bool = False,
        alert_level: str = "SAFE",
    ) -> np.ndarray:
        """Render publication-quality translucent rip masks, heatmap, flow & swimmer alerts."""
        max_side = 960
        orig_h, orig_w = bgr.shape[:2]
        if max(orig_h, orig_w) > max_side:
            scale = max_side / float(max(orig_h, orig_w))
            canvas = cv2.resize(bgr, (int(orig_w * scale), int(orig_h * scale)))
        else:
            canvas = bgr.copy()

        h, w = canvas.shape[:2]

        # 1. Heatmap overlay
        if show_heatmap and result.heatmap is not None and result.heatmap.shape[:2] == (h, w):
            hm_u8 = np.clip(result.heatmap * 255.0, 0, 255).astype(np.uint8)
            hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_TURBO)
            alpha_map = np.clip(result.heatmap * 0.48, 0.0, 0.48)[..., None]
            canvas = (canvas.astype(np.float32) * (1.0 - alpha_map) + hm_color.astype(np.float32) * alpha_map).astype(np.uint8)

        # 2. Instance segmentation mask polygons & glowing contours
        if show_masks and result.rip_masks:
            mask_tint = np.zeros_like(canvas)
            for m in result.rip_masks:
                if m.shape[:2] != (h, w):
                    continue
                mask_tint[m > 0] = (45, 70, 255)  # vivid coral-red in BGR
                contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(canvas, contours, -1, (0, 220, 255), 2, cv2.LINE_AA)
            active = mask_tint.sum(axis=2) > 0
            canvas[active] = cv2.addWeighted(canvas, 0.58, mask_tint, 0.42, 0)[active]

        # 3. Optical flow vectors
        if show_flow and result.flow_vectors:
            for vec in result.flow_vectors:
                cv2.arrowedLine(
                    canvas,
                    (vec["x1"], vec["y1"]),
                    (vec["x2"], vec["y2"]),
                    (255, 255, 110),
                    1,
                    cv2.LINE_AA,
                    tipLength=0.35,
                )

        # 4. Rip bounding boxes & confidence badges
        if show_boxes:
            for i, box in enumerate(result.rip_boxes, start=1):
                x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 2)
                tag = f"RIP #{i} {int(box['conf'] * 100)}%"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                ty = max(th + 8, y1)
                cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 10, ty), (15, 23, 42), -1)
                cv2.putText(canvas, tag, (x1 + 5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 1, cv2.LINE_AA)

            # Swimmer boxes
            for sb in result.swimmer_boxes:
                x1, y1, x2, y2 = sb["x1"], sb["y1"], sb["x2"], sb["y2"]
                if sb["in_rip"]:
                    col, label = (40, 40, 255), "SWIMMER IN RIP!"
                elif sb["near_rip"]:
                    col, label = (0, 195, 255), "SWIMMER NEAR RIP"
                else:
                    col, label = (80, 235, 140), f"SWIMMER {int(sb['conf'] * 100)}%"
                cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(th + 8, y1)
                cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), col, -1)
                cv2.putText(canvas, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 12, 18), 1, cv2.LINE_AA)

        # 5. Subtle HUD badge on top-left
        level_colors = {
            "CRITICAL": (50, 50, 255),
            "HIGH": (25, 120, 255),
            "CAUTION": (0, 210, 255),
            "SAFE": (90, 220, 120),
        }
        badge_col = level_colors.get(alert_level, (200, 200, 200))
        hud = f"RipGuard AI  |  {alert_level}  |  {result.mode.upper()}  |  {result.inference_ms:.0f}ms"
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (10, 10), (tw + 46, th + 24), (10, 18, 30), -1)
        cv2.circle(canvas, (22, 17 + th // 2), 5, badge_col, -1)
        cv2.putText(canvas, hud, (34, 17 + th // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 248, 255), 1, cv2.LINE_AA)

        return canvas
