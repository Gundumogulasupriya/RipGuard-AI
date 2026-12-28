"""Evaluation & ablation benchmark helper for RipGuard AI (report-ready).

Usage:
    # Quick benchmark on synthetic beach scene (zero external files required):
    python training/evaluate_ablation.py

    # Evaluate on a folder of beach images (optional ground-truth binary masks):
    python training/evaluate_ablation.py --images path/to/images --masks path/to/masks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import REPORTS_DIR, load_settings
from backend.cv_engine import RipVisionEngine
from backend.demo_assets import generate_synthetic_rip_scene
from backend.fusion import fuse_risks
from backend.ocean_engine import OceanRiskEngine


def dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p = (pred > 0).astype(np.uint8)
    g = (gt > 0).astype(np.uint8)
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    denom = int(p.sum() + g.sum())
    iou = inter / union if union else 1.0
    dice = (2.0 * inter) / denom if denom else 1.0
    return dice, iou


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=str, default=None)
    parser.add_argument("--masks", type=str, default=None)
    args = parser.parse_args()

    engine = RipVisionEngine()
    ocean = OceanRiskEngine()
    settings = load_settings()

    if args.images:
        img_paths = sorted(
            p for p in Path(args.images).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        samples = [(p.name, cv2.imread(str(p))) for p in img_paths]
    else:
        samples = [("synthetic_rip_scene.jpg", generate_synthetic_rip_scene())]

    latencies = []
    dices, ious = [], []
    summary_rows = []
    sample_ocean = ocean.score_conditions(wave_height_m=1.6, wave_period_s=10.5, tide_stage=0.25)["score"]

    for name, bgr in samples:
        if bgr is None:
            continue
        det = engine.analyze_frame(bgr, conf_threshold=settings.rip_conf_threshold, update_temporal=False)
        fusion = fuse_risks(det.visual_score, sample_ocean, det.swimmers_in_rip, det.swimmers_near_rip, settings)
        latencies.append(det.inference_ms)
        row = {
            "image": name,
            "mode": det.mode,
            "inference_ms": det.inference_ms,
            "rip_count": len(det.rip_boxes),
            "mask_coverage_pct": det.mask_coverage_pct,
            "visual_score": det.visual_score,
            "ocean_score": sample_ocean,
            "composite_risk": fusion["composite_risk"],
            "alert_level": fusion["alert_level"],
        }

        if args.masks:
            gt_path = Path(args.masks) / (Path(name).stem + ".png")
            if gt_path.exists():
                gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                if gt is not None:
                    h, w = gt.shape[:2]
                    pred_union = np.zeros((h, w), dtype=np.uint8)
                    for m in det.rip_masks:
                        pred_union = np.maximum(pred_union, cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST))
                    dice, iou = dice_iou(pred_union, gt)
                    dices.append(dice)
                    ious.append(iou)
                    row["dice"] = round(dice, 4)
                    row["iou"] = round(iou, 4)
        summary_rows.append(row)

    report = {
        "engine_mode": engine.mode,
        "num_images": len(summary_rows),
        "avg_inference_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "est_fps": round(1000.0 / float(np.mean(latencies)), 2) if latencies and np.mean(latencies) > 0 else 0.0,
        "mean_dice": round(float(np.mean(dices)), 4) if dices else None,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "rows": summary_rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = REPORTS_DIR / "cv_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved benchmark -> {out_file}")


if __name__ == "__main__":
    main()
