"""Multimodal hybrid fusion engine combining CV detection + ocean risk."""

from __future__ import annotations

from typing import Dict, List

from .config import AppSettings


def fuse_risks(
    visual_score: float,
    ocean_score: float,
    swimmers_in_rip: int,
    swimmers_near_rip: int,
    settings: AppSettings,
    extra_notes: List[str] | None = None,
) -> Dict:
    """Fuse visual rip score, oceanographic risk, and swimmer hazard into one decision."""
    vw = max(0.0, float(settings.vision_weight))
    ow = max(0.0, float(settings.ocean_weight))
    denom = vw + ow
    if denom <= 0:
        vw, ow = 0.65, 0.35
    else:
        vw, ow = vw / denom, ow / denom

    base_score = vw * float(visual_score) + ow * float(ocean_score)
    reasons: List[str] = []

    if extra_notes:
        reasons.extend(extra_notes)

    # Dynamic safety gating: never suppress an active swimmer-in-rip event!
    escalated = False
    if swimmers_in_rip > 0:
        composite = max(base_score, 92.0)
        alert_level = "CRITICAL"
        escalated = True
        reasons.insert(
            0,
            f"Safety gate triggered: {swimmers_in_rip} swimmer(s) overlapping detected rip channel.",
        )
        action = "IMMEDIATE RESCUE ALERT: Dispatch lifeguard with rescue buoy & sound siren."
    elif swimmers_near_rip > 0:
        composite = min(100.0, max(base_score + 12.0, float(settings.high_risk_threshold)))
        reasons.insert(
            0,
            f"{swimmers_near_rip} swimmer(s) detected close to rip zone boundary.",
        )
        alert_level = "CRITICAL" if composite >= settings.critical_risk_threshold else "HIGH"
        action = "Whistle warning: guide nearby swimmers laterally out of the rip zone."
    else:
        composite = min(100.0, max(0.0, base_score))
        if composite >= settings.critical_risk_threshold:
            alert_level = "CRITICAL"
            action = "Red flag conditions: close surf zone immediately and alert lifeguards."
        elif composite >= settings.high_risk_threshold:
            alert_level = "HIGH"
            action = "Strong rip hazard: restrict swimming to lifeguard-supervised flags."
        elif composite >= settings.caution_risk_threshold:
            alert_level = "CAUTION"
            action = "Moderate rip risk: monitor breaking-wave gaps closely."
        else:
            alert_level = "SAFE"
            action = "Low rip current indicator: continue standard beach surveillance."

    return {
        "composite_risk": round(composite, 1),
        "alert_level": alert_level,
        "recommended_action": action,
        "escalated_by_swimmer": escalated,
        "weights": {"vision": round(vw, 2), "ocean": round(ow, 2)},
        "components": {
            "visual_score": round(float(visual_score), 1),
            "ocean_score": round(float(ocean_score), 1),
            "visual_contribution": round(vw * float(visual_score), 1),
            "ocean_contribution": round(ow * float(ocean_score), 1),
        },
        "reasons": reasons[:6],
    }
