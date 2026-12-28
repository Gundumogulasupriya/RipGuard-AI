"""Oceanographic rip-current risk engine.

Combines live Open-Meteo Marine & Weather forecasts (free, no API key) with
physics-informed wave-energy features and an optional scikit-learn risk model
trained via ``training/train_ocean_model.py``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import requests

from .config import OCEAN_MODEL_PATH, PRESET_BEACHES

MARINE_API_URL = "https://marine-api.open-meteo.com/v1/marine"
WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"

FEATURE_NAMES = [
    "wave_height_m",
    "wave_period_s",
    "swell_wave_height_m",
    "swell_wave_period_s",
    "wind_speed_ms",
    "shore_alignment",      # 0..1 (1 = waves approaching perpendicular to shore)
    "wave_energy_flux",     # proxy H^2 * T (kW/m scale)
    "wave_steepness",       # H / L proxy
    "tide_stage",           # 0 = low (highest rip hazard), 0.5 = mid, 1.0 = high
    "wind_onshore_factor",  # -1 offshore .. +1 onshore
]


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def angle_alignment(wave_dir_deg: float, shore_normal_deg: float) -> float:
    """Return 0..1 alignment where 1.0 means waves hit head-on to the shore."""
    diff = abs((wave_dir_deg - shore_normal_deg + 180.0) % 360.0 - 180.0)
    # Cosine taper: 0 deg -> 1.0, 90 deg -> 0.0
    return _clamp(math.cos(math.radians(min(diff, 90.0))), 0.0, 1.0)


def wind_onshore_component(wind_dir_deg: float, shore_normal_deg: float) -> float:
    """Return -1 (pure offshore) to +1 (pure onshore) wind component."""
    diff = (wind_dir_deg - shore_normal_deg + 180.0) % 360.0 - 180.0
    return math.cos(math.radians(diff))


def compute_physics_features(
    wave_height_m: float,
    wave_period_s: float,
    wave_direction_deg: float = 250.0,
    swell_wave_height_m: Optional[float] = None,
    swell_wave_period_s: Optional[float] = None,
    wind_speed_ms: float = 4.0,
    wind_direction_deg: float = 250.0,
    shore_normal_deg: float = 250.0,
    tide_stage: float = 0.35,
) -> Dict[str, float]:
    """Derive physically meaningful rip-current predictors from raw meteo data."""
    wh = max(0.0, float(wave_height_m))
    wp = max(2.0, float(wave_period_s))
    swh = wh * 0.72 if swell_wave_height_m is None else max(0.0, float(swell_wave_height_m))
    swp = wp * 1.15 if swell_wave_period_s is None else max(2.0, float(swell_wave_period_s))
    ws = max(0.0, float(wind_speed_ms))
    tide = _clamp(tide_stage, 0.0, 1.0)

    # Deep-water wavelength L = g * T^2 / (2 * pi)
    wavelength = (9.81 * (wp ** 2)) / (2.0 * math.pi)
    wave_steepness = _clamp(wh / max(wavelength, 1.0), 0.0, 0.25)
    # Energy flux proxy (kW/m) ~ 0.49 * H^2 * T
    wave_energy_flux = 0.49 * (wh ** 2) * wp
    alignment = angle_alignment(wave_direction_deg, shore_normal_deg)
    onshore = wind_onshore_component(wind_direction_deg, shore_normal_deg)

    return {
        "wave_height_m": round(wh, 3),
        "wave_period_s": round(wp, 3),
        "swell_wave_height_m": round(swh, 3),
        "swell_wave_period_s": round(swp, 3),
        "wind_speed_ms": round(ws, 3),
        "shore_alignment": round(alignment, 3),
        "wave_energy_flux": round(wave_energy_flux, 3),
        "wave_steepness": round(wave_steepness, 4),
        "tide_stage": round(tide, 3),
        "wind_onshore_factor": round(onshore, 3),
    }


def physics_risk_formula(features: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """Transparent physics-guided Lushine-inspired rip current risk score (0..100).

    Returns (score, normalized_feature_contributions_0_to_100).
    """
    wh = features["wave_height_m"]
    wp = features["wave_period_s"]
    swh = features["swell_wave_height_m"]
    swp = features["swell_wave_period_s"]
    ws = features["wind_speed_ms"]
    align = features["shore_alignment"]
    flux = features["wave_energy_flux"]
    tide = features["tide_stage"]
    onshore = features["wind_onshore_factor"]

    # Individual normalized hazard sub-scores (0..1)
    c_wave = _clamp((wh - 0.35) / 2.2)
    c_period = _clamp((wp - 5.0) / 10.0)
    c_swell = _clamp(((swh / 1.8) * 0.6 + ((swp - 6.0) / 10.0) * 0.4))
    c_flux = _clamp(math.log1p(flux) / math.log1p(45.0))
    c_align = align
    # Low-to-rising tide (0.0..0.4) strongly intensifies bar-channel rip flow
    c_tide = _clamp(1.0 - tide * 0.85)
    # Strong onshore wind piles water up; mild-moderate onshore adds hazard
    c_wind = _clamp((max(0.0, onshore) * 0.65 + 0.35) * (ws / 12.0))

    weights = {
        "Wave Height": (0.24, c_wave),
        "Wave Energy Flux": (0.20, c_flux),
        "Wave Period": (0.14, c_period),
        "Swell Energy": (0.12, c_swell),
        "Shore-Normal Angle": (0.12, c_align),
        "Low-Tide Amplification": (0.11, c_tide),
        "Onshore Wind Setup": (0.07, c_wind),
    }

    total = 0.0
    contributions: Dict[str, float] = {}
    for label, (w, val) in weights.items():
        pts = round(w * val * 100.0, 1)
        contributions[label] = pts
        total += pts

    # Nonlinear surge interaction: big perpendicular waves at low tide spike sharply
    interaction_bonus = 14.0 * c_wave * c_align * c_tide
    if interaction_bonus > 0.5:
        contributions["Low-Tide Wave Surge"] = round(interaction_bonus, 1)
        total += interaction_bonus

    return round(min(100.0, max(0.0, total)), 1), contributions


def classify_ocean_risk(score: float) -> Tuple[str, str]:
    if score >= 75:
        return "EXTREME", "Strong rip currents highly likely; avoid entering surf zone."
    if score >= 55:
        return "HIGH", "Frequent dangerous rip channels expected; swim only near lifeguards."
    if score >= 32:
        return "MODERATE", "Localized rip currents possible near sandbars, piers, or headlands."
    return "LOW", "Calm surf conditions; remain alert to sudden set waves."


class OceanRiskEngine:
    """Predicts oceanographic rip-current risk and fetches live beach forecasts."""

    def __init__(self) -> None:
        self.model = None
        self.model_meta: Dict = {"type": "physics_formula", "path": None}
        self._cache: Dict[str, Tuple[float, Dict]] = {}
        self._cache_ttl_sec = 600  # 10 min cache for live API responses
        self.reload_model()

    def reload_model(self) -> None:
        if OCEAN_MODEL_PATH.exists():
            try:
                bundle = joblib.load(OCEAN_MODEL_PATH)
                self.model = bundle.get("model")
                self.model_meta = {
                    "type": bundle.get("model_name", "sklearn_ensemble"),
                    "path": str(OCEAN_MODEL_PATH),
                    "metrics": bundle.get("metrics", {}),
                    "trained_on": bundle.get("trained_on", "physics_guided_synthetic"),
                }
            except Exception as exc:
                self.model = None
                self.model_meta = {"type": "physics_formula", "load_error": str(exc)}
        else:
            self.model = None
            self.model_meta = {"type": "physics_formula", "path": None}

    def score_conditions(
        self,
        wave_height_m: float,
        wave_period_s: float,
        wave_direction_deg: float = 250.0,
        swell_wave_height_m: Optional[float] = None,
        swell_wave_period_s: Optional[float] = None,
        wind_speed_ms: float = 4.0,
        wind_direction_deg: float = 250.0,
        shore_normal_deg: float = 250.0,
        tide_stage: float = 0.35,
    ) -> Dict:
        features = compute_physics_features(
            wave_height_m=wave_height_m,
            wave_period_s=wave_period_s,
            wave_direction_deg=wave_direction_deg,
            swell_wave_height_m=swell_wave_height_m,
            swell_wave_period_s=swell_wave_period_s,
            wind_speed_ms=wind_speed_ms,
            wind_direction_deg=wind_direction_deg,
            shore_normal_deg=shore_normal_deg,
            tide_stage=tide_stage,
        )
        physics_score, contributions = physics_risk_formula(features)

        ml_score = None
        if self.model is not None:
            try:
                vec = np.array([[features[name] for name in FEATURE_NAMES]], dtype=np.float32)
                pred = float(self.model.predict(vec)[0])
                ml_score = round(min(100.0, max(0.0, pred)), 1)
            except Exception:
                ml_score = None

        # Blend ML ensemble with transparent physics formula when model is loaded
        final_score = (
            round(0.6 * ml_score + 0.4 * physics_score, 1)
            if ml_score is not None
            else physics_score
        )
        level, advisory = classify_ocean_risk(final_score)

        return {
            "score": final_score,
            "physics_score": physics_score,
            "ml_score": ml_score,
            "model_used": self.model_meta["type"] if ml_score is not None else "physics_formula",
            "level": level,
            "advisory": advisory,
            "features": features,
            "contributions": dict(sorted(contributions.items(), key=lambda kv: kv[1], reverse=True)),
        }

    def fetch_live_forecast(
        self,
        lat: float,
        lon: float,
        shore_normal_deg: Optional[float] = None,
        beach_name: Optional[str] = None,
    ) -> Dict:
        if shore_normal_deg is None:
            match = next(
                (b for b in PRESET_BEACHES if abs(b["lat"] - lat) < 0.05 and abs(b["lon"] - lon) < 0.05),
                None,
            )
            shore_normal_deg = match["shore_normal_deg"] if match else 250.0
            beach_name = beach_name or (match["name"] if match else f"Custom ({lat:.3f}, {lon:.3f})")

        cache_key = f"{lat:.3f},{lon:.3f},{shore_normal_deg:.0f}"
        now = time.time()
        if cache_key in self._cache:
            ts, payload = self._cache[cache_key]
            if now - ts < self._cache_ttl_sec:
                return payload

        try:
            marine_resp = requests.get(
                MARINE_API_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "wave_height,wave_direction,wave_period,swell_wave_height,swell_wave_period,wind_wave_height",
                    "hourly": "wave_height,wave_period,wave_direction,swell_wave_height,swell_wave_period",
                    "forecast_days": 2,
                    "timezone": "auto",
                },
                timeout=8,
            )
            marine_resp.raise_for_status()
            marine = marine_resp.json()

            weather_resp = requests.get(
                WEATHER_API_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "wind_speed_10m,wind_direction_10m,temperature_2m",
                    "hourly": "wind_speed_10m,wind_direction_10m",
                    "wind_speed_unit": "ms",
                    "forecast_days": 2,
                    "timezone": "auto",
                },
                timeout=8,
            )
            weather_resp.raise_for_status()
            weather = weather_resp.json()

            mc = marine.get("current", {})
            wc = weather.get("current", {})

            # Synthetic semi-diurnal tide estimate (12.42h period) when gauge data is absent
            tide_est = round(0.5 + 0.5 * math.sin((2.0 * math.pi / (12.42 * 3600.0)) * now), 2)

            current_eval = self.score_conditions(
                wave_height_m=mc.get("wave_height") or 1.1,
                wave_period_s=mc.get("wave_period") or 8.5,
                wave_direction_deg=mc.get("wave_direction") or shore_normal_deg,
                swell_wave_height_m=mc.get("swell_wave_height"),
                swell_wave_period_s=mc.get("swell_wave_period"),
                wind_speed_ms=wc.get("wind_speed_10m") or 4.0,
                wind_direction_deg=wc.get("wind_direction_10m") or shore_normal_deg,
                shore_normal_deg=shore_normal_deg,
                tide_stage=tide_est,
            )

            # Build 24-hour forecast series
            mh = marine.get("hourly", {})
            wh = weather.get("hourly", {})
            times = mh.get("time", [])[:24]
            forecast_24h: List[Dict] = []
            for i, t in enumerate(times):
                tide_h = round(0.5 + 0.5 * math.sin((2.0 * math.pi / 12.42) * i), 2)
                w_h = (mh.get("wave_height") or [1.0] * 24)[i] or 0.8
                w_p = (mh.get("wave_period") or [8.0] * 24)[i] or 8.0
                w_d = (mh.get("wave_direction") or [shore_normal_deg] * 24)[i] or shore_normal_deg
                sw_h = (mh.get("swell_wave_height") or [w_h * 0.7] * 24)[i]
                sw_p = (mh.get("swell_wave_period") or [w_p * 1.1] * 24)[i]
                wnd_s = (wh.get("wind_speed_10m") or [4.0] * 24)[i] if i < len(wh.get("wind_speed_10m") or []) else 4.0
                wnd_d = (wh.get("wind_direction_10m") or [shore_normal_deg] * 24)[i] if i < len(wh.get("wind_direction_10m") or []) else shore_normal_deg

                ev = self.score_conditions(
                    wave_height_m=w_h,
                    wave_period_s=w_p,
                    wave_direction_deg=w_d,
                    swell_wave_height_m=sw_h,
                    swell_wave_period_s=sw_p,
                    wind_speed_ms=wnd_s,
                    wind_direction_deg=wnd_d,
                    shore_normal_deg=shore_normal_deg,
                    tide_stage=tide_h,
                )
                forecast_24h.append({
                    "time": t,
                    "wave_height_m": round(float(w_h), 2),
                    "wave_period_s": round(float(w_p), 1),
                    "risk_score": ev["score"],
                    "level": ev["level"],
                    "tide_stage": tide_h,
                })

            payload = {
                "source": "open-meteo-live",
                "beach_name": beach_name or f"({lat:.3f}, {lon:.3f})",
                "lat": lat,
                "lon": lon,
                "shore_normal_deg": shore_normal_deg,
                "timestamp": int(now),
                "raw_current": {
                    "wave_height_m": mc.get("wave_height"),
                    "wave_period_s": mc.get("wave_period"),
                    "wave_direction_deg": mc.get("wave_direction"),
                    "swell_wave_height_m": mc.get("swell_wave_height"),
                    "swell_wave_period_s": mc.get("swell_wave_period"),
                    "wind_wave_height_m": mc.get("wind_wave_height"),
                    "wind_speed_ms": wc.get("wind_speed_10m"),
                    "wind_direction_deg": wc.get("wind_direction_10m"),
                    "air_temp_c": wc.get("temperature_2m"),
                    "tide_stage_est": tide_est,
                },
                "risk": current_eval,
                "forecast_24h": forecast_24h,
            }
            self._cache[cache_key] = (now, payload)
            return payload

        except Exception as exc:
            # Graceful offline fallback so the dashboard always remains usable
            fallback_eval = self.score_conditions(
                wave_height_m=1.45,
                wave_period_s=10.5,
                wave_direction_deg=shore_normal_deg + 12,
                swell_wave_height_m=1.15,
                swell_wave_period_s=12.0,
                wind_speed_ms=5.8,
                wind_direction_deg=shore_normal_deg + 8,
                shore_normal_deg=shore_normal_deg,
                tide_stage=0.28,
            )
            forecast_24h = []
            for i in range(24):
                wave_h = 1.15 + 0.45 * math.sin(i / 4.2)
                wave_p = 9.5 + 1.8 * math.cos(i / 5.0)
                tide_h = round(0.5 + 0.5 * math.sin((2.0 * math.pi / 12.42) * i), 2)
                ev = self.score_conditions(
                    wave_height_m=wave_h,
                    wave_period_s=wave_p,
                    wave_direction_deg=shore_normal_deg + 10,
                    wind_speed_ms=5.2,
                    wind_direction_deg=shore_normal_deg,
                    shore_normal_deg=shore_normal_deg,
                    tide_stage=tide_h,
                )
                forecast_24h.append({
                    "time": f"+{i:02d}h",
                    "wave_height_m": round(wave_h, 2),
                    "wave_period_s": round(wave_p, 1),
                    "risk_score": ev["score"],
                    "level": ev["level"],
                    "tide_stage": tide_h,
                })
            return {
                "source": "offline-demo-fallback",
                "warning": f"Live Open-Meteo fetch unavailable ({exc}). Showing representative demo surf data.",
                "beach_name": beach_name or f"({lat:.3f}, {lon:.3f})",
                "lat": lat,
                "lon": lon,
                "shore_normal_deg": shore_normal_deg,
                "timestamp": int(now),
                "raw_current": {
                    "wave_height_m": 1.45,
                    "wave_period_s": 10.5,
                    "wave_direction_deg": (shore_normal_deg + 12) % 360,
                    "swell_wave_height_m": 1.15,
                    "swell_wave_period_s": 12.0,
                    "wind_wave_height_m": 0.65,
                    "wind_speed_ms": 5.8,
                    "wind_direction_deg": (shore_normal_deg + 8) % 360,
                    "air_temp_c": 29.0,
                    "tide_stage_est": 0.28,
                },
                "risk": fallback_eval,
                "forecast_24h": forecast_24h,
            }
