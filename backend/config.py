"""Configuration and persistent runtime settings for RipGuard AI."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
STATIC_DIR = ROOT_DIR / "static"
REPORTS_DIR = ROOT_DIR / "reports"
UPLOADS_DIR = DATA_DIR / "uploads"

SETTINGS_FILE = DATA_DIR / "settings.json"
CUSTOM_BEACHES_FILE = DATA_DIR / "custom_beaches.json"
ALERTS_DB_FILE = DATA_DIR / "alerts.db"
RIP_MODEL_PATH = MODELS_DIR / "rip_seg.pt"
PERSON_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
OCEAN_MODEL_PATH = MODELS_DIR / "ocean_risk_model.joblib"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


PRESET_BEACHES: List[Dict] = [
    # India — West Coast
    {"id": "goa_calangute", "name": "Calangute Beach, Goa", "region": "India — West Coast", "lat": 15.5439, "lon": 73.7553, "shore_normal_deg": 255},
    {"id": "goa_baga", "name": "Baga Beach, Goa", "region": "India — West Coast", "lat": 15.5553, "lon": 73.7517, "shore_normal_deg": 258},
    {"id": "goa_anjuna", "name": "Anjuna Beach, Goa", "region": "India — West Coast", "lat": 15.5736, "lon": 73.7407, "shore_normal_deg": 255},
    {"id": "goa_palolem", "name": "Palolem Beach, Goa", "region": "India — West Coast", "lat": 15.0100, "lon": 74.0232, "shore_normal_deg": 248},
    {"id": "mh_alibaug", "name": "Alibaug Beach, Maharashtra", "region": "India — West Coast", "lat": 18.6414, "lon": 72.8722, "shore_normal_deg": 255},
    {"id": "mh_juhu", "name": "Juhu Beach, Mumbai", "region": "India — West Coast", "lat": 19.0988, "lon": 72.8264, "shore_normal_deg": 265},
    {"id": "mh_tarkarli", "name": "Tarkarli Beach, Maharashtra", "region": "India — West Coast", "lat": 16.0135, "lon": 73.4673, "shore_normal_deg": 250},
    {"id": "gokarna_om", "name": "Om Beach, Gokarna", "region": "India — West Coast", "lat": 14.5197, "lon": 74.3228, "shore_normal_deg": 240},
    {"id": "ka_malpe", "name": "Malpe Beach, Udupi", "region": "India — West Coast", "lat": 13.3526, "lon": 74.7003, "shore_normal_deg": 258},
    {"id": "ka_karwar", "name": "Rabindranath Tagore Beach, Karwar", "region": "India — West Coast", "lat": 14.8126, "lon": 74.1240, "shore_normal_deg": 250},
    {"id": "kovalam", "name": "Kovalam Beach, Kerala", "region": "India — West Coast", "lat": 8.4004, "lon": 76.9787, "shore_normal_deg": 235},
    {"id": "kl_varkala", "name": "Varkala Beach, Kerala", "region": "India — West Coast", "lat": 8.7379, "lon": 76.7032, "shore_normal_deg": 245},
    {"id": "kl_cherai", "name": "Cherai Beach, Kochi", "region": "India — West Coast", "lat": 10.1416, "lon": 76.1783, "shore_normal_deg": 255},
    {"id": "gj_shivrajpur", "name": "Shivrajpur Beach, Dwarka", "region": "India — West Coast", "lat": 22.3364, "lon": 68.9488, "shore_normal_deg": 265},
    # India — East Coast
    {"id": "chennai_marina", "name": "Marina Beach, Chennai", "region": "India — East Coast", "lat": 13.0500, "lon": 80.2824, "shore_normal_deg": 95},
    {"id": "tn_mahabalipuram", "name": "Mahabalipuram Beach, TN", "region": "India — East Coast", "lat": 12.6208, "lon": 80.1945, "shore_normal_deg": 100},
    {"id": "py_promenade", "name": "Promenade Beach, Puducherry", "region": "India — East Coast", "lat": 11.9340, "lon": 79.8355, "shore_normal_deg": 95},
    {"id": "vizag_rk", "name": "RK Beach, Visakhapatnam", "region": "India — East Coast", "lat": 17.7143, "lon": 83.3235, "shore_normal_deg": 130},
    {"id": "ap_rushikonda", "name": "Rushikonda Beach, Visakhapatnam", "region": "India — East Coast", "lat": 17.7825, "lon": 83.3853, "shore_normal_deg": 125},
    {"id": "puri_golden", "name": "Golden Beach, Puri", "region": "India — East Coast", "lat": 19.7983, "lon": 85.8249, "shore_normal_deg": 150},
    {"id": "od_chandrabhaga", "name": "Chandrabhaga Beach, Konark", "region": "India — East Coast", "lat": 19.8669, "lon": 86.1103, "shore_normal_deg": 148},
    {"id": "wb_digha", "name": "Digha Beach, West Bengal", "region": "India — East Coast", "lat": 21.6266, "lon": 87.5074, "shore_normal_deg": 165},
    # India — Islands
    {"id": "an_radhanagar", "name": "Radhanagar Beach, Havelock (Andaman)", "region": "India — Islands", "lat": 11.9845, "lon": 92.9508, "shore_normal_deg": 285},
    {"id": "ld_kavaratti", "name": "Kavaratti Beach, Lakshadweep", "region": "India — Islands", "lat": 10.5669, "lon": 72.6417, "shore_normal_deg": 290},
    # Global Benchmarks
    {"id": "bondi", "name": "Bondi Beach, Sydney (Australia)", "region": "Global Benchmarks", "lat": -33.8915, "lon": 151.2767, "shore_normal_deg": 115},
    {"id": "au_snapper", "name": "Snapper Rocks, Gold Coast (Australia)", "region": "Global Benchmarks", "lat": -28.1636, "lon": 153.5495, "shore_normal_deg": 60},
    {"id": "huntington", "name": "Huntington Beach, CA (USA)", "region": "Global Benchmarks", "lat": 33.6553, "lon": -117.9988, "shore_normal_deg": 225},
    {"id": "us_waikiki", "name": "Waikiki Beach, Honolulu (USA)", "region": "Global Benchmarks", "lat": 21.2766, "lon": -157.8278, "shore_normal_deg": 220},
    {"id": "pt_nazare", "name": "Nazaré Beach (Portugal)", "region": "Global Benchmarks", "lat": 39.6012, "lon": -9.0710, "shore_normal_deg": 270},
    {"id": "id_kuta", "name": "Kuta Beach, Bali (Indonesia)", "region": "Global Benchmarks", "lat": -8.7185, "lon": 115.1686, "shore_normal_deg": 250},
]


def infer_shore_normal_deg(lat: float, lon: float) -> float:
    """Best-effort default beach-facing direction when user does not specify one."""
    # Rough Indian peninsula split: Arabian Sea (west-facing) vs Bay of Bengal (east/SE-facing)
    if 6.0 <= lat <= 24.5 and 67.0 <= lon <= 90.0:
        return 250.0 if lon < 77.5 else 125.0
    return 180.0


def load_custom_beaches() -> List[Dict]:
    if CUSTOM_BEACHES_FILE.exists():
        try:
            raw = json.loads(CUSTOM_BEACHES_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return raw
        except Exception:
            pass
    return []


def save_custom_beaches(beaches: List[Dict]) -> None:
    CUSTOM_BEACHES_FILE.write_text(json.dumps(beaches, indent=2), encoding="utf-8")


def get_all_beaches() -> List[Dict]:
    custom = [{**b, "region": "Saved Custom Beaches", "is_custom": True} for b in load_custom_beaches()]
    presets = [{**b, "is_custom": False} for b in PRESET_BEACHES]
    return custom + presets


def add_custom_beach(name: str, lat: float, lon: float, shore_normal_deg: Optional[float] = None) -> Dict:
    clean_name = name.strip()
    slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:28] or "beach"
    beach_id = f"custom_{slug}_{int(time.time())}"
    shore_deg = round(float(shore_normal_deg), 1) % 360.0 if shore_normal_deg is not None else infer_shore_normal_deg(lat, lon)
    entry = {
        "id": beach_id,
        "name": clean_name,
        "region": "Saved Custom Beaches",
        "lat": round(float(lat), 5),
        "lon": round(float(lon), 5),
        "shore_normal_deg": shore_deg,
        "is_custom": True,
    }
    beaches = load_custom_beaches()
    beaches.insert(0, entry)
    save_custom_beaches(beaches)
    return entry


def delete_custom_beach(beach_id: str) -> bool:
    beaches = load_custom_beaches()
    filtered = [b for b in beaches if b.get("id") != beach_id]
    if len(filtered) == len(beaches):
        return False
    save_custom_beaches(filtered)
    return True


@dataclass
class AppSettings:
    # Hybrid fusion weights (normalized dynamically at runtime)
    vision_weight: float = 0.65
    ocean_weight: float = 0.35

    # Detection & alert thresholds
    rip_conf_threshold: float = 0.38
    person_conf_threshold: float = 0.35
    caution_risk_threshold: int = 35
    high_risk_threshold: int = 62
    critical_risk_threshold: int = 80
    swimmer_proximity_px: int = 48
    temporal_window_frames: int = 5
    alert_cooldown_seconds: int = 20

    # Active beach defaults
    active_beach_id: str = "goa_calangute"

    # Notification integrations (optional)
    webhook_url: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    sound_alerts_enabled: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)


def load_settings() -> AppSettings:
    if SETTINGS_FILE.exists():
        try:
            raw = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            valid_fields = {k: v for k, v in raw.items() if k in AppSettings.__dataclass_fields__}
            return AppSettings(**valid_fields)
        except Exception:
            pass
    settings = AppSettings()
    save_settings(settings)
    return settings


def save_settings(settings: AppSettings) -> AppSettings:
    SETTINGS_FILE.write_text(json.dumps(settings.to_dict(), indent=2), encoding="utf-8")
    return settings
