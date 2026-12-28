"""End-to-end smoke test for RipGuard AI backend & inference engines."""

from __future__ import annotations

import base64
import sys
import threading
import time
from pathlib import Path

import requests
import uvicorn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app import app


def main() -> None:
    port = 8765
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(30):
        try:
            r = requests.get(f"{base}/api/status", timeout=2)
            if r.status_code == 200:
                break
        except Exception:
            time.sleep(0.25)

    try:
        # 1. Homepage HTML
        r = requests.get(f"{base}/", timeout=5)
        assert r.status_code == 200 and "RipGuard AI" in r.text, "Homepage check failed"
        print("[OK] GET / (SPA HTML served)")

        # 2. Status & model check
        st = requests.get(f"{base}/api/status", timeout=5).json()
        print(f"[OK] GET /api/status | vision={st['vision']['mode']} | ocean={st['ocean_model']['type']}")

        # 3. Beaches
        beaches = requests.get(f"{base}/api/beaches", timeout=5).json()["beaches"]
        assert len(beaches) >= 6
        print(f"[OK] GET /api/beaches | {len(beaches)} beaches loaded")

        # 4. Ocean simulation
        sim = requests.post(
            f"{base}/api/ocean/simulate",
            json={"wave_height_m": 2.2, "wave_period_s": 12.0, "wind_speed_ms": 8.0, "tide_stage": 0.15},
            timeout=5,
        ).json()
        print(f"[OK] POST /api/ocean/simulate | score={sim['risk']['score']} ({sim['risk']['level']})")

        # 5. Synthetic sample image + full CV analysis pipeline
        sample = requests.get(f"{base}/api/sample-image", timeout=5).json()
        raw_b64 = sample["image"].split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        ana = requests.post(
            f"{base}/api/analyze/image",
            files={"file": ("sample.jpg", img_bytes, "image/jpeg")},
            data={"ocean_score": str(sim["risk"]["score"])},
            timeout=15,
        ).json()
        assert ana["annotated_image"].startswith("data:image/jpeg;base64,")
        print(
            f"[OK] POST /api/analyze/image | mode={ana['detection']['mode']} "
            f"| rips={ana['detection']['rip_count']} | visual={ana['detection']['visual_score']} "
            f"| composite={ana['fusion']['composite_risk']} ({ana['fusion']['alert_level']}) "
            f"| latency={ana['detection']['inference_ms']}ms"
        )

        # 6. Manual SOS + Alert Center + CSV export + Cleanup
        sos = requests.post(f"{base}/api/alerts/sos", json={"beach_id": "goa_calangute"}, timeout=5).json()
        assert sos["ok"] is True
        alerts = requests.get(f"{base}/api/alerts", timeout=5).json()["alerts"]
        assert len(alerts) >= 1
        csv_resp = requests.get(f"{base}/api/alerts/export", timeout=5)
        assert csv_resp.status_code == 200 and "composite_risk" in csv_resp.text
        requests.delete(f"{base}/api/alerts", timeout=5)
        print(f"[OK] SOS + Alert Center + CSV Export + Cleanup verified")

        print("\nALL SMOKE TESTS PASSED!")
    finally:
        server.should_exit = True
        t.join(timeout=3)


if __name__ == "__main__":
    main()
