"""SQLite-backed alert & SOS notification manager for RipGuard AI."""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
from typing import Dict, List, Optional

import requests

from .config import ALERTS_DB_FILE, AppSettings


class AlertManager:
    """Stores, throttles, acknowledges, exports, and dispatches lifeguard SOS alerts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_auto_alert_ts: float = 0.0
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(ALERTS_DB_FILE) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    level TEXT NOT NULL,
                    source TEXT NOT NULL,
                    beach TEXT NOT NULL,
                    composite_risk REAL NOT NULL,
                    visual_score REAL NOT NULL,
                    ocean_score REAL NOT NULL,
                    swimmers_in_rip INTEGER NOT NULL DEFAULT 0,
                    message TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()

    def _dispatch_external(self, alert: Dict, settings: AppSettings) -> List[str]:
        """Fire optional webhook or Telegram notifications asynchronously without crashing."""
        channels: List[str] = []
        summary = (
            f"[{alert['level']}] RipGuard AI — {alert['beach']}\n"
            f"Risk: {alert['composite_risk']:.0f}/100 (CV: {alert['visual_score']:.0f}, Ocean: {alert['ocean_score']:.0f})\n"
            f"Message: {alert['message']}"
        )

        if settings.webhook_url.strip():
            def _send_webhook() -> None:
                try:
                    requests.post(
                        settings.webhook_url.strip(),
                        json={"text": summary, "alert": alert},
                        timeout=4,
                    )
                except Exception:
                    pass
            threading.Thread(target=_send_webhook, daemon=True).start()
            channels.append("webhook")

        if settings.telegram_bot_token.strip() and settings.telegram_chat_id.strip():
            def _send_tg() -> None:
                try:
                    url = f"https://api.telegram.org/bot{settings.telegram_bot_token.strip()}/sendMessage"
                    requests.post(
                        url,
                        json={"chat_id": settings.telegram_chat_id.strip(), "text": summary},
                        timeout=4,
                    )
                except Exception:
                    pass
            threading.Thread(target=_send_tg, daemon=True).start()
            channels.append("telegram")

        return channels

    def record_alert(
        self,
        level: str,
        source: str,
        beach: str,
        composite_risk: float,
        visual_score: float,
        ocean_score: float,
        swimmers_in_rip: int,
        message: str,
        settings: AppSettings,
        force: bool = False,
    ) -> Optional[Dict]:
        now = time.time()
        if not force and (now - self._last_auto_alert_ts) < max(3, settings.alert_cooldown_seconds):
            return None

        if not force:
            self._last_auto_alert_ts = now

        with self._lock, sqlite3.connect(ALERTS_DB_FILE) as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts
                (created_at, level, source, beach, composite_risk, visual_score, ocean_score, swimmers_in_rip, message, acknowledged)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    now,
                    level,
                    source,
                    beach,
                    round(float(composite_risk), 1),
                    round(float(visual_score), 1),
                    round(float(ocean_score), 1),
                    int(swimmers_in_rip),
                    message,
                ),
            )
            alert_id = cur.lastrowid
            conn.commit()

        alert = {
            "id": alert_id,
            "created_at": now,
            "level": level,
            "source": source,
            "beach": beach,
            "composite_risk": round(float(composite_risk), 1),
            "visual_score": round(float(visual_score), 1),
            "ocean_score": round(float(ocean_score), 1),
            "swimmers_in_rip": int(swimmers_in_rip),
            "message": message,
            "acknowledged": False,
        }
        alert["dispatched_channels"] = self._dispatch_external(alert, settings)
        return alert

    def list_alerts(self, limit: int = 100) -> List[Dict]:
        with self._lock, sqlite3.connect(ALERTS_DB_FILE) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "created_at": r["created_at"],
                "level": r["level"],
                "source": r["source"],
                "beach": r["beach"],
                "composite_risk": r["composite_risk"],
                "visual_score": r["visual_score"],
                "ocean_score": r["ocean_score"],
                "swimmers_in_rip": r["swimmers_in_rip"],
                "message": r["message"],
                "acknowledged": bool(r["acknowledged"]),
            }
            for r in rows
        ]

    def acknowledge(self, alert_id: int) -> bool:
        with self._lock, sqlite3.connect(ALERTS_DB_FILE) as conn:
            cur = conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all(self) -> None:
        with self._lock, sqlite3.connect(ALERTS_DB_FILE) as conn:
            conn.execute("DELETE FROM alerts")
            conn.commit()

    def export_csv(self) -> str:
        alerts = self.list_alerts(limit=1000)
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "id",
                "created_at",
                "level",
                "source",
                "beach",
                "composite_risk",
                "visual_score",
                "ocean_score",
                "swimmers_in_rip",
                "message",
                "acknowledged",
            ],
        )
        writer.writeheader()
        writer.writerows(alerts)
        return buf.getvalue()
