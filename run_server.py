"""Launch the RipGuard AI web server locally."""

from __future__ import annotations

import uvicorn


def main() -> None:
    print("=====================================================")
    print("  RipGuard AI — Hybrid Rip Current Detection System  ")
    print("  Open in browser: http://127.0.0.1:8000             ")
    print("  (On LAN/mobile use http://<your-pc-ip>:8000)       ")
    print("=====================================================")
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    main()
