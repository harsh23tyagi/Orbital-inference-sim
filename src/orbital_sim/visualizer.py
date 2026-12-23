"""Lightweight localhost web visualizer for ConstellationEngine.

Run with:
    .venv/bin/python -m orbital_sim.visualizer --port 8765
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from sgp4.api import jday

from orbital_sim.orbit import ConstellationEngine, _gmst_rad

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[2]


def build_constellation_payload(
    tle_path: Path,
    duration_s: int = 7200,
    sample_step_s: int = 15,
) -> bytes:
    """Propagate real SGP4 TLEs and serialize visualization frames to JSON bytes."""
    start = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    eng = ConstellationEngine(tle_path, start_utc=start, duration_s=duration_s, step_s=1)

    id_to_idx = {sid: i for i, sid in enumerate(eng.sat_ids)}
    frames = []
    for t in range(0, duration_s + 1, sample_step_s):
        dt = start + timedelta(seconds=t)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        gmst = _gmst_rad(jd + fr)
        cos_g, sin_g = math.cos(gmst), math.sin(gmst)

        sats = []
        for sid in eng.sat_ids:
            snap = eng.snapshot(sid, t)
            x, y, z = snap.pos_eci_km
            xe = cos_g * x + sin_g * y
            ye = -sin_g * x + cos_g * y
            r = math.sqrt(xe * xe + ye * ye + z * z)
            lat = round(math.degrees(math.asin(z / r)), 2)
            lon = round(math.degrees(math.atan2(ye, xe)), 2)
            sats.append(
                [
                    lat,
                    lon,
                    1 if snap.visible else 0,
                    snap.t_los_s,
                    snap.rtt_ms or 0,
                    snap.elevation_deg,
                    1 if snap.in_eclipse else 0,
                ]
            )

        isl = []
        seen: set[tuple[int, int]] = set()
        for sid in eng.sat_ids:
            i = id_to_idx[sid]
            for nbr in eng.neighbors(sid, t, max_isl_km=2500.0, max_neighbors=6):
                j = id_to_idx[nbr.neighbor_id]
                pair = (min(i, j), max(i, j))
                if pair not in seen:
                    seen.add(pair)
                    isl.append([pair[0], pair[1], nbr.distance_km, nbr.one_way_ms])
        frames.append({"t": t, "s": sats, "l": isl})

    payload = {
        "gs": {
            "name": eng.ground_station.name,
            "lat": eng.ground_station.lat_deg,
            "lon": eng.ground_station.lon_deg,
        },
        "sat_ids": eng.sat_ids,
        "stats": eng.summary_stats(),
        "frames": frames,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _default_tle_path() -> Path:
    cwd_path = Path.cwd() / "data" / "constellation_tle.txt"
    if cwd_path.exists():
        return cwd_path
    return REPO_ROOT / "data" / "constellation_tle.txt"


def serve(host: str = "127.0.0.1", port: int = 8765, tle_path: Path | None = None) -> None:
    tle = tle_path or _default_tle_path()
    print(f"Precomputing real SGP4 constellation frames from {tle.name}...")
    cached_json = build_constellation_payload(tle)
    index_html = (STATIC_DIR / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _send_bytes(self, content_type: str, body: bytes, head_only: bool = False) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _handle(self, head_only: bool = False) -> None:
            route = urlsplit(self.path).path
            if route in ("", "/", "/index.html"):
                self._send_bytes("text/html; charset=utf-8", index_html, head_only=head_only)
            elif route == "/api/constellation":
                self._send_bytes("application/json", cached_json, head_only=head_only)
            else:
                self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802
            self._handle(head_only=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._handle(head_only=True)

        def log_message(self, fmt: str, *args) -> None:
            pass  # Keep console clean

    class FastThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_bind(self) -> None:
            # Skip socket.getfqdn() reverse-DNS lookup that can stall on macOS
            self.socket.bind(self.server_address)
            self.server_address = self.socket.getsockname()
            host_addr, port_num = self.server_address[:2]
            self.server_name = str(host_addr)
            self.server_port = int(port_num)

    server = FastThreadingHTTPServer((host, port), Handler)
    print(f"Orbital Visualizer running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main() -> None:
    default_port = int(os.environ.get("PORT", "8765"))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    parser = argparse.ArgumentParser(description="Localhost/Render visualizer for ConstellationEngine")
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
