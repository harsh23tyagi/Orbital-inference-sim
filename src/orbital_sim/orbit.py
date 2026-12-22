"""Real SGP4 LEO constellation physics engine.

Propagates real CelesTrak TLEs to compute:
1. 3D satellite ECI positions (km)
2. Ground-station visibility (AOS/LOS), elevation angle, slant range, RTT, and T_LOS
3. Cylindrical Earth-shadow eclipse state (SUNLIT vs. ECLIPSE)
4. Hex-Cell Laser Inter-Satellite Link (ISL) neighbor topology & propagation latency
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

EARTH_RADIUS_KM = 6378.137
SPEED_OF_LIGHT_KM_S = 299792.458


@dataclass(frozen=True)
class GroundStation:
    """Fixed terrestrial ground station (default: Ashburn, VA / AWS us-east-1)."""

    name: str = "Ashburn-VA"
    lat_deg: float = 39.0438
    lon_deg: float = -77.4874
    alt_km: float = 0.09
    min_elevation_deg: float = 10.0
    fiber_rtt_ms: float = 0.0  # Terrestrial fiber RTT back to primary client region (Ashburn)


DEFAULT_GLOBAL_STATIONS: tuple[GroundStation, ...] = (
    GroundStation(name="Ashburn-VA", lat_deg=39.0438, lon_deg=-77.4874, alt_km=0.09, fiber_rtt_ms=0.0),
    GroundStation(name="Oregon-US", lat_deg=45.8399, lon_deg=-119.7006, alt_km=0.14, fiber_rtt_ms=65.0),
    GroundStation(name="Frankfurt-DE", lat_deg=50.1109, lon_deg=8.6821, alt_km=0.11, fiber_rtt_ms=85.0),
    GroundStation(name="Svalbard-NO", lat_deg=78.2298, lon_deg=15.4078, alt_km=0.45, fiber_rtt_ms=120.0),
)


@dataclass(frozen=True)
class GroundLink:
    """Active radio link between a ground station and a visible orbital GPU node."""

    station_name: str
    fiber_rtt_ms: float
    snapshot: SatSnapshot

    @property
    def total_rtt_ms(self) -> float:
        return round(self.fiber_rtt_ms + (self.snapshot.rtt_ms or 0.0), 2)


@dataclass(frozen=True)
class AOSWindow:
    """Earliest future Acquisition of Signal across a multi-station ground network."""

    aos_t_s: int
    station_name: str
    fiber_rtt_ms: float


@dataclass(frozen=True)
class SatSnapshot:
    """Physical and link state of a single orbital GPU node at time t."""

    sat_id: str
    t_s: int
    pos_eci_km: tuple[float, float, float]
    elevation_deg: float
    slant_range_km: float
    visible: bool
    t_los_s: int  # Remaining seconds until LOS (0 if currently in blackout)
    rtt_ms: float | None  # Ground-to-space speed-of-light RTT (None if blackout)
    in_eclipse: bool


@dataclass(frozen=True)
class NeighborLink:
    """Laser ISL link to an orbital neighbor within Hex-Cell optical range."""

    neighbor_id: str
    distance_km: float
    one_way_ms: float


def _gmst_rad(jd_ut1: float) -> float:
    """Compute Greenwich Mean Sidereal Time in radians (IAU 1982 approximation)."""
    t_ut1 = (jd_ut1 - 2451545.0) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * (t_ut1**2)
        - 6.2e-6 * (t_ut1**3)
    )
    return math.radians((gmst_sec % 86400.0) / 240.0)


def _ground_station_eci(gs: GroundStation, jd: float) -> np.ndarray:
    """Convert ground-station geodetic coordinates to ECI (km)."""
    lat = math.radians(gs.lat_deg)
    lon = math.radians(gs.lon_deg)
    theta = _gmst_rad(jd) + lon
    r = EARTH_RADIUS_KM + gs.alt_km
    return np.array(
        [
            r * math.cos(lat) * math.cos(theta),
            r * math.cos(lat) * math.sin(theta),
            r * math.sin(lat),
        ],
        dtype=float,
    )


def _sun_unit_eci(jd: float) -> np.ndarray:
    """Approximate unit vector from Earth to Sun in ECI coordinates."""
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    ecliptic_lon = mean_lon + math.radians(1.915 * math.sin(mean_anom) + 0.020 * math.sin(2 * mean_anom))
    obliquity = math.radians(23.439 - 0.0000004 * n)
    return np.array(
        [
            math.cos(ecliptic_lon),
            math.cos(obliquity) * math.sin(ecliptic_lon),
            math.sin(obliquity) * math.sin(ecliptic_lon),
        ],
        dtype=float,
    )


def _is_in_eclipse(sat_eci: np.ndarray, sun_unit: np.ndarray) -> bool:
    """Cylindrical Earth-shadow eclipse test."""
    proj = float(np.dot(sat_eci, sun_unit))
    if proj >= 0.0:
        return False  # Sunlit hemisphere
    perp = sat_eci - proj * sun_unit
    return float(np.linalg.norm(perp)) < EARTH_RADIUS_KM


def _elevation_and_range(sat_eci: np.ndarray, gs_eci: np.ndarray) -> tuple[float, float]:
    """Return (elevation_deg, slant_range_km) of satellite above ground station horizon."""
    rho = sat_eci - gs_eci
    slant_range = float(np.linalg.norm(rho))
    gs_unit = gs_eci / float(np.linalg.norm(gs_eci))
    sin_el = float(np.dot(rho, gs_unit)) / slant_range
    sin_el = max(-1.0, min(1.0, sin_el))
    return math.degrees(math.asin(sin_el)), slant_range


class ConstellationEngine:
    """Precomputes and serves real SGP4 orbital mechanics for a multi-satellite fleet."""

    def __init__(
        self,
        tle_path: Path,
        start_utc: datetime,
        duration_s: int = 7200,
        step_s: int = 1,
        ground_station: GroundStation | None = None,
    ) -> None:
        self.tle_path = Path(tle_path)
        self.start_utc = start_utc.astimezone(timezone.utc)
        self.duration_s = duration_s
        self.step_s = step_s
        self.ground_station = ground_station or GroundStation()

        self._sats: dict[str, Satrec] = self._load_tles(self.tle_path)
        self.sat_ids: list[str] = list(self._sats.keys())

        # Precompute positions, visibility, eclipse, and T_LOS across [0, duration_s + lookahead]
        self._lookahead_s = 1200  # 20 min lookahead so T_LOS is exact even near end of run
        self._total_steps = (self.duration_s + self._lookahead_s) // self.step_s + 1
        self._positions: dict[str, np.ndarray] = {}
        self._elevations: dict[str, np.ndarray] = {}
        self._ranges: dict[str, np.ndarray] = {}
        self._visible: dict[str, np.ndarray] = {}
        self._eclipse: dict[str, np.ndarray] = {}
        self._t_los: dict[str, np.ndarray] = {}

        self._precompute()

    @staticmethod
    def _load_tles(path: Path) -> dict[str, Satrec]:
        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        sats: dict[str, Satrec] = {}
        for i in range(0, len(lines) - 2, 3):
            name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
            if l1.startswith("1 ") and l2.startswith("2 "):
                sats[name] = Satrec.twoline2rv(l1, l2)
        if not sats:
            raise ValueError(f"No valid 3-line TLE entries found in {path}")
        return sats

    def _precompute(self) -> None:
        n = self._total_steps
        jds = np.zeros(n, dtype=float)
        gs_ecis = np.zeros((n, 3), dtype=float)
        sun_units = np.zeros((n, 3), dtype=float)

        for idx in range(n):
            dt = self.start_utc + timedelta(seconds=idx * self.step_s)
            jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
            jds[idx] = jd + fr
            gs_ecis[idx] = _ground_station_eci(self.ground_station, jd + fr)
            sun_units[idx] = _sun_unit_eci(jd + fr)

        for sat_id, satrec in self._sats.items():
            pos = np.zeros((n, 3), dtype=float)
            elev = np.zeros(n, dtype=float)
            rng = np.zeros(n, dtype=float)
            vis = np.zeros(n, dtype=bool)
            ecl = np.zeros(n, dtype=bool)

            for idx in range(n):
                dt = self.start_utc + timedelta(seconds=idx * self.step_s)
                jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)
                err, r_km, _ = satrec.sgp4(jd, fr)
                if err != 0:
                    raise RuntimeError(f"SGP4 error {err} propagating {sat_id} at t={idx * self.step_s}s")
                p = np.array(r_km, dtype=float)
                pos[idx] = p
                el, sr = _elevation_and_range(p, gs_ecis[idx])
                elev[idx] = el
                rng[idx] = sr
                vis[idx] = el >= self.ground_station.min_elevation_deg
                ecl[idx] = _is_in_eclipse(p, sun_units[idx])

            # Backward pass to compute exact remaining seconds until LOS (T_LOS)
            t_los = np.zeros(n, dtype=int)
            for idx in range(n - 2, -1, -1):
                if vis[idx]:
                    t_los[idx] = t_los[idx + 1] + self.step_s

            self._positions[sat_id] = pos
            self._elevations[sat_id] = elev
            self._ranges[sat_id] = rng
            self._visible[sat_id] = vis
            self._eclipse[sat_id] = ecl
            self._t_los[sat_id] = t_los

    def _idx(self, t_s: int) -> int:
        if t_s < 0 or t_s > self.duration_s:
            raise ValueError(f"t_s={t_s} outside simulation window [0, {self.duration_s}]")
        return t_s // self.step_s

    def snapshot(self, sat_id: str, t_s: int) -> SatSnapshot:
        """Return full orbital & visibility state for sat_id at second t_s."""
        idx = self._idx(t_s)
        vis = bool(self._visible[sat_id][idx])
        sr = float(self._ranges[sat_id][idx])
        rtt = round((2.0 * sr / SPEED_OF_LIGHT_KM_S) * 1000.0, 2) if vis else None
        p = self._positions[sat_id][idx]
        return SatSnapshot(
            sat_id=sat_id,
            t_s=t_s,
            pos_eci_km=(float(p[0]), float(p[1]), float(p[2])),
            elevation_deg=round(float(self._elevations[sat_id][idx]), 2),
            slant_range_km=round(sr, 2),
            visible=vis,
            t_los_s=int(self._t_los[sat_id][idx]),
            rtt_ms=rtt,
            in_eclipse=bool(self._eclipse[sat_id][idx]),
        )

    def visible_satellites(self, t_s: int) -> list[SatSnapshot]:
        """Return all satellites currently above the ground station elevation mask."""
        return [
            snap
            for sat_id in self.sat_ids
            if (snap := self.snapshot(sat_id, t_s)).visible
        ]

    def neighbors(
        self,
        sat_id: str,
        t_s: int,
        max_isl_km: float = 2500.0,
        max_neighbors: int = 6,
    ) -> list[NeighborLink]:
        """Return up to 6 nearest Hex-Cell Laser ISL neighbors within optical range."""
        idx = self._idx(t_s)
        p_self = self._positions[sat_id][idx]
        links: list[NeighborLink] = []
        for other_id in self.sat_ids:
            if other_id == sat_id:
                continue
            dist = float(np.linalg.norm(self._positions[other_id][idx] - p_self))
            if dist <= max_isl_km:
                links.append(
                    NeighborLink(
                        neighbor_id=other_id,
                        distance_km=round(dist, 2),
                        one_way_ms=round((dist / SPEED_OF_LIGHT_KM_S) * 1000.0, 2),
                    )
                )
        links.sort(key=lambda x: x.distance_km)
        return links[:max_neighbors]

    def summary_stats(self) -> dict:
        """Compute aggregate visibility, eclipse, and pass stats over [0, duration_s]."""
        steps = self.duration_s // self.step_s + 1
        sat_vis_fractions = []
        sat_ecl_fractions = []
        any_vis_steps = 0
        multi_vis_steps = 0

        for idx in range(steps):
            vis_count = sum(1 for sid in self.sat_ids if self._visible[sid][idx])
            if vis_count >= 1:
                any_vis_steps += 1
            if vis_count >= 2:
                multi_vis_steps += 1

        for sid in self.sat_ids:
            sat_vis_fractions.append(float(np.mean(self._visible[sid][:steps])))
            sat_ecl_fractions.append(float(np.mean(self._eclipse[sid][:steps])))

        return {
            "ground_station": self.ground_station.name,
            "num_satellites": len(self.sat_ids),
            "duration_s": self.duration_s,
            "avg_single_sat_visibility_pct": round(100.0 * float(np.mean(sat_vis_fractions)), 2),
            "avg_single_sat_eclipse_pct": round(100.0 * float(np.mean(sat_ecl_fractions)), 2),
            "constellation_any_visible_pct": round(100.0 * any_vis_steps / steps, 2),
            "constellation_multi_visible_pct": round(100.0 * multi_vis_steps / steps, 2),
        }


class GroundNetwork:
    """Multi-station global ground network sharing one real SGP4 constellation."""

    def __init__(
        self,
        tle_path: Path,
        start_utc: datetime,
        duration_s: int = 7200,
        step_s: int = 1,
        stations: tuple[GroundStation, ...] = DEFAULT_GLOBAL_STATIONS,
    ) -> None:
        self.duration_s = duration_s
        self.step_s = step_s
        self.stations: dict[str, GroundStation] = {gs.name: gs for gs in stations}
        self.engines: dict[str, ConstellationEngine] = {
            gs.name: ConstellationEngine(
                tle_path=tle_path,
                start_utc=start_utc,
                duration_s=duration_s,
                step_s=step_s,
                ground_station=gs,
            )
            for gs in stations
        }
        # Primary engine used for orbit-only queries (positions, eclipse, ISL neighbors)
        self._primary: ConstellationEngine = next(iter(self.engines.values()))
        self.sat_ids: list[str] = self._primary.sat_ids

    def visible_links(self, t_s: int) -> list[GroundLink]:
        """Ground -> Space: return all active (ground_station, satellite) links at t_s."""
        links: list[GroundLink] = []
        for name, engine in self.engines.items():
            fiber_rtt = self.stations[name].fiber_rtt_ms
            for snap in engine.visible_satellites(t_s):
                links.append(
                    GroundLink(
                        station_name=name,
                        fiber_rtt_ms=fiber_rtt,
                        snapshot=snap,
                    )
                )
        return links

    def next_aos(self, sat_id: str, after_t_s: int) -> AOSWindow | None:
        """Space -> Ground: find the earliest t >= after_t_s when sat_id sees ANY station."""
        start_idx = max(0, after_t_s // self.step_s)
        total_steps = self._primary._total_steps
        for idx in range(start_idx, total_steps):
            best_station: str | None = None
            best_fiber = float("inf")
            for name, engine in self.engines.items():
                if engine._visible[sat_id][idx]:
                    fiber = self.stations[name].fiber_rtt_ms
                    if fiber < best_fiber:
                        best_fiber = fiber
                        best_station = name
            if best_station is not None:
                return AOSWindow(
                    aos_t_s=idx * self.step_s,
                    station_name=best_station,
                    fiber_rtt_ms=best_fiber,
                )
        return None

    def neighbors(
        self,
        sat_id: str,
        t_s: int,
        max_isl_km: float = 2500.0,
        max_neighbors: int = 6,
    ) -> list[NeighborLink]:
        """Delegate Hex-Cell Laser ISL neighbor lookup to the shared orbital positions."""
        return self._primary.neighbors(sat_id, t_s, max_isl_km=max_isl_km, max_neighbors=max_neighbors)

    def snapshot(self, station_name: str, sat_id: str, t_s: int) -> SatSnapshot:
        """Return orbital & visibility state of sat_id relative to a specific ground station."""
        return self.engines[station_name].snapshot(sat_id, t_s)

    def summary_stats(self) -> dict:
        """Aggregate global multi-station coverage vs. single-station Ashburn baseline."""
        steps = self.duration_s // self.step_s + 1
        any_vis = 0
        multi_vis = 0
        for idx in range(steps):
            visible_sats = {
                sid
                for eng in self.engines.values()
                for sid in self.sat_ids
                if eng._visible[sid][idx]
            }
            if len(visible_sats) >= 1:
                any_vis += 1
            if len(visible_sats) >= 2:
                multi_vis += 1

        return {
            "num_stations": len(self.stations),
            "stations": list(self.stations.keys()),
            "num_satellites": len(self.sat_ids),
            "global_any_visible_pct": round(100.0 * any_vis / steps, 2),
            "global_multi_visible_pct": round(100.0 * multi_vis / steps, 2),
        }
