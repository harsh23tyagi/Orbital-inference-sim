# Ground-Orbit-Mesh (`GoM`) — Orbital Inference Simulator (`v0.1`)

**Live Interactive Constellation Visualizer:** https://orbital-inference-sim.onrender.com

Companion open-source repository for **Paper B-1**:
*Inference in Space: Architecting Distributed AI Serving Stacks Across Space and Ground*

## What This Repo Implements
- **Real LEO Physics (`orbit.py`):** Propagates **18 real ~550 km CelesTrak LEO satellites (`SGP4`)** across 4 global ground stations (`Ashburn-VA`, `Oregon-US`, `Frankfurt-DE`, `Svalbard-NO`), computing exact `T_LOS`, RTT, Earth-shadow eclipses, and 3D Laser ISL neighbors (`≤ 2,500 km`).
- **Real Production LLM Traces (`data/`):** Replays **500 real Microsoft Azure** requests (`azure_llm_slice.json`) and **500 real BurstGPT** requests (`burstgpt_slice.json`, up to 2,048 output tokens) on a Starcloud-1 class 1× H100 profile (70B quantized model: `1,500` tok/s prefill, `25` tok/s decode, `2` slots, `0.5×` eclipse throttle).
- **Terrestrial Baselines (`baseline_sync.py`):** `round_robin_blind` and `least_loaded_health_checked` synchronous HTTP L7 routers.
- **Ground-Orbit-Mesh (`GoM`):**
  - `ephemeris_feed.py` — `OrbitalDataIngestionFactory` & `OfflineIngestionPipeline` (NORAD epoch parsing & 48h drag staleness check).
  - `gossip.py` — Soft-state `1s` `GossipBus` connecting active-active `US` & `EU` regional LBs with `5s` TTL and elapsed-time decay.
  - `cluster.py` — Algo 1 `CellClusterHeuristics` (3D optical range, `60s` `SGP4` stability gate, sunlit/eclipse weights, `K ≤ 6` Hex-Cell cap).
  - `ground_lb.py` — Algo 2 `RegionalGoMLB` & `GroundMegaLB` (Rolling P75 estimator, `T_LOS` pass-window gate, cluster-aware scoring).
  - `dtn_outbox.py` — Pluggable `ResponseStore` (ABC) + crash-safe `SQLiteResponseStore` (WAL mode, `P0`/`P1`/`P2` priority flush, 95-min orbit TTL).
  - `resp_registry.py` — Pluggable `ResponseRegistry` (ABC) + `InMemoryRespRegistryBus` (cross-station direct webhook delivery bypassing ingress LB).
  - `gom_router.py` — `SatRouter` (zero-peeking 2–3 stage Hex-Cell pipeline planner) + 2-Tier LOS Revival (`isl_relay` → `dtn_revival`).

## Quickstart (Reproduce Paper B-1 Offline in <10 Seconds)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                # 30/30 unit & integration tests
orbital-sim              # Runs full 4-way Azure & BurstGPT benchmark
python -m orbital_sim.visualizer --port 8765  # Local constellation map
```

## 4-Way Benchmark Summary (18 LEO Sats, 2-Hour Window)

| Dataset | Policy | Completed | Blackout TO | Mid-Gen LOS | Median Lat | P95 Lat | Retries |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Azure LLM** | `round_robin_blind` | **16.8%** (84) | 82.8% (414) | 0.4% (2) | 16.18s | 30.83s | 1,346 |
| **Azure LLM** | `least_loaded_health_checked` | **67.8%** (339) | 30.0% (150) | 2.2% (11) | 15.75s | 36.19s | 465 |
| **Azure LLM** | `gom_lb_only` | **94.0%** (470) | 5.2% (26) | 0.8% (4) | 14.26s | 26.61s | 95 |
| **Azure LLM** | **`gom_full`** | **99.6%** (498) | **0.0%** (0) | 0.4% (2) | **9.97s** | 90.81s | **0** |
| **BurstGPT** | `round_robin_blind` | **17.2%** (86) | 82.4% (412) | 0.4% (2) | 15.15s | 34.91s | 1,322 |
| **BurstGPT** | `least_loaded_health_checked` | **54.8%** (274) | 22.6% (113) | 22.6% (113) | 47.11s | 205.59s | 345 |
| **BurstGPT** | `gom_lb_only` | **87.0%** (435) | 4.6% (23) | 8.4% (42) | 24.70s | 155.63s | 73 |
| **BurstGPT** | **`gom_full`** | **99.8%** (499) | **0.0%** (0) | 0.2% (1) | **17.45s** | 219.32s | **0** |
