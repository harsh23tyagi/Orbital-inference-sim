# Orbital Inference Simulator (`v0.1`)

Companion open-source repository for **Paper B-1**:
*Inference in Orbit: Architecting Distributed AI Serving Stacks Across Space and Ground*

## What This Repo Tests
1. **Real Orbital Mechanics (`sgp4`):** Propagates real LEO Two-Line Elements (TLEs) to produce authentic Acquisition of Signal (AOS) / Loss of Signal (LOS) pass windows, ~80-minute blackouts, and ~35-minute eclipse intervals.
2. **Real Public Spacecraft Telemetry (`data/`):**
   - **NASA SMAP (`khundman/telemanom`):** Real LEO Earth-observation satellite telemetry with expert-labeled anomaly windows.
   - **ESA OPSSAT-AD (`Zenodo 12588359`):** Real 3U CubeSat ADCS telemetry segments with expert-labeled anomalies.
3. **Side-by-Side Serving Comparison:**
   - **Terrestrial Sync Baseline:** Standard synchronous HTTP inference client (`POST /v1/chat/completions`) with timeouts & retry backoff.
   - **Space-to-Ground Split-Compute:** Tier 1 onboard triage → Tier 2 SQLite WAL DTN Priority Outbox (`P0`/`P1`/`P2`) → Tier 3 AOS priority flush.
