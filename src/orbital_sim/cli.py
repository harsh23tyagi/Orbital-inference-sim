"""One-command 4-way benchmark CLI for Paper B-1 (Ground-Orbit-Mesh v0.1).

Replays real Microsoft Azure & BurstGPT traces across 18 real CelesTrak LEO
satellites (SGP4) comparing:
  1. round_robin_blind (single station, orbit-blind sync HTTP)
  2. least_loaded_health_checked (single station, health-checked sync HTTP)
  3. gom_lb_only (4-station Ground Mega LB only, sync HTTP)
  4. gom_full (Full Ground-Orbit-Mesh: 4-station LB + Hex-Cell Pipeline + DTN Revival)

Run with:
    orbital-sim
    python -m orbital_sim.cli --output results/benchmark_results.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.baseline_sync import run_terrestrial_baseline
from orbital_sim.gom_router import run_gom_simulation
from orbital_sim.orbit import GroundNetwork
from orbital_sim.workload import load_workload

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_data_dir() -> Path:
    cwd_data = Path.cwd() / "data"
    if (cwd_data / "constellation_tle.txt").exists():
        return cwd_data
    return REPO_ROOT / "data"


def run_benchmark(
    data_dir: Path | None = None,
    duration_s: int = 7200,
    horizon_s: float = 7000.0,
    output_path: Path | None = None,
) -> list[dict]:
    """Execute the full 4-way benchmark on Azure & BurstGPT and print Markdown table."""
    ddir = data_dir or _resolve_data_dir()
    tle_path = ddir / "constellation_tle.txt"

    net = GroundNetwork(
        tle_path=tle_path,
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=duration_s,
        step_s=1,
    )
    ashburn = net.engines["Ashburn-VA"]

    print("\n=== Ground-Orbit-Mesh (GoM) v0.1 — 4-Way Real-Orbit Benchmark ===")
    print(f"Constellation: {len(net.sat_ids)} real LEO sats (~550 km) | Horizon: {duration_s}s (2 hrs)")
    print(f"1-Station Coverage (Ashburn): {ashburn.summary_stats()['constellation_any_visible_pct']}%")
    print(f"4-Station Global Coverage:    {net.summary_stats()['global_any_visible_pct']}%\n")

    print("| Dataset | Policy | Completed | Blackout TO | Mid-Gen LOS | Median Lat | P95 Lat | Wasted GPU-s | Retries |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    all_rows: list[dict] = []
    for fname in ("azure_llm_slice.json", "burstgpt_slice.json"):
        ds, reqs = load_workload(ddir / fname, horizon_s=horizon_s)
        for pol in ("round_robin_blind", "least_loaded_health_checked"):
            summary, _ = run_terrestrial_baseline(ashburn, ds, reqs, pol)
            row = summary.model_dump()
            all_rows.append(row)
            print(
                f"| {row['dataset']} | {row['policy']} | **{row['completion_rate_pct']}%** ({row['completed']}) "
                f"| {row['blackout_failure_pct']}% ({row['blackout_timeouts']}) "
                f"| {row['mid_gen_los_drop_pct']}% ({row['mid_gen_los_drops']}) "
                f"| {row['median_latency_s']}s | {row['p95_latency_s']}s "
                f"| {row['total_wasted_gpu_s']}s | {row['total_retries']} |"
            )

        for mode in ("gom_lb_only", "gom_full"):
            summary, _, diag = run_gom_simulation(net, tle_path, ds, reqs, mode=mode)
            row = summary.model_dump()
            row["diagnostics"] = diag
            all_rows.append(row)
            print(
                f"| {row['dataset']} | {row['policy']} | **{row['completion_rate_pct']}%** ({row['completed']}) "
                f"| {row['blackout_failure_pct']}% ({row['blackout_timeouts']}) "
                f"| {row['mid_gen_los_drop_pct']}% ({row['mid_gen_los_drops']}) "
                f"| {row['median_latency_s']}s | {row['p95_latency_s']}s "
                f"| {row['total_wasted_gpu_s']}s | {row['total_retries']} |"
            )
            if mode == "gom_full":
                dc = diag["delivery_counts"]
                st = diag["dtn_store_stats"]
                print(
                    f"  ↳ {ds} gom_full: direct={dc['direct']}, isl_relay={dc['isl_relay']}, "
                    f"dtn_revival={dc['dtn_revival']} (P0={st['flushed_by_priority'][0]}, "
                    f"P1={st['flushed_by_priority'][1]}, P2={st['flushed_by_priority'][2]}, "
                    f"expired={st['expired']}), pipelined={diag['pipeline_accelerated']}, "
                    f"ingress_buffered={diag['ingress_buffered']}"
                )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(all_rows, indent=2))
        print(f"\nSaved full JSON results -> {output_path}")

    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-way Ground-Orbit-Mesh benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmark_results.json"),
        help="Path to write JSON benchmark results.",
    )
    args = parser.parse_args()
    run_benchmark(output_path=args.output)


if __name__ == "__main__":
    main()
