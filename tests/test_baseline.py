"""Tests for the terrestrial synchronous L7 load-balancer baselines."""

from datetime import datetime, timezone
from pathlib import Path

from orbital_sim.baseline_sync import run_terrestrial_baseline
from orbital_sim.orbit import ConstellationEngine
from orbital_sim.workload import load_workload

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_terrestrial_baselines_run_on_both_datasets():
    engine = ConstellationEngine(
        tle_path=DATA_DIR / "constellation_tle.txt",
        start_utc=datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc),
        duration_s=7200,
        step_s=1,
    )
    for fname in ("azure_llm_slice.json", "burstgpt_slice.json"):
        ds_name, reqs = load_workload(DATA_DIR / fname, horizon_s=7000.0)
        assert len(reqs) == 500
        for policy in ("round_robin_blind", "least_loaded_health_checked"):
            summary, outcomes = run_terrestrial_baseline(engine, ds_name, reqs, policy)
            assert len(outcomes) == 500
            assert summary.completed + summary.blackout_timeouts + summary.mid_gen_los_drops == 500
            assert summary.blackout_timeouts > 0
