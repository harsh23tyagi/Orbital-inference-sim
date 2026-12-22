"""Load real public LLM inference traces (Microsoft Azure & BurstGPT)."""

from __future__ import annotations

import json
from pathlib import Path

from orbital_sim.schemas import WorkloadRequest


def load_workload(
    slice_path: Path,
    horizon_s: float = 7000.0,
) -> tuple[str, list[WorkloadRequest]]:
    """Load a real JSON workload slice and scale relative arrival times across [0, horizon_s].

    Preserves exact relative inter-arrival burstiness and exact real prompt/output token counts.
    """
    raw = json.loads(Path(slice_path).read_text())
    dataset_name: str = raw["dataset"]
    reqs_raw: list[dict] = raw["requests"]
    if not reqs_raw:
        raise ValueError(f"Empty workload slice: {slice_path}")

    max_offset = max(float(r["arrival_offset_s"]) for r in reqs_raw)
    scale = (horizon_s / max_offset) if max_offset > 0 else 1.0

    requests = [
        WorkloadRequest(
            req_id=r["req_id"],
            arrival_s=round(float(r["arrival_offset_s"]) * scale, 2),
            prompt_tokens=int(r["prompt_tokens"]),
            output_tokens=int(r["output_tokens"]),
            model_tier=str(r.get("model_tier", "70B-class")),
        )
        for r in reqs_raw
    ]
    requests.sort(key=lambda x: x.arrival_s)
    return dataset_name, requests
