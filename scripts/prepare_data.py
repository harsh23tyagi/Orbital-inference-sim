"""Distill real raw CelesTrak TLEs, Azure LLM Trace, and BurstGPT into compact repo slices.

Reads gitignored raw files in data/raw/ and writes deterministic, self-contained
slices to data/ so anyone can clone and reproduce Paper B-1 offline in seconds.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data"


def build_constellation_tle(num_sats: int = 18) -> list[dict]:
    """Select real ~540-560 km LEO satellites spread across orbital planes (RAAN)."""
    lines = [l.strip() for l in (RAW_DIR / "starlink_all.tle").read_text().splitlines() if l.strip()]
    candidates = []
    for i in range(0, len(lines) - 2, 3):
        name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
        if not (l1.startswith("1 ") and l2.startswith("2 ")):
            continue
        try:
            inc = float(l2[8:16])
            raan = float(l2[17:25])
            mean_motion = float(l2[52:63])  # revs/day (~15.05 = ~550 km LEO)
        except ValueError:
            continue
        # Filter to ~540-560 km shell (mean motion 15.0 - 15.15 revs/day, ~53 deg inclination)
        if 52.5 <= inc <= 53.5 and 15.0 <= mean_motion <= 15.15:
            candidates.append({"name": name, "l1": l1, "l2": l2, "raan": raan, "inc": inc, "mm": mean_motion})

    # Sort by RAAN (orbital plane) and pick evenly spaced satellites across planes
    candidates.sort(key=lambda x: x["raan"])
    step = max(1, len(candidates) // num_sats)
    selected = [candidates[i * step] for i in range(min(num_sats, len(candidates) // step))]

    tle_text = "\n".join(f"{s['name']}\n{s['l1']}\n{s['l2']}" for s in selected) + "\n"
    (DATA_DIR / "constellation_tle.txt").write_text(tle_text)
    return selected


def build_azure_slice(num_requests: int = 500) -> dict:
    """Slice 500 real requests from Microsoft Azure LLM Inference Trace (conv)."""
    requests = []
    t0: datetime | None = None
    with (RAW_DIR / "azure_llm_conv.csv").open("r", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if len(requests) >= num_requests:
                break
            ts_str = row["TIMESTAMP"].strip()
            # Truncate 7-digit fractional seconds to 6 digits for Python fromisoformat
            if "." in ts_str:
                base, frac = ts_str.split(".", 1)
                ts_str = f"{base}.{frac[:6]}"
            ts = datetime.fromisoformat(ts_str)
            if t0 is None:
                t0 = ts
            offset_s = round((ts - t0).total_seconds(), 3)
            ctx = int(row["ContextTokens"])
            gen = int(row["GeneratedTokens"])
            requests.append(
                {
                    "req_id": f"az-{idx:04d}",
                    "arrival_offset_s": offset_s,
                    "prompt_tokens": ctx,
                    "output_tokens": gen,
                }
            )

    out = {
        "dataset": "azure_llm_conv",
        "source": "github.com/Azure/AzurePublicDataset (Splitwise, ISCA '24)",
        "num_requests": len(requests),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in requests) / len(requests), 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in requests) / len(requests), 1),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in requests),
        "max_output_tokens": max(r["output_tokens"] for r in requests),
        "requests": requests,
    }
    (DATA_DIR / "azure_llm_slice.json").write_text(json.dumps(out, indent=2))
    return out


def build_burstgpt_slice(num_requests: int = 500) -> dict:
    """Slice 500 real requests from BurstGPT (ChatGPT / GPT-4 production trace)."""
    requests = []
    t0: float | None = None
    with (RAW_DIR / "burstgpt_sample.csv").open("r", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if len(requests) >= num_requests:
                break
            ts = float(row["Timestamp"])
            if t0 is None:
                t0 = ts
            prompt_tok = int(row["Request tokens"])
            resp_tok = int(row["Response tokens"])
            if resp_tok <= 0:
                continue
            requests.append(
                {
                    "req_id": f"bg-{idx:04d}",
                    "arrival_offset_s": round(ts - t0, 3),
                    "model_tier": row["Model"].strip(),
                    "prompt_tokens": prompt_tok,
                    "output_tokens": resp_tok,
                }
            )

    out = {
        "dataset": "burstgpt",
        "source": "github.com/HPMLL/BurstGPT (BurstGPT_1.csv)",
        "num_requests": len(requests),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in requests) / len(requests), 1),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in requests) / len(requests), 1),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in requests),
        "max_output_tokens": max(r["output_tokens"] for r in requests),
        "requests": requests,
    }
    (DATA_DIR / "burstgpt_slice.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    sats = build_constellation_tle(18)
    az = build_azure_slice(500)
    bg = build_burstgpt_slice(500)

    print(f"Wrote constellation_tle.txt: {len(sats)} real LEO satellites (~550 km shell)")
    print(
        f"Wrote azure_llm_slice.json: {az['num_requests']} reqs "
        f"(avg prompt={az['avg_prompt_tokens']}, avg out={az['avg_output_tokens']}, max out={az['max_output_tokens']})"
    )
    print(
        f"Wrote burstgpt_slice.json: {bg['num_requests']} reqs "
        f"(avg prompt={bg['avg_prompt_tokens']}, avg out={bg['avg_output_tokens']}, max out={bg['max_output_tokens']})"
    )


if __name__ == "__main__":
    main()
