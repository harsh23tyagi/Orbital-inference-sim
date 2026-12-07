# Dataset Attribution & Provenance (`data/`)

All orbital mechanics and LLM workload traces used by `orbital-inference-sim` (`v0.1`) come from public, peer-reviewed sources:

1. **Real LEO Constellation Ephemeris (`constellation_tle.txt`):**
   - **Source:** CelesTrak GP/TLE element set (`https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=TLE`), 18 real ~540–560 km LEO satellites sampled evenly across orbital planes (RAAN), propagated locally via `sgp4`.
2. **Microsoft Azure LLM Inference Trace (`azure_llm_slice.json`):**
   - **Source:** Patel, P. et al. (2024). *Splitwise: Efficient Generative LLM Inference Using Phase Splitting* (ACM/IEEE ISCA '24).
   - **Repository:** `https://github.com/Azure/AzurePublicDataset` (`AzureLLMInferenceTrace_conv.csv`, 500-request slice).
3. **BurstGPT Production LLM Trace (`burstgpt_slice.json`):**
   - **Source:** Wang, Y. et al. (2024). *BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems*.
   - **Repository:** `https://github.com/HPMLL/BurstGPT` (`BurstGPT_1.csv`, 500-request slice).

Raw archives live in `data/raw/` (gitignored) and are distilled into compact, deterministic JSON/TLE slices by `scripts/prepare_data.py` so anyone can clone and reproduce Paper B-1 offline in seconds.
