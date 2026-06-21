"""Wrapper to run the full factorial and print a summary on completion."""
import time
import sys
from pathlib import Path

t_start = time.time()
print("Starting full factorial run...", flush=True)

from sensitivity_analyzer import run_factorial, pareto_table, acceptance_summary
import pandas as pd
import numpy as np

_ROOT = Path(__file__).parent.parent

df, path = run_factorial(
    n_trials=200,
    n_jobs=4,
    output_dir=str(_ROOT / "results"),
    seed_base=0,
    verbose=5,
)

elapsed = time.time() - t_start
print(f"\n=== Run complete in {elapsed/60:.1f} min ===")
print(f"Saved: {path}")
print(f"Shape: {df.shape}")

# Acceptance summary
print("\n--- Conditions meeting >=90% frac_le_100m ---")
pareto = pareto_table(df)
print(f"  {len(pareto)} / {len(df)} conditions pass acceptance (≥90% trials ≤ 100 m)")
if len(pareto):
    print(pareto[["N","sigma_sync_ms","v","geometry","method","P_det",
                   "rms_2d","crlb_2d","frac_le_100m","n_valid"]].head(20).to_string(index=False))

# Top configs by factor
print("\n--- Best geometry × method (mean RMS, averaged over N/sigma/v/P_det) ---")
agg = df.groupby(["geometry","method"])["rms_2d"].mean().unstack().round(1)
print(agg.to_string())

print("\n--- RMS by N and method (mean over all other factors) ---")
agg2 = df.groupby(["N","method"])["rms_2d"].mean().unstack().round(1)
print(agg2.to_string())

print("\n--- RMS by sigma_sync_ms and method ---")
agg3 = df.groupby(["sigma_sync_ms","method"])["rms_2d"].mean().unstack().round(1)
print(agg3.to_string())

print("\nDone.")
