"""
run_extended_mc.py
==================
Monte Carlo study of extended inverse-problem calibration.

Factor grid
-----------
  configs  : Base, C1, C2, C3, C4           (5)
  sigma_t  : 50e-6, 200e-6, 500e-6  [s]     (3)
  P_det    : 1.0, 0.8                        (2)
  trials   : 100 per condition

  Total    : 5 × 3 × 2 × 100 = 3,000 trial evaluations

Array & true parameters
-----------------------
  N=7, circular R=200 m
  Z_true = [500, 0, 0.5] m
  U_true = az=180°, el=0°
  M_true = 2.67, w_true = [3, -1.5, 0] m/s
  σ_GPS  = 2 m  (sensor GPS noise seen by the estimator)
  c      = sound_speed(25°C)

Output
------
  results/extended_mc_results.parquet — one row per condition (30 rows)
  results/extended_mc_trials.parquet  — one row per trial (3000 rows)
"""

import sys
import time
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

# Make sure the python/ directory is on the path
sys.path.insert(0, str(Path(__file__).parent))

from estimators import sound_speed, unit_vec
from geometry_generator import circular_array
from extended_calibrator import (
    extended_forward_dt,
    solve_multistart,
    jacobian_at,
    condition_number,
    param_uncertainties,
    CONFIG_SPECS,
    _unpack,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

C0       = sound_speed(25.0)
N_SENS   = 7
R_ARR    = 200.0
Z_TRUE   = np.array([500.0, 0.0, 0.5])
U_TRUE   = unit_vec(np.radians(180.0), 0.0)
M_TRUE   = 2.67
W_TRUE   = np.array([3.0, -1.5, 0.0])
SIGMA_GPS = 2.0          # std-dev of GPS position error seen by estimator [m]
N_TRIALS = 100
LAMBDA   = 1.0           # Tikhonov regularization strength

SIGMA_T_VALS = [50e-6, 200e-6, 500e-6]
PDET_VALS    = [1.0, 0.8]
CONFIGS      = list(CONFIG_SPECS.keys())

OUT_DIR = Path(__file__).parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# True sensor positions (fixed geometry, no GPS noise in simulation truth)
S_TRUE = circular_array(N_SENS, R_ARR)

# Noiseless observations with TRUE extended parameters
DT_TRUE_FULL = extended_forward_dt(Z_TRUE, U_TRUE, S_TRUE, M_TRUE, C0, W_TRUE)


# ---------------------------------------------------------------------------
# Single-trial function
# ---------------------------------------------------------------------------

def run_trial(config: str, sigma_t: float, P_det: float,
              trial_idx: int, seed: int) -> dict:
    """Run one MC trial. Returns a dict of per-trial results."""
    rng = np.random.default_rng(seed)

    # 1. Inject noise into observations
    N = N_SENS
    eps = rng.normal(0.0, sigma_t, N)
    dt_obs = DT_TRUE_FULL + eps
    dt_obs = np.maximum(dt_obs, 1e-7)

    # 2. Sensor dropout
    if P_det < 1.0:
        mask = rng.random(N) < P_det
        if mask.sum() < 4:
            # Too few sensors — record failure
            return {
                "config": config, "sigma_t_us": sigma_t * 1e6,
                "P_det": P_det, "trial": trial_idx,
                "ok": False, "dropout": True,
                "err_2d": np.nan, "err_3d": np.nan,
                "err_M": np.nan, "err_wx": np.nan,
                "err_wy": np.nan, "err_wz": np.nan,
                "err_dS0": np.nan, "err_dS1": np.nan,
                "kappa": np.nan, "n_ok_starts": 0,
            }
        idx_active = np.where(mask)[0]
    else:
        idx_active = np.arange(N)

    dt_obs_act = dt_obs[idx_active]

    # 3. GPS-noisy sensor positions for the estimator
    S_gps = S_TRUE[idx_active] + rng.normal(0.0, SIGMA_GPS, (len(idx_active), 3))

    # 4. Warm start near truth (with ±20% position perturbation)
    Z_warm = Z_TRUE + rng.normal(0.0, 50.0, 3)
    Z_warm[2] = np.clip(Z_warm[2], 0.1, 10.0)
    az_warm = np.radians(180.0) + rng.normal(0.0, 0.3)
    el_warm = rng.normal(0.0, 0.1)

    # 5. Multi-start solve
    x_best, cost, ok, n_ok = solve_multistart(
        dt_obs_act, S_gps, C0, config,
        Z_warm=Z_warm, az_warm=az_warm, el_warm=el_warm,
        lambda_reg=LAMBDA, rng=rng,
    )

    # 6. Extract solution
    p = _unpack(x_best, config, C0)
    Z_est = p["Z"]
    err_2d = float(np.linalg.norm(Z_est[:2] - Z_TRUE[:2]))
    err_3d = float(np.linalg.norm(Z_est - Z_TRUE))

    err_M  = float(abs(p["M"]  - M_TRUE)) if "M"  in CONFIG_SPECS[config]["extra_params"] else np.nan
    err_wx = float(abs(p["w"][0] - W_TRUE[0])) if "wx" in CONFIG_SPECS[config]["extra_params"] else np.nan
    err_wy = float(abs(p["w"][1] - W_TRUE[1])) if "wy" in CONFIG_SPECS[config]["extra_params"] else np.nan
    err_wz = float(abs(p["w"][2] - W_TRUE[2])) if "wz" in CONFIG_SPECS[config]["extra_params"] else np.nan

    has_dS = any(e.startswith("dS") for e in CONFIG_SPECS[config]["extra_params"])
    err_dS0 = float(np.linalg.norm(p["dS"][0])) if has_dS else np.nan
    err_dS1 = float(np.linalg.norm(p["dS"][1])) if has_dS else np.nan

    # 7. Condition number at solution (skip for Base to save time)
    if config != "Base":
        try:
            J = jacobian_at(x_best, dt_obs_act, S_gps, C0, config, LAMBDA)
            kappa = condition_number(J)
        except Exception:
            kappa = np.nan
    else:
        kappa = np.nan

    return {
        "config": config, "sigma_t_us": sigma_t * 1e6,
        "P_det": P_det, "trial": trial_idx,
        "ok": ok, "dropout": False,
        "err_2d": err_2d, "err_3d": err_3d,
        "err_M": err_M, "err_wx": err_wx,
        "err_wy": err_wy, "err_wz": err_wz,
        "err_dS0": err_dS0, "err_dS1": err_dS1,
        "kappa": kappa, "n_ok_starts": n_ok,
    }


# ---------------------------------------------------------------------------
# Condition-level aggregation
# ---------------------------------------------------------------------------

def aggregate_condition(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    valid = df[df["ok"] & ~df["dropout"]]
    n_valid = len(valid)
    n_total = len(df)

    def rms(col):
        v = valid[col].dropna()
        return float(np.sqrt(np.mean(v**2))) if len(v) > 0 else np.nan

    def med(col):
        v = valid[col].dropna()
        return float(np.median(v)) if len(v) > 0 else np.nan

    def bias(col):
        v = valid[col].dropna()
        return float(np.mean(v)) if len(v) > 0 else np.nan

    return {
        "config":      rows[0]["config"],
        "sigma_t_us":  rows[0]["sigma_t_us"],
        "P_det":       rows[0]["P_det"],
        "n_valid":     n_valid,
        "n_total":     n_total,
        "success_rate": n_valid / n_total if n_total > 0 else 0.0,
        "frac_le_5m":  float((valid["err_2d"] <= 5).mean()) if n_valid > 0 else 0.0,
        "frac_le_50m": float((valid["err_2d"] <= 50).mean()) if n_valid > 0 else 0.0,
        "frac_le_100m":float((valid["err_2d"] <= 100).mean()) if n_valid > 0 else 0.0,
        "rms_2d":      rms("err_2d"),
        "med_2d":      med("err_2d"),
        "rms_3d":      rms("err_3d"),
        "rms_M":       rms("err_M"),
        "bias_M":      bias("err_M"),
        "rms_wx":      rms("err_wx"),
        "rms_wy":      rms("err_wy"),
        "rms_wz":      rms("err_wz"),
        "rms_dS0":     rms("err_dS0"),
        "rms_dS1":     rms("err_dS1"),
        "med_kappa":   med("kappa"),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()

    # --- Profile C4 speed on a single trial first ---
    print("Profiling C4 (single trial)...", flush=True)
    t_p = time.time()
    run_trial("C4", 200e-6, 1.0, 0, seed=999)
    t_c4 = time.time() - t_p
    n_conditions = len(CONFIGS) * len(SIGMA_T_VALS) * len(PDET_VALS)
    n_trials_total = n_conditions * N_TRIALS
    print(f"  C4 trial time: {t_c4:.2f}s")
    print(f"  Total trials: {n_trials_total}")
    print(f"  Est. wall time (n_jobs=4): {t_c4 * n_trials_total / 4 / 60:.1f} min", flush=True)

    # --- Build all trial specs ---
    specs = []
    for config, sigma_t, P_det in itertools.product(CONFIGS, SIGMA_T_VALS, PDET_VALS):
        for trial in range(N_TRIALS):
            # Unique seed per (config, sigma_t, P_det, trial)
            seed = hash((config, sigma_t, P_det, trial)) & 0xFFFFFFFF
            specs.append((config, sigma_t, P_det, trial, seed))

    print(f"\nLaunching {len(specs)} trials on 4 cores...", flush=True)
    results = Parallel(n_jobs=4, verbose=5, prefer="processes")(
        delayed(run_trial)(*s) for s in specs
    )

    # --- Save raw trials ---
    df_trials = pd.DataFrame(results)
    path_trials = OUT_DIR / "extended_mc_trials.parquet"
    df_trials.to_parquet(path_trials, index=False)
    print(f"\nTrials saved: {path_trials}  shape={df_trials.shape}")

    # --- Aggregate per condition ---
    cond_rows = []
    for config, sigma_t, P_det in itertools.product(CONFIGS, SIGMA_T_VALS, PDET_VALS):
        subset = [
            r for r in results
            if r["config"] == config
            and abs(r["sigma_t_us"] - sigma_t * 1e6) < 1e-3
            and abs(r["P_det"] - P_det) < 1e-9
        ]
        cond_rows.append(aggregate_condition(subset))

    df_cond = pd.DataFrame(cond_rows)
    path_cond = OUT_DIR / "extended_mc_results.parquet"
    df_cond.to_parquet(path_cond, index=False)

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed/60:.1f} min ===")
    print(f"Condition table saved: {path_cond}  shape={df_cond.shape}")
    print()

    # --- Summary table ---
    print(df_cond[["config","sigma_t_us","P_det",
                   "n_valid","rms_2d","frac_le_100m",
                   "med_kappa","rms_M","rms_wx","rms_wy"]].to_string(index=False))


if __name__ == "__main__":
    main()
