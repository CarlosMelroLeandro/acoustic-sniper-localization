"""
sensitivity_analyzer.py
=======================
Full-factorial Monte Carlo sensitivity study for the smartphone acoustic grid.

Factor grid (34,020 conditions × 200 trials = 6.8M total)
-----------------------------------------------------------
  N          : [4, 6, 8, 10, 12, 16]         — number of sensors
  sigma_sync : [0, 1, 3, 10, 30, 50] ms      — per-sensor clock std
  v          : [800, 850, 900, 950, 1000] m/s — projectile speed
  geometry   : 7 layouts (circ_50/100/200, rect_100/200/500, random_500)
  method     : A, B, C                        — localization method
  P_det      : [0.5, 0.8, 1.0]               — per-sensor detection probability

Fixed parameters
----------------
  sigma_TDOA = 200 µs   (timestamping jitter)
  sigma_pos  = 2.0 m    (GPS noise per coordinate)
  Z_true     = [500, 0, 0.5] m   (500 m standoff)
  U_true     = direction(az=180°, el=0°)  (bullet heading back toward array)
  c          = sound_speed(25°C)

Output
------
  Parquet file with one row per condition.  Key columns:
    rms_2d   — Monte Carlo RMS 2-D error [m]
    bias_2d  — ‖mean(Z_est − Z_true)‖ in 2-D [m]
    crlb_2d  — Cramér–Rao lower bound [m]
    frac_le_100m — fraction of trials achieving ≤ 100 m
    n_valid / n_fail_noise / n_fail_solver
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from geometry_generator import GEOMETRIES
from noise_injector import inject_all
from estimators import (
    sound_speed, unit_vec,
    forward_dt, forward_tdoa,
    solve_A, solve_B, solve_C,
    compute_crlb,
)

__all__ = [
    "run_condition",
    "run_factorial",
    "quick_run",
    "FACTOR_GRID",
]

# ---------------------------------------------------------------------------
# Factor grid
# ---------------------------------------------------------------------------

FACTOR_GRID = {
    "N":          [4, 6, 8, 10, 12, 16],
    "sigma_sync": [0.0, 1e-3, 3e-3, 10e-3, 30e-3, 50e-3],  # seconds
    "v":          [800., 850., 900., 950., 1000.],           # m/s
    "geometry":   list(GEOMETRIES.keys()),                    # 7 names
    "method":     ["A", "B", "C"],
    "P_det":      [0.5, 0.8, 1.0],
}

# Fixed noise parameters
_SIGMA_TDOA = 200e-6   # s
_SIGMA_POS  = 2.0      # m  (GPS noise per coordinate)

# True shooter position and direction (fixed reference scenario)
_Z_TRUE = np.array([500.0, 0.0, 0.5])            # 500 m standoff
_U_TRUE = unit_vec(np.radians(180.0), 0.0)        # bullet heading back toward array


# ---------------------------------------------------------------------------
# Single-condition runner
# ---------------------------------------------------------------------------

def run_condition(
    N: int,
    sigma_sync: float,
    v: float,
    geometry_name: str,
    method: str,
    P_det: float,
    n_trials: int = 200,
    seed: int = 0,
    sigma_tdoa: float = _SIGMA_TDOA,
    sigma_pos: float = _SIGMA_POS,
    Z_true: Optional[np.ndarray] = None,
    U_true: Optional[np.ndarray] = None,
    c: Optional[float] = None,
) -> dict:
    """
    Run n_trials MC trials for one (N, sigma_sync, v, geometry, method, P_det)
    condition and return a summary statistics dictionary.

    Parameters
    ----------
    N            : Number of sensors.
    sigma_sync   : Per-sensor clock offset std [s].
    v            : Projectile speed [m/s].
    geometry_name: Key in GEOMETRIES dict.
    method       : "A", "B", or "C".
    P_det        : Per-sensor detection probability.
    n_trials     : Number of Monte Carlo trials.
    seed         : RNG seed for reproducibility.
    sigma_tdoa   : Timestamping jitter std [s].  Fixed at 200 µs.
    sigma_pos    : GPS position noise std per coordinate [m].
    Z_true       : True shooter position (3,); defaults to [500, 0, 0.5].
    U_true       : True bullet direction (3,); defaults to az=180°, el=0°.
    c            : Sound speed [m/s]; defaults to sound_speed(25°C).

    Returns
    -------
    dict with keys (all floats unless noted):
      N, sigma_sync_ms, v, geometry, method, P_det   — input factors
      n_valid, n_fail_noise, n_fail_solver            — trial counts (int)
      rms_2d, median_2d, p90_2d, p95_2d              — 2-D error stats [m]
      bias_x, bias_y                                  — mean signed error per axis [m]
      bias_2d                                         — ‖mean(Z_est - Z_true)‖ in 2-D [m]
      crlb_2d                                         — CRLB 2-D lower bound [m]
      crlb_ratio                                      — rms_2d / crlb_2d
      frac_le_100m                                    — fraction ≤ 100 m threshold
    """
    if c is None:
        c = sound_speed(25.0)
    if Z_true is None:
        Z_true = _Z_TRUE.copy()
    if U_true is None:
        U_true = _U_TRUE.copy()

    rng = np.random.default_rng(seed)

    # Sensor geometry (fixed for all trials in this condition)
    S = GEOMETRIES[geometry_name](N, seed=seed)

    # True absolute arrival times
    d = np.linalg.norm(S - Z_true, axis=1)
    t_MB_true = d / c
    dt_true   = forward_dt(Z_true, U_true, S, v, c)
    t_SW_true = t_MB_true - dt_true   # Δt = t_MB − t_SW

    # CRLB at true parameters (uses full sensor array, before dropout)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        crlb = compute_crlb(S, Z_true, U_true, v, c, sigma_sync, sigma_tdoa)
    crlb_2d = float(crlb[f"rms_2d_{method}"])

    errors_2d   = []
    errors_x    = []   # signed error in x
    errors_y    = []   # signed error in y
    n_fail_noise  = 0
    n_fail_solver = 0

    for _ in range(n_trials):
        obs = inject_all(
            t_MB_true, t_SW_true, S,
            sigma_sync, sigma_tdoa, sigma_pos, P_det, rng,
        )
        if not obs["valid"]:
            n_fail_noise += 1
            continue

        R_obs       = obs["R_obs"]
        delta_t_obs = obs["delta_t_obs"]
        tdoa_obs    = obs["tdoa_obs"]

        try:
            if method == "A":
                Z_est, _iters = solve_A(tdoa_obs, R_obs, c)
            elif method == "B":
                Z_est, _U_est, _cond = solve_B(delta_t_obs, R_obs, v, c)
            else:  # "C"
                Z_est, _U_est, ok = solve_C(
                    delta_t_obs, tdoa_obs, R_obs, v, c,
                    sigma_sync, sigma_tdoa,
                )
                if not ok:
                    n_fail_solver += 1
                    continue

            err = float(np.linalg.norm(Z_est[:2] - Z_true[:2]))
            # Discard clearly diverged solutions (> 10 km)
            if err < 10_000.0:
                errors_2d.append(err)
                errors_x.append(float(Z_est[0] - Z_true[0]))
                errors_y.append(float(Z_est[1] - Z_true[1]))
            else:
                n_fail_solver += 1
        except Exception:
            n_fail_solver += 1

    n_valid = len(errors_2d)
    row: dict = {
        "N":            N,
        "sigma_sync_ms": round(sigma_sync * 1e3, 6),
        "v":            v,
        "geometry":     geometry_name,
        "method":       method,
        "P_det":        P_det,
        "n_valid":      n_valid,
        "n_fail_noise": n_fail_noise,
        "n_fail_solver": n_fail_solver,
        "crlb_2d":      crlb_2d,
    }

    if n_valid == 0:
        row.update({
            "rms_2d":       np.nan,
            "median_2d":    np.nan,
            "p90_2d":       np.nan,
            "p95_2d":       np.nan,
            "bias_x":       np.nan,
            "bias_y":       np.nan,
            "bias_2d":      np.nan,
            "crlb_ratio":   np.nan,
            "frac_le_100m": 0.0,
        })
        return row

    arr    = np.array(errors_2d)
    arr_x  = np.array(errors_x)
    arr_y  = np.array(errors_y)
    rms_2d = float(np.sqrt(np.mean(arr ** 2)))
    bias_x = float(np.mean(arr_x))
    bias_y = float(np.mean(arr_y))
    bias_2d = float(np.sqrt(bias_x ** 2 + bias_y ** 2))

    row.update({
        "rms_2d":       rms_2d,
        "median_2d":    float(np.median(arr)),
        "p90_2d":       float(np.percentile(arr, 90)),
        "p95_2d":       float(np.percentile(arr, 95)),
        "bias_x":       bias_x,
        "bias_y":       bias_y,
        "bias_2d":      bias_2d,
        "crlb_ratio":   rms_2d / max(crlb_2d, 1e-9),
        "frac_le_100m": float(np.mean(arr <= 100.0)),
    })
    return row


# ---------------------------------------------------------------------------
# Full factorial runner
# ---------------------------------------------------------------------------

def run_factorial(
    n_trials: int = 200,
    n_jobs: int = -1,
    output_dir: str = ".",
    seed_base: int = 0,
    sigma_tdoa: float = _SIGMA_TDOA,
    sigma_pos: float = _SIGMA_POS,
    Z_true: Optional[np.ndarray] = None,
    U_true: Optional[np.ndarray] = None,
    c: Optional[float] = None,
    verbose: int = 10,
) -> tuple[pd.DataFrame, Path]:
    """
    Run all 34,020 conditions and save results to a Parquet file.

    Parameters
    ----------
    n_trials   : MC trials per condition (default 200).
    n_jobs     : joblib parallelism (-1 = all CPUs).
    output_dir : Directory for the output Parquet file.
    seed_base  : Base seed; condition i gets seed seed_base + i.
    verbose    : joblib verbosity (0 = silent, 10 = progress).

    Returns
    -------
    (DataFrame, Path)  — full results table and path to saved Parquet.
    """
    # Build condition list
    conditions = list(itertools.product(
        FACTOR_GRID["N"],
        FACTOR_GRID["sigma_sync"],
        FACTOR_GRID["v"],
        FACTOR_GRID["geometry"],
        FACTOR_GRID["method"],
        FACTOR_GRID["P_det"],
    ))
    n_cond = len(conditions)
    print(f"run_factorial: {n_cond} conditions × {n_trials} trials = "
          f"{n_cond * n_trials:,} total trials")

    def _worker(idx: int) -> dict:
        N, ss, v, geo, meth, pd_ = conditions[idx]
        return run_condition(
            N, ss, v, geo, meth, pd_,
            n_trials=n_trials,
            seed=seed_base + idx,
            sigma_tdoa=sigma_tdoa,
            sigma_pos=sigma_pos,
            Z_true=Z_true,
            U_true=U_true,
            c=c,
        )

    rows = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_worker)(i) for i in range(n_cond)
    )

    df = pd.DataFrame(rows)

    out_path = Path(output_dir) / "factorial_results.parquet"
    df.to_parquet(out_path, index=False)
    print(f"run_factorial: saved {len(df)} rows → {out_path}")
    return df, out_path


# ---------------------------------------------------------------------------
# Pareto / acceptance analysis helpers
# ---------------------------------------------------------------------------

def pareto_table(df: pd.DataFrame, threshold: float = 100.0) -> pd.DataFrame:
    """
    Return rows where ≥ 90% of valid trials achieve error ≤ threshold [m].

    Excludes conditions with n_valid < 10 (too few trials to judge).
    """
    mask = (df["frac_le_100m"] >= 0.9) & (df["n_valid"] >= 10)
    return df[mask].sort_values("rms_2d").reset_index(drop=True)


def acceptance_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group by (N, method, geometry) and report mean rms_2d and acceptance fraction.
    """
    return (
        df.groupby(["N", "method", "geometry"])
        .agg(
            mean_rms_2d=("rms_2d", "mean"),
            mean_frac_le_100m=("frac_le_100m", "mean"),
            n_conditions=("rms_2d", "count"),
        )
        .sort_values("mean_rms_2d")
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Quick smoke-test (5 conditions × 20 trials)
# ---------------------------------------------------------------------------

def quick_run(n_trials: int = 20) -> list[dict]:
    """
    Run 5 representative conditions to verify the pipeline end-to-end.

    Typical execution: < 30 seconds on a modern laptop.
    """
    sample = [
        # (N, sigma_sync[s], v[m/s], geometry, method, P_det)
        (8,  1e-3,   900., "circ_100", "C", 0.8),   # recommended config
        (8,  10e-3,  900., "circ_100", "B", 0.8),   # high sync, fallback B
        (6,  1e-3,   900., "circ_50",  "A", 1.0),   # small array, method A
        (16, 50e-3,  800., "rect_500", "C", 0.5),   # challenging: slow round, sparse
        (4,  0.0,    950., "circ_200", "B", 1.0),   # minimal sensors, noise-free
    ]
    results = []
    for N, ss, v, geo, meth, pd_ in sample:
        r = run_condition(N, ss, v, geo, meth, pd_, n_trials=n_trials, seed=42)
        rms = f"{r['rms_2d']:.1f} m" if not np.isnan(r["rms_2d"]) else "—"
        crlb = f"{r['crlb_2d']:.1f} m"
        print(
            f"  N={N:2d}  σ_sync={ss*1e3:5.1f}ms  v={v:.0f}  "
            f"{geo:<12}  {meth}  P_det={pd_}  "
            f"RMS={rms:>8}  CRLB={crlb:>8}  "
            f"valid={r['n_valid']}/{n_trials}"
        )
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# CLI / self-test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("=== sensitivity_analyzer quick_run ===")
    results = quick_run(n_trials=20)

    # Verify at least 3 of 5 conditions produced valid results
    n_ok = sum(1 for r in results if r["n_valid"] > 0)
    assert n_ok >= 3, f"Too few valid conditions: {n_ok}/5"

    # Recommended config (index 0) should achieve RMS < 500 m
    rms_rec = results[0]["rms_2d"]
    if not np.isnan(rms_rec):
        assert rms_rec < 500.0, f"Recommended config RMS too large: {rms_rec:.1f} m"

    print(f"\n{n_ok}/5 conditions produced valid results.")
    print("sensitivity_analyzer: self-test OK")
