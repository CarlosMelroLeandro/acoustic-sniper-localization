"""
Thin wrapper around the Algorithm C solver for use inside Django views.

Uses scipy.optimize.least_squares with method='trf' (Trust Region Reflective),
which is compatible with any number of sensors N >= 4 and supports bounds.
The underlying physics is identical to scenario_simulatorV2.solve().
"""

from __future__ import annotations

import os
import sys
import numpy as np
from scipy.optimize import least_squares

# ── physics helpers (imported from the project solver) ────────────────────────
_SOLVER_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), '..', '..', 'python')
)
if _SOLVER_DIR not in sys.path:
    sys.path.insert(0, _SOLVER_DIR)

from scenario_simulatorV2 import (   # noqa: E402
    sound_speed, mach_angle, unit_vec, normalise, forward,
)


# ─────────────────────────────────────────────────────────────────────────────
# Internal residual function
# ─────────────────────────────────────────────────────────────────────────────

def _residuals(x: np.ndarray, S: np.ndarray, dt_obs: np.ndarray,
               M: float, c: float, theta: float) -> np.ndarray:
    """Residual vector for TRF-based bounded NLS."""
    Z  = x[:3]
    az, el = x[3], x[4]
    U  = unit_vec(np.degrees(az), np.degrees(el))
    return forward(Z, U, S, M) - dt_obs


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_algorithm_c(
    dt_obs:    list[float],
    positions: list[list[float]],
    mach:      float = 2.67,
    tau_c:     float = 25.0,
    n_random:  int   = 60,
    z_bounds:  tuple[float, float] = (-5.0, 30.0),
    el_bounds: tuple[float, float] = (-np.pi / 3, np.pi / 3),
) -> dict:
    """
    Multi-start bounded NLS using TRF — works for N >= 4 sensors.

    Parameters
    ----------
    dt_obs    : Δt_k values [seconds], length N >= 4
    positions : [[x,y,z], …] sensor positions [m], same order as dt_obs
    mach      : bullet Mach number
    tau_c     : air temperature [°C]
    n_random  : number of random restarts
    z_bounds  : (min, max) for shooter height [m]
    el_bounds : (min, max) for bullet elevation angle [rad]

    Returns
    -------
    dict with keys: Z, U, rmse, cond_j, param_std, n_sensors
    """
    if len(dt_obs) < 4:
        raise ValueError(f"Need ≥ 4 sensor events, got {len(dt_obs)}")

    dt_arr = np.asarray(dt_obs,    dtype=float)
    S_arr  = np.asarray(positions, dtype=float)

    c     = sound_speed(tau_c)
    theta = mach_angle(mach)

    lb = np.array([-np.inf, -np.inf, z_bounds[0], -np.pi, el_bounds[0]])
    ub = np.array([ np.inf,  np.inf, z_bounds[1],  np.pi, el_bounds[1]])

    best_res  = None
    best_cost = np.inf
    rng = np.random.default_rng(0)

    # Warm start: centroid of sensor array, east-pointing bullet
    centroid = S_arr.mean(axis=0)
    x0 = np.array([centroid[0], centroid[1], centroid[2], 0.0, 0.0])
    x0 = np.clip(x0, lb, ub)

    try:
        res = least_squares(_residuals, x0,
                            args=(S_arr, dt_arr, mach, c, theta),
                            bounds=(lb, ub), method='trf',
                            xtol=1e-12, ftol=1e-12, max_nfev=10_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res
    except Exception:
        pass

    # Random restarts
    for _ in range(n_random):
        Zr  = np.array([rng.uniform(-800, 800),
                        rng.uniform(-800, 800),
                        rng.uniform(*z_bounds)])
        azr = rng.uniform(-np.pi, np.pi)
        elr = rng.uniform(*el_bounds)
        x0  = np.clip([*Zr, azr, elr], lb, ub)
        try:
            res = least_squares(_residuals, x0,
                                args=(S_arr, dt_arr, mach, c, theta),
                                bounds=(lb, ub), method='trf',
                                xtol=1e-12, ftol=1e-12, max_nfev=10_000)
            if res.cost < best_cost:
                best_cost, best_res = res.cost, res
        except Exception:
            continue

    if best_res is None:
        raise RuntimeError("All NLS restarts failed.")

    x_opt = best_res.x
    Z_est = x_opt[:3]
    U_est = normalise(unit_vec(np.degrees(x_opt[3]), np.degrees(x_opt[4])))
    rmse  = float(np.sqrt(np.mean(best_res.fun ** 2)))

    # Jacobian-based uncertainty (finite differences)
    eps = 1e-6
    f0  = forward(Z_est, U_est, S_arr, mach)
    J   = np.zeros((len(dt_arr), 5))
    for i in range(5):
        xp = x_opt.copy(); xp[i] += eps
        Zp = xp[:3]
        Up = normalise(unit_vec(np.degrees(xp[3]), np.degrees(xp[4])))
        J[:, i] = (forward(Zp, Up, S_arr, mach) - f0) / eps

    try:
        cond_j    = float(np.linalg.cond(J))
        param_std = np.sqrt(np.diag(np.linalg.inv(J.T @ J))).tolist()
    except np.linalg.LinAlgError:
        cond_j    = float('nan')
        param_std = [float('nan')] * 5

    return {
        'Z':         Z_est.tolist(),
        'U':         U_est.tolist(),
        'rmse':      rmse,
        'cond_j':    cond_j,
        'param_std': param_std,
        'n_sensors': len(dt_obs),
    }
