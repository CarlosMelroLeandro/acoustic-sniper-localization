"""
extended_calibrator.py
======================
Extended inverse-problem calibration for acoustic sniper localization.

Extends the baseline (Z, U) estimator with optional co-estimation of:
  C1 — Mach number M
  C2 — horizontal wind vector (wx, wy, wz)
  C3 — GPS position offsets for 2 sensors (ΔS0, ΔS1)
  C4 — combined M + wind + sensor offsets

Forward model with extensions
------------------------------
  Δt_k = (‖S_k_eff − Z‖ / c_eff_k) · max(0, 1 − sin(θ_M + γ_k))

  S_k_eff   = S_k_GPS + ΔS_k          (sensor position correction)
  θ_M       = arcsin(c / v)  where v = M · c
  c_eff_k   = c + w · n̂_k            (wind correction, first-order)
  n̂_k       = (S_k_eff − Z) / ‖S_k_eff − Z‖

Solver
------
  scipy.optimize.least_squares(method='trf') with Tikhonov pseudo-residuals
  and multi-start (n_starts random initializations).

Parameter vector layout (see CONFIG_SPECS)
------------------------------------------
  Base: [Zx, Zy, Zz, az, el]                             dim=5
  C1:   [Zx, Zy, Zz, az, el, M]                          dim=6
  C2:   [Zx, Zy, Zz, az, el, wx, wy, wz]                 dim=8
  C3:   [Zx, Zy, Zz, az, el, dS0x,dS0y,dS0z,
                              dS1x,dS1y,dS1z]             dim=11
  C4:   [Zx, Zy, Zz, az, el, M, wx, wy, wz,
                              dS0x,dS0y,dS0z,
                              dS1x,dS1y,dS1z]             dim=15
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from typing import Optional, Tuple
from estimators import sound_speed, unit_vec, mach_angle

__all__ = [
    "extended_forward_dt",
    "make_cost_fn",
    "solve_extended",
    "solve_multistart",
    "jacobian_at",
    "condition_number",
    "CONFIG_SPECS",
]

# ---------------------------------------------------------------------------
# Configuration registry
# ---------------------------------------------------------------------------

CONFIG_SPECS: dict = {
    "Base": {
        "extra_params": [],
        "dim": 5,
        "n_starts": 30,
    },
    "C1": {
        "extra_params": ["M"],
        "dim": 6,
        "n_starts": 30,
    },
    "C2": {
        "extra_params": ["wx", "wy", "wz"],
        "dim": 8,
        "n_starts": 30,
    },
    "C3": {
        "extra_params": ["dS0x", "dS0y", "dS0z", "dS1x", "dS1y", "dS1z"],
        "dim": 11,
        "n_starts": 40,
    },
    "C4": {
        "extra_params": ["M", "wx", "wy", "wz",
                         "dS0x", "dS0y", "dS0z", "dS1x", "dS1y", "dS1z"],
        "dim": 15,
        "n_starts": 40,
    },
}

# Tikhonov priors: (mean, sigma)
PRIORS: dict = {
    "M":    (2.67, 0.30),
    "wx":   (0.0,  5.0),
    "wy":   (0.0,  5.0),
    "wz":   (0.0,  2.0),
    "dS0x": (0.0,  2.0),
    "dS0y": (0.0,  2.0),
    "dS0z": (0.0,  0.5),
    "dS1x": (0.0,  2.0),
    "dS1y": (0.0,  2.0),
    "dS1z": (0.0,  0.5),
}

# Parameter bounds: [lower, upper]
BOUNDS_MAP: dict = {
    "Zx": (-np.inf,  np.inf),
    "Zy": (-np.inf,  np.inf),
    "Zz": (-5.0,     50.0),
    "az": (-np.pi,   np.pi),
    "el": (-np.pi/3, np.pi/3),
    "M":  (1.5,      4.0),
    "wx": (-15.0,    15.0),
    "wy": (-15.0,    15.0),
    "wz": (-5.0,     5.0),
    "dS0x": (-10.0,  10.0),
    "dS0y": (-10.0,  10.0),
    "dS0z": (-3.0,   3.0),
    "dS1x": (-10.0,  10.0),
    "dS1y": (-10.0,  10.0),
    "dS1z": (-3.0,   3.0),
}

_BASE_PARAMS = ["Zx", "Zy", "Zz", "az", "el"]


def _param_names(config: str) -> list[str]:
    return _BASE_PARAMS + CONFIG_SPECS[config]["extra_params"]


def _pack(Z: np.ndarray, az: float, el: float,
          M: float = 2.67,
          wx: float = 0.0, wy: float = 0.0, wz: float = 0.0,
          dS: Optional[np.ndarray] = None,
          config: str = "Base") -> np.ndarray:
    """Pack solver parameters into a vector for the given config."""
    x = [Z[0], Z[1], Z[2], az, el]
    extras = CONFIG_SPECS[config]["extra_params"]
    vals = {"M": M, "wx": wx, "wy": wy, "wz": wz}
    if dS is not None:
        vals["dS0x"] = dS[0, 0]; vals["dS0y"] = dS[0, 1]; vals["dS0z"] = dS[0, 2]
        vals["dS1x"] = dS[1, 0]; vals["dS1y"] = dS[1, 1]; vals["dS1z"] = dS[1, 2]
    else:
        for k in ["dS0x","dS0y","dS0z","dS1x","dS1y","dS1z"]:
            vals[k] = 0.0
    for e in extras:
        x.append(vals[e])
    return np.array(x, dtype=float)


def _unpack(x: np.ndarray, config: str, c_base: float) -> dict:
    """Unpack parameter vector into named values."""
    out = {"Z": x[:3].copy(), "az": x[3], "el": x[4],
           "M": 2.67, "w": np.zeros(3),
           "dS": np.zeros((2, 3))}
    extras = CONFIG_SPECS[config]["extra_params"]
    idx = 5
    for e in extras:
        if e == "M":
            out["M"] = x[idx]; idx += 1
        elif e == "wx":
            out["w"][0] = x[idx]; idx += 1
        elif e == "wy":
            out["w"][1] = x[idx]; idx += 1
        elif e == "wz":
            out["w"][2] = x[idx]; idx += 1
        elif e == "dS0x":
            out["dS"][0, 0] = x[idx]; idx += 1
        elif e == "dS0y":
            out["dS"][0, 1] = x[idx]; idx += 1
        elif e == "dS0z":
            out["dS"][0, 2] = x[idx]; idx += 1
        elif e == "dS1x":
            out["dS"][1, 0] = x[idx]; idx += 1
        elif e == "dS1y":
            out["dS"][1, 1] = x[idx]; idx += 1
        elif e == "dS1z":
            out["dS"][1, 2] = x[idx]; idx += 1
    out["U"] = unit_vec(out["az"], out["el"])
    out["v"] = out["M"] * c_base
    return out


# ---------------------------------------------------------------------------
# Extended forward model
# ---------------------------------------------------------------------------

def extended_forward_dt(
    Z: np.ndarray,
    U: np.ndarray,
    S_gps: np.ndarray,
    M: float,
    c: float,
    w: np.ndarray,
    dS_calib: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extended Δt forward model.

    Parameters
    ----------
    Z       : (3,)   Shooter position.
    U       : (3,)   Bullet direction unit vector.
    S_gps   : (N,3)  GPS sensor positions (possibly noisy).
    M       : float  Mach number.
    c       : float  Base sound speed [m/s].
    w       : (3,)   Wind vector [m/s].
    dS_calib: (2,3) or None  Position corrections for sensors 0 and 1.

    Returns
    -------
    dt : (N,)  Predicted Δt per sensor [s].
    """
    S = S_gps.copy()
    if dS_calib is not None:
        S[0] += dS_calib[0]
        S[1] += dS_calib[1]

    diffs = S - Z                              # (N,3)
    r = np.linalg.norm(diffs, axis=1)         # (N,)
    r = np.maximum(r, 1e-6)
    n_hat = diffs / r[:, np.newaxis]          # (N,3) unit vecs shooter→sensor

    # Wind-corrected effective sound speed per sensor
    c_eff = c + n_hat @ w                     # (N,)
    c_eff = np.maximum(c_eff, c * 0.1)        # physical floor

    v = M * c                                 # bullet speed
    theta = np.arcsin(np.clip(c / v, 0.0, 1.0))

    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    q = np.maximum(1.0 - np.sin(theta + gamma), 0.0)

    return r * q / c_eff


# ---------------------------------------------------------------------------
# Cost function factory
# ---------------------------------------------------------------------------

def make_cost_fn(
    delta_t_obs: np.ndarray,
    S_gps: np.ndarray,
    c: float,
    config: str,
    lambda_reg: float = 1.0,
):
    """
    Returns a residuals(x) callable for use with scipy least_squares.

    Residuals = data residuals (weighted by 1/σ_obs) + Tikhonov terms.
    sigma_obs is absorbed into the data residuals (we use unit weights for
    the data; Tikhonov terms scale relative to data).
    """
    extras = CONFIG_SPECS[config]["extra_params"]

    def residuals(x: np.ndarray) -> np.ndarray:
        p = _unpack(x, config, c)
        pred = extended_forward_dt(
            p["Z"], p["U"], S_gps,
            p["M"], c, p["w"],
            dS_calib=p["dS"] if any(e.startswith("dS") for e in extras) else None,
        )
        r_data = pred - delta_t_obs                     # (N,) data residuals

        # Tikhonov pseudo-residuals for extra parameters
        r_reg = []
        idx = 5
        for e in extras:
            mu, sigma = PRIORS[e]
            r_reg.append(lambda_reg * (x[idx] - mu) / sigma)
            idx += 1

        if r_reg:
            return np.concatenate([r_data, np.array(r_reg)])
        return r_data

    return residuals


# ---------------------------------------------------------------------------
# Single-start solver
# ---------------------------------------------------------------------------

def _bounds_for_config(config: str):
    """Return (lb, ub) arrays for TRF bounds."""
    names = _param_names(config)
    lb = np.array([BOUNDS_MAP[n][0] for n in names])
    ub = np.array([BOUNDS_MAP[n][1] for n in names])
    return lb, ub


def solve_extended(
    delta_t_obs: np.ndarray,
    S_gps: np.ndarray,
    c: float,
    config: str,
    x0: np.ndarray,
    lambda_reg: float = 1.0,
) -> Tuple[np.ndarray, float, bool]:
    """
    Single-start TRF solve.

    Returns
    -------
    x_sol : parameter vector at solution
    cost  : 0.5 * ‖residuals‖²
    ok    : bool  True on convergence
    """
    fn = make_cost_fn(delta_t_obs, S_gps, c, config, lambda_reg)
    lb, ub = _bounds_for_config(config)
    x0_clipped = np.clip(x0, lb, ub)

    try:
        res = least_squares(
            fn, x0_clipped,
            method="trf",
            bounds=(lb, ub),
            xtol=1e-5, ftol=1e-5, max_nfev=1000,
        )
        return res.x.copy(), float(res.cost), res.success or res.cost < 1.0
    except Exception:
        return x0_clipped.copy(), np.inf, False


# ---------------------------------------------------------------------------
# Multi-start solver
# ---------------------------------------------------------------------------

def _random_x0(
    Z_center: np.ndarray,
    config: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a random initial parameter vector."""
    # Perturb around a rough shooter estimate with wide spread
    Zx = Z_center[0] + rng.uniform(-200, 200)
    Zy = Z_center[1] + rng.uniform(-200, 200)
    Zz = rng.uniform(0.0, 5.0)
    az = rng.uniform(-np.pi, np.pi)
    el = rng.uniform(-np.pi / 4, np.pi / 4)
    extras = CONFIG_SPECS[config]["extra_params"]
    extra_vals = []
    for e in extras:
        mu, sigma = PRIORS[e]
        extra_vals.append(float(rng.normal(mu, sigma * 0.5)))
    x0 = np.array([Zx, Zy, Zz, az, el] + extra_vals)
    lb, ub = _bounds_for_config(config)
    return np.clip(x0, lb, ub)


def solve_multistart(
    delta_t_obs: np.ndarray,
    S_gps: np.ndarray,
    c: float,
    config: str,
    Z_warm: Optional[np.ndarray] = None,
    az_warm: float = np.pi,
    el_warm: float = 0.0,
    lambda_reg: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float, bool, int]:
    """
    Multi-start TRF minimization.

    Always includes the warm-start as the first initial point.

    Returns
    -------
    x_best  : best parameter vector found
    cost    : cost at best solution
    ok      : True if at least one start converged
    n_ok    : number of successful starts
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if Z_warm is None:
        Z_warm = np.array([0.0, 0.0, 0.5])

    n_starts = CONFIG_SPECS[config]["n_starts"]
    extras = CONFIG_SPECS[config]["extra_params"]

    # Build warm-start x0
    x_warm = _pack(Z_warm, az_warm, el_warm, config=config)

    best_x, best_cost, best_ok = x_warm.copy(), np.inf, False
    n_ok = 0

    for i in range(n_starts):
        if i == 0:
            x0 = x_warm.copy()
        else:
            x0 = _random_x0(Z_warm, config, rng)

        x_sol, cost, ok = solve_extended(
            delta_t_obs, S_gps, c, config, x0, lambda_reg
        )
        if ok:
            n_ok += 1
        if cost < best_cost:
            best_x, best_cost, best_ok = x_sol, cost, ok

    return best_x, best_cost, best_ok, n_ok


# ---------------------------------------------------------------------------
# Jacobian and identifiability
# ---------------------------------------------------------------------------

def jacobian_at(
    x: np.ndarray,
    delta_t_obs: np.ndarray,
    S_gps: np.ndarray,
    c: float,
    config: str,
    lambda_reg: float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Numerical Jacobian of the residuals vector at x.
    Returns J of shape (n_residuals, dim).
    """
    fn = make_cost_fn(delta_t_obs, S_gps, c, config, lambda_reg)
    r0 = fn(x)
    n_res = len(r0)
    dim = len(x)
    J = np.zeros((n_res, dim))
    for i in range(dim):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        J[:, i] = (fn(xp) - fn(xm)) / (2 * eps)
    return J


def condition_number(J: np.ndarray) -> float:
    """Condition number κ(J) = σ_max / σ_min."""
    sv = np.linalg.svd(J, compute_uv=False)
    if sv[-1] < 1e-15:
        return np.inf
    return float(sv[0] / sv[-1])


def param_uncertainties(J: np.ndarray) -> np.ndarray:
    """
    Estimated parameter std-devs from (JᵀJ)⁻¹ diagonal.
    Returns (dim,) array; inf where unidentifiable.
    """
    JtJ = J.T @ J
    try:
        cov = np.linalg.inv(JtJ + 1e-30 * np.eye(JtJ.shape[0]))
        diag = np.diag(cov)
        diag = np.where(diag < 0, np.inf, diag)
        return np.sqrt(diag)
    except np.linalg.LinAlgError:
        return np.full(J.shape[1], np.inf)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from geometry_generator import circular_array

    c0 = sound_speed(25.0)
    N = 7
    S_true = circular_array(N, R=200.0)
    Z_true = np.array([500.0, 0.0, 0.5])
    U_true = unit_vec(np.radians(180.0), 0.0)
    M_true = 2.67
    w_true = np.array([3.0, -1.5, 0.0])

    # Generate noiseless data with wind
    dt_true = extended_forward_dt(Z_true, U_true, S_true, M_true, c0, w_true)
    print(f"dt_true = {dt_true.round(5)}")

    for cfg in CONFIG_SPECS:
        x_best, cost, ok, n_ok = solve_multistart(
            dt_true, S_true, c0, cfg,
            Z_warm=np.array([400.0, 50.0, 1.0]),
            az_warm=np.radians(175.0),
            rng=np.random.default_rng(42),
        )
        p = _unpack(x_best, cfg, c0)
        err_2d = float(np.linalg.norm(p["Z"][:2] - Z_true[:2]))
        print(f"{cfg}: 2D err={err_2d:.1f} m  cost={cost:.4f}  ok={ok}  n_ok={n_ok}/{CONFIG_SPECS[cfg]['n_starts']}")
