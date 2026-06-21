"""
estimators.py
=============
Forward models, localization solvers, and CRLB computation for the
smartphone acoustic grid feasibility study.

Physics convention (matches sniper_localizationV2.py / scenario_simulatorV2.py)
---
  Δt_k = (‖R_k − Z‖ / c) · [1 − sin(θ_M + γ_k)]

  θ_M = arcsin(c / v)                          (Mach cone half-angle)
  γ_k = arccos( (R_k − Z)ᵀ û / ‖R_k − Z‖ )   (sensor–trajectory angle)

  TDOA_k_ref = (‖R_k − Z‖ − ‖R_ref − Z‖) / c  (muzzle-blast only)

Solvers
-------
  Method A : TDOA linearized Taylor solver — estimates Z only (2D, z fixed).
  Method B : Δt single-pass linearized LS (Algorithm A of original paper,
             generalized to arbitrary arrays) — estimates (Z, û).
  Method C : Hybrid joint NLS (weighted Δt + TDOA residuals, LM, single
             warm-start from Method B) — estimates (Z, û).

CRLB
----
  compute_crlb() returns the Cramér–Rao lower bound for all three methods
  using numerical Jacobians of the forward models at the true parameters.
"""

from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares
from typing import Optional, Tuple

__all__ = [
    "sound_speed", "mach_angle", "unit_vec",
    "forward_dt", "forward_tdoa",
    "solve_A", "solve_B", "solve_C",
    "compute_crlb",
]

# ---------------------------------------------------------------------------
# Physical helpers
# ---------------------------------------------------------------------------

def sound_speed(tau_celsius: float = 25.0) -> float:
    """c [m/s] = 331.3 √(1 + τ/273.15)"""
    return 331.3 * np.sqrt(1.0 + tau_celsius / 273.15)


def mach_angle(v: float, c: float) -> float:
    """θ_M = arcsin(c/v)  — Mach cone half-angle [rad]."""
    return float(np.arcsin(np.clip(c / v, 0.0, 1.0)))


def unit_vec(az_rad: float, el_rad: float) -> np.ndarray:
    """Unit direction vector from azimuth and elevation [rad]."""
    return np.array([
        np.cos(el_rad) * np.cos(az_rad),
        np.cos(el_rad) * np.sin(az_rad),
        np.sin(el_rad),
    ])


# ---------------------------------------------------------------------------
# Forward models
# ---------------------------------------------------------------------------

def forward_dt(
    Z: np.ndarray,
    U: np.ndarray,
    S: np.ndarray,
    v: float,
    c: float,
) -> np.ndarray:
    """
    Δt̂_k = (‖R_k − Z‖ / c) · max(0, 1 − sin(θ_M + γ_k))

    Parameters
    ----------
    Z : (3,)   Shooter position [m].
    U : (3,)   Bullet direction unit vector.
    S : (N, 3) Sensor positions [m].
    v : float  Projectile speed [m/s].
    c : float  Sound speed [m/s].
    """
    theta = mach_angle(v, c)
    diffs = S - Z
    r = np.linalg.norm(diffs, axis=1)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    q = np.maximum(1.0 - np.sin(theta + gamma), 0.0)
    return r * q / c


def forward_tdoa(
    Z: np.ndarray,
    S: np.ndarray,
    c: float,
) -> np.ndarray:
    """
    TDOA_k = (‖R_k − Z‖ − ‖R_0 − Z‖) / c,  for k = 1 … N−1.

    Sensor S[0] is the reference.  Returns array of length N−1.
    """
    r = np.linalg.norm(S - Z, axis=1)
    return (r[1:] - r[0]) / c


# ---------------------------------------------------------------------------
# Method A — TDOA Taylor linearization (2D, z fixed)
# ---------------------------------------------------------------------------

def solve_A(
    tdoa_obs: np.ndarray,
    S_active: np.ndarray,
    c: float,
    z_fix: Optional[float] = None,
    max_iter: int = 20,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, int]:
    """
    Method A: localize shooter in the horizontal plane using TDOA.

    Z_z is fixed (not estimated) because a near-planar sensor array cannot
    determine elevation reliably (Gap 1).

    Parameters
    ----------
    tdoa_obs : (N_active − 1,)  TDOA observations relative to sensor 0 [s].
    S_active : (N_active, 3)    GPS-noisy sensor positions [m].
    c        : float            Sound speed [m/s].
    z_fix    : float or None    Fixed shooter height; defaults to mean sensor z.
    max_iter : int              Taylor iteration limit.
    tol      : float            Convergence threshold [m].

    Returns
    -------
    Z_est : (3,) estimated position.
    iters : int  iterations used.
    """
    if z_fix is None:
        z_fix = float(S_active[:, 2].mean())

    # Initialize at GPS-centroid of sensors (xy only)
    Z = np.array([S_active[:, 0].mean(),
                  S_active[:, 1].mean(),
                  z_fix])

    for it in range(max_iter):
        diffs = Z - S_active          # (N, 3) vectors from sensor to Z
        r = np.linalg.norm(diffs, axis=1)
        r = np.maximum(r, 1e-6)       # avoid division by zero

        # Jacobian (x, y columns only; z fixed)
        # h_i = (1/c) * (u_ref_xy − u_i_xy)   where u = diffs/r
        u = diffs / r[:, np.newaxis]  # (N, 3) unit vectors sensor→Z
        # Reference is sensor 0; rows i = 1…N-1
        H = (1.0 / c) * (u[1:, :2] - u[0, :2])   # (N-1, 2)

        pred = (r[1:] - r[0]) / c
        resid = tdoa_obs - pred

        # Least-squares step
        try:
            delta_xy, _, _, _ = np.linalg.lstsq(H, resid, rcond=None)
        except np.linalg.LinAlgError:
            break

        Z[:2] += delta_xy
        if np.linalg.norm(delta_xy) < tol:
            break

    return Z.copy(), it + 1


# ---------------------------------------------------------------------------
# Method B — Δt single-pass linearized LS (Algorithm A of original paper)
# ---------------------------------------------------------------------------

def solve_B(
    delta_t_obs: np.ndarray,
    S_active: np.ndarray,
    v: float,
    c: float,
    gamma_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Method B: single-pass linearized LS for (Z, û) from per-sensor Δt.

    Direct port of Algorithm A from sniper_localization.py, generalized
    to arbitrary sensor arrays.  Estimates both position and direction.

    Parameters
    ----------
    delta_t_obs : (N_active,)  Observed Δt per sensor [s].
    S_active    : (N_active, 3) Sensor positions [m].
    v           : float        Projectile speed [m/s].
    c           : float        Sound speed [m/s].
    gamma_init  : (N_active,) or None  Initial γ estimate [rad]; defaults to 0.01.

    Returns
    -------
    Z_est   : (3,) estimated shooter position.
    U_est   : (3,) estimated bullet direction (unit vector).
    cond    : float  condition number of the linearization matrix.
    """
    N = len(delta_t_obs)
    theta = mach_angle(v, c)

    if gamma_init is None:
        gamma_init = np.full(N, 0.01)

    d = c * delta_t_obs   # range proxies  d_k = c · Δt_k

    # q_k = 1 − sin(θ + γ_k)
    q = 1.0 - np.sin(theta + gamma_init)
    q = np.maximum(q, 1e-6)

    # Linearised system for Z  (Eq. 8 of original paper)
    r2 = (d / q) ** 2
    A_mat = 2.0 * (S_active[1:] - S_active[0])       # (N-1, 3)
    b = (r2[0] - r2[1:]
         - np.dot(S_active[0], S_active[0])
         + np.einsum("ij,ij->i", S_active[1:], S_active[1:]))

    Z, _, _, sv = np.linalg.lstsq(A_mat, b, rcond=None)
    cond = float(sv[0] / sv[-1]) if (len(sv) > 0 and sv[-1] > 1e-15) else np.inf

    # Update γ from Z  (Eq. 9)
    r = np.linalg.norm(S_active - Z, axis=1)
    r = np.maximum(r, 1e-6)
    arg = np.clip(1.0 - d / r, -1.0, 1.0)
    gamma_upd = np.arcsin(arg) - theta
    gamma_upd = np.clip(gamma_upd, 0.0, np.pi / 2.0 - theta + 1e-6)

    # Estimate û  (Eq. 10)
    diffs = S_active - Z
    U, _, _, _ = np.linalg.lstsq(diffs, r * np.cos(gamma_upd), rcond=None)
    nrm = np.linalg.norm(U)
    U = U / nrm if nrm > 1e-12 else np.array([1.0, 0.0, 0.0])

    return Z.copy(), U.copy(), cond


# ---------------------------------------------------------------------------
# Method C — Hybrid joint NLS (weighted Δt + TDOA, single warm-start)
# ---------------------------------------------------------------------------

def solve_C(
    delta_t_obs: np.ndarray,
    tdoa_obs: np.ndarray,
    S_active: np.ndarray,
    v: float,
    c: float,
    sigma_sync: float,
    sigma_TDOA: float,
    Z_warm: Optional[np.ndarray] = None,
    U_warm: Optional[np.ndarray] = None,
    z_bounds: Tuple[float, float] = (-5.0, 50.0),
    el_bounds: Tuple[float, float] = (-np.pi / 3, np.pi / 3),
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Method C: joint NLS on weighted Δt + TDOA residuals.

    Weights are derived from the noise variances:
      w_B = 1 / (2 σ_TDOA²)           (Δt, sync-immune)
      w_A = 1 / (2(σ_sync² + σ_TDOA²)) (TDOA, sync-sensitive)

    When σ_sync >> σ_TDOA the TDOA weight collapses to near zero and
    Method C degenerates to Method B.

    Parameters
    ----------
    delta_t_obs : (N_active,)     Δt observations [s].
    tdoa_obs    : (N_active − 1,) TDOA observations [s].
    S_active    : (N_active, 3)   Sensor positions [m].
    v, c        : float           Projectile speed and sound speed [m/s].
    sigma_sync  : float           Sync noise std [s].
    sigma_TDOA  : float           Jitter noise std [s].
    Z_warm      : (3,) or None    Initial Z; defaults to Method B result.
    U_warm      : (3,) or None    Initial û; defaults to Method B result.
    z_bounds    : (lo, hi)        Bounds on Z_z [m].
    el_bounds   : (lo, hi)        Bounds on elevation angle [rad].

    Returns
    -------
    Z_est   : (3,) estimated shooter position.
    U_est   : (3,) estimated bullet direction.
    success : bool  False if the solver raised an exception.
    """
    # Noise weights
    var_B = 2.0 * max(sigma_TDOA, 1e-9) ** 2
    var_A = 2.0 * (sigma_sync ** 2 + max(sigma_TDOA, 1e-9) ** 2)
    sqrt_wB = 1.0 / np.sqrt(var_B)
    sqrt_wA = 1.0 / np.sqrt(var_A) if var_A > 0.0 else 0.0

    # Warm start from Method B if not provided
    if Z_warm is None or U_warm is None:
        Z_warm, U_warm, _ = solve_B(delta_t_obs, S_active, v, c)

    az0 = float(np.arctan2(U_warm[1], U_warm[0]))
    el0 = float(np.arcsin(np.clip(U_warm[2], -1.0, 1.0)))
    x0 = np.array([Z_warm[0], Z_warm[1], Z_warm[2], az0, el0])

    # Apply bounds (clip initial guess)
    lb = np.array([-np.inf, -np.inf, z_bounds[0], -np.pi, el_bounds[0]])
    ub = np.array([ np.inf,  np.inf, z_bounds[1],  np.pi, el_bounds[1]])
    x0 = np.clip(x0, lb, ub)

    use_tdoa = (sqrt_wA > 1e-30) and (len(tdoa_obs) >= 1)

    def _residuals(x: np.ndarray) -> np.ndarray:
        Z = x[:3]
        U = unit_vec(x[3], x[4])
        r_B = sqrt_wB * (forward_dt(Z, U, S_active, v, c) - delta_t_obs)
        if use_tdoa:
            r_A = sqrt_wA * (forward_tdoa(Z, S_active, c) - tdoa_obs)
            return np.concatenate([r_B, r_A])
        return r_B

    try:
        res = least_squares(
            _residuals, x0,
            method="lm",
            xtol=1e-4, ftol=1e-4, max_nfev=500,
        )
        Z_est = res.x[:3].copy()
        U_est = unit_vec(res.x[3], res.x[4])
        return Z_est, U_est, True
    except Exception:
        return Z_warm.copy(), U_warm.copy(), False


# ---------------------------------------------------------------------------
# CRLB computation
# ---------------------------------------------------------------------------

def compute_crlb(
    S_active: np.ndarray,
    Z_true: np.ndarray,
    U_true: np.ndarray,
    v: float,
    c: float,
    sigma_sync: float,
    sigma_TDOA: float,
    eps: float = 1e-6,
) -> dict:
    """
    Cramér–Rao Lower Bound for Methods A, B, and C.

    Uses numerical Jacobians of forward_dt and forward_tdoa evaluated at
    the true parameters θ = [Z_x, Z_y, Z_z, az, el].

    Noise variances
    ---------------
      Method A (TDOA pair):  2(σ_sync² + σ_TDOA²)  — sync contributes
      Method B (Δt per sensor): 2 σ_TDOA²           — sync-immune

    FIM additivity: F_C = F_A + F_B  (Methods A and B are independent).

    Returns
    -------
    dict with keys:
      'cov_A', 'cov_B', 'cov_C' : (5, 5) or (3, 3) covariance lower bounds.
      'rms_2d_A', 'rms_2d_B', 'rms_2d_C' : √(var_Zx + var_Zy) [m].
      'rms_3d_B', 'rms_3d_C'              : √(var_Zx+var_Zy+var_Zz) [m].
      'FIM_A', 'FIM_B', 'FIM_C'          : raw FIM matrices.
    """
    N = len(S_active)
    az_true = float(np.arctan2(U_true[1], U_true[0]))
    el_true = float(np.arcsin(np.clip(U_true[2], -1.0, 1.0)))
    x_true = np.array([Z_true[0], Z_true[1], Z_true[2], az_true, el_true])

    # Noise variances
    var_B = 2.0 * max(sigma_TDOA, 1e-15) ** 2
    var_A = 2.0 * (sigma_sync ** 2 + max(sigma_TDOA, 1e-15) ** 2)

    # ----------------------------------------------------------------
    # Jacobian of forward_dt  w.r.t. [Zx, Zy, Zz, az, el]  — (N, 5)
    # ----------------------------------------------------------------
    f0_B = forward_dt(Z_true, U_true, S_active, v, c)
    J_B = np.zeros((N, 5))
    for i in range(5):
        xp = x_true.copy()
        xp[i] += eps
        Zp = xp[:3]
        Up = unit_vec(xp[3], xp[4])
        J_B[:, i] = (forward_dt(Zp, Up, S_active, v, c) - f0_B) / eps

    # ----------------------------------------------------------------
    # Jacobian of forward_tdoa  w.r.t. [Zx, Zy, Zz]  — (N-1, 3)
    # embedded into a (N-1, 5) matrix with zeros in az/el columns.
    # ----------------------------------------------------------------
    f0_A = forward_tdoa(Z_true, S_active, c)
    J_A = np.zeros((N - 1, 5))
    for i in range(3):          # only position columns
        xp = x_true.copy()
        xp[i] += eps
        J_A[:, i] = (forward_tdoa(xp[:3], S_active, c) - f0_A) / eps

    # ----------------------------------------------------------------
    # Fisher Information Matrices
    # ----------------------------------------------------------------
    FIM_B = (1.0 / var_B) * (J_B.T @ J_B)                     # (5, 5)
    FIM_A = (1.0 / var_A) * (J_A.T @ J_A)                     # (5, 5)
    FIM_C = FIM_A + FIM_B                                      # (5, 5)

    # Method A only constrains Z (3 DOF); extract the 3×3 block
    FIM_A3 = FIM_A[:3, :3]

    def _safe_inv(F: np.ndarray) -> np.ndarray:
        try:
            cov = np.linalg.inv(F + 1e-30 * np.eye(F.shape[0]))
        except np.linalg.LinAlgError:
            cov = np.full_like(F, np.inf)
        # Replace negative diagonal with inf (singular direction)
        cov[np.diag(cov) < 0] = np.inf
        return cov

    cov_A3 = _safe_inv(FIM_A3)   # (3, 3) — position only
    cov_B  = _safe_inv(FIM_B)    # (5, 5) — position + direction
    cov_C  = _safe_inv(FIM_C)    # (5, 5) — position + direction

    # 2-D and 3-D CRLB [m]
    def rms2d(cov):
        return float(np.sqrt(np.abs(cov[0, 0]) + np.abs(cov[1, 1])))

    def rms3d(cov):
        return float(np.sqrt(np.abs(cov[0, 0]) + np.abs(cov[1, 1]) + np.abs(cov[2, 2])))

    return {
        # Covariance matrices
        "cov_A": cov_A3,
        "cov_B": cov_B,
        "cov_C": cov_C,
        # 2-D CRLB (horizontal position)
        "rms_2d_A": rms2d(cov_A3),
        "rms_2d_B": rms2d(cov_B),
        "rms_2d_C": rms2d(cov_C),
        # 3-D CRLB (full position)
        "rms_3d_B": rms3d(cov_B),
        "rms_3d_C": rms3d(cov_C),
        # Raw FIMs
        "FIM_A": FIM_A,
        "FIM_B": FIM_B,
        "FIM_C": FIM_C,
    }


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    c = sound_speed(25.0)
    v = 900.0
    N = 8
    R_circ = np.column_stack([
        100.0 * np.cos(np.linspace(0, 2 * np.pi, N, endpoint=False)),
        100.0 * np.sin(np.linspace(0, 2 * np.pi, N, endpoint=False)),
        np.ones(N),
    ])
    Z0 = np.array([5.0, -3.0, 0.5])
    U0 = unit_vec(np.radians(45.0), np.radians(0.0))

    # Forward model
    dt_true = forward_dt(Z0, U0, R_circ, v, c)
    tdoa_true = forward_tdoa(Z0, R_circ, c)
    assert len(dt_true) == N
    assert len(tdoa_true) == N - 1
    assert np.all(dt_true > 0), "All Δt must be positive for this geometry"
    print("forward models: OK")

    # Method B solve (noise-free)
    Z_B, U_B, cond = solve_B(dt_true, R_circ, v, c)
    err_B = float(np.linalg.norm(Z_B[:2] - Z0[:2]))
    print(f"Method B (noise-free):  2D pos error = {err_B:.3f} m  cond = {cond:.1f}")

    # Method A solve (noise-free)
    Z_A, iters = solve_A(tdoa_true, R_circ, c)
    err_A = float(np.linalg.norm(Z_A[:2] - Z0[:2]))
    print(f"Method A (noise-free):  2D pos error = {err_A:.3f} m  iters = {iters}")

    # Method C solve (noise-free)
    Z_C, U_C, ok = solve_C(dt_true, tdoa_true, R_circ, v, c,
                            sigma_sync=1e-3, sigma_TDOA=200e-6)
    err_C = float(np.linalg.norm(Z_C[:2] - Z0[:2]))
    print(f"Method C (noise-free):  2D pos error = {err_C:.3f} m  ok = {ok}")

    # CRLB
    crlb = compute_crlb(R_circ, Z0, U0, v, c,
                        sigma_sync=1e-3, sigma_TDOA=200e-6)
    print(f"CRLB 2D:  A={crlb['rms_2d_A']:.3f} m  "
          f"B={crlb['rms_2d_B']:.3f} m  "
          f"C={crlb['rms_2d_C']:.3f} m")

    # CRLB should be ≤ empirical noise-free errors (which are purely numerical)
    print("\nestimators: self-test OK")
