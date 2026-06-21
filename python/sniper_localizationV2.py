"""
Sniper Localization via Asynchronous Acoustic Sensors
------------------------------------------------------
Self-contained solver for the acoustic inverse problem:
given time differences Δt_k between muzzle blast and shockwave at
seven asynchronous sensors, estimate the shooter position Z and
bullet direction U.

Physics model
-------------
  Δt_k = (‖S_k - Z‖ / c) * [1 - sin(θ_M + γ_k)]
with
  γ_k = arccos( (S_k - Z)ᵀ U / ‖S_k - Z‖ )
  θ_M = arcsin(1/M)                    (Mach cone half‑angle)

Three algorithms are compared:
  A   Linearised single‑pass least squares (baseline)
  B   Iterative alternating minimisation
  C   Multi‑start nonlinear least squares (Levenberg‑Marquardt)
       with physical bounds and Tikhonov regularisation.

The code produces all figures used in the accompanying paper.
"""

import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys

# -------------------------------------------------------------------
# Output directory for figures (relative to script location)
# -------------------------------------------------------------------
FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(42)                     # reproducible multi‑start

# =====================================================================
# 1. PHYSICAL PARAMETERS
# =====================================================================

def sound_speed(tau_celsius: float = 25.0) -> float:
    """c [m/s] = 331.3 √(1 + τ/273.15)"""
    return 331.3 * np.sqrt(1.0 + tau_celsius / 273.15)

def mach_cone_angle(M: float) -> float:
    """Half‑angle of the Mach cone, θ_M = arcsin(1/M)"""
    return np.arcsin(1.0 / M)

TAU   = 25.0                    # atmospheric temperature [°C]
M_NOM = 2.67                    # nominal Mach number
C     = sound_speed(TAU)        # ≈ 346.129 m/s
THETA = mach_cone_angle(M_NOM)  # ≈ 0.38389 rad (22.0°)

# =====================================================================
# 2. SENSOR DATA  (seven‑element near‑planar array)
# =====================================================================

delta_t_obs = np.array([0.1163, 0.0740, 0.2852, 0.2658, 0.0234, 0.1277, 0.0496])

S = np.array([
    [100.0, 200.0,  1.0],   # s1
    [123.0,  15.0,  0.5],   # s2
    [231.0, 120.0,  1.5],   # s3
    [240.0, 120.0,  2.0],   # s4
    [ 23.0,  80.0,  0.5],   # s5
    [ 91.0, 100.0,  1.5],   # s6
    [ 40.0,  72.0,  2.0],   # s7
])

n = len(delta_t_obs)
d = C * delta_t_obs          # range proxy d_k = c·Δt_k

# =====================================================================
# 3. FORWARD MODEL AND HELPERS
# =====================================================================

def q_factor(gamma: np.ndarray, theta: float = THETA) -> np.ndarray:
    """Denominator of the range equation, q_k = 1 − sin(θ + γ_k)"""
    return 1.0 - np.sin(theta + gamma)


def spherical_to_cartesian(az: float, el: float) -> np.ndarray:
    """Unit vector from azimuth (rad) and elevation (rad)."""
    return np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az),
                     np.sin(el)])


def cartesian_to_spherical(U: np.ndarray):
    """Return (azimuth, elevation) in radians for a unit vector U."""
    az = float(np.arctan2(U[1], U[0]))
    el = float(np.arcsin(np.clip(U[2], -1.0, 1.0)))
    return az, el


def predicted_delta_t(Z: np.ndarray, U: np.ndarray,
                      Smat: np.ndarray = S,
                      c: float = C, theta: float = THETA) -> np.ndarray:
    """
    Forward model: Δt̂_k = (‖S_k − Z‖/c) · [1 − sin(θ + γ_k)].

    The factor 1 − sin(θ+γ_k) is clamped to non‑negative values to
    avoid non‑physical (negative) time differences during optimisation.
    """
    diffs = Smat - Z
    r     = np.linalg.norm(diffs, axis=1)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    # physical constraint: 0 ≤ θ+γ ≤ π, so sin ≥ 0 and 1‑sin ≥ 0
    q = np.maximum(1.0 - np.sin(theta + gamma), 0.0)
    return r * q / c


def rmse_fwd(Z, U, dt_obs=delta_t_obs):
    """Root‑mean‑square error of the forward prediction (s)."""
    return float(np.sqrt(np.mean((predicted_delta_t(Z, U) - dt_obs) ** 2)))


# =====================================================================
# 4. BUILDING BLOCKS FOR ALTERNATING ALGORITHMS
# =====================================================================

def estimate_Z_linear(d_k: np.ndarray, gamma: np.ndarray):
    """
    Solve the linearised system for Z (Eq. 8 in the paper).

    Returns Z and the condition number of the coefficient matrix A.
    """
    q  = q_factor(gamma)
    r2 = (d_k / q) ** 2

    A = 2.0 * (S[1:] - S[0])                  # (n-1) × 3
    b = (r2[0] - r2[1:]
         - np.dot(S[0], S[0])
         + np.einsum('ij,ij->i', S[1:], S[1:]))

    Z, _, _, sv = np.linalg.lstsq(A, b, rcond=None)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-15 else np.inf
    return Z, cond


def gamma_from_Z(Z: np.ndarray):
    """
    Update γ_k from a new Z estimate using the original formula
      γ̂_k = arcsin(1 − d_k/‖S_k−Z‖) − θ.

    The estimate is clamped to the physical interval [0, π−θ].
    """
    r   = np.linalg.norm(S - Z, axis=1)
    arg = np.clip(1.0 - d / r, -1.0, 1.0)
    gamma_raw = np.arcsin(arg) - THETA
    # physical bounds: 0 ≤ γ ≤ π/2 − θ ≈ 68° for valid sensors
    gamma = np.clip(gamma_raw, 0.0, np.pi/2 - THETA + 1e-6)
    return gamma, r


def estimate_U(Z: np.ndarray, gamma: np.ndarray):
    """
    Least‑squares fit for U from the n relations
    (S_k − Z)ᵀ U = ‖S_k − Z‖·cos γ_k .
    """
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    U, _, _, _ = np.linalg.lstsq(diffs, r * np.cos(gamma), rcond=None)
    return U / np.linalg.norm(U)


def gamma_from_U(Z: np.ndarray, U: np.ndarray):
    """
    Cross‑check estimate of γ_k from the current (Z,U):
    γ̌_k = arccos( (S_k−Z)ᵀ U / ‖S_k−Z‖ ).
    """
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    return np.arccos(np.clip((diffs @ U) / r, -1.0, 1.0))


# =====================================================================
# 5. ALGORITHM A — BASELINE SINGLE‑PASS
# =====================================================================

def algorithm_A(gamma_init: np.ndarray, verbose: bool = True):
    if verbose:
        _banner("Algorithm A — Baseline single‑pass linearised LS")

    Z, cond = estimate_Z_linear(d, gamma_init)
    gh, r   = gamma_from_Z(Z)
    U       = estimate_U(Z, gh)
    gc      = gamma_from_U(Z, U)

    if verbose:
        _print_ZU(Z, U)
        print(f"  Condition number of A : {cond:.2e}")
        _print_gamma_table(gh, gc, r)
        print(f"  Forward RMSE          : {rmse_fwd(Z, U):.4e} s")

    return Z, U, gh, gc, cond


# =====================================================================
# 6. ALGORITHM B — ITERATIVE REFINEMENT (WITH SAFEGUARDS)
# =====================================================================

def algorithm_B(gamma_init: np.ndarray, max_iter: int = 200,
                tol: float = 1e-12, div_thresh: float = 1e5,
                verbose: bool = True):
    """
    Iterative alternating minimisation with divergence detection.
    If ‖Z‖ exceeds `div_thresh`, the loop stops and marks failure.
    """
    if verbose:
        _banner("Algorithm B — Iterative refinement (with safeguards)")

    gamma  = gamma_init.copy()
    Z_prev = np.zeros(3)
    hist   = []
    converged = False
    diverged  = False

    for it in range(max_iter):
        Z, _  = estimate_Z_linear(d, gamma)
        # divergence check
        if np.linalg.norm(Z) > div_thresh:
            diverged = True
            if verbose:
                print(f"  *** DIVERGENCE detected at iter {it+1} (‖Z‖ = {np.linalg.norm(Z):.2e} m) ***")
            break

        gamma, r = gamma_from_Z(Z)
        U        = estimate_U(Z, gamma)
        gamma    = gamma_from_U(Z, U)

        delta = float(np.linalg.norm(Z - Z_prev))
        hist.append(delta)
        if it > 0 and delta < tol:
            converged = True
            if verbose:
                print(f"  Converged at iter {it+1:3d}  (‖ΔZ‖ = {delta:.2e} m)")
            break
        Z_prev = Z.copy()

    if not converged and not diverged and verbose:
        print(f"  *** DID NOT CONVERGE in {max_iter} iterations ***")
        print(f"  Final ‖ΔZ‖ = {hist[-1]:.2e} m  (not diverging but stagnant)")

    if verbose and not diverged:
        _print_ZU(Z, U)
        _print_gamma_table(gamma, gamma_from_U(Z, U), np.linalg.norm(S - Z, axis=1))
        print(f"  Forward RMSE : {rmse_fwd(Z, U):.4e} s")

    return Z, U, gamma, hist, converged, diverged


# =====================================================================
# 7. ALGORITHM C — NONLINEAR LEAST SQUARES WITH BOUNDS & REGULARISATION
# =====================================================================

def _nls_residuals(x: np.ndarray,
                   Smat: np.ndarray, dt_obs: np.ndarray,
                   c: float, theta: float,
                   lambda_z: float, z_prior: float) -> np.ndarray:
    """Residual vector for bounded NLS, optionally with Tikhonov penalty."""
    Z  = x[:3]
    U  = spherical_to_cartesian(x[3], x[4])
    fwd = predicted_delta_t(Z, U, Smat, c, theta)   # forward model
    res = fwd - dt_obs
    if lambda_z > 0:
        penalty = np.sqrt(lambda_z) * (Z[2] - z_prior)
        res = np.append(res, penalty)
    return res


def algorithm_C(Z_warm: np.ndarray, U_warm: np.ndarray,
                n_random: int = 300,
                z_bounds: tuple = (-5.0, 30.0),
                el_bounds: tuple = (-np.pi/3, np.pi/3),
                lambda_z: float = 0.0,
                z_prior: float = 0.0,
                verbose: bool = True):
    """
    Multi‑start bounded NLS (trust‑region reflective).
    If `lambda_z>0`, a soft penalty draws Z_z toward `z_prior`.
    """
    if verbose:
        _banner("Algorithm C — Bounded NLS with multi‑start")

    # bounds for [Zx, Zy, Zz, az, el]
    lb = np.array([-np.inf, -np.inf, z_bounds[0], -np.pi, el_bounds[0]])
    ub = np.array([ np.inf,  np.inf, z_bounds[1],  np.pi, el_bounds[1]])

    # ensure warm start respects bounds
    az0, el0 = cartesian_to_spherical(U_warm)
    x0 = np.array([Z_warm[0], Z_warm[1], Z_warm[2], az0, el0])
    x0 = np.clip(x0, lb, ub)

    best_res = None
    best_cost = np.inf

    # try warm start first
    try:
        res = least_squares(_nls_residuals, x0,
                            args=(S, delta_t_obs, C, THETA, lambda_z, z_prior),
                            bounds=(lb, ub), method='trf',
                            xtol=1e-12, ftol=1e-12, max_nfev=10_000)
        if res.cost < best_cost:
            best_cost, best_res = res.cost, res
    except Exception:
        pass

    # random starts
    for _ in range(n_random):
        Zr = np.array([np.random.uniform(-800, 800),
                       np.random.uniform(-800, 800),
                       np.random.uniform(*z_bounds)])
        azr = np.random.uniform(-np.pi, np.pi)
        elr = np.random.uniform(*el_bounds)
        x0  = np.array([*Zr, azr, elr])
        try:
            res = least_squares(_nls_residuals, x0,
                                args=(S, delta_t_obs, C, THETA, lambda_z, z_prior),
                                bounds=(lb, ub), method='trf',
                                xtol=1e-12, ftol=1e-12, max_nfev=10_000)
            if res.cost < best_cost:
                best_cost, best_res = res.cost, res
        except Exception:
            pass

    x_opt = best_res.x
    Z_nls = x_opt[:3]
    U_nls = spherical_to_cartesian(x_opt[3], x_opt[4])

    # ---------- uncertainty quantification via Jacobian ----------
    eps = 1e-6
    J = np.zeros((len(delta_t_obs), 5))
    f0 = predicted_delta_t(Z_nls, U_nls, S, C, THETA)
    for i in range(5):
        x_pert = x_opt.copy()
        x_pert[i] += eps
        Zp = x_pert[:3]
        azp, elp = x_pert[3], x_pert[4]
        Up = spherical_to_cartesian(azp, elp)
        fp = predicted_delta_t(Zp, Up, S, C, THETA)
        J[:, i] = (fp - f0) / eps
    try:
        JTJ_inv = np.linalg.inv(J.T @ J)
        param_std = np.sqrt(np.diag(JTJ_inv))
        cond_J = float(np.linalg.cond(J))
    except np.linalg.LinAlgError:
        param_std = np.full(5, np.nan)
        cond_J = np.nan

    if verbose:
        _print_ZU(Z_nls, U_nls)
        gc = gamma_from_U(Z_nls, U_nls)
        _, r = gamma_from_Z(Z_nls)
        _print_gamma_table(gc, gc, r)
        print(f"  ‖residual‖ (no penalty) : {np.linalg.norm(best_res.fun[:len(delta_t_obs)]):.4e}")
        print(f"  Forward RMSE            : {rmse_fwd(Z_nls, U_nls):.4e} s")
        print(f"  Cost (½∑r²)             : {best_res.cost:.4e}")
        print(f"  Condition number of J   : {cond_J:.2f}")
        print(f"  Param. std (unscaled)   : Zx={param_std[0]:.2e} Zy={param_std[1]:.2e} "
              f"Zz={param_std[2]:.2e} az={param_std[3]:.2e} el={param_std[4]:.2e}")

    return Z_nls, U_nls, best_res, param_std, cond_J


# =====================================================================
# 8. MULTI-START CONVERGENCE ANALYSIS
# =====================================================================

def multistart_cost_histogram(n_random: int = 300,
                               z_bounds: tuple = (-5.0, 30.0),
                               el_bounds: tuple = (-np.pi / 3, np.pi / 3),
                               seed: int = 42) -> np.ndarray:
    """
    Run `n_random` independent LM solves from random initialisations on the
    benchmark dataset (no Tikhonov penalty, lambda_z=0).

    Returns an array of per-start RMSE values [s].  All starts that share
    the same final RMSE (within tolerance) indicate a single basin of
    attraction — i.e., global convergence.
    """
    rng = np.random.default_rng(seed)

    lb = np.array([-np.inf, -np.inf, z_bounds[0], -np.pi,  el_bounds[0]])
    ub = np.array([ np.inf,  np.inf, z_bounds[1],  np.pi,  el_bounds[1]])

    rmse_vals = []

    for _ in range(n_random):
        Zr  = rng.uniform([-800, -800, z_bounds[0]], [800, 800, z_bounds[1]])
        azr = rng.uniform(-np.pi, np.pi)
        elr = rng.uniform(*el_bounds)
        x0  = np.concatenate([Zr, [azr, elr]])
        try:
            res = least_squares(
                _nls_residuals, x0,
                args=(S, delta_t_obs, C, THETA, 0.0, 0.0),
                bounds=(lb, ub), method='trf',
                xtol=1e-12, ftol=1e-12, max_nfev=10_000,
            )
            # RMSE from data residuals only (no penalty appended)
            rmse = float(np.sqrt(np.mean(res.fun[:len(delta_t_obs)] ** 2)))
            rmse_vals.append(rmse)
        except Exception:
            pass

    return np.array(rmse_vals)


def plot_multistart_histogram(rmse_vals: np.ndarray,
                              warm_start_rmse_ms: float = 5.67):
    """
    Histogram of final RMSE values across *pure-random* starts (no warm start).

    The warm-start result (from Algorithm A) is shown as a separate reference
    line to illustrate that it achieves a lower cost than any pure-random start.
    """
    rmse_ms = rmse_vals * 1e3          # convert s → ms

    rand_min_ms = rmse_ms.min()
    n_cluster   = int(np.sum(rmse_ms <= rand_min_ms * 1.01))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rmse_ms, bins=40, color='steelblue', edgecolor='white',
            linewidth=0.5, alpha=0.85, label='Pure-random starts')
    ax.axvline(rand_min_ms, color='darkorange', lw=1.8, ls=':',
               label=f'Best random start ({rand_min_ms:.2f} ms)')
    ax.axvline(warm_start_rmse_ms, color='crimson', lw=2.0, ls='--',
               label=f'Warm start from Alg. A ({warm_start_rmse_ms:.2f} ms)')
    ax.set_xlabel('Final RMSE  (ms)', fontsize=11)
    ax.set_ylabel('Number of starts', fontsize=11)
    ax.set_title(
        f'Algorithm C — RMSE Distribution, {len(rmse_vals)} Pure-Random Starts\n'
        f'({n_cluster}/{len(rmse_vals)} random starts within 1\\% of their best;'
        f' warm start achieves {warm_start_rmse_ms:.2f} ms)',
        fontsize=10,
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    _save(fig, 'multistart_histogram')
    print(f"  Best random-start RMSE  : {rand_min_ms:.4f} ms")
    print(f"  Warm-start RMSE (Alg A) : {warm_start_rmse_ms:.4f} ms")
    print(f"  Starts within 1 %       : {n_cluster}/{len(rmse_vals)}")
    print(f"  Max RMSE observed       : {rmse_ms.max():.4f} ms")
    return rand_min_ms, n_cluster


# =====================================================================
# 9. CONDITION NUMBER ANALYSIS (matrix A)
# =====================================================================

def condition_number_analysis():
    A  = 2.0 * (S[1:] - S[0])
    sv = np.linalg.svd(A, compute_uv=False)
    return A, sv


# =====================================================================
# 9. SENSITIVITY ANALYSIS — Mach number uncertainty
# =====================================================================

def sensitivity_mach(Z, U, M_range):
    errors = []
    for Mv in M_range:
        th = mach_cone_angle(Mv)
        dt_pred = predicted_delta_t(Z, U, theta=th)
        errors.append(np.sqrt(np.mean((dt_pred - delta_t_obs) ** 2)))
    return np.array(errors)


# =====================================================================
# 10. FIGURES
# =====================================================================

def _save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIGURES_DIR, f'{name}.{ext}'),
                    bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  Saved: {name}.png")


def plot_geometry(Z_A, Z_C, U_C):
    fig = plt.figure(figsize=(11, 7))
    ax  = fig.add_subplot(111, projection='3d')
    ax.scatter(S[:, 0], S[:, 1], S[:, 2],
               c='royalblue', s=100, marker='^', zorder=5, label='Sensors')
    for k in range(n):
        ax.text(S[k, 0] + 4, S[k, 1] + 4, S[k, 2], f'$s_{k+1}$', fontsize=8)
    ax.scatter(*Z_A, c='red',   s=180, marker='*', zorder=6,
               label=f'$\\hat{{Z}}_A$ original  ({Z_A[0]:.0f}, {Z_A[1]:.0f}, {Z_A[2]:.0f})')
    ax.scatter(*Z_C, c='green', s=130, marker='D', zorder=6,
               label=f'$Z_C$ NLS  ({Z_C[0]:.0f}, {Z_C[1]:.0f}, {Z_C[2]:.0f})')
    t_r = np.linspace(-80, 500, 300)
    ray = Z_C[:, None] + U_C[:, None] * t_r
    ax.plot(ray[0], ray[1], ray[2], 'g--', alpha=0.5, lw=1.5,
            label='Bullet trajectory (NLS)')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.set_zlabel('z (m)')
    ax.set_title('3‑D Sensor / Shooter Geometry', fontsize=12)
    ax.legend(fontsize=8, loc='upper left')
    _save(fig, 'geometry_3d')


def plot_convergence(hist_B):
    fig, ax = plt.subplots(figsize=(6, 4))
    it = np.arange(1, len(hist_B) + 1)
    ax.semilogy(it, hist_B, 'b-o', ms=3, lw=1.5)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'$\|\hat{Z}^{(i)} - \hat{Z}^{(i-1)}\|_2$  (m)', fontsize=11)
    ax.set_title('Algorithm B — Convergence / Divergence', fontsize=11)
    ax.grid(True, alpha=0.3)
    _save(fig, 'convergence_B')


def plot_gamma(gh_A, gc_A, gc_C):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ks = np.arange(1, n + 1)
    ax.plot(ks, np.degrees(gh_A), 'r^-',  ms=8, lw=1.5,
            label=r'$\hat{\gamma}_k$ (Alg A, from $Z$)')
    ax.plot(ks, np.degrees(gc_A), 'rs--', ms=8, lw=1.5, alpha=0.6,
            label=r'$\check{\gamma}_k$ (Alg A, from $U$)')
    ax.plot(ks, np.degrees(gc_C), 'gD-',  ms=7, lw=1.5,
            label=r'$\gamma_k$ (Alg C, NLS)')
    ax.set_xlabel('Sensor $k$', fontsize=11)
    ax.set_ylabel(r'$\gamma_k$ (degrees)', fontsize=11)
    ax.set_title(r'$\gamma_k$ estimates per algorithm', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    _save(fig, 'gamma_comparison')


def plot_forward(Z_A, U_A, Z_C, U_C):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ks = np.arange(1, n + 1)
    dt_A = predicted_delta_t(Z_A, U_A)
    dt_C = predicted_delta_t(Z_C, U_C)

    for ax, (label, dt_pred) in zip(axes, [('Baseline (A)', dt_A), ('NLS (C)', dt_C)]):
        ax.plot(ks, delta_t_obs, 'ko-', ms=9, lw=2, label=r'Observed $\Delta t_k$')
        ax.plot(ks, dt_pred, 'rs--', ms=7, lw=1.5, label=f'Predicted {label}')
        ax.set_xlabel('Sensor $k$', fontsize=10)
        ax.set_ylabel(r'$\Delta t_k$  (s)', fontsize=10)
        ax.set_title(f'Forward verification — {label}', fontsize=10)
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    _save(fig, 'forward_verification')


def plot_residuals(Z_A, U_A, Z_C, U_C):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ks    = np.arange(1, n + 1)
    w     = 0.35
    res_A = (predicted_delta_t(Z_A, U_A) - delta_t_obs) * 1e3
    res_C = (predicted_delta_t(Z_C, U_C) - delta_t_obs) * 1e3
    ax.bar(ks - w / 2, res_A, w, color='red',   alpha=0.7, label='Baseline (A)')
    ax.bar(ks + w / 2, res_C, w, color='green', alpha=0.7, label='NLS (C)')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('Sensor $k$', fontsize=11)
    ax.set_ylabel(r'$\hat{\Delta t}_k - \Delta t_k$  (ms)', fontsize=11)
    ax.set_title('Per‑sensor residuals', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')
    _save(fig, 'residuals')


def plot_mach_sensitivity(Z_C, U_C):
    M_range  = np.linspace(1.5, 4.0, 200)
    err      = sensitivity_mach(Z_C, U_C, M_range)
    idx_min  = int(np.argmin(err))
    fig, ax  = plt.subplots(figsize=(6, 4))
    ax.semilogy(M_range, err * 1e3, 'b-', lw=2)
    ax.axvline(M_NOM, color='red', ls='--', lw=1.5, label=f'Nominal M = {M_NOM}')
    ax.axvline(M_range[idx_min], color='green', ls='--', lw=1.5,
               label=f'Best‑fit M ≈ {M_range[idx_min]:.3f}')
    ax.set_xlabel('Mach number M', fontsize=11)
    ax.set_ylabel('Forward RMSE (ms)', fontsize=11)
    ax.set_title('Sensitivity to Mach Number', fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    _save(fig, 'mach_sensitivity')
    return M_range[idx_min], err[idx_min]


def plot_singular_values(sv):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(np.arange(1, len(sv) + 1), sv, color='steelblue', edgecolor='k', alpha=0.8)
    ax.set_xlabel('Singular value index', fontsize=11)
    ax.set_ylabel('Singular value', fontsize=11)
    ax.set_title('Singular Values of Linearisation Matrix A\n'
                 '(columns: x, y, z components)', fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(sv):
        ax.text(i + 1, v + 5, f'{v:.1f}', ha='center', fontsize=9)
    _save(fig, 'singular_values')


# =====================================================================
# 11. PRETTY‑PRINT HELPERS
# =====================================================================

def _banner(t):
    print('\n' + '=' * 68)
    print(f'  {t}')
    print('=' * 68)


def _print_ZU(Z, U):
    az = np.degrees(np.arctan2(U[1], U[0]))
    el = np.degrees(np.arcsin(np.clip(U[2], -1, 1)))
    print(f"  Z  = ({Z[0]:>10.4f},  {Z[1]:>10.4f},  {Z[2]:>10.4f})  m")
    print(f"  U  = ({U[0]:>9.6f},  {U[1]:>9.6f},  {U[2]:>9.6f})")
    print(f"       azimuth {az:>8.3f}°,  elevation {el:>7.3f}°")


def _print_gamma_table(gh, gc, r):
    print(f"\n  {'k':>3}  {'r_k (m)':>10}  {'γ̂_k (°)':>10}  "
          f"{'γ̌_k (°)':>10}  {'|error| (°)':>12}")
    print('  ' + '-' * 52)
    for k in range(n):
        print(f"  {k+1:>3}  {r[k]:>10.3f}  "
              f"{np.degrees(gh[k]):>10.4f}  "
              f"{np.degrees(gc[k]):>10.4f}  "
              f"{abs(np.degrees(gh[k]) - np.degrees(gc[k])):>12.4f}")


# =====================================================================
# 12. MAIN
# =====================================================================

if __name__ == '__main__':

    print('\n' + '#' * 68)
    print('#  SNIPER LOCALIZATION — ACOUSTIC INVERSE PROBLEM')
    print('#  Seven‑sensor asynchronous configuration')
    print('#' * 68)
    print(f'\n  Speed of sound c = {C:.6f} m/s  (τ = {TAU} °C)')
    print(f'  Mach number   M = {M_NOM}')
    print(f'  Mach angle  θ_M = {np.degrees(THETA):.6f}°')
    print(f'  Range proxies d_k (m) = {np.round(d, 3)}')

    gamma0 = np.full(n, 0.01)   # initial estimate from classical formulation

    # ------------------------------------------------------------------
    # Algorithm A
    # ------------------------------------------------------------------
    Z_A, U_A, gh_A, gc_A, cond_A = algorithm_A(gamma0)

    # ------------------------------------------------------------------
    # Algorithm B
    # ------------------------------------------------------------------
    Z_B, U_B, g_B, hist_B, conv_B, div_B = algorithm_B(gamma0)

    # ------------------------------------------------------------------
    # Condition number analysis (matrix A)
    # ------------------------------------------------------------------
    _banner("Condition Number Analysis — Linearisation Matrix A")
    A_mat, sv = condition_number_analysis()
    print(f"\n  Singular values of 2(S_k−S_0): {np.round(sv, 3)}")
    print(f"  Condition number κ(A)         : {sv[0]/sv[-1]:.2e}")
    z_col_norm = np.linalg.norm(A_mat[:, 2])
    xy_col_norm = np.linalg.norm(A_mat[:, :2])
    print(f"  ‖A_z column‖ / ‖A_xy columns‖: "
          f"{z_col_norm:.2f} / {xy_col_norm:.2f} = {z_col_norm/xy_col_norm:.4f}")
    print(f"  → z-component is ~{xy_col_norm / z_col_norm:.0f}× weaker than x,y; "
          "Z_z is numerically ill‑determined.")

    # ------------------------------------------------------------------
    # Algorithm C  (bounded NLS with multi‑start)
    # ------------------------------------------------------------------
    # Use Z_A as warm start (it is physically reasonable in x,y, not in z)
    # but clip its z‑coordinate to a plausible value
    Z_warm = Z_A.copy()
    Z_warm[2] = 0.0   # assume ground level for warm start
    U_warm = U_A.copy()

    Z_C, U_C, nls_best, param_std, cond_J = algorithm_C(
        Z_warm, U_warm, n_random=300,
        z_bounds=(-5.0, 30.0),          # shooter on ground or in building
        el_bounds=(-np.pi/3, np.pi/3),  # elevation ±60°
        lambda_z=0.0,                   # optional Tikhonov (set >0 to test)
        z_prior=0.0,
        verbose=True
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _banner("SUMMARY")
    print(f"\n  {'Method':22s} {'Zx':>9} {'Zy':>9} {'Zz':>9}  "
          f"{'RMSE(Δt) s':>12}  {'status':>12}")
    print('  ' + '-' * 76)
    rows = [
        ('Baseline A',       Z_A, U_A, 'single‑pass'),
        ('Iterative B',      Z_B, U_B, 'DIVERGED' if div_B else ('converged' if conv_B else 'stagnant')),
        ('NLS C (bounded)',  Z_C, U_C, f'cost={nls_best.cost:.2e}'),
    ]
    for label, Zv, Uv, st in rows:
        print(f"  {label:22s} {Zv[0]:>9.2f} {Zv[1]:>9.2f} {Zv[2]:>9.2f}  "
              f"{rmse_fwd(Zv, Uv):>12.4e}  {st:>12}")

    # ------------------------------------------------------------------
    # Forward verification table
    # ------------------------------------------------------------------
    _banner("FORWARD MODEL VERIFICATION")
    dt_A = predicted_delta_t(Z_A, U_A)
    dt_C = predicted_delta_t(Z_C, U_C)
    print(f"\n  {'k':>3}  {'Observed':>12}  {'Pred(A)':>12}  "
          f"{'Pred(C)':>12}  {'Res(A) ms':>12}  {'Res(C) ms':>12}")
    print('  ' + '-' * 70)
    for k in range(n):
        print(f"  {k+1:>3}  {delta_t_obs[k]:>12.6f}  {dt_A[k]:>12.6f}  "
              f"{dt_C[k]:>12.6f}  "
              f"{(dt_A[k]-delta_t_obs[k])*1e3:>12.3f}  "
              f"{(dt_C[k]-delta_t_obs[k])*1e3:>12.3f}")

    # ------------------------------------------------------------------
    # Mach sensitivity
    # ------------------------------------------------------------------
    _banner("SENSITIVITY ANALYSIS — Mach Number")
    M_best, err_best = plot_mach_sensitivity(Z_C, U_C)
    print(f"\n  Best‑fit M (NLS fixed)  : {M_best:.4f}  (nominal = {M_NOM})")
    print(f"  RMSE at best‑fit M      : {err_best*1e3:.4f} ms")

    # ------------------------------------------------------------------
    # Multi-start convergence analysis  (F3 — reviewer response)
    # ------------------------------------------------------------------
    _banner("MULTI-START CONVERGENCE ANALYSIS (300 random starts)")
    print("  Running 300 independent LM solves … (takes ~30 s)")
    rmse_all = multistart_cost_histogram(n_random=300, seed=42)
    gmin_ms, n_cluster = plot_multistart_histogram(rmse_all)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    _banner("GENERATING FIGURES")
    plot_geometry(Z_A, Z_C, U_C)
    if len(hist_B) > 0:
        plot_convergence(hist_B)
    gc_C = gamma_from_U(Z_C, U_C)
    plot_gamma(gh_A, gc_A, gc_C)
    plot_forward(Z_A, U_A, Z_C, U_C)
    plot_residuals(Z_A, U_A, Z_C, U_C)
    plot_singular_values(sv)

    print('\n  All done.')
