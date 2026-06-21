"""
Sniper Localization via Asynchronous Acoustic Sensors
======================================================
Python replication and extension of the Portuguese academic project:
  "Projecto 1 de MNO 2010-2011 — Localização de snipers usando sensores assíncronos"

Physics recap
-------------
A supersonic bullet (Mach M > 1) produces two acoustic events at each sensor k:
  - Muzzle blast   : travels from gun position Z at speed c;  arrival time T_k = ||S_k-Z||/c
  - Shockwave      : Mach-cone front sweeps the sensor;       arrival time t_k = (||S_k-Z||/c) sin(θ+γ_k)
    where θ = arcsin(1/M) is the Mach half-angle and
          γ_k = arccos((S_k-Z)ᵀU / ||S_k-Z||) is the angle between the bullet direction U
          and the sensor direction (S_k-Z).

Each sensor k measures the LOCAL difference Δt_k = T_k - t_k; no inter-sensor clock
synchronisation is required.

From Eq. (4) of the paper:
  Δt_k = (||S_k-Z|| / c) [1 - sin(θ + γ_k)]

Inverse problem: {Δt_k, S_k}_{k=1..n}  ⟹  recover (Z, U)

Three algorithms are compared:
  A  Linearised Least Squares  — original paper (one pass)
  B  Iterative Refinement      — alternate Z and U until convergence (may diverge)
  C  Nonlinear Least Squares   — Levenberg-Marquardt on full residual vector (multi-start)
"""

import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(42)

# =====================================================================
# 1. PHYSICAL CONSTANTS
# =====================================================================

def sound_speed(tau_celsius: float) -> float:
    """c = 331.3 √(1 + τ/273.15)  m/s"""
    return 331.3 * np.sqrt(1.0 + tau_celsius / 273.15)

def mach_cone_angle(M: float) -> float:
    """θ_M = arcsin(1/M)  — Mach cone half-angle"""
    return np.arcsin(1.0 / M)

TAU   = 25.0                    # atmospheric temperature [°C]
M_NOM = 2.67                    # nominal Mach number
C     = sound_speed(TAU)        # 346.129 m/s
THETA = mach_cone_angle(M_NOM)  # 0.38389 rad ≈ 22.0°

# =====================================================================
# 2. SENSOR DATA  (Table 1, Proj1 MNO 2010-2011)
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
d = C * delta_t_obs          # range proxy d_k = c Δt_k

# =====================================================================
# 3. FORWARD MODEL  and HELPERS
# =====================================================================

def q_factor(gamma: np.ndarray, theta: float = THETA) -> np.ndarray:
    """q_k = 1 − sin(θ + γ_k)  (denominator in Eq. 5)"""
    return 1.0 - np.sin(theta + gamma)


def spherical_to_cartesian(az: float, el: float) -> np.ndarray:
    return np.array([np.cos(el) * np.cos(az),
                     np.cos(el) * np.sin(az),
                     np.sin(el)])


def cartesian_to_spherical(U: np.ndarray):
    az = float(np.arctan2(U[1], U[0]))
    el = float(np.arcsin(np.clip(U[2], -1.0, 1.0)))
    return az, el


def predicted_delta_t(Z: np.ndarray, U: np.ndarray,
                      Smat: np.ndarray = S,
                      c: float = C, theta: float = THETA) -> np.ndarray:
    """Forward model Δt̂_k(Z, U)."""
    diffs = Smat - Z
    r     = np.linalg.norm(diffs, axis=1)
    cos_g = np.clip((diffs @ U) / r, -1.0, 1.0)
    gamma = np.arccos(cos_g)
    return r * q_factor(gamma, theta) / c


def rmse_fwd(Z, U, dt_obs=delta_t_obs):
    return float(np.sqrt(np.mean((predicted_delta_t(Z, U) - dt_obs) ** 2)))

# =====================================================================
# 4. BUILDING BLOCKS FOR ALTERNATING ALGORITHMS
# =====================================================================

def estimate_Z_linear(d_k, gamma):
    """
    Linearised LS for Z using Eq. (8):
        2(S_k - S_0)ᵀ Z = (d_0/q_0)² - (d_k/q_k)² - ||S_0||² + ||S_k||²

    Returns Z and the condition number of the coefficient matrix.
    """
    q  = q_factor(gamma)
    r2 = (d_k / q) ** 2

    A = 2.0 * (S[1:] - S[0])
    b = (r2[0] - r2[1:]
         - np.dot(S[0], S[0])
         + np.einsum('ij,ij->i', S[1:], S[1:]))

    Z, _, _, sv = np.linalg.lstsq(A, b, rcond=None)
    cond = float(sv[0] / sv[-1]) if sv[-1] > 1e-15 else np.inf
    return Z, cond


def gamma_from_Z(Z):
    """γ̂_k = arcsin(1 - d_k/r_k) − θ  (Eq. 9)"""
    r   = np.linalg.norm(S - Z, axis=1)
    arg = np.clip(1.0 - d / r, -1.0, 1.0)
    return np.arcsin(arg) - THETA, r


def estimate_U(Z, gamma):
    """Least-squares fit for U from (S_k-Z)ᵀU = r_k cos γ_k  (Eq. 10)."""
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    U, _, _, _ = np.linalg.lstsq(diffs, r * np.cos(gamma), rcond=None)
    return U / np.linalg.norm(U)


def gamma_from_U(Z, U):
    """γ̌_k = arccos((S_k-Z)ᵀÛ / ||S_k-Z||)  (Eq. 11)"""
    diffs = S - Z
    r     = np.linalg.norm(diffs, axis=1)
    return np.arccos(np.clip((diffs @ U) / r, -1.0, 1.0))

# =====================================================================
# 5. ALGORITHM A — ORIGINAL SINGLE-PASS
# =====================================================================

def algorithm_A(gamma_init, verbose=True):
    if verbose:
        _banner("Algorithm A — Original Single-Pass  (Proj1 MNO 2010)")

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
# 6. ALGORITHM B — ITERATIVE REFINEMENT
# =====================================================================

def algorithm_B(gamma_init, max_iter=200, tol=1e-12, verbose=True):
    if verbose:
        _banner("Algorithm B — Iterative Refinement")

    gamma  = gamma_init.copy()
    Z_prev = np.zeros(3)
    hist   = []
    converged = False

    for it in range(max_iter):
        Z, _  = estimate_Z_linear(d, gamma)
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

    if not converged and verbose:
        print(f"  *** DID NOT CONVERGE in {max_iter} iterations ***")
        print(f"  Final ‖ΔZ‖ = {hist[-1]:.2e} m  (diverging)")

    if verbose:
        _print_ZU(Z, U)
        _print_gamma_table(gamma, gamma_from_U(Z, U), np.linalg.norm(S - Z, axis=1))
        print(f"  Forward RMSE : {rmse_fwd(Z, U):.4e} s")

    return Z, U, gamma, hist, converged

# =====================================================================
# 7. ALGORITHM C — NONLINEAR LEAST SQUARES  (multi-start)
# =====================================================================

def _nls_residuals(x):
    Z  = x[:3]
    U  = spherical_to_cartesian(x[3], x[4])
    return predicted_delta_t(Z, U) - delta_t_obs


def _single_nls(Z0, U0):
    az0, el0 = cartesian_to_spherical(U0)
    x0  = np.array([Z0[0], Z0[1], Z0[2], az0, el0])
    return least_squares(_nls_residuals, x0, method='lm',
                         xtol=1e-15, ftol=1e-15, gtol=1e-15,
                         max_nfev=50_000)


def algorithm_C(Z_warm, U_warm, n_random=500, verbose=True):
    """
    Nonlinear LS with multi-start:
      - One warm start from Algorithm B result
      - n_random random trials over a search box  [−800,800]² × [−50,50]  for Z
        and uniform (az, el) for U direction.
    """
    if verbose:
        _banner("Algorithm C — Nonlinear Least Squares  (multi-start)")

    best = _single_nls(Z_warm, U_warm)
    if verbose:
        print(f"  Warm start: cost = {best.cost:.4e}")

    for _ in range(n_random):
        Z_rand = np.array([np.random.uniform(-800, 800),
                           np.random.uniform(-800, 800),
                           np.random.uniform(-50,   50)])
        az_r   = np.random.uniform(-np.pi, np.pi)
        el_r   = np.random.uniform(-np.pi / 2, np.pi / 2)
        U_rand = spherical_to_cartesian(az_r, el_r)
        res    = _single_nls(Z_rand, U_rand)
        if res.cost < best.cost:
            best = res

    Z_nls = best.x[:3]
    U_nls = spherical_to_cartesian(best.x[3], best.x[4])

    if verbose:
        _print_ZU(Z_nls, U_nls)
        gc = gamma_from_U(Z_nls, U_nls)
        _, r = gamma_from_Z(Z_nls)
        _print_gamma_table(gc, gc, r)
        print(f"  ‖residual‖   : {np.linalg.norm(best.fun):.4e}")
        print(f"  Forward RMSE : {rmse_fwd(Z_nls, U_nls):.4e} s")
        print(f"  Cost         : {best.cost:.4e}")

    return Z_nls, U_nls, best

# =====================================================================
# 8. CONDITION NUMBER ANALYSIS
# =====================================================================

def condition_number_analysis():
    """
    Report the conditioning of the linearisation matrix A = 2(S_k - S_0)
    and its singular values, to explain the ill-determination of Z_z.
    """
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
    ax.set_title('3-D Sensor / Shooter Geometry', fontsize=12)
    ax.legend(fontsize=8, loc='upper left')
    _save(fig, 'geometry_3d')


def plot_convergence(hist_B):
    fig, ax = plt.subplots(figsize=(6, 4))
    it = np.arange(1, len(hist_B) + 1)
    ax.semilogy(it, hist_B, 'b-o', ms=3, lw=1.5)
    ax.set_xlabel('Iteration', fontsize=11)
    ax.set_ylabel(r'$\|\hat{Z}^{(i)} - \hat{Z}^{(i-1)}\|_2$  (m)', fontsize=11)
    ax.set_title('Algorithm B — Divergence of Iterative Refinement', fontsize=11)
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

    for ax, (label, dt_pred) in zip(axes, [('Original (A)', dt_A), ('NLS (C)', dt_C)]):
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
    ax.bar(ks - w / 2, res_A, w, color='red',   alpha=0.7, label='Original (A)')
    ax.bar(ks + w / 2, res_C, w, color='green', alpha=0.7, label='NLS (C)')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('Sensor $k$', fontsize=11)
    ax.set_ylabel(r'$\hat{\Delta t}_k - \Delta t_k$  (ms)', fontsize=11)
    ax.set_title('Per-sensor residuals', fontsize=11)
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
               label=f'Best-fit M ≈ {M_range[idx_min]:.3f}')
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
# 11. PRETTY-PRINT HELPERS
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
    print('#  Python replication of Proj1 MNO 2010-2011')
    print('#' * 68)
    print(f'\n  Speed of sound c = {C:.6f} m/s  (τ = {TAU} °C)')
    print(f'  Mach number   M = {M_NOM}')
    print(f'  Mach angle  θ_M = {np.degrees(THETA):.6f}°')
    print(f'  Range proxies d_k (m) = {np.round(d, 3)}')

    gamma0 = np.full(n, 0.01)   # initial estimate from original paper

    # ------------------------------------------------------------------
    # Algorithm A
    # ------------------------------------------------------------------
    Z_A, U_A, gh_A, gc_A, cond_A = algorithm_A(gamma0)

    # ------------------------------------------------------------------
    # Algorithm B
    # ------------------------------------------------------------------
    Z_B, U_B, g_B, hist_B, conv_B = algorithm_B(gamma0)

    # ------------------------------------------------------------------
    # Condition number analysis
    # ------------------------------------------------------------------
    _banner("Condition Number Analysis — Linearisation Matrix A")
    A_mat, sv = condition_number_analysis()
    print(f"\n  Singular values of 2(S_k-S_0): {np.round(sv, 3)}")
    print(f"  Condition number κ(A)         : {sv[0]/sv[-1]:.2e}")
    # z-column: check how small the z-component of A is
    z_col_norm = np.linalg.norm(A_mat[:, 2])
    xy_col_norm = np.linalg.norm(A_mat[:, :2])
    print(f"  ‖A_z column‖ / ‖A_xy columns‖: "
          f"{z_col_norm:.2f} / {xy_col_norm:.2f} = {z_col_norm/xy_col_norm:.4f}")
    print("  → z-component is ~{:.0f}x weaker than x,y; "
          "Z_z is numerically ill-determined.".format(xy_col_norm / z_col_norm))

    # ------------------------------------------------------------------
    # Algorithm C  (multi-start NLS)
    # ------------------------------------------------------------------
    Z_C, U_C, nls_best = algorithm_C(Z_B, U_B, n_random=300, verbose=True)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    _banner("SUMMARY")
    print(f"\n  {'Method':22s} {'Zx':>9} {'Zy':>9} {'Zz':>9}  "
          f"{'RMSE(Δt) s':>12}  {'status':>12}")
    print('  ' + '-' * 76)
    rows = [
        ('Original A',    Z_A, U_A, 'single-pass'),
        ('Iterative B',   Z_B, U_B, 'DIVERGED' if not conv_B else 'converged'),
        ('NLS C',         Z_C, U_C, f'cost={nls_best.cost:.2e}'),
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
    print(f"\n  Best-fit M (NLS fixed)  : {M_best:.4f}  (nominal = {M_NOM})")
    print(f"  RMSE at best-fit M      : {err_best*1e3:.4f} ms")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    _banner("GENERATING FIGURES")
    plot_geometry(Z_A, Z_C, U_C)
    plot_convergence(hist_B)
    gc_C = gamma_from_U(Z_C, U_C)
    plot_gamma(gh_A, gc_A, gc_C)
    plot_forward(Z_A, U_A, Z_C, U_C)
    plot_residuals(Z_A, U_A, Z_C, U_C)
    plot_singular_values(sv)

    print('\n  All done.')
